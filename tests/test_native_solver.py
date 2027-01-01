"""The complete solver in C++ as Python sees it (``nppro.convex._native``) against ``nppro.Solver``.

Random sequences of new data, new matrices, rows and starts, in both: every field of every result
must be the same, to the bit, the counters and the message too. What the two add up in another order
(``d`` of a fit with more rows than columns, several terms of a Hessian at once) is compared to
rounding in ``test_cpp_library.py``, on the same C++ code. That the functions of the core, which
``nppro.Solver`` calls, have the bits of numba is the matter of ``test_backend.py``.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import signal
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import fields
from types import FrameType
from typing import Any

import numpy as np
import pytest

from nppro import Options, PresolvedProblem, Problem, Result, Solver, Status, presolve
from nppro.convex._native import NativeSolver
from nppro.convex.problem import sparse_copy
from nppro.core.arrays import DType, FloatArray
from nppro.core.backend import BACKEND
from nppro.testing import (
    random_infeasible,
    random_lp,
    random_psd_qp,
    random_qp,
    random_unbounded_lp,
    random_unbounded_psd_qp,
)

if BACKEND != "cpp":
    pytest.skip("needs the C++ core", allow_module_level=True)

BOTH = pytest.mark.parametrize("dtype", [np.float32, np.float64])
INF = np.inf
SIGNALS = pytest.mark.skipif(
    sys.platform == "win32", reason="os.kill(SIGINT) terminates the process on Windows"
)


def _same(ours: Result, theirs: Result) -> None:
    """Every field but the time is the same, to the bit."""
    for field in fields(Result):
        a, b = getattr(ours, field.name), getattr(theirs, field.name)
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), field.name
        elif field.name != "solve_time":
            assert type(a) is type(b) and a == b, field.name


def _refusal(solver: Any, name: str, *args: Any, **data: Any) -> str:
    """Return why a call is refused; "" if it is not."""
    try:
        getattr(solver, name)(*args, **data)
    except ValueError as error:
        return str(error)
    return ""


def _problems(rng: np.random.Generator, n: int, m: int, dtype: DType) -> Iterator[Problem]:
    """QPs and LPs of every outcome, and fits and penalties of every kind."""
    kind: dict[str, Any] = {"seed": int(rng.integers(1 << 30)), "dtype": dtype}
    yield random_qp(n, m, degenerate_fraction=0.3, equality_fraction=0.1, **kind)[0]
    yield random_psd_qp(n, m, rank=n // 2, **kind)[0]
    yield random_lp(n, m, **kind)[0]
    yield random_infeasible(n, m, **kind)[0]
    yield random_unbounded_lp(n, m, **kind)[0]
    yield random_unbounded_psd_qp(n, m, rank=n // 2, **kind)[0]
    size = 10.0 ** rng.uniform(-2, 2, n)
    box = (0.3 + rng.random(n)) / size
    A, f = rng.standard_normal((m, n)) * size, rng.standard_normal(n) * size
    rest: dict[str, Any] = {"lbA": -0.3, "ubA": 0.3, "dtype": dtype}
    for mc in (n // 2, n + 5, 12 * n + 30):
        C, d = rng.standard_normal((mc, n)) * size, rng.standard_normal(mc)
        yield Problem(None, 0.1 * f, A, -box, box, C=C, d=d, **rest)
        yield Problem(None, 0.1 * f, A, -box, box, C=C, lbC=d - 0.3, ubC=d + 0.5, **rest)
        yield Problem(None, 0.1 * f, A, -box, box, C=C, d=d, wC=0.4, **rest)
        yield Problem(None, f, A, -box, box, C=C, d=d, wA=0.2, **rest)
    wx = np.where(np.arange(n) % 2 == 0, 0.5, INF)
    yield Problem(C.T @ C / mc, 2.0 * f, A, -box, box, wx=wx, wA=0.2, **rest)


def _sparse(problem: Problem) -> Problem:
    """``H`` and ``A`` by rows."""
    if problem.C is None:
        return sparse_copy(problem)
    p = problem
    return Problem(None, p.f, sparse_copy(p).A, p.lb, p.ub, p.lbA, p.ubA, C=p.C, d=p.d, lbC=p.lbC,
                   ubC=p.ubC, wC=p.wC, wx=p.wx, wA=p.wA, dtype=p.dtype)  # fmt: skip


def _reducible(rng: np.random.Generator, p: Problem) -> Problem:
    """``p`` with rows that presolve takes out: empty, of one entry, a multiple of another one."""
    A = np.array(p.A if isinstance(p.A, np.ndarray) else p.A.toarray())
    for j in range(p.m):
        kind = rng.integers(5)
        if kind == 0:
            A[j, rng.random(p.n) < 0.7] = 0.0
        elif kind == 1:
            A[j] = np.where(np.arange(p.n) == rng.integers(p.n), A[j], 0.0)
        elif kind == 2:
            A[j] = (2.0 if j % 2 else -0.5) * A[j - 1]
    return Problem(None if p.C is not None else p.H, p.f, A, p.lb, p.ub, p.lbA, p.ubA, C=p.C,
                   d=p.d, lbC=p.lbC, ubC=p.ubC, wC=p.wC, dtype=p.dtype)  # fmt: skip


def _step(rng: np.random.Generator, p: Problem) -> tuple[str, tuple[Any, ...], dict[str, Any]]:
    """Return a change of ``p``: a method with its arguments."""
    n, m = p.n, p.m

    def small(shape: Any) -> FloatArray:
        out: FloatArray = 0.3 * rng.standard_normal(shape)
        return out

    size = np.mean(np.abs(p.f)) + 0.1
    steps: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = [
        ("update", (), {"f": p.f + size * small(n)}),
        ("update", (), {"lb": p.lb - 0.1 * rng.random(n), "ubA": p.ubA + 0.1 * rng.random(m)}),
        ("update", (), {"ub": p.ub + 0.1 * rng.random(n), "lbA": p.lbA, "f": p.f}),
        ("update", (), {"A": (p.A if isinstance(p.A, np.ndarray) else p.A.toarray()) * 1.5}),
        ("solve", (small(n),), {}),
        ("solve", (), {}),
    ]
    if p.C is None and p.H is not None:
        Q: FloatArray = small((n, n))
        new = {"H": Q[: n // 2].T @ Q[: n // 2]}, {"H": Q.T @ Q + np.eye(n)}, {"H": 0.0 * Q}
        steps += [("update", (), h) for h in new]
        if isinstance(p.H, np.ndarray):
            steps.append(("update_hessian", (small(n), 0.5), {}))
    elif p.C is None:
        steps.append(("update", (), {"wA": np.full(m, 0.3)}))  # the first weights
    if p.C is not None:
        C: FloatArray = np.asarray(p.C) + 0.1 * small(p.C.shape)
        mc = int(rng.integers(1, 2 * n + 4))  # another number of rows
        D, e = small((mc, n)) * np.max(np.abs(C), axis=0), small(mc)
        if p.lbC is not None and p.ubC is not None:
            steps.append(("update", (), {"C": C}))
            steps.append(("update", (), {"lbC": p.lbC - 0.1}))
            steps.append(("update", (), {"wC": np.full(len(C), 0.3)}))
            steps.append(("update", (), {"C": D, "lbC": e, "ubC": e + 0.1}))
            steps.append(("update", (), {"C": D, "lbC": e, "ubC": e + 0.1, "wC": np.full(mc, 0.2)}))
        elif p.d is not None:
            steps.append(("update", (), {"C": C}))
            steps += 2 * [("update", (), {"C": D, "d": e})]
            steps += 2 * [("add_rows", (D[0], e[0]), {})]
    some = rng.choice(n, 2, replace=False)
    steps.append(("set_bounds", (some,), {"lb": p.lb[some] - 0.1, "ub": p.ub[some] - 0.1}))
    name, args, data = steps[rng.integers(len(steps))]
    to = p.dtype
    data = {k: np.asarray(v, dtype=to) for k, v in data.items()}
    if "A" in data and not isinstance(p.A, np.ndarray):
        data["A"] = type(p.A).from_dense(data["A"], to)
    if "H" in data and not isinstance(p.H, np.ndarray):
        data["H"] = type(p.H).from_dense(data["H"], to)  # type: ignore[union-attr]
    return name, tuple(a if a is some else np.asarray(a, dtype=to) for a in args), data


def _twins(rng: np.random.Generator, solvers: list[Any], states: list[Any]) -> list[Any]:
    """Leave, save or copy the state of both solvers; return those that go on."""
    what = rng.integers(7)
    if what == 0:
        states[:] = [s.snapshot() for s in solvers]
        assert states[0].x.tobytes() == states[1].x.tobytes()
        assert states[0].ws.tobytes() == states[1].ws.tobytes()
    elif what == 1 and states:
        for s, state in zip(solvers, states, strict=True):
            s.restore(state)
    elif what == 2:
        for s in solvers:
            s.checkpoint(0)
    elif what == 3:
        why = [_refusal(s, "rollback", 0) for s in solvers]
        assert why[0] == why[1]
    elif what == 4:
        return [s.fork().reserve_checkpoints(1) for s in solvers]
    elif what == 5:
        return [pickle.loads(pickle.dumps(s)).reserve_checkpoints(1) for s in solvers]
    return solvers


@BOTH
def test_random_sequences_give_the_same_results(dtype: DType) -> None:
    seen: Counter[str] = Counter()
    for seed in range(8):
        rng = np.random.default_rng(seed)
        n, m = int(rng.integers(4, 25)), int(rng.integers(2, 25))
        for k, dense in enumerate(_problems(rng, n, m, dtype)):
            problem = _sparse(dense) if (seed + k) % 2 else dense
            given: Problem | PresolvedProblem = problem
            if rng.random() < 0.3 and not problem.is_penalized:
                problem = _reducible(rng, problem)
                given = presolve(problem)
            options = Options(predict=seed % 4 != 3, scaling=seed % 3 != 2)
            ours, theirs = NativeSolver(given, options), Solver(given, options)
            for s in (ours, theirs):
                s.reserve_checkpoints(1).checkpoint(0)
            _same(ours.solve(), theirs.solve())
            states: list[Any] = []
            for _ in range(12):
                ours, theirs = _twins(rng, [ours, theirs], states)
                name, args, data = _step(rng, problem)
                if name == "solve":
                    a, b = ours.solve(*args), theirs.solve(*args)
                else:
                    why = _refusal(ours, name, *args, **data)
                    assert why == _refusal(theirs, name, *args, **data)
                    seen["refused"] += why != ""
                    a, b = ours.solve(), theirs.solve()
                _same(a, b)
                seen[b.status.name] += 1
                seen[name] += 1
                seen["certificate"] += b.certificate is not None
    assert min(seen[s] for s in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED", "update_hessian")) > 10


@BOTH
def test_rows_that_come_and_go(dtype: DType) -> None:
    rng = np.random.default_rng(1)
    C: FloatArray = rng.standard_normal((60, 8)).astype(dtype)
    d: FloatArray = rng.standard_normal(60).astype(dtype)
    fit = Problem(None, np.zeros(8), C=C[:20], d=d[:20], lb=-0.2, ub=0.2, dtype=dtype)
    ours, theirs = NativeSolver(fit), Solver(fit)
    for k in range(20, 30):
        _same(ours.add_rows(C[k], d[k]).solve(), theirs.add_rows(C[k], d[k]).solve())
        old = k - 20
        _same(ours.remove_rows(C[old], d[old]).solve(), theirs.remove_rows(C[old], d[old]).solve())
    for solver in (ours, theirs):
        with pytest.raises(ValueError, match="rank deficient"):
            solver.remove_rows(100.0 * C[:8], d[:8])
        with pytest.raises(ValueError, match="the rows are not kept"):
            solver.update(d=d[:20])
        with pytest.raises(ValueError, match="needs its target d"):
            solver.update(C=C[:20])
    _same(ours.update(C=C[:20], d=d[:20]).solve(), theirs.update(C=C[:20], d=d[:20]).solve())


@BOTH
@pytest.mark.parametrize("count", [0, 1, 5, 8])
def test_rows_that_come_to_a_fit_of_few(count: int, dtype: DType) -> None:
    """Up to ``n`` rows are held as they are; the first change makes a triangle of them."""
    rng = np.random.default_rng(count)
    C: FloatArray = rng.standard_normal((40, 8)).astype(dtype)
    d: FloatArray = rng.standard_normal(40).astype(dtype)
    fit = Problem(None, np.zeros(8), C=C[:count], d=d[:count], lb=-0.2, ub=0.2, dtype=dtype)
    ours, theirs = NativeSolver(fit), Solver(fit)
    _same(ours.solve(), theirs.solve())
    for k in range(count, count + 12):
        forget = 0.9 if k % 3 == 0 else 1.0
        for solver in (ours, theirs):
            solver.add_rows(C[k], d[k], forget=forget)
        _same(ours.solve(), theirs.solve())
    for solver in (ours, theirs):
        solver.remove_rows(C[count + 11], d[count + 11])
    _same(ours.solve(), theirs.solve())
    few = {"C": C[:3], "d": d[:3]}  # held as they are again
    _same(ours.update(**few).solve(), theirs.update(**few).solve())
    _same(ours.add_rows(C[9], d[9]).solve(), theirs.add_rows(C[9], d[9]).solve())


def test_old_results_outlive_a_move() -> None:
    rng = np.random.default_rng(0)
    C, d = rng.standard_normal((30, 6)), rng.standard_normal(30)
    solver = NativeSolver(Problem(None, np.zeros(6), C=C[:10], d=d[:10]))
    before, held = solver.solve(), solver.memory_footprint
    kept = before.copy()
    after = solver.update(C=C, d=d).solve()
    assert solver.memory_footprint > held
    assert after.x is not before.x
    del solver, after
    assert before.x.tobytes() == kept.x.tobytes()


def test_a_solver_of_another_version_is_not_loaded() -> None:
    solver = NativeSolver(random_qp(5, 3, seed=0)[0])
    state = solver.__getstate__()
    core: Any = state["_core"]
    for bad in (("1.0.0", *core[1:]), (*core[:-1], core[-1][:-8])):
        with pytest.raises(ValueError, match="another version"):
            object.__new__(NativeSolver).__setstate__(state | {"_core": bad})


@pytest.mark.parametrize(
    "options",
    [
        Options(tol_dual=1e-15, tol_rel=0.0), Options(tol_primal=1e-3), Options(tol_rel=1e-6),
        Options(tol_primal=1e-16, tol_dual=1e-12), Options(max_iter=3), Options(max_iter=12),
    ],
)  # fmt: skip
def test_the_options_and_every_message(options: Options) -> None:
    for seed in range(6):
        for problem in (random_psd_qp(25, 15, rank=12, seed=seed)[0],
                        random_qp(25, 15, cond=1e6, seed=seed)[0]):  # fmt: skip
            _same(NativeSolver(problem, options).solve(), Solver(problem, options).solve())


def test_bad_data_are_refused_as_by_the_solver() -> None:
    n, m = 6, 4
    p = random_qp(n, m, seed=3)[0]
    C, d = np.eye(9, n) + 0.1, np.ones(9)
    fit = Problem(None, p.f, p.A, C=C, d=d)
    soft = Problem(None, p.f, p.A, C=C, lbC=d, ubC=d)
    lp = Problem(None, p.f, p.A, -1.0, 1.0)
    nan, inf = np.full(n, np.nan), np.full(n, INF)
    assert isinstance(p.H, np.ndarray)
    bad: list[tuple[Problem, str, tuple[Any, ...], dict[str, Any]]] = [
        (p, "update", (), data)
        for data in (
            {"f": nan}, {"f": np.ones(n + 1)}, {"lb": inf}, {"ub": -inf}, {"lbA": nan},
            {"ubA": np.ones(m + 1)}, {"d": d}, {"lbC": d}, {"C": C}, {"H": -p.H}, {"H": np.ones(n)},
            {"H": p.H + np.triu(np.ones((n, n)), 1)}, {"A": np.ones((m + 1, n))}, {"f": 1j * p.f},
            {"A": sparse_copy(p).A}, {"H": sparse_copy(p).H},
        )
    ]  # fmt: skip
    bad += [
        (lp, "update", (), {"H": p.H}), (fit, "update", (), {"H": p.H}),
        (fit, "update", (), {"ubC": d}), (soft, "update", (), {"d": d}),
        (p, "add_rows", (C, d), {}), (soft, "add_rows", (C, d), {}),
        (fit, "add_rows", (C, d), {"forget": 0.0}), (fit, "add_rows", (C[:, :2], d), {}),
        (p, "update_hessian", (np.ones(n), -1e6), {}), (p, "update_hessian", (nan,), {}),
        (sparse_copy(p), "update_hessian", (np.ones(n),), {}), (p, "solve", (nan,), {}),
    ]  # fmt: skip
    for problem, name, args, data in bad:
        ours, theirs = NativeSolver(problem), Solver(problem)
        ours.solve()
        theirs.solve()
        why = _refusal(ours, name, *args, **data)
        assert why and why == _refusal(theirs, name, *args, **data)
        if "not positive semidefinite" in why:  # the test of H took the memory of the factor
            assert np.allclose(ours.solve().x, theirs.solve().x, rtol=0, atol=1e-12)
        else:
            _same(ours.solve(), theirs.solve())
    indefinite = Problem(-p.H, p.f)
    why = _refusal(NativeSolver, "__call__", indefinite)
    assert why and why == _refusal(Solver, "__call__", indefinite)
    with pytest.raises(TypeError):
        NativeSolver(p).update(g=p.f)


@BOTH
def test_derivatives(dtype: DType) -> None:
    """To rounding: the reference forms the terms in Python."""
    tol = 1e-8 if dtype is np.float64 else 3e-3

    def close(a: Any, b: Any) -> None:
        assert (a is None) == (b is None)
        if a is not None:
            assert a.dtype == b.dtype == np.float64
            assert np.max(abs(a - b), initial=0.0) <= tol * (1.0 + np.max(abs(b), initial=0.0))

    seen: Counter[str] = Counter()
    for seed in range(6):
        rng = np.random.default_rng(seed)
        for k, dense in enumerate(_problems(rng, 9, 6, dtype)):
            problem = _sparse(dense) if (seed + k) % 2 else dense
            ours, theirs = NativeSolver(problem), Solver(problem)
            v = rng.standard_normal(9)
            assert _refusal(ours, "gradient", v) == _refusal(theirs, "gradient", v) != ""
            if not ours.solve().ok:
                continue
            theirs.solve()
            change: dict[str, Any] = {k: rng.standard_normal(9) for k in ("f", "lb", "ub")}
            change |= {name: rng.standard_normal(6) for name in ("lbA", "ubA")}
            change["A"] = rng.standard_normal((6, 9))
            if problem.C is None:
                change["H"] = rng.standard_normal((9, 9))
            if problem.C is not None:
                rows = ("d",) if problem.lbC is None else ("lbC", "ubC", "wC")
                change |= {name: rng.standard_normal(problem.C.shape[0]) for name in rows}
            why = _refusal(theirs, "derivative", **change)
            assert _refusal(ours, "derivative", **change) == why
            if why:  # not unique
                seen["refused"] += 1
                continue
            a, b = ours.derivative(**change), theirs.derivative(**change)
            for name in ("x", "lam_x", "lam_A"):
                close(getattr(a, name), getattr(b, name))
            g, h = ours.gradient(v), theirs.gradient(v)
            names = ["f", "lb", "ub", "lbA", "ubA", "d", "lbC", "ubC", "wC", "A"]
            for name in [*names, "H" if problem.C is None else "C"]:
                close(getattr(g, name), getattr(h, name))
            for bad in ({"d": v}, {"lbC": v}, {"H": np.eye(9)}, {"f": np.nan * v}, {"A": v}):
                assert _refusal(ours, "derivative", **bad) == _refusal(theirs, "derivative", **bad)
            seen["compared"] += 1
    assert seen["compared"] > 60
    assert seen["refused"] >= 3
    fit = NativeSolver(Problem(None, np.zeros(2), C=np.eye(3, 2), d=np.ones(3)))
    fit.solve()
    fit.add_rows(np.ones(2), 1.0).solve()
    with pytest.raises(ValueError, match="after add_rows"):
        fit.gradient(np.ones(2))


def test_results_are_views_that_keep_the_memory() -> None:
    problem = random_qp(10, 6, seed=1)[0]
    solver = NativeSolver(problem)
    first = solver.solve()
    kept = first.copy()
    assert first.x is solver.solve().x and not first.x.flags.writeable
    assert solver.memory_footprint > 8 * 11 * 11
    del solver
    assert first.x.tobytes() == kept.x.tobytes()


# -------------------------------------------------------------------- what stops a solve
def _long() -> Problem:
    return random_lp(400, 600, seed=2)[0]


SLOW = Options(predict=False)


def test_the_time_limit() -> None:
    short = Options(predict=False, time_limit=1e-9)
    r = NativeSolver(_long(), short).solve()
    assert r.status is Status.TIME_LIMIT
    assert r.message == Solver(_long(), short).solve().message
    problem = random_qp(20, 10, seed=1)[0]
    _same(NativeSolver(problem, Options(time_limit=60.0)).solve(), Solver(problem).solve())


def _stopped_by(number: int, solver: NativeSolver, after: float) -> Result:
    timer = threading.Timer(after, lambda: os.kill(os.getpid(), number))
    timer.start()
    try:
        return solver.solve()
    finally:
        timer.join()


@SIGNALS
def test_ctrl_c() -> None:
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        solver = NativeSolver(_long(), SLOW)
        whole = solver.solve().copy()
        solver = NativeSolver(_long(), SLOW)
        r = None
        with contextlib.suppress(KeyboardInterrupt):  # the signal came after the solve
            r = _stopped_by(signal.SIGINT, solver, whole.solve_time / 4)
        if r is None:
            pytest.skip("the solve finished before the signal")
        assert r.status is Status.INTERRUPTED and r.message.startswith("interrupted (Ctrl-C)")
        assert r.solve_time < whole.solve_time
        again = solver.solve()
        assert abs(again.objective - whole.objective) < 1e-9 * abs(whole.objective)
    finally:
        signal.signal(signal.SIGINT, previous)


@SIGNALS
def test_a_handler_of_the_application() -> None:
    """It runs during the solve; what it raises ends the solve and arrives."""
    seen: list[int] = []

    def note(number: int, frame: FrameType | None) -> None:
        seen.append(number)

    def fail(number: int, frame: FrameType | None) -> None:
        raise OverflowError("enough")

    def own(number: int, frame: FrameType | None) -> None:
        raise KeyboardInterrupt("mine")

    solver = NativeSolver(_long(), SLOW)
    time_needed = solver.solve().solve_time
    for number, handler, error in (
        (signal.SIGUSR1, note, None), (signal.SIGUSR1, fail, OverflowError),
        (signal.SIGINT, own, KeyboardInterrupt),
    ):  # fmt: skip
        solver = NativeSolver(_long(), SLOW)
        previous = signal.signal(number, handler)
        try:
            if error is None:
                assert _stopped_by(number, solver, time_needed / 4).ok
                assert seen == [number]
            else:
                with pytest.raises(error):
                    _stopped_by(number, solver, time_needed / 4)
            assert solver.solve().ok
        finally:
            signal.signal(number, previous)


def test_solves_in_threads_do_not_wait_for_python() -> None:
    """A thread other than the main one never asks for the GIL during a solve."""
    solver = NativeSolver(_long(), SLOW)
    alone = solver.solve().solve_time
    solver = NativeSolver(_long(), SLOW)
    results: list[Result] = []
    thread = threading.Thread(target=lambda: results.append(solver.solve()))
    thread.start()
    end = time.perf_counter() + 20.0 * alone + 5.0
    while not results and time.perf_counter() < end:
        sum(range(1000))  # holds the GIL
    thread.join()
    assert results[0].ok
