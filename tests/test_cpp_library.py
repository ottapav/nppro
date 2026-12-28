"""The library with the interface of ``nppro.h`` against ``nppro.Solver``.

The same problems, options and updates in both: the results must have the same bits, but after a new
target ``d``, where the reference multiplies with NumPy. How to run it: ``cpp_core.py``.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from c_library import CError, CSolver, Outcome
from cpp_core import EACH_NPPRO, require_build
from nppro import Options, Problem, Result, Solver
from nppro.convex.problem import sparse_copy
from nppro.core.arrays import DType, FloatArray
from nppro.testing import (
    random_infeasible,
    random_lp,
    random_psd_qp,
    random_qp,
    random_unbounded_lp,
    random_unbounded_psd_qp,
)

require_build(numba=False)

BOTH = pytest.mark.parametrize("dtype", [np.float32, np.float64])
INF = np.inf


def _same(ours: Result, theirs: Outcome) -> None:
    """Every result has the same bits."""
    assert ours.status.name == theirs.status
    if theirs.status not in ("INFEASIBLE", "UNBOUNDED"):
        for name in ("x", "lam_x", "lam_A", "working_set"):
            assert getattr(ours, name).tobytes() == getattr(theirs, name).tobytes(), name
    if theirs.certificate is not None:
        assert ours.certificate is not None
        assert ours.certificate.tobytes() == theirs.certificate.tobytes()
    else:
        assert ours.certificate is None or not ours.certificate.any()
    for name in ("objective", "primal_residual", "dual_residual", "duality_gap", "iterations"):
        assert getattr(ours, name) == getattr(theirs, name), name
    assert ours.events["newton_solves"] == theirs.newton_solves


def _dense(rng: np.random.Generator, n: int, m: int, kind: dict[str, Any]) -> Iterator[Problem]:
    """QPs and LPs of every outcome."""
    yield random_qp(n, m, **kind)[0]
    yield random_qp(n, m, degenerate_fraction=0.5, equality_fraction=0.1, **kind)[0]
    yield random_psd_qp(n, m, rank=n // 2, **kind)[0]
    yield random_lp(n, m, **kind)[0]
    yield random_infeasible(n, m, **kind)[0]
    yield random_unbounded_lp(n, m, **kind)[0]
    yield random_unbounded_psd_qp(n, m, rank=n // 2, **kind)[0]
    H = np.diag(2.0 + rng.random(80)) + np.diag(rng.random(79), 1)  # the prediction factors it
    A = np.zeros((40, 80))  # as a sparse matrix, also if it is given dense
    for j in range(40):
        A[j, 2 * j : 2 * j + 3] = rng.standard_normal(min(3, 80 - 2 * j))
    f = 5.0 * rng.standard_normal(80)
    yield Problem((H + H.T) / 2, f, A, -1.0, 1.0, lbA=-0.3, ubA=0.2, dtype=kind["dtype"])
    for share in (0.04, 0.06, 0.08):  # from sparse to dense: where the factor of it fills in
        A = rng.standard_normal((40, 80)) * (rng.random((40, 80)) < share)
        yield Problem(np.eye(80), f, A, -1.0, 1.0, lbA=-0.3, ubA=0.2, dtype=kind["dtype"])


def _families(rng: np.random.Generator, n: int, m: int, dtype: DType) -> Iterator[Problem]:
    """Least squares with every kind of row, and bounds at a price, on a badly scaled problem."""
    size = 10.0 ** rng.uniform(-2, 2, n)
    box = (0.3 + rng.random(n)) / size
    A, f = rng.standard_normal((m, n)) * size, rng.standard_normal(n) * size
    rest: dict[str, Any] = {"lbA": -0.3, "ubA": 0.3, "dtype": dtype}
    for mc in (n // 2, n, n + 5, 12 * n + 30):  # with the last one the rows go in as a tree
        C, d = rng.standard_normal((mc, n)) * size, rng.standard_normal(mc)
        yield Problem(None, 0.1 * f, A, -box, box, C=C, d=d, **rest)
        yield Problem(None, 0.1 * f, A, -box, box, C=C, lbC=d - 0.3, ubC=d + 0.5, **rest)
        yield Problem(None, 0.1 * f, A, -box, box, C=C, d=d, wC=0.4, **rest)
        yield Problem(None, f, A, -box, box, C=C, d=d, wA=0.2, **rest)
    H = C.T @ C / mc
    wx = np.where(np.arange(n) % 2 == 0, 0.5, INF)
    yield Problem(H, 2.0 * f, A, -box, box, wx=wx, wA=0.2, **rest)


def _check(
    path: Path, problem: Problem, options: Options, rng: np.random.Generator
) -> Counter[str]:
    """Solve in both, with new data and from a new start."""
    seen: Counter[str] = Counter()
    ours, theirs = Solver(problem, options), CSolver(path, problem, options)
    mean = float(np.mean(abs(problem.f))) + 0.1

    def both() -> None:
        r = ours.solve()
        _same(r, theirs.solve())
        seen[r.status.name] += 1

    both()
    both()  # from the solution
    changes: list[dict[str, Any]] = [
        {"f": problem.f + 0.3 * mean * rng.standard_normal(problem.n)},
        {"lb": problem.lb - 0.1, "ubA": problem.ubA + 0.05},
        {"ub": problem.ub + 0.1, "lbA": problem.lbA - 0.05, "f": problem.f},
    ]
    if problem.lbC is not None and problem.ubC is not None:
        changes += [
            {"lbC": problem.lbC - 0.1},
            {"ubC": problem.ubC + 0.2, "wC": np.full(problem.ubC.size, 0.3)},
        ]
    for new in changes:
        change = {k: np.asarray(v, dtype=problem.dtype) for k, v in new.items()}
        ours.update(**change)
        theirs.update(**change)
        both()
    x0 = rng.standard_normal(problem.n).astype(problem.dtype)
    theirs.update(x0=x0)
    _same(ours.solve(x0), theirs.solve())
    _same(Solver(problem, options).solve(x0), CSolver(path, problem, options, x0=x0).solve())
    return seen


@EACH_NPPRO
@BOTH
def test_the_library_gives_the_bits_of_the_solver(path: Path, dtype: DType) -> None:
    seen: Counter[str] = Counter()
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n, m = int(rng.integers(4, 30)), int(rng.integers(2, 25))
        for p in _dense(rng, n, m, {"seed": seed, "dtype": dtype}):
            q = sparse_copy(p)
            mixed = Problem(p.H, p.f, q.A, p.lb, p.ub, p.lbA, p.ubA, dtype=dtype)
            for problem in (p, q, mixed):
                seen += _check(path, problem, Options(), rng)
            other = Problem(q.H, p.f, p.A, p.lb, p.ub, p.lbA, p.ubA, dtype=dtype)
            seen += _check(path, other, Options(predict=False, scaling=False), rng)
        for p in _families(rng, n, m, dtype):
            seen += _check(path, p, Options(), rng)
            sparse = Problem(p.H if p.C is None else None, p.f, sparse_copy(p).A, p.lb, p.ub, p.lbA,
                             p.ubA, C=p.C, d=p.d, lbC=p.lbC, ubC=p.ubC, wC=p.wC, wx=p.wx, wA=p.wA,
                             dtype=dtype)  # fmt: skip
            seen += _check(path, sparse, Options(predict=False), rng)
    assert {"OPTIMAL", "INFEASIBLE", "UNBOUNDED"} <= set(seen)


@EACH_NPPRO
@BOTH
def test_a_new_target(path: Path, dtype: DType) -> None:
    rng = np.random.default_rng(3)
    tol = 1e-8 if dtype is np.float64 else 3e-3
    for mc, loss in itertools.product((5, 40), (0.0, 1e-9, 1.0)):
        C, d = rng.standard_normal((mc, 10)), rng.standard_normal(mc)
        C[:, 9] = C[:, 8] + loss * C[:, 9]  # also with C near rank deficient
        problem = Problem(None, np.zeros(10), None, -0.2, 0.2, C=C, d=d, dtype=dtype)
        solver, reference = CSolver(path, problem), Solver(problem)
        _same(reference.solve(), solver.solve())
        for _ in range(3):
            d = rng.standard_normal(mc).astype(dtype)
            r = solver.update(d=d).solve()
            if mc < 10:  # C is held as it is: no products
                _same(reference.update(d=d).solve(), r)
            fresh = Problem(None, np.zeros(10), None, -0.2, 0.2, C=C, d=d, dtype=dtype)
            assert r.status in ("OPTIMAL", "SUBOPTIMAL")
            best = Solver(fresh).solve().objective
            assert abs(r.objective - best) <= tol * max(1.0, best)
            assert abs(r.objective - fresh.objective(r.x)) <= tol * max(1.0, best)
    # C ill-conditioned, but not so much that the factor of [C | d] is needed
    C, d = rng.standard_normal((40, 10)), rng.standard_normal(40)
    C[:, 9] = C[:, 8] + (1e-4 if dtype is np.float64 else 1e-1) * C[:, 9]
    solver = CSolver(path, Problem(None, np.zeros(10), None, C=C, d=0.0 * d, dtype=dtype))
    x = solver.update(d=d).solve().x
    best = np.linalg.lstsq(C.astype(dtype).astype(float), d.astype(dtype), rcond=None)[0]
    assert np.max(abs(x - best)) <= (1e-10 if dtype is np.float64 else 1e-5) * np.max(abs(best))
    # a robust fit: d is the range lbC = ubC = d
    d = np.asarray(100.0 * d, dtype=np.float64).astype(dtype)
    robust = Problem(None, np.zeros(10), None, -0.2, 0.2, C=C, d=d, wC=0.4, dtype=dtype)
    ours, theirs = Solver(robust), CSolver(path, robust, d=d, lbC=None, ubC=None)
    _same(ours.solve(), theirs.solve())
    d = rng.standard_normal(d.size).astype(dtype)
    _same(ours.update(lbC=d, ubC=d).solve(), theirs.update(d=d).solve())


@EACH_NPPRO
@BOTH
def test_a_fit_after_an_unbounded_one(path: Path, dtype: DType) -> None:
    rng = np.random.default_rng(6)
    unbounded = 0
    for mc in (4, 7, 30):
        C, d = rng.standard_normal((mc, 8)), rng.standard_normal(mc)
        f: FloatArray = rng.standard_normal(8).astype(dtype)
        for wC in (None, 0.4):
            fit = Problem(None, 30.0 * f, C=C, lbC=d - 0.3, ubC=d + 0.3, wC=wC, dtype=dtype)
            ours, theirs = Solver(fit), CSolver(path, fit)
            first = ours.solve()
            _same(first, theirs.solve())
            unbounded += first.status.name == "UNBOUNDED"
            for new in (0.0 * f, f, 30.0 * f, 0.01 * f):
                _same(ours.update(f=new).solve(), theirs.update(f=new).solve())
    assert unbounded >= 3


@EACH_NPPRO
def test_the_options(path: Path) -> None:
    rng = np.random.default_rng(4)
    changed = 0
    for seed, options in enumerate((
        Options(tol_dual=1e-5, tol_rel=0.0), Options(tol_rel=1e-6), Options(tol_primal=1e-11),
        Options(tol_primal=1e-3), Options(prox_rho=1e-4), Options(prox_rho=0.3),
        Options(max_iter=4), Options(refactor_every=3, predict=False),
        Options(gamma_x=0.1, gamma_y=0.1, predict=False), Options(gamma_x=30.0, predict=False),
    )):  # fmt: skip
        for problem, _ in (
            random_psd_qp(25, 15, rank=12, seed=seed),
            random_qp(25, 15, cond=1e4, seed=seed),
        ):
            _check(path, problem, options, rng)
            a, b = Solver(problem).solve(), Solver(problem, options).solve()
            changed += a.x.tobytes() != b.x.tobytes()
    assert changed >= 8


@EACH_NPPRO
def test_absent_data(path: Path) -> None:
    one = Problem(np.eye(3), [1.0, -2.0, 0.5])
    r = CSolver(path, one).solve()
    assert r.status == "OPTIMAL" and np.allclose(r.x, [-1.0, 2.0, -0.5])
    # what is NULL is absent, and can be given later
    solver = CSolver(path, one, f=None, lb=None, ub=None)
    assert np.array_equal(solver.solve().x, np.zeros(3))
    r = solver.update(f=[1.0, -2.0, 0.5], ub=[INF, 1.0, INF]).solve()
    assert np.allclose(r.x, [-1.0, 1.0, -0.5]) and r.working_set.tolist() == [0, 1, 0]
    assert np.allclose(r.lam_x, [0.0, 1.0, 0.0])
    # a zero H is a linear program, dense or sparse
    for problem in (Problem(None, np.ones(3), lb=0.0), Problem(None, -np.ones(3), lb=0.0)):
        expected = Solver(problem).solve()
        for H in (np.zeros((3, 3)), None):
            keep: list[Any] = []
            solver = CSolver.__new__(CSolver)
            solver.dtype = np.float64
            matrix = solver._matrix(H, keep)
            _same(expected, CSolver(path, problem, H=matrix).solve())
    # C without a target: d = 0
    fit = Problem(None, np.ones(2), C=np.array([[1.0, 2.0], [0.0, 1.0], [1.0, 1.0]]))
    _same(Solver(fit).solve(), CSolver(path, fit, d=None).solve())


@EACH_NPPRO
def test_bad_arguments_are_refused(path: Path) -> None:
    H, A = np.array([[2.0, 1.0], [1.0, 2.0]]), np.ones((1, 2))
    p = Problem(H, np.ones(2), A, 0.0, 1.0, lbA=0.0, ubA=1.0)
    fit = Problem(None, np.ones(2), A, C=H, d=np.ones(2))
    soft = Problem(None, np.ones(2), A, C=H, lbC=-np.ones(2), ubC=np.ones(2))
    nan, inf = np.array([np.nan, 0.0]), np.array([INF, 0.0])
    bad: list[tuple[Problem, dict[str, Any]]] = [
        (p, {"f": nan}), (p, {"f": inf}), (p, {"lb": nan}), (p, {"lb": inf}), (p, {"ub": -inf}),
        (p, {"ubA": np.array([np.nan])}), (p, {"lbA": np.array([INF])}), (p, {"x0": nan}),
        (p, {"d": np.ones(2)}), (p, {"lbC": np.ones(2)}), (p, {"wC": np.ones(2)}),
        (p, {"wx": -np.ones(2)}), (p, {"wx": nan}), (p, {"n": 0}), (p, {"m": -1}), (p, {"mc": 1}),
        (p, {"C": H, "mc": 2}), (p, {"wx": np.ones(2), "lb": np.ones(2), "ub": np.zeros(2)}),
        (p, {"wA": np.ones(1), "lbA": np.ones(1), "ubA": np.zeros(1)}), (p, {"n": 2**40}),
        (fit, {"lbC": np.ones(2)}), (fit, {"d": nan}), (fit, {"d": inf}), (fit, {"C": H * nan}),
        (soft, {"lbC": 2.0 * np.ones(2)}), (soft, {"wC": -np.ones(2)}), (soft, {"wx": np.ones(2)}),
    ]  # fmt: skip
    for problem, change in bad:
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            CSolver(path, problem, **change)
    for problem, change in bad:  # and in an update, which then changes nothing
        name = next(iter(change))
        if name in ("n", "m", "mc") or set(change) & {"wx", "wA", "C"}:
            continue
        solver = CSolver(path, problem)
        before = solver.solve()
        good = {} if name == "x0" else {"f": np.zeros(2)}
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            solver.update(**(good | change))
        after = solver.solve()
        assert after.x.tobytes() == before.x.tobytes() and after.objective == before.objective
    with pytest.raises(CError, match="BAD_ARGUMENT"):
        CSolver(path, soft).update(d=np.ones(2), lbC=np.ones(2))
    for name in ("wx", "wA", "C"):  # not to be changed
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            CSolver(path, p).update(**{name: np.ones(4)})


@EACH_NPPRO
def test_bad_matrices_are_refused(path: Path) -> None:
    f = np.ones(2)
    p = Problem(np.eye(2), f, np.ones((2, 2)), ubA=1.0)
    good = CSolver(path, p)
    keep: list[Any] = []

    def matrix(values: Any, start: Any = None, column: Any = None) -> Any:
        out = good._matrix(np.asarray(values, dtype=np.float64), keep)
        out.row_start = good._pointer(start, keep, np.int64)
        out.column = good._pointer(column, keep, np.int64)
        return out

    for name in ("H", "A"):
        CSolver(path, p, **{name: matrix([1.0, 1.0], [0, 1, 2], [0, 1])}).solve()
        for bad in (
            matrix([1.0, 1.0], [1, 1, 2], [0, 1]),  # the first row starts late
            matrix([1.0, 1.0], [0, 2, 1], [0, 1]),
            matrix([1.0, 1.0], [0, 2, 2], [1, 0]),  # columns in no order, or twice
            matrix([1.0, 1.0], [0, 2, 2], [1, 1]),
            matrix([1.0, 1.0], [0, 1, 2], [0, 2]),  # too large, or negative
            matrix([1.0, 1.0], [0, 1, 2], [-1, 1]),
            matrix([1.0, np.nan], [0, 1, 2], [0, 1]),
            matrix([1.0, 1.0], [0, 1, 2]),  # no columns
            matrix([[1.0, 0.0], [0.0, INF]]),
        ):
            with pytest.raises(CError, match="BAD_ARGUMENT"):
                CSolver(path, p, **{name: bad})
    for bad in (
        matrix([[1.0, 0.5], [0.0, 1.0]]),  # one triangle only
        matrix([1.0, 0.5, 1.0], [0, 2, 3], [0, 1, 1]),
        matrix([1.0, 0.5, 0.4, 1.0], [0, 2, 4], [0, 1, 0, 1]),
    ):
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            CSolver(path, p, H=bad)
    cycle = matrix([1.0] * 6, [0, 2, 4, 6], [0, 1, 1, 2, 0, 2])  # as many entries by row and column
    with pytest.raises(CError, match="BAD_ARGUMENT"):
        CSolver(path, Problem(np.eye(3), np.ones(3)), H=cycle)
    for indefinite in (
        matrix([[1.0, 2.0], [2.0, 1.0]]), matrix([1.0, 2.0, 2.0, 1.0], [0, 2, 4], [0, 1, 0, 1])
    ):  # fmt: skip
        with pytest.raises(CError, match="NOT_CONVEX"):
            CSolver(path, p, H=indefinite)
    # asymmetric by rounding: the symmetric part
    H = np.array([[2.0, 1.0 + 1e-9], [1.0, 2.0]])
    expected = Solver(Problem(H, f, np.ones((2, 2)), ubA=1.0)).solve()
    _same(expected, CSolver(path, p, H=matrix(H)).solve())
    _same(expected, CSolver(path, p, H=matrix(H.ravel(), [0, 2, 4], [0, 1, 0, 1])).solve())


@EACH_NPPRO
def test_the_memory(path: Path) -> None:
    from ctypes import byref, c_size_t, c_void_p

    p = random_qp(10, 5, seed=1)[0]
    s = CSolver(path, p)
    keep: list[Any] = []
    data = s._problem(p, keep)

    def setup(at: int, size: int) -> int:
        out = c_void_p()
        code: int = s._error["setup"](c_void_p(at), c_size_t(size), byref(data), None, byref(out))
        return code

    start = s.memory.ctypes.data
    assert setup(start, s.bytes) == 0  # also in memory that was used before
    assert setup(start, s.bytes - 1) == 2
    assert setup(start + 4, s.bytes) == 2
    assert setup(0, s.bytes) == 2
    # what the solver in Python holds, and room for the ordering
    assert s.bytes < 1.2 * Solver(p).memory_footprint
    assert CSolver(path, p, Options(predict=False)).bytes < 1.1 * Solver(p).memory_footprint


@EACH_NPPRO
def test_the_clock_stops_a_solve(path: Path) -> None:
    p = random_lp(60, 80, seed=2)[0]
    options = Options(predict=False, time_limit=10.0)
    free = CSolver(path, p, Options(predict=False)).solve()
    assert free.status == "OPTIMAL" and free.iterations > 32
    times = iter([0.0, 5.0, 9.0, 11.0] + [11.0] * 1000)
    assert CSolver(path, p, options, clock=lambda: next(times)).solve().status == "TIME_LIMIT"
    ticks = itertools.count()
    solver = CSolver(path, p, options, clock=lambda: 1e-3 * next(ticks))
    assert solver.solve().status == "OPTIMAL"
    # without a limit: infinity stops it
    calls = itertools.count()
    solver = CSolver(path, p, Options(predict=False), clock=lambda: INF if next(calls) else 0.0)
    r = solver.solve()
    assert r.status == "TIME_LIMIT" and r.iterations < free.iterations
    with pytest.raises(CError, match="BAD_ARGUMENT"):
        CSolver(path, p, options)  # a limit needs a clock
