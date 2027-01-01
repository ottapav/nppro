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

import c_library
from c_library import CError, CSolver, Outcome
from cpp_core import EACH_NPPRO, require_build
from nppro import CsrMatrix, Options, Problem, Result
from nppro.convex._reference import ReferenceSolver as Solver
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


def _sequence(rng: np.random.Generator, n: int, m: int) -> Iterator[dict[str, Any]]:
    """``H`` (of every rank, 0 too) and ``A`` (with fewer entries each time) one after the other."""
    Q, A = rng.standard_normal((n, n)), rng.standard_normal((m, n))
    for rank in (n, n, n // 2, 0, n, 1, n):
        Q += 0.1 * rng.standard_normal((n, n))
        yield {"H": Q[:rank].T @ Q[:rank]}
        A = (A + 0.1 * rng.standard_normal((m, n))) * (rng.random((m, n)) < 0.97)
        yield {"A": A, "f": 5.0 * rng.standard_normal(n)}
        yield {"H": Q.T @ Q + np.eye(n), "A": -A, "ub": np.full(n, 0.5 + rng.random())}


@EACH_NPPRO
@BOTH
@pytest.mark.parametrize("sparse", ["", "A", "H", "HA"])
def test_new_matrices(path: Path, dtype: DType, sparse: str) -> None:
    """The bits of ``Solver.update``, through every kind of ``H``."""

    def store(name: str, M: FloatArray) -> Any:
        return CsrMatrix.from_dense(M, dtype) if name in sparse else M.astype(dtype)

    seen: Counter[str] = Counter()
    for seed in range(4):
        rng = np.random.default_rng(seed)
        n, m = int(rng.integers(3, 25)), int(rng.integers(1, 30))
        data = {k: store(k, v) for k, v in next(_sequence(rng, n, m)).items()}
        data["A"] = store("A", rng.standard_normal((m, n)))
        problem = Problem(f=5.0 * rng.standard_normal(n), lb=-1.0, ub=1.0, lbA=-0.5, ubA=0.7,
                          dtype=dtype, **data)  # fmt: skip
        ours, theirs = Solver(problem), CSolver(path, problem)
        for change in _sequence(rng, n, m):
            new = {k: store(k, v) if k in "HA" else v.astype(dtype) for k, v in change.items()}
            r = ours.update(**new).solve()
            _same(r, theirs.update(**new).solve())
            seen[r.status.name] += 1
        if m > 1:  # more entries than at first: no room
            if "A" in sparse:
                full = CSolver(
                    path, Problem(None, np.ones(n), store("A", np.eye(m, n)), dtype=dtype)
                )
                with pytest.raises(CError, match="BAD_MEMORY"):
                    full.update(A=store("A", np.ones((m, n))))
            ones = np.ones((m, n))
            other = ones if "A" in sparse else CsrMatrix.from_dense(ones, dtype)
            with pytest.raises(CError, match="BAD_ARGUMENT"):  # the other storage
                theirs.update(A=other)
        if "H" in sparse:
            diagonal = CSolver(path, Problem(store("H", np.eye(n)), np.ones(n), dtype=dtype))
            with pytest.raises(CError, match="BAD_MEMORY"):
                diagonal.update(H=store("H", np.eye(n) + 0.1))
    assert seen["OPTIMAL"] > 60


@EACH_NPPRO
def test_new_sparse_patterns(path: Path) -> None:
    """Each one is ordered again for the prediction, which starts cold here from a new ``x0``."""
    rng = np.random.default_rng(8)
    n, m = 80, 40

    def rows(share: float) -> FloatArray:
        out: FloatArray = rng.standard_normal((m, n)) * (rng.random((m, n)) < share)
        return out

    def hessian(share: float) -> FloatArray:
        B = rng.standard_normal((n, n)) * (rng.random((n, n)) < share)
        out: FloatArray = B.T @ B + np.eye(n)
        return out

    store = CsrMatrix.from_dense
    f = 5.0 * rng.standard_normal(n)
    problem = Problem(store(hessian(0.1)), f, store(rows(0.3)), -1.0, 1.0, lbA=-0.3, ubA=0.2)
    ours, theirs = Solver(problem), CSolver(path, problem)
    _same(ours.solve(), theirs.solve())
    for share in (0.0, 0.01, 0.03, 0.005, 0.02):
        new: dict[str, Any] = {"H": store(hessian(share)), "A": store(rows(2.0 * share))}
        x0 = 3.0 * rng.standard_normal(n)
        _same(ours.update(**new).solve(x0), theirs.update(**new, x0=x0).solve())
        _same(ours.solve(), theirs.solve())


@EACH_NPPRO
@BOTH
def test_new_rows_of_a_fit(path: Path, dtype: DType) -> None:
    """A new ``C``, with and without a new target or new ranges (Gauss-Newton)."""
    for seed, mc in itertools.product(range(3), (4, 10, 11, 40, 400)):
        rng = np.random.default_rng(seed)
        C, d = rng.standard_normal((mc, 10)), rng.standard_normal(mc)
        A = rng.standard_normal((6, 10))
        kinds: tuple[dict[str, Any], ...] = (
            {"d": d}, {"lbC": d - 0.2, "ubC": d + 0.3}, {"lbC": d, "ubC": d, "wC": 0.4},
        )  # fmt: skip
        for kind in kinds:
            problem = Problem(None, 0.1 * rng.standard_normal(10), A, -0.4, 0.4, lbA=-0.3, ubA=0.3,
                              C=C, dtype=dtype, **kind)  # fmt: skip
            ours, theirs = Solver(problem), CSolver(path, problem)
            _same(ours.solve(), theirs.solve())
            for step in range(4):
                new: dict[str, Any] = {"C": (C + 0.1 * rng.standard_normal(C.shape)).astype(dtype)}
                if step % 2:
                    e = d + 0.1 * rng.standard_normal(mc)
                    new |= {"d": e} if "d" in kind else {"lbC": e, "ubC": e + 0.5}
                    new = {k: np.asarray(v, dtype=dtype) for k, v in new.items()}
                if step == 3:
                    new["A"] = (1.1 * A).astype(dtype)
                _same(ours.update(**new).solve(), theirs.update(**new).solve())


@EACH_NPPRO
@BOTH
def test_new_weights(path: Path, dtype: DType) -> None:
    """Weights that change, that become hard bounds, and that come back."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n, m = 12, 9
        Q, A = rng.standard_normal((n, n)), rng.standard_normal((m, n))
        some = np.where(np.arange(n) % 2 == 0, 0.5, INF)
        problem = Problem(Q.T @ Q, 6.0 * rng.standard_normal(n), A, -0.3, 0.3, lbA=-0.2, ubA=0.2,
                          wx=some, wA=1.0, dtype=dtype)  # fmt: skip
        ours, theirs = Solver(problem), CSolver(path, problem)
        _same(ours.solve(), theirs.solve())
        changes: tuple[dict[str, Any], ...] = (
            {"wx": 3.0 * some}, {"wA": np.full(m, 0.1), "f": problem.f * 2},
            {"wx": np.full(n, INF), "wA": np.full(m, INF)}, {"wA": np.full(m, 0.7)},
            {"wx": some[::-1], "H": Q.T @ Q + np.eye(n), "A": 0.9 * A},
        )  # fmt: skip
        for change in changes:
            new = {k: np.asarray(v, dtype=dtype) for k, v in change.items()}
            _same(ours.update(**new).solve(), theirs.update(**new).solve())
        lb = np.ones(n, dtype=dtype)
        with pytest.raises(CError, match="BAD_ARGUMENT"):  # a range that is inverted
            theirs.update(wx=np.ones(n), lb=lb)


@EACH_NPPRO
def test_a_refused_matrix_changes_nothing(path: Path) -> None:
    rng = np.random.default_rng(5)
    n, m = 8, 5
    Q, A, f = rng.standard_normal((n, n)), rng.standard_normal((m, n)), rng.standard_normal(n)
    H = Q.T @ Q
    skew, indefinite = H.copy(), H - 1.5 * np.linalg.eigvalsh(H)[1] * np.eye(n)
    skew[0, 1] += 1.0
    for store in (np.asarray, CsrMatrix.from_dense):
        p = Problem(store(H), f, store(A), -0.3, 0.3, ubA=0.1)
        solver = CSolver(path, p)
        before = solver.solve()
        good = {"A": store(2.0 * A), "f": -f}
        for bad, error in (
            ({"H": store(skew)}, "BAD_ARGUMENT"), ({"H": store(H * np.nan)}, "BAD_ARGUMENT"),
            ({"H": store(indefinite)}, "NOT_CONVEX"), ({"H": store(-H)}, "NOT_CONVEX"),
            ({"H": store(H), "A": store(A * INF)}, "BAD_ARGUMENT"),
            ({"H": store(H), "lb": np.full(n, np.nan)}, "BAD_ARGUMENT"),
        ):  # fmt: skip
            with pytest.raises(CError, match=error):
                solver.update(**(good | bad))
            after = solver.solve()
            assert after.status == "OPTIMAL"
            assert np.max(abs(after.x - before.x)) < 1e-12
            assert abs(after.objective - before.objective) < 1e-12
        expected = Solver(Problem(store(H), -f, store(2.0 * A), -0.3, 0.3, ubA=0.1)).solve()
        assert np.max(abs(solver.update(**good).solve().x - expected.x)) < 1e-9
    lp = CSolver(path, Problem(None, f, A, -0.3, 0.3))  # no room for H
    with pytest.raises(CError, match="BAD_ARGUMENT"):
        lp.update(H=H)


def _near(ours: Result, theirs: Outcome, dtype: DType) -> None:
    """The same solution to rounding, where the reference adds in another order."""
    tol = 1e-8 if dtype is np.float64 else 2e-3
    assert ours.status.name == theirs.status == "OPTIMAL"
    assert np.max(abs(ours.x - theirs.x)) <= tol * max(1.0, float(np.max(abs(ours.x))))
    assert abs(ours.objective - theirs.objective) <= tol * max(1.0, abs(ours.objective))


@EACH_NPPRO
@BOTH
def test_a_hessian_that_changes_by_low_rank(path: Path, dtype: DType) -> None:
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n, m = 14, 9
        Q, A = rng.standard_normal((n, n)), rng.standard_normal((m, n))
        problem = Problem(Q.T @ Q + np.eye(n), 4.0 * rng.standard_normal(n), A, -0.5, 0.5, lbA=-0.4,
                          ubA=0.4, dtype=dtype)  # fmt: skip
        ours, theirs = Solver(problem), CSolver(path, problem)
        _same(ours.solve(), theirs.solve())
        v: FloatArray = rng.standard_normal((6, n)).astype(dtype)
        for k in range(3):  # one term at a time that keeps the factor: the same bits
            g = np.array([0.5 + k], dtype=dtype)
            _same(ours.update_hessian(v[k], g).solve(), theirs.update_hessian(v[k], g).solve())
        _near(ours.update_hessian(v[:4]).solve(), theirs.update_hessian(v[:4]).solve(), dtype)
        g = np.array([1.0, -0.4, 0.0], dtype=dtype)  # as BFGS
        _near(ours.update_hessian(v[:3], g).solve(), theirs.update_hessian(v[:3], g).solve(), dtype)
        before = theirs.solve()
        with pytest.raises(CError, match="NOT_CONVEX"):
            theirs.update_hessian(v[5], np.array([-1e3]))
        after = theirs.solve()
        assert np.max(abs(before.x - after.x)) < (1e-10 if dtype is np.float64 else 1e-4)
        # from H = 0, through a semidefinite one
        zero = np.zeros((n, n), dtype=dtype)
        _near(ours.update(H=zero).solve(), theirs.update(H=zero).solve(), dtype)
        for V in (v[:2], 3.0 * np.eye(n)):
            r = theirs.update_hessian(V).solve()
            assert r.status == "OPTIMAL"
            best = ours.update_hessian(V).solve().objective
            assert abs(r.objective - best) < (1e-6 if dtype is np.float64 else 1e-2)
    sparse = CSolver(path, sparse_copy(problem))
    lp = CSolver(path, Problem(None, problem.f, lb=0.0, dtype=dtype))
    for solver, V in ((sparse, v), (lp, v), (theirs, v * np.nan)):
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            solver.update_hessian(V)


@EACH_NPPRO
@BOTH
def test_rows_that_come_and_go(path: Path, dtype: DType) -> None:
    """Recursive least squares and a moving window."""
    rng = np.random.default_rng(1)
    n = 8
    for mc in (n + 1, 23, 60):
        C: FloatArray = rng.standard_normal((200, n)).astype(dtype)
        d: FloatArray = rng.standard_normal(200).astype(dtype)
        box: dict[str, Any] = {"lb": -0.2, "ub": 0.2, "dtype": dtype}
        fit = Problem(None, np.zeros(n), C=C[:mc], d=d[:mc], **box)
        ours, theirs = Solver(fit), CSolver(path, fit)
        _same(ours.solve(), theirs.solve())
        e = rng.standard_normal(mc).astype(dtype)  # a target after which R is not that of C, d
        ours.update(d=e)
        theirs.update(d=e)
        for k in range(mc, mc + 5):  # the same rotations: the same bits
            _same(ours.add_rows(C[k], d[k]).solve(), theirs.add_rows(C[k], d[k : k + 1]).solve())
            old = k - mc
            ours.remove_rows(C[old], e[old])
            _same(ours.solve(), theirs.remove_rows(C[old], e[old : old + 1]).solve())
        many = slice(100, 100 + 2 * mc)  # more than fit into the memory at once
        ours.add_rows(C[many], d[many], forget=0.5)
        _near(ours.solve(), theirs.add_rows(C[many], d[many], forget=0.5).solve(), dtype)
        held = theirs.solve()
        with pytest.raises(CError, match="NOT_CONVEX"):  # rows that were never in
            theirs.remove_rows(100.0 * C[:n], d[:n])
        after = theirs.solve()
        assert np.max(abs(after.x - held.x)) < (1e-11 if dtype is np.float64 else 1e-5)
        _near(ours.add_rows(C[0], d[0]).solve(), theirs.add_rows(C[0], d[:1]).solve(), dtype)
        with pytest.raises(CError, match="BAD_ARGUMENT"):  # C is not kept
            theirs.update(d=e)
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            theirs.update(C=C[:mc])
        _same(Solver(fit).solve(), CSolver(path, fit).solve())
        theirs.update(C=C[:mc], d=d[:mc])
        _near(Solver(fit).solve(), theirs.solve(), dtype)
        theirs.update(d=e)
        fresh = Problem(None, np.zeros(n), C=C[:mc], d=e, **box)
        _near(Solver(fresh).solve(), theirs.solve(), dtype)
        # refused at the first change: C and d are still those of the fit
        solver = CSolver(path, fit)
        with pytest.raises(CError, match="NOT_CONVEX"):
            solver.remove_rows(100.0 * C[:n], d[:n])
        _near(Solver(fresh).solve(), solver.update(d=e).solve(), dtype)
    few = Problem(None, np.zeros(n), C=C[:n], d=d[:n], dtype=dtype)
    soft = Problem(None, np.zeros(n), C=C[:20], lbC=-1.0, ubC=1.0, dtype=dtype)
    qp = Problem(np.eye(n), np.zeros(n), dtype=dtype)
    for problem in (few, soft, qp):
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            CSolver(path, problem).add_rows(C[0], d[:1])
    for forget in (0.0, -1.0, 1.1, np.nan):
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            theirs.add_rows(C[0], d[:1], forget)


@EACH_NPPRO
@BOTH
def test_derivatives(path: Path, dtype: DType) -> None:
    """Those of ``Solver``, for every kind of problem and all data."""
    tol = 1e-8 if dtype is np.float64 else 2e-3
    seen: Counter[str] = Counter()

    def close(a: Any, b: Any) -> None:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        assert np.max(abs(a - b), initial=0.0) <= tol * (1.0 + np.max(abs(a), initial=0.0))

    for seed in range(5):
        rng = np.random.default_rng(seed)
        n, m = 11, 7
        kind: dict[str, Any] = {"seed": seed, "dtype": dtype}
        qp = random_qp(n, m, equality_fraction=0.2, **kind)[0]
        A, f = rng.standard_normal((m, n)), rng.standard_normal(n)
        rest: dict[str, Any] = {"lbA": -0.3, "ubA": 0.3, "dtype": dtype}
        fits = []
        for mc in (6, n, 30):
            C, d = rng.standard_normal((mc, n)), rng.standard_normal(mc)
            fits += [
                Problem(None, 0.1 * f, A, -0.3, 0.3, C=C, d=d, **rest),
                Problem(None, 0.1 * f, A, -0.3, 0.3, C=C, lbC=d - 0.3, ubC=d + 0.4, **rest),
                Problem(None, 0.1 * f, A, -0.3, 0.3, C=C, lbC=d, ubC=d, wC=0.3, **rest),
            ]
        weak = Problem(qp.H, 5.0 * f, A, -0.2, 0.2, wx=0.5, wA=0.2, **rest)
        for problem in (qp, sparse_copy(qp), random_lp(n, m, **kind)[0], weak, *fits):
            ours, theirs = Solver(problem), CSolver(path, problem)
            with pytest.raises(CError, match="NO_DERIVATIVE"):
                theirs.gradient(f)
            assert ours.solve().status.name == theirs.solve().status == "OPTIMAL"
            sizes = {"f": n, "lb": n, "ub": n, "lbA": m, "ubA": m}
            matrices = {"A": (m, n)} if problem.C is not None else {"A": (m, n), "H": (n, n)}
            if problem.lbC is not None:
                sizes |= dict.fromkeys(("lbC", "ubC", "wC"), problem.lbC.size)
            elif problem.d is not None:
                sizes["d"] = problem.d.size
            data = {k: rng.standard_normal(size).astype(dtype) for k, size in sizes.items()}
            data |= {k: rng.standard_normal(shape).astype(dtype) for k, shape in matrices.items()}
            try:
                expected = ours.derivative(**data)
            except ValueError:
                seen["none"] += 1
                with pytest.raises(CError, match="NO_DERIVATIVE"):
                    theirs.derivative(**data)
                continue
            got = theirs.derivative(**data)
            for name in ("x", "lam_x", "lam_A"):
                close(getattr(expected, name), got[name])
            for name in data:  # one at a time; a matrix also sparse
                one = data[name]
                close(ours.derivative(**{name: one}).x, theirs.derivative(**{name: one})["x"])
            some = data["A"] * (rng.random((m, n)) < 0.3)
            sparse = theirs.derivative(A=CsrMatrix.from_dense(some, dtype))
            close(ours.derivative(A=some).lam_x, sparse["lam_x"])
            v: FloatArray = rng.standard_normal(n).astype(dtype)
            g, h = ours.gradient(v), theirs.gradient(v)
            for name in ("f", "lb", "ub", "lbA", "ubA", "d", "lbC", "ubC", "wC"):
                if getattr(g, name) is not None:
                    close(getattr(g, name), h[name])
                elif name != "d":  # with ranges it is their sum
                    assert h[name] is None, name
            r = theirs.solve()  # the solver goes on
            _same(ours.solve(), r)
            close(g.A, np.outer(r.lam_A, h["f"]) - np.outer(h["lbA"] + h["ubA"], r.x))
            if problem.C is None:
                close(g.H, 0.5 * (np.outer(h["f"], r.x) + np.outer(r.x, h["f"])))
                assert h["d"] is None and h["force"] is None
            else:
                close(g.C, np.outer(h["force"], h["f"]) - np.outer(h["d"], r.x))
                seen["fit"] += 1
            theirs.update(f=f)
            with pytest.raises(CError, match="NO_DERIVATIVE"):  # of data that are not solved
                theirs.gradient(v)
            seen["all"] += 1
    assert seen["all"] > 50 and seen["fit"] > 40


@EACH_NPPRO
def test_derivatives_that_are_refused(path: Path) -> None:
    from ctypes import byref, c_size_t, c_void_p

    qp = random_qp(6, 3, seed=1)[0]
    fit = Problem(None, np.zeros(6), C=np.ones((8, 6)) + np.eye(8, 6), d=np.ones(8))
    solver, other = CSolver(path, qp), CSolver(path, fit)
    solver.solve()
    other.solve()
    ones = np.ones(8)
    bad: tuple[tuple[CSolver, dict[str, Any]], ...] = (
        (solver, {"f": np.nan * ones}), (solver, {"ub": INF * ones}), (solver, {"d": ones}),
        (solver, {"wx": ones}), (solver, {"x0": ones}), (solver, {"wC": ones}),
        (solver, {"A": np.full((3, 6), np.nan)}), (other, {"H": np.eye(6)}), (other, {"lbC": ones}),
        (other, {"C": np.ones((8, 6))}),
    )  # fmt: skip
    for s, change in bad:
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            s.derivative(**change)
    with pytest.raises(CError, match="BAD_ARGUMENT"):
        solver.gradient(np.full(6, np.nan))
    size = int(solver._function("derivative_size", c_size_t)(solver.solver))
    memory, out = np.zeros(size // 8 + 2), (c_void_p * 10)()
    v = c_void_p(ones.ctypes.data)
    for at, given in ((0, size), (memory.ctypes.data, size - 1), (memory.ctypes.data + 4, size)):
        code = solver._error["gradient"](
            solver.solver, c_void_p(at), c_size_t(given), v, byref(out)
        )  # fmt: skip
        assert code == 2
    other.add_rows(np.ones(6), [1.0]).solve()
    with pytest.raises(CError, match="NO_DERIVATIVE"):  # C is not kept
        other.gradient(ones[:6])
    line = CSolver(path, Problem(np.diag([1.0, 0.0]), np.zeros(2), lb=-1.0, ub=1.0))
    assert line.solve().status == "OPTIMAL"  # but not the only one
    with pytest.raises(CError, match="NO_DERIVATIVE"):
        line.gradient(np.ones(2))


@EACH_NPPRO
def test_a_copy_of_the_memory_is_a_checkpoint(path: Path) -> None:
    rng = np.random.default_rng(2)
    p = random_qp(20, 12, seed=2)[0]
    C, d = rng.standard_normal((40, 20)), rng.standard_normal(40)
    fit = Problem(None, p.f, p.A, -0.2, 0.2, C=C, d=d)
    soft = Problem(None, p.f, p.A, -0.2, 0.2, C=C, lbC=d - 0.1, ubC=d + 0.1)
    for problem in (p, sparse_copy(p), fit, soft):
        solver = CSolver(path, problem)
        solver.solve()
        saved = solver.memory.copy()

        def go_on(solver: CSolver = solver) -> list[Outcome]:
            return [solver.update(f=k * p.f, ub=np.full(20, 0.1 * k)).solve() for k in range(1, 4)]

        first = go_on()
        if problem is p:
            solver.update(A=np.ones((12, 20)), H=np.eye(20)).solve()
        solver.memory[:] = saved
        for a, b in zip(first, go_on(), strict=True):
            assert a.status == b.status and a.x.tobytes() == b.x.tobytes()
            assert a.lam_A.tobytes() == b.lam_A.tobytes() and a.iterations == b.iterations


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
        Options(tol_primal=1e-3), Options(max_iter=4), Options(predict=False),
        Options(scaling=False), Options(scaling=False, predict=False),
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
def test_settings_that_are_fixed_now_do_nothing(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem, _ = random_psd_qp(25, 15, rank=12, seed=1)
    expected = CSolver(path, problem).solve()
    make = c_library.options
    for value in (3.0, float("nan"), -1.0):

        def with_old_names(o: Options, clock: Any = None, value: float = value) -> Any:
            out = make(o, clock)
            out.prox_rho = out.gamma_x = out.gamma_y = value
            out.refactor_every = -1
            return out

        monkeypatch.setattr(c_library, "options", with_old_names)
        r = CSolver(path, problem).solve()
        assert r.x.tobytes() == expected.x.tobytes() and r.iterations == expected.iterations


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
        (p, {"wx": -np.ones(2)}), (p, {"wx": nan}), (p, {"n": -1}), (p, {"m": -1}), (p, {"mc": 1}),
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
    for name in ("wx", "wA", "C"):  # there is no room for them
        with pytest.raises(CError, match="BAD_ARGUMENT"):
            CSolver(path, p).update(**{name: np.ones(4)})
    assert CSolver(path, p).update(wx=np.full(2, INF)).solve().status == "OPTIMAL"  # none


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
    held = Solver(p).memory_footprint + 1500  # and its struct
    assert s.bytes < 1.2 * held
    assert CSolver(path, p, Options(predict=False)).bytes < 1.1 * held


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
