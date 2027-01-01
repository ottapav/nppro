"""The least-squares family on one row factor: recursive and soft least squares, the SVM."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from inside import compiled_only, python_only
from nppro import (
    Options,
    Problem,
    Solver,
    Status,
    certificate_residuals,
    kkt_residuals,
    presolve,
    solve_ls,
    solve_qp,
    solve_svm,
)
from nppro.convex._reference import ReferenceSolver
from nppro.core import kernels, metric, soft
from nppro.core.jit import FALSE
from nppro.core.rows import RowFactor, Tree, add, readonly_rows
from nppro.core.setup import insert, triangular_metric, withdraw
from nppro.core.soft import SoftRows, line_search
from nppro.testing import sparse_copy

INF = np.inf


def data(m: int, n: int, seed: int) -> tuple[np.random.Generator, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng, rng.standard_normal((m, n)), rng.standard_normal(m)


# ------------------------------------------------------------------------- the row factor
@pytest.mark.parametrize("n", [1, 2, 7])
def test_rows_in_and_out_match_the_factor_of_the_rows_left(n: int) -> None:
    rng, C, d = data(4 * n + 3, n, n)
    scale = 2.0 ** rng.integers(-3, 3, n)
    R, ref = RowFactor.allocate(scale, 0.5), RowFactor.allocate(scale, 0.5)
    insert(R, C, d)
    keep = np.arange(C.shape[0]) >= 2 * n
    assert withdraw(R, C[~keep], d[~keep])
    insert(ref, C[keep], d[keep])
    np.testing.assert_allclose(R.W, ref.W, atol=1e-12)
    x = rng.standard_normal(n)
    cost = metric.fit_cost(triangular_metric(R, np.float64), x / scale) / 0.5**2
    assert cost == pytest.approx(0.5 * np.sum((C[keep] @ x - d[keep]) ** 2))


def test_a_row_that_carries_the_rank_does_not_leave() -> None:
    C, d = np.eye(3), np.ones(3)
    R = RowFactor.allocate(np.ones(3), 1.0)
    insert(R, C, d)
    assert not withdraw(R, C[:1], d[:1])


def test_a_refused_removal_leaves_the_factor_alone() -> None:
    W = np.diag([1.0, 0.0])
    q, sig = np.zeros(2), np.zeros(2)
    assert kernels.dyadic_remove_row(W, 2, np.array([0.5, 0.0]), 1.0, q, sig, 1e-8) == 0.0
    np.testing.assert_array_equal(W, np.diag([1.0, 0.0]))


# ------------------------------------------------------------------ recursive least squares
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mc", [3, 9, 20])  # a wide C is turned into the factor of its rows
def test_added_rows_give_the_solution_of_all_rows(mc: int, dtype: Any) -> None:
    rng, C, d = data(40, 6, mc)
    A = rng.standard_normal((3, 6))
    hard: dict[str, Any] = {"A": A, "ubA": 0.1, "lb": -0.1, "ub": 0.2, "dtype": dtype}
    s = Solver(Problem(None, np.zeros(6), C=C[:mc], d=d[:mc], **hard))
    s.solve()
    tol = 1e-8 if dtype is np.float64 else 2e-3
    for i in range(mc, 40, 5):
        r = s.add_rows(C[i : i + 5], d[i : i + 5]).solve()
        ref = solve_ls(C[: i + 5], d[: i + 5], **hard)
        assert r.status is Status.OPTIMAL
        if i + 5 >= 8:
            np.testing.assert_allclose(r.x, ref.x, atol=tol)
        assert r.objective == pytest.approx(ref.objective, rel=tol)


def test_forgetting_weights_the_old_rows() -> None:
    _, C, d = data(60, 5, 1)
    s = Solver(Problem(None, np.zeros(5), C=C[:10], d=d[:10]))
    for i in range(10, 60):
        s.add_rows(C[i], d[i], forget=0.95)
    w = np.sqrt(0.95 ** np.maximum(0, np.minimum(50, 59 - np.arange(60))))
    ref = np.linalg.lstsq(w[:, None] * C, w * d, rcond=None)[0]
    np.testing.assert_allclose(s.solve().x, ref, atol=1e-10)


def test_a_sliding_window_keeps_the_accuracy() -> None:
    _, C, d = data(2000, 5, 2)
    s = Solver(Problem(None, np.zeros(5), C=C[:30], d=d[:30], lb=-0.2, ub=0.2))
    for i in range(30, 2000):
        s.add_rows(C[i], d[i]).remove_rows(C[i - 30], d[i - 30])
    r = s.solve()
    ref = solve_ls(C[-30:], d[-30:], lb=-0.2, ub=0.2)
    np.testing.assert_allclose(r.x, ref.x, atol=1e-10)
    assert r.objective == pytest.approx(ref.objective)


def test_rows_of_presolved_and_sparse_problems() -> None:
    _, C, d = data(20, 4, 3)
    A = np.array([[2.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    p = Problem(None, np.ones(4), A, ubA=0.1, C=C[:12], d=d[:12])
    ref = Solver(Problem(None, np.ones(4), A, ubA=0.1, C=C, d=d)).solve()
    for q in (presolve(p), sparse_copy(p)):
        r = Solver(q).add_rows(C[12:], d[12:]).solve()
        np.testing.assert_allclose(r.x, ref.x, atol=1e-10)
        np.testing.assert_allclose(r.lam_A, ref.lam_A, atol=1e-9)


def test_rows_of_a_fork_and_after_a_rollback() -> None:
    _, C, d = data(20, 4, 4)
    s = Solver(Problem(None, np.zeros(4), C=C[:10], d=d[:10], ub=0.1)).reserve_checkpoints(1)
    x0 = s.solve().x.copy()
    s.checkpoint(0)
    fork = s.fork()
    s.add_rows(C[10:], d[10:])
    x1 = s.solve().x.copy()
    s.rollback(0)
    np.testing.assert_allclose(s.solve().x, x1, atol=1e-10)  # the rows stay
    np.testing.assert_allclose(fork.solve().x, x0, atol=1e-12)
    second = s.fork()
    s.remove_rows(C[10:], d[10:])
    np.testing.assert_allclose(s.solve().x, x0, atol=1e-10)
    np.testing.assert_allclose(second.solve().x, x1, atol=1e-10)


def test_row_errors() -> None:
    C, d = np.eye(2), np.ones(2)
    s = Solver(Problem(None, np.zeros(2), C=C, d=d))
    for name, rows, target in (
        ("C must have shape", [[1.0]], 1.0),
        ("C must not contain NaN", [[np.nan, 1.0]], 1.0),
        ("d must be finite", C, [np.inf, 1.0]),
    ):
        with pytest.raises(ValueError, match=name):
            s.add_rows(rows, target)
    with pytest.raises(ValueError, match="shape"):
        s.add_rows(C, [1.0])
    with pytest.raises(ValueError, match="forget"):
        s.add_rows(C, d, forget=0.0)
    with pytest.raises(ValueError, match="rank deficient"):
        s.remove_rows(C[:1], d[:1])
    np.testing.assert_allclose(s.solve().x, 1.0)  # unchanged
    s.update(d=[2.0, 2.0]).add_rows(C, d)
    with pytest.raises(ValueError, match="not kept"):
        s.update(d=d)
    with pytest.raises(ValueError, match="least-squares"):
        Solver(Problem(C, d)).add_rows(C, d)
    with pytest.raises(ValueError, match="soft"):
        Solver(Problem(None, d, C=C, lbC=0.0)).add_rows(C, d)
    with pytest.raises(ValueError, match="soft"):
        s.update(lbC=0.0)


# ----------------------------------------------------------------------- soft least squares
def test_the_line_search_is_exact() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = 12
        y, v = rng.standard_normal(m), rng.standard_normal(m)
        lo = np.where(rng.random(m) < 0.3, -INF, rng.standard_normal(m) - 0.5)
        hi = np.where(rng.random(m) < 0.3, INF, np.maximum(lo, -9) + rng.random(m))
        cap = np.where(rng.random(m) < 0.5, INF, rng.random(m))
        a0 = float(rng.standard_normal())

        def slope(  # type: ignore[no-untyped-def]
            t: float, y=y, v=v, lo=lo, hi=hi, cap=cap, a0=a0
        ) -> float:
            z = y + t * v
            out: float = float(v @ np.clip(z - np.clip(z, lo, hi), -cap, cap)) + a0
            return out

        for tmax in (1.0, INF):
            t = line_search(
                y, v, lo, hi, cap, a0, tmax, np.zeros(4 * m), float(np.finfo(np.float64).eps)
            )
            if t == 0.0:
                assert slope(0.0) >= 0.0
            elif t == tmax:
                assert slope(min(t, 1e9)) <= 0.0
            else:
                assert abs(slope(t)) < 1e-9 * (1 + t)


def soft_problem(seed: int, dtype: Any = np.float64) -> tuple[Problem, float]:
    """A random soft problem, and its optimal value from the QP with slack variables."""
    rng = np.random.default_rng(seed)
    n, mc, m = int(rng.integers(1, 9)), int(rng.integers(1, 30)), int(rng.integers(0, 5))
    C = rng.standard_normal((mc, n)) * 10.0 ** rng.uniform(-1, 1, n)
    mid, kind = 2 * rng.standard_normal(mc), rng.integers(0, 4, mc)
    lo, hi = mid - rng.random(mc), mid + rng.random(mc)
    lo[kind == 0], hi[kind == 1] = -INF, INF
    lo[kind == 2] = hi[kind == 2] = mid[kind == 2]
    A = rng.standard_normal((m, n))
    box = rng.random() < 0.6
    f = rng.standard_normal(n) * (0.3 if box else 0.0)
    lb, ub = (-0.5 * np.ones(n), rng.random(n)) if box else (np.full(n, -INF), np.full(n, INF))
    ubA = rng.random(m) + (0.0 if box else 0.1)
    p = Problem(None, f, A, lb, ub, None, ubA, C=C, lbC=lo, ubC=hi, dtype=dtype)
    # min ½‖s‖² + fᵀx  s.t.  lo ≤ Cx − s ≤ hi
    q = solve_qp(
        np.diag(np.r_[np.zeros(n), np.ones(mc)]), np.r_[f, np.zeros(mc)],
        np.block([[C, -np.eye(mc)], [A, np.zeros((m, mc))]]),
        np.r_[lb, np.full(mc, -INF)], np.r_[ub, np.full(mc, INF)],
        np.r_[lo, np.full(m, -INF)], np.r_[hi, ubA],
    )  # fmt: skip
    assert q.status in (Status.OPTIMAL, Status.SUBOPTIMAL), q
    return p, q.objective


@pytest.mark.parametrize("seed", range(80))
def test_soft_least_squares_matches_the_qp_with_slacks(seed: int) -> None:
    p, ref = soft_problem(seed)
    s = Solver(p)
    for again in range(2):
        r = s.solve()
        assert r.status is Status.OPTIMAL, (again, r.message)
        assert r.objective == pytest.approx(ref, rel=1e-6, abs=1e-8)
        assert r.objective == pytest.approx(p.objective(r.x), rel=1e-9, abs=1e-12)
        assert kkt_residuals(p, r.x, r.lam_x, r.lam_A).max < 1e-6
    q = Solver(presolve(sparse_copy(p))).solve()
    assert q.objective == pytest.approx(ref, rel=1e-6, abs=1e-8)


@python_only
@pytest.mark.parametrize("seed", range(20))
def test_soft_least_squares_in_float32(seed: int) -> None:
    p, ref = soft_problem(seed, np.float32)
    r = Solver(p).solve()
    assert r.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
    assert r.objective == pytest.approx(ref, rel=1e-3, abs=1e-3)


def test_equal_bounds_are_least_squares() -> None:
    _, C, d = data(20, 5, 5)
    hard: dict[str, Any] = {"lb": -0.1, "ub": 0.3}
    r, ref = solve_ls(C, lbC=d, ubC=d, **hard), solve_ls(C, d, **hard)
    np.testing.assert_allclose(r.x, ref.x, atol=1e-12)
    np.testing.assert_allclose(r.lam_x, ref.lam_x, atol=1e-10)


def test_new_ranges_and_forks_start_warm() -> None:
    rng, C, d = data(60, 6, 6)
    p = Problem(None, np.zeros(6), C=C, lbC=d - 0.2, ubC=d + 0.2, lb=-0.3, ub=0.3)
    s = Solver(p)
    s.solve()
    fork = s.fork()
    for k in range(5):
        e = d + 0.1 * rng.standard_normal(60)
        ref = solve_ls(C, lbC=e - 0.2, ubC=e + 0.2 + k, lb=-0.3, ub=0.25)
        r = s.update(lbC=e - 0.2, ubC=e + 0.2 + k, ub=0.25).solve()
        np.testing.assert_allclose(r.x, ref.x, atol=1e-9)
    np.testing.assert_allclose(fork.solve().x, Solver(p).solve().x, atol=1e-9)
    assert s.memory_footprint > C.nbytes


@compiled_only  # threads that never run at the same time test nothing
@pytest.mark.parametrize("box", [{}, {"lb": -0.1, "ub": 0.1}])
def test_forks_of_a_soft_problem_solve_in_threads(box: dict[str, Any]) -> None:
    """The metric is written by every solve, so no two solvers may share it."""
    rng, C, d = data(400, 40, 0)
    f = 3.0 * rng.standard_normal((4, 30, 40))
    s = Solver(Problem(None, np.zeros(40), C=C, lbC=d - 0.3, ubC=d + 0.3, **box))
    s.solve()
    forks = [s.fork() for _ in f]

    def solutions(solver: Solver, terms: np.ndarray) -> list[np.ndarray]:
        return [solver.update(f=g).solve().x.copy() for g in terms]

    with ThreadPoolExecutor(len(forks)) as pool:
        together = list(pool.map(solutions, forks, f))
    for k, xs in enumerate(together):
        np.testing.assert_allclose(xs, solutions(s, f[k]), atol=1e-8)


def test_forks_of_the_reference_share_no_metric() -> None:
    _, C, d = data(40, 4, 0)
    s = ReferenceSolver(Problem(None, np.zeros(4), C=C, lbC=d - 0.3, ubC=d + 0.3))
    for a, b in zip(metric_arrays(s), metric_arrays(s.fork()), strict=True):
        assert not np.shares_memory(a, b)


def metric_arrays(s: ReferenceSolver) -> list[np.ndarray]:
    assert isinstance(s._eng.H, metric.Factor)
    return [a for a in s._eng.H if isinstance(a, np.ndarray)]


def test_a_soft_problem_without_minimum_is_unbounded_with_a_ray() -> None:
    p = Problem(None, [-1.0, 0.0], C=np.eye(2), lbC=[0.0, 0.0])
    r = Solver(p).solve()
    assert r.status is Status.UNBOUNDED
    c = certificate_residuals(p, r)
    assert c is not None
    assert c.stationarity < 1e-9
    # bounded only by a row that is inside its range at the start
    r = solve_ls_f([1.0], [[1.0]], lbC=-5.0)
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, -6.0)
    # the same next to a constraint, where the start is not known to be feasible
    r = solve_ls_f([-1.0, -1.0], np.eye(2), lbC=-1.0, ubC=1.0, lb=[0.0, -INF])
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, 2.0)


def solve_ls_f(f: Any, C: Any, **ranges: Any) -> Any:
    return Solver(Problem(None, f, C=C, **ranges)).solve(np.zeros(len(f)))


def test_soft_infeasible_and_inside() -> None:
    r = solve_ls([[1.0]], lbC=0.0, A=[[1.0], [1.0]], lbA=[1.0, -INF], ubA=[INF, 0.0])
    assert r.status is Status.INFEASIBLE
    r = solve_ls(np.eye(2), lbC=-1.0, ubC=1.0, lb=0.0, ub=0.5)  # every point is optimal
    assert (r.status, r.objective) == (Status.OPTIMAL, 0.0)


def test_range_errors() -> None:
    C, f = np.eye(2), np.zeros(2)
    with pytest.raises(ValueError, match="give C"):
        Problem(None, f, lbC=0.0)
    with pytest.raises(ValueError, match="not d"):
        Problem(None, f, C=C, d=f, lbC=0.0)
    with pytest.raises(ValueError, match="exceed"):
        Problem(None, f, C=C, lbC=1.0, ubC=0.0)
    with pytest.raises(ValueError, match="targets d"):
        solve_ls(C)
    s = Solver(Problem(None, f, C=C, lbC=1.0))
    for bad in ({"lbC": [0.0]}, {"lbC": np.nan}, {"lbC": 1.0, "ubC": 0.0}, {"lbC": INF}):
        with pytest.raises(ValueError, match="C must"):
            s.update(**bad)
    with pytest.raises(ValueError, match="no target d"):
        s.update(d=f)


def test_the_time_limit_applies_to_soft_problems() -> None:
    _, C, d = data(200, 20, 7)
    r = solve_ls(C, lbC=d, options=Options(time_limit=1e-9))
    assert r.status is Status.TIME_LIMIT


def test_a_saved_soft_problem(tmp_path: Any) -> None:
    p, ref = soft_problem(3)
    q = presolve(p)
    q.save(tmp_path / "p.npz")
    r = Solver(type(q).load(tmp_path / "p.npz")).solve()
    assert r.objective == pytest.approx(ref, rel=1e-6, abs=1e-8)
    assert "soft" in repr(p)


def test_row_updates_and_a_new_factor_agree() -> None:
    rng, C, d = data(50, 5, 8)
    S = SoftRows.allocate(C, d, d + 0.5, np.where(d > 1.0, 0.4, INF), np.ones(5), 1.0)
    soft.outside(S, np.zeros(50))
    soft.activate(S, FALSE)
    for _ in range(30):
        soft.outside(S, C @ rng.standard_normal(5) * 0.3)
        assert not soft.are_active(S)
        soft.activate(S, FALSE)
        assert soft.are_active(S)
        T = S.copy()
        soft.repair(T)
        assert T.fresh[0] == 1
        np.testing.assert_allclose(S.R.W, T.R.W, atol=1e-10)
    assert S.fresh[0] == 0


@pytest.mark.parametrize("seed", range(6))
def test_a_drifted_factor_is_found_and_built_anew(seed: int) -> None:
    """The gradient of the rows themselves does not agree with that of a wrong factor."""
    rng, C, d = data(30, 4, seed)
    p = Problem(None, 0.1 * d[:4], C=C, lbC=d - 0.3, ubC=d + 0.3, lb=-0.2, ub=0.3)
    s = ReferenceSolver(p)
    x = s.solve().x.copy()
    rows = s._soft
    assert rows is not None
    rows.R.W[:] *= 1.0 + 1e-3 * np.triu(rng.standard_normal(rows.R.W.shape))
    rows.fresh[0] = 0
    r = s.solve()
    assert (r.status, rows.fresh[0]) == (Status.OPTIMAL, 1)
    np.testing.assert_allclose(r.x, x, atol=1e-9)


def test_soft_rows_with_an_unattainable_tolerance_are_suboptimal() -> None:
    _, C, d = data(40, 6, 3)
    options = Options(tol_dual=1e-300, tol_rel=0.0)
    r = solve_ls(1e3 * C, lbC=d - 0.1, ubC=d + 0.1, lb=-1.0, options=options)
    ref = solve_ls(1e3 * C, lbC=d - 0.1, ubC=d + 0.1, lb=-1.0)
    assert (r.status, ref.status) == (Status.SUBOPTIMAL, Status.OPTIMAL)
    assert "dual residual" in r.message
    np.testing.assert_allclose(r.x, ref.x, atol=1e-12)


# ----------------------------------------------------------------------------------- SVM
@pytest.mark.parametrize("rho", [0.03, 0.3, 3.0, 30.0])
@pytest.mark.parametrize(
    ("m", "n", "noise", "scale"), [(20, 10, 0.1, 1), (30, 20, 0, 3), (80, 10, 3, 5)]
)
def test_the_svm_matches_its_dual(m: int, n: int, noise: float, scale: float, rho: float) -> None:
    for seed in range(2):
        g = np.random.default_rng(seed)
        X = np.c_[np.ones(m), scale * (g.standard_normal((m, n - 1)) + g.standard_normal(n - 1))]
        y = np.where(X @ g.standard_normal(n) + noise * g.standard_normal(m) > 0, 1.0, -1.0)
        r = solve_svm(X, y, rho)
        assert r.status is Status.OPTIMAL
        B = y[:, None] * X
        dual = solve_qp(B @ B.T / rho**2 + np.eye(m), -np.ones(m), lb=0.0)
        assert r.objective == pytest.approx(-dual.objective, rel=1e-7, abs=1e-9)


@pytest.mark.parametrize("rho", [0.03, 0.3, 3.0])
@pytest.mark.parametrize(
    ("m", "n", "noise", "scale"), [(20, 10, 0.1, 1), (30, 20, 0, 3), (80, 10, 3, 5)]
)
def test_the_hinge_svm_matches_its_dual(
    m: int, n: int, noise: float, scale: float, rho: float
) -> None:
    for seed in range(2):
        g = np.random.default_rng(seed)
        X = np.c_[np.ones(m), scale * (g.standard_normal((m, n - 1)) + g.standard_normal(n - 1))]
        y = np.where(X @ g.standard_normal(n) + noise * g.standard_normal(m) > 0, 1.0, -1.0)
        r = solve_svm(X, y, rho, loss="hinge")
        assert r.status is Status.OPTIMAL
        B = y[:, None] * X
        loss = 0.5 * rho**2 * r.x @ r.x + np.maximum(0.0, 1.0 - B @ r.x).sum()
        assert r.objective == pytest.approx(loss, rel=1e-7, abs=1e-9)
        dual = solve_qp(B @ B.T / rho**2, -np.ones(m), lb=0.0, ub=1.0)
        assert r.objective == pytest.approx(-dual.objective, rel=1e-6, abs=1e-8)
        alpha = -r.lam_A
        assert alpha.min() >= -1e-7 and alpha.max() <= 1.0 + 1e-7
        np.testing.assert_allclose(B.T @ alpha, rho**2 * r.x, atol=1e-6)


def test_svm_arguments() -> None:
    X, y = np.array([[1.0, -1.0], [1.0, 2.0]]), np.array([-1.0, 1.0])
    w = solve_svm(X, y, [0.0, 1.0]).x  # the intercept is not regularized: a wide margin
    np.testing.assert_array_equal(np.sign(X @ w), y)
    assert solve_svm(X, y, ub=[0.0, 0.1]).x[1] <= 0.1
    np.testing.assert_allclose(solve_svm(sparse_copy(Problem(X.T @ X, y, X)).A, y).x,
                               solve_svm(X, y).x)  # fmt: skip
    for rho in ([0.0, 1.0], 0.0):  # an intercept, and nothing regularized (an LP)
        w = solve_svm(X, y, rho, loss="hinge").x
        np.testing.assert_array_equal(np.sign(X @ w), y)
    assert solve_svm(X, y, ub=[0.0, 0.1], loss="hinge").x[1] <= 0.1
    with pytest.raises(ValueError, match="loss"):
        solve_svm(X, y, loss="log")  # type: ignore[arg-type]
    for args, match in (((X, [0.0, 1.0]), "labels"), ((X, y, -1.0), "rho"), ((y, y), "2-D")):
        with pytest.raises(ValueError, match=match):
            solve_svm(*args)


def _gram_error(R: RowFactor, M: np.ndarray) -> float:
    """Largest error of ``UᵀDU`` of the rows ``M = [C | d]``, scaled by columns, in eps."""
    n1 = R.W.shape[0]
    U = (np.triu(R.W, 1) + np.eye(n1)).astype(np.longdouble)
    G = M.astype(np.longdouble).T @ M.astype(np.longdouble)
    E = U.T @ (np.diagonal(R.W).astype(np.longdouble)[:, None] * U) - G
    size = np.sqrt(np.diagonal(G))
    return float(np.max(np.abs(E) / np.outer(size, size)) / np.finfo(float).eps)


@pytest.mark.skipif(
    float(np.finfo(np.longdouble).eps) > 1e-18, reason="needs an extended long double"
)
def test_the_error_of_a_fit_does_not_grow_with_its_rows() -> None:
    # one row at a time the error is about 0.3·√rows eps: 40 here
    rng = np.random.default_rng(0)
    M = rng.standard_normal((20_000, 6))
    R = RowFactor.allocate(np.ones(5), 1.0)
    insert(R, M[:, :5], M[:, 5])
    assert _gram_error(R, M) < 6.0


@pytest.mark.parametrize("m", [24, 25, 49, 73, 97, 170, 241])  # one leaf holds 24 rows
def test_the_tree_holds_every_row_once(m: int) -> None:
    rng = np.random.default_rng(m)
    C, d = rng.standard_normal((m, 5)), rng.standard_normal(m)
    C[:, 3] = 2.0 * C[:, 1]  # rank deficient: weights of zero
    C[rng.random(m) < 0.2] = 0.0
    scale = np.array([1.0, 2.0, 0.5, 1.0, 4.0])
    before, extra = rng.standard_normal((3, 5)), rng.standard_normal(3)
    R = RowFactor.allocate(scale, 0.5)
    insert(R, before, extra)  # rows already in the factor stay
    pick = rng.permutation(m)
    add(R, readonly_rows(C), d, pick, Tree.allocate(m, 5))
    M = 0.5 * np.column_stack([np.vstack([before, C]) * scale, np.concatenate([extra, d])])
    U = np.triu(R.W, 1) + np.eye(6)
    assert np.all(np.diagonal(R.W) >= 0.0)
    np.testing.assert_allclose(U.T @ (np.diagonal(R.W)[:, None] * U), M.T @ M, atol=1e-12)
