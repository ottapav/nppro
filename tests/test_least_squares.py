"""Least squares with the quadratic term as a factor, ``½‖Cx − d‖² + fᵀx`` (``metric.Factor``)."""

from __future__ import annotations

import numpy as np
import pytest

import nppro
from inside import engine_run, python_only
from nppro import (
    Options,
    PresolvedProblem,
    Problem,
    Solver,
    Status,
    certificate_residuals,
    presolve,
    solve_ls,
    solve_qp,
)
from nppro.convex._reference import ReferenceSolver
from nppro.core import metric
from nppro.core.setup import (
    compressed_target,
    factor_metric,
    row_factor,
    triangular_metric,
)
from nppro.testing import sparse_copy


def conditioned(mc: int, n: int, kappa: float, seed: int) -> tuple[np.ndarray, np.random.Generator]:
    """A matrix ``C`` (``mc × n``) with singular values from 1 down to ``1/kappa``."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((mc, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (U * np.logspace(0, -np.log10(kappa), n)) @ V.T, rng


# --------------------------------------------------------------------------- the problem
def test_problem_holds_the_factor_and_its_qp_form() -> None:
    C = np.array([[1.0, 2.0], [0.0, 1.0], [1.0, 0.0]])
    d = np.array([1.0, -1.0, 2.0])
    f = np.array([0.5, 0.0])
    p = Problem(None, f, C=C, d=d)
    np.testing.assert_array_equal(p.H, C.T @ C)
    np.testing.assert_allclose(p.qp_f, f - C.T @ d)
    x = np.array([0.3, -0.7])
    assert p.objective(x) == pytest.approx(0.5 * np.sum((C @ x - d) ** 2) + f @ x)
    assert not p.is_lp
    assert "least squares, mc=3" in repr(p)
    assert isinstance(p.C, np.ndarray) and not p.C.flags.writeable


def test_problem_rejects_inconsistent_factors() -> None:
    C = np.ones((3, 2))
    with pytest.raises(ValueError, match="not both"):
        Problem(np.eye(2), [0.0, 0.0], C=C)
    with pytest.raises(ValueError, match="give C"):
        Problem(None, [0.0, 0.0], d=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="C must have shape"):
        Problem(None, [0.0, 0.0], C=np.ones((3, 3)))
    with pytest.raises(ValueError, match="d must have shape"):
        Problem(None, [0.0, 0.0], C=C, d=[1.0, 2.0])
    with pytest.raises(ValueError, match="d must be finite"):
        Problem(None, [0.0, 0.0], C=C, d=[1.0, np.inf, 0.0])
    fit = Problem(None, [1.0, 0.0], C=np.zeros((3, 2)), d=[1.0, 2.0, 2.0])
    assert not fit.is_lp  # it keeps the constant ½‖d‖²
    assert fit.objective([0.0, 0.0]) == 4.5


# --------------------------------------------------------------------------- the metric
def test_the_factor_metric_reads_c_and_d() -> None:
    rng = np.random.default_rng(1)
    C, d = rng.standard_normal((9, 5)), rng.standard_normal(9)
    M = factor_metric(C, d, np.ones(5), 1.0, np.float64)
    x = rng.standard_normal(5)
    out = np.zeros(5)
    metric.gradient_term(M, x, out)
    np.testing.assert_allclose(out, C.T @ (C @ x - d), rtol=1e-13, atol=1e-13)
    assert metric.rows(M) == 5 and metric.extra_terms(M) == 5  # a tall fit: its triangle
    assert M.tri
    assert metric.offset_norm(M) == pytest.approx(np.max(np.abs(M.Ct) @ (M.g * np.abs(M.d))))
    assert metric.entry(M, 1, 3) == pytest.approx((C.T @ C)[1, 3])
    assert metric.refines_by_step(M) and not metric.refines_by_step(np.eye(2))


@pytest.mark.parametrize("rho", [0.0, 0.3])
def test_the_factor_of_a_face_is_the_qr_of_its_columns(rho: float) -> None:
    rng = np.random.default_rng(2)
    C = rng.standard_normal((12, 7))
    M = factor_metric(C, np.zeros(12), np.ones(7), 1.0, np.float64)
    perm = np.array([3, 0, 6, 1, 5, 2, 4], dtype=np.int32)
    nF = 5
    W = np.zeros((7, 9))
    assert metric.ldl_inplace(M, perm, nF, rho, W) == 0
    U = np.triu(W[:nF, :nF], 1) + np.eye(nF)
    CF = C[:, perm[:nF]]
    D = np.diag(np.diag(W[:nF, :nF]))
    np.testing.assert_allclose(U.T @ D @ U, CF.T @ CF + rho * np.eye(nF), atol=1e-12)


def test_a_dependent_column_is_a_zero_pivot_without_proximal_weight() -> None:
    C = np.array([[1.0, 2.0, 0.0], [1.0, 2.0, 1.0], [0.0, 0.0, 1.0]])  # column 1 = 2·column 0
    M = factor_metric(C, np.zeros(3), np.ones(3), 1.0, np.float64)
    perm = np.arange(3, dtype=np.int32)
    assert metric.ldl_inplace(M, perm, 3, 0.0, np.zeros((3, 4))) == 2
    assert metric.ldl_inplace(M, perm, 3, 1e-3, np.zeros((3, 4))) == 0


def test_the_pivot_of_a_joining_variable_is_its_schur_complement() -> None:
    C, _ = conditioned(20, 8, 1e6, 3)
    rho, nF, i = 1e-9, 6, 7
    M = factor_metric(C, np.zeros(20), np.ones(8), 1.0, np.float64)
    perm = np.arange(8, dtype=np.int32)
    W = np.zeros((8, 10))
    metric.ldl_inplace(M, perm, nF, rho, W)
    h = C[:, :nF].T @ C[:, i]
    U = np.triu(W[:nF, :nF], 1) + np.eye(nF)
    u = np.linalg.solve(U.T, h)
    g = metric.join_pivot(M, np.int64(i), perm, nF, W, u, rho, -1.0)
    CF = C[:, :nF]
    z = np.linalg.solve(CF.T @ CF + rho * np.eye(nF), h)
    r = C[:, i] - CF @ z
    assert g == pytest.approx(r @ r + rho * (z @ z) + rho, rel=1e-6)
    assert g > rho


def test_a_tall_fit_is_reduced_to_its_triangle() -> None:
    """``½‖Cx − d‖² = ½‖Rx − Q₁ᵀd‖² + const``: same ``CᵀC``, same gradient, ``n`` rows."""
    rng = np.random.default_rng(12)
    C, d = rng.standard_normal((40, 6)), rng.standard_normal(40)
    M = factor_metric(C, d, np.ones(6), 1.0, np.float64)
    assert M.Ct.shape == (6, 6) and np.array_equal(np.triu(M.Ct), np.eye(6))
    np.testing.assert_allclose(M.Ct @ (M.g[:, None] * M.Ct.T), C.T @ C, atol=1e-12)
    x = rng.standard_normal(6)
    out = np.zeros(6)
    metric.gradient_term(M, x, out)
    np.testing.assert_allclose(out, C.T @ (C @ x - d), atol=1e-12)


# --------------------------------------------------------------------------- solving
@pytest.mark.parametrize("seed", range(3))
def test_solve_ls_agrees_with_the_qp_form_on_well_conditioned_data(seed: int) -> None:
    rng = np.random.default_rng(seed)
    C, d = rng.standard_normal((25, 10)), rng.standard_normal(25)
    A = rng.standard_normal((3, 10))
    kw = {"lb": -0.4, "ub": 0.6, "A": A, "lbA": -0.5, "ubA": [0.5, 0.5, 0.2]}
    r = solve_ls(C, d, **kw)  # type: ignore[arg-type]
    q = solve_qp(C.T @ C, -(C.T @ d), **kw)  # type: ignore[arg-type]
    assert r.status is Status.OPTIMAL and q.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, q.x, atol=1e-8)
    assert r.objective == pytest.approx(0.5 * np.sum((C @ r.x - d) ** 2), rel=1e-12)
    assert r.dual_residual <= 1e-9 and r.primal_residual <= 1e-9


@pytest.mark.parametrize("kappa", [1e4, 1e6, 1e8, 1e10, 1e12])
def test_the_accuracy_follows_the_condition_of_c_not_of_ctc(kappa: float) -> None:
    """A zero residual fit inside the box: ``x*`` is the solution, to about ``κ(C)·ε``.

    The same data as a QP (``H = CᵀC``) lose ``κ(C)²ε``: 1e-7 at ``κ = 1e4``, all digits from
    ``1e6`` (``docs/decisions/M13-least-squares.md``).
    """
    for seed in range(2):
        C, rng = conditioned(30, 12, kappa, seed)
        xs = rng.uniform(-0.5, 0.5, 12)
        r = solve_ls(C, C @ xs, lb=-1.0, ub=1.0)
        assert r.status is Status.OPTIMAL
        assert np.max(np.abs(r.x - xs)) <= 100 * kappa * np.finfo(float).eps


@pytest.mark.parametrize("seed", range(3))
def test_an_ill_conditioned_fit_with_active_bounds_matches_the_reduced_fit(seed: int) -> None:
    C, rng = conditioned(30, 12, 1e6, seed)
    d = C @ rng.uniform(-1.0, 1.0, 12) + 1e-3 * rng.standard_normal(30)
    lb, ub = -0.8 * np.ones(12), 0.8 * np.ones(12)
    r = solve_ls(C, d, lb=lb, ub=ub)
    assert r.status is Status.OPTIMAL
    x = r.x
    at_lb, at_ub = np.abs(x - lb) < 1e-12, np.abs(x - ub) < 1e-12
    free = ~(at_lb | at_ub)
    assert 0 < free.sum() < 12
    ref = np.linalg.lstsq(C[:, free], d - C[:, ~free] @ x[~free], rcond=None)[0]
    assert np.max(np.abs(x[free] - ref)) <= 1e-10
    g = C.T @ (C @ x - d)  # the bound multipliers are −g
    assert np.all(g[at_lb] >= -1e-9) and np.all(g[at_ub] <= 1e-9)


def test_a_rank_deficient_fit_is_regularized() -> None:
    rng = np.random.default_rng(5)
    C, d = rng.standard_normal((6, 20)), rng.standard_normal(6)
    r = solve_ls(C, d, lb=-1.0, ub=1.0, A=np.ones((1, 20)), lbA=2.0, ubA=2.0)
    assert r.status is Status.OPTIMAL
    assert 0.5 * np.sum((C @ r.x - d) ** 2) <= 1e-12  # 6 equations, 20 unknowns: an exact fit
    assert abs(r.x.sum() - 2.0) <= 1e-9 and np.all(np.abs(r.x) <= 1.0 + 1e-12)


# one row and five variables; the engine used to go round the same faces: 600 iterations, MAX_ITER
ONE_ROW = (
    np.array([[7.0, 8.0, 6.0, 7.0, 3.0]]), np.array([3.0]), np.array([-2.0, 1.0, 3.0, 0.0, -3.0]),
    np.array([-1.0, -1.0, -np.inf, -np.inf, 0.0]), np.array([np.inf, 2.0, 3.0, 2.0, 1.0]),
)  # fmt: skip


def test_an_unbounded_fit_of_one_row_ends() -> None:
    C, d, f, lb, ub = ONE_ROW
    problem = Problem(None, f, C=C, d=d, lb=lb, ub=ub)
    r = Solver(problem).solve()
    assert r.status is Status.UNBOUNDED and r.iterations <= 60
    ray = certificate_residuals(problem, r)
    assert ray.margin > 0.1 and ray.stationarity <= 1e-9 and ray.cone <= 1e-9


@pytest.mark.parametrize("far", [1e2, 1e3, 1e4, 1e6])
def test_a_fit_of_one_row_ends_at_far_bounds(far: float) -> None:
    C, d, f, lb, ub = ONE_ROW
    lb, ub = np.maximum(lb, -far), np.minimum(ub, far)
    r = Solver(Problem(None, f, C=C, d=d, lb=lb, ub=ub)).solve()
    assert r.status is Status.OPTIMAL and r.iterations <= 60
    # x₁ and x₃ go to their far bounds and x₄ makes the fit exact: fᵀx = −2·far − 1 − 3·far − 3
    assert abs(r.objective + 5.0 * far + 4.0) <= 1e-9 * far
    assert abs(float((C @ r.x - d)[0])) <= 1e-6


@pytest.mark.parametrize("seed", [44, 309, 489, 929, 1215, 1762])  # MAX_ITER before PR #111
def test_a_fit_of_few_rows_in_a_half_open_box_ends(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, rows = int(rng.integers(5, 30)), int(rng.integers(1, 4))
    C, d, f = rng.standard_normal((rows, n)), rng.standard_normal(rows), rng.standard_normal(n)
    lb = np.where(rng.random(n) < 0.6, -rng.random(n), -np.inf)
    ub = np.where(rng.random(n) < 0.6, rng.random(n), np.inf)
    problem = Problem(None, f, C=C, d=d, lb=lb, ub=ub)
    r = Solver(problem).solve()
    assert r.status in (Status.UNBOUNDED, Status.OPTIMAL)
    assert r.iterations <= 10 * n + 50
    if r.status is Status.UNBOUNDED:
        ray = certificate_residuals(problem, r)
        assert ray.margin > 1e-6 and max(ray.stationarity, ray.cone) <= 1e-6


def test_float32() -> None:
    rng = np.random.default_rng(7)
    C, d = rng.standard_normal((15, 6)), rng.standard_normal(15)
    r32 = solve_ls(C, d, lb=-0.3, ub=0.3, dtype=np.float32)
    r64 = solve_ls(C, d, lb=-0.3, ub=0.3)
    assert r32.status is Status.OPTIMAL and r32.x.dtype == np.float32
    np.testing.assert_allclose(r32.x, r64.x, atol=1e-4)


def test_a_linear_term_outside_the_fit() -> None:
    rng = np.random.default_rng(8)
    C, d, f = rng.standard_normal((10, 4)), rng.standard_normal(10), rng.standard_normal(4)
    r = Solver(Problem(None, f, C=C, d=d, lb=-1.0, ub=1.0)).solve()
    q = solve_qp(C.T @ C, f - C.T @ d, lb=-1.0, ub=1.0)
    np.testing.assert_allclose(r.x, q.x, atol=1e-9)
    assert r.objective == pytest.approx(0.5 * np.sum((C @ r.x - d) ** 2) + f @ r.x, rel=1e-12)


def test_fork_and_presolve() -> None:
    rng = np.random.default_rng(9)
    C, d = rng.standard_normal((12, 5)), rng.standard_normal(12)
    p = Problem(None, np.zeros(5), A=rng.standard_normal((2, 5)), ubA=0.1, C=C, d=d, lb=-1.0)
    s = ReferenceSolver(p)
    t = s.fork()
    H, Ht = engine_run(s).H, engine_run(t).H
    assert isinstance(H, metric.Factor) and isinstance(Ht, metric.Factor)
    assert Ht.Ct is H.Ct and Ht.r is not H.r and Ht.z is not H.z
    x = s.solve().x.copy()
    np.testing.assert_allclose(t.solve().x, x, atol=1e-12)
    # presolve continues as the QP CᵀC (no factor), with the same solution
    pre = ReferenceSolver(nppro.presolve(p)).solve()
    assert pre.status is Status.OPTIMAL
    np.testing.assert_allclose(pre.x, x, atol=1e-8)


def test_options_are_passed_through() -> None:
    C, _ = conditioned(10, 4, 10.0, 0)
    r = solve_ls(C, np.ones(10), options=Options(tol_dual=1e-6))
    assert r.status is Status.OPTIMAL


# --------------------------------------------------------------------------- low rank
def test_a_low_rank_factor_reads_c_and_forms_no_n_by_n_array() -> None:
    rng = np.random.default_rng(11)
    C, d = rng.standard_normal((2, 9)), rng.standard_normal(2)
    M = factor_metric(C, d, np.ones(9), 1.0, np.float64)
    assert not M.tri and np.array_equal(M.g, np.ones(2))
    H = C.T @ C
    x, v = rng.standard_normal(9), rng.standard_normal(9)
    perm = rng.permutation(9).astype(np.int32)
    assert metric.entry(M, 2, 7) == pytest.approx(H[2, 7])
    metric.prepare_dot(M, x)
    assert metric.row_dot(M, 3, x, 0.5) == pytest.approx(0.5 + H[3] @ x)
    metric.prepare_gather(M, perm, v, 5)
    assert metric.row_gather_dot(M, 3, perm, v, 5, 0.0) == pytest.approx(H[3, perm[:5]] @ v[:5])
    metric.prepare_abs(M, x)
    bound = (np.abs(C).T @ (np.abs(C) @ np.abs(x) + np.abs(d)))[6]
    assert metric.row_abs_dot(M, 6, x, 0.0) == pytest.approx(bound)
    assert metric.row_norm1(M, 1, 0.0) == pytest.approx((np.abs(C).T @ np.abs(C))[1].sum())
    y = np.zeros(9)
    metric.column_axpy(M, 4, 2.0, y)
    np.testing.assert_allclose(y, 2.0 * H[:, 4], atol=1e-13)
    y = np.ones(9)
    metric.mul_add(M, x, y)
    np.testing.assert_allclose(y, 1.0 + H @ x, atol=1e-13)


@pytest.mark.parametrize("seed", range(4))
def test_a_low_rank_fit_agrees_with_the_qp_form(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, mc = 30, 6
    C, d = rng.standard_normal((mc, n)), rng.standard_normal(mc)
    A = rng.standard_normal((5, n))
    kw = {"lb": -0.5, "ub": 0.5, "A": A, "lbA": -1.0, "ubA": 1.0}
    r = solve_ls(C, d, **kw)  # type: ignore[arg-type]
    q = solve_qp(C.T @ C, -(C.T @ d), **kw)  # type: ignore[arg-type]
    assert r.status is Status.OPTIMAL and q.status is Status.OPTIMAL
    fit = 0.5 * np.sum((C @ r.x - d) ** 2)
    assert fit == pytest.approx(0.5 * np.sum((C @ q.x - d) ** 2), abs=1e-9)
    assert r.dual_residual <= 1e-9 and r.primal_residual <= 1e-9


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("reduce", [False, True])
def test_update_f_and_presolve(dtype: type, reduce: bool) -> None:
    rng = np.random.default_rng(11)
    C, d = rng.standard_normal((9, 5)), 3.0 * rng.standard_normal(9)
    A = np.array([[1.0, 1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0, 2.0]])  # parallel rows
    f = rng.standard_normal(5)

    def problem(f: np.ndarray) -> Problem:
        return Problem(None, f, A=A, ubA=[0.5, 2.0], lb=-2.0, ub=2.0, C=C, d=d, dtype=dtype)

    p = problem(f)
    solver = Solver(presolve(p) if reduce else p)
    atol = 1e-8 if dtype is np.float64 else 1e-3
    for g in (f, 2.0 * f + 1.0):
        r = solver.update(f=g).solve().copy()
        ref = Solver(problem(g)).solve().copy()
        np.testing.assert_allclose(r.x, ref.x, atol=atol)
        assert r.objective == pytest.approx(problem(g).objective(r.x), rel=atol)
        assert solver.fork().solve().objective == pytest.approx(r.objective, rel=atol)


def test_presolved_least_squares_keeps_the_factor(tmp_path: object) -> None:
    C, d = np.eye(3), np.arange(3.0)
    pre = presolve(Problem(None, np.zeros(3), A=[[1.0, 1.0, 1.0]], ubA=1.0, C=C, d=d))
    assert pre.C is not None and pre.d is not None
    path = f"{tmp_path}/pre.npz"
    pre.save(path)
    back = PresolvedProblem.load(path)
    assert back.C is not None and back.reduced.C is not None
    np.testing.assert_array_equal(Solver(back).solve().x, Solver(pre).solve().x)
    r = solve_ls(C, d, A=[[1.0, 1.0, 1.0]], ubA=1.0, presolve=True)
    assert r.ok and r.objective == pytest.approx(2.0 / 3.0)  # x = d − 2/3


@pytest.mark.parametrize("mc", [2, 5, 20])  # low-rank, wide, tall (compressed to a triangle)
@pytest.mark.parametrize(
    ("dtype", "form"),
    [(np.float64, "dense"), (np.float64, "sparse"), (np.float64, "presolved"),
     (np.float32, "dense"), pytest.param(np.float32, "sparse", marks=python_only)],
)  # fmt: skip
def test_update_d_agrees_with_a_new_solver(dtype: type, mc: int, form: str) -> None:
    rng = np.random.default_rng(5)
    C = rng.standard_normal((mc, 8))
    A = rng.standard_normal((3, 8))
    d0, d1 = rng.standard_normal(mc), 3.0 * rng.standard_normal(mc)

    def solver(d: np.ndarray) -> Solver:
        p = Problem(None, np.zeros(8), A=A, ubA=0.5, lb=-1.0, ub=1.0, C=C, d=d, dtype=dtype)
        if form == "sparse":
            p = sparse_copy(p)
        return Solver(presolve(p) if form == "presolved" else p)

    warm = solver(d0)
    warm.solve()
    r = warm.update(d=d1).solve().copy()
    ref = solver(d1).solve().copy()
    assert r.status is Status.OPTIMAL and ref.status is Status.OPTIMAL
    tol = 1e-8 if dtype is np.float64 else 1e-3
    assert r.objective == pytest.approx(ref.objective, rel=tol)
    np.testing.assert_allclose(C @ r.x, C @ ref.x, atol=tol)
    if mc >= 8:  # a unique solution
        np.testing.assert_allclose(r.x, ref.x, atol=tol)


@pytest.mark.parametrize("noise", [1.0, 1e-6])
@pytest.mark.parametrize("case", ["1e1", "1e4", "1e6", "1e10", "zero column", "equal columns"])
def test_the_compressed_target_is_that_of_the_qr(case: str, noise: float) -> None:
    rng = np.random.default_rng(7)
    m, n = 30, 6
    if case.startswith("1e"):
        U = np.linalg.qr(rng.standard_normal((m, n)))[0]
        V = np.linalg.qr(rng.standard_normal((n, n)))[0]
        C = U * np.logspace(0, -np.log10(float(case)), n) @ V.T
    else:
        C = rng.standard_normal((m, n))
        C[:, 3] = 0.0 if case == "zero column" else C[:, 1]
    d = C @ rng.standard_normal(n) + noise * rng.standard_normal(m)
    ref = np.linalg.qr(np.column_stack([C, d]), mode="r")
    M = triangular_metric(row_factor(C, d, np.ones(n), 1.0), np.float64)
    T, g, e = M.Ct.T, M.g, M.d
    np.testing.assert_allclose(T.T @ (g[:, None] * T), ref[:, :n].T @ ref[:, :n], atol=1e-12)
    z = compressed_target(T, g, C, d, np.ones(n), 1.0)
    if z is None:  # not trusted: the caller takes the QR
        assert case not in ("1e1", "1e4") or (case == "1e4" and noise == 1.0)
    else:  # as accurate as the QR
        assert case in ("1e1", "1e4", "1e6")
        error = np.linalg.norm(np.sqrt(g) * (z[0] - e)) / np.linalg.norm(d)
        assert error <= 50.0 * np.finfo(np.float64).eps
        assert z[1] == pytest.approx(0.5 * ref[n, n] ** 2, rel=1e-6)


def test_update_d_of_a_fork_leaves_the_original() -> None:
    C, d = np.vstack([np.eye(3), np.eye(3)]), np.arange(6.0)
    s = Solver(Problem(None, np.zeros(3), C=C, d=d))
    x = s.solve().x.copy()
    other = s.fork().update(d=2.0 * d)
    np.testing.assert_allclose(other.solve().x, 2.0 * x, atol=1e-12)
    np.testing.assert_allclose(s.solve().x, x, atol=1e-12)


def test_update_d_rejects_bad_input_before_changing_anything() -> None:
    s = Solver(Problem(None, np.zeros(2), C=np.eye(2), d=[1.0, 2.0]))
    for bad in ([1.0], [1.0, np.nan]):
        with pytest.raises(ValueError, match="d must"):
            s.update(f=[5.0, 5.0], d=bad)
    np.testing.assert_allclose(s.solve().x, [1.0, 2.0])
    with pytest.raises(ValueError, match="least-squares"):
        Solver(Problem(np.eye(2), np.zeros(2))).update(d=[0.0, 0.0])


# --------------------------------------------------------------------------- relative tolerances
@pytest.mark.parametrize("seed", range(6))
def test_the_relative_tolerance_does_not_depend_on_the_form_of_the_problem(seed: int) -> None:
    """The scales are those of the QP ``CᵀC, −Cᵀd``: ``w.g`` alone hides them near a solution."""
    rng = np.random.default_rng(100 + seed)
    C = np.abs(rng.standard_normal((300, 40)))
    d = 30.0 * C @ np.maximum(rng.standard_normal(40), 0.0) + rng.standard_normal(300)
    ls = ReferenceSolver(Problem(None, np.zeros(40), C=C, d=d, lb=0.0))
    qp = ReferenceSolver(Problem(C.T @ C, -(C.T @ d), lb=0.0))
    r, q = ls.solve(), qp.solve()
    assert r.status is Status.OPTIMAL and q.status is Status.OPTIMAL
    fit, reference = engine_run(ls).quality, engine_run(qp).quality
    np.testing.assert_allclose(fit.dual_scale, reference.dual_scale, rtol=1e-6)
    np.testing.assert_allclose(fit.gap_scale, reference.gap_scale, rtol=1e-6)
    assert fit.gap_scale > 1e4 > r.objective  # large terms, a small objective
