"""Least squares far beyond ``κ(C)² ε = 1`` (docs/decisions/M14-ill-conditioned-fits.md).

A small gradient does not tell whether such a fit is solved, so every solution is compared with the
exact one of its working set, computed with fractions.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from inside import engine_run
from nppro import Options, Problem, Result, Solver, Status, solve_ls, solve_svm
from nppro.convex._reference import ReferenceSolver
from nppro.core import metric, prox
from nppro.core.setup import factor_metric

EPS = float(np.finfo(np.float64).eps)
N = 8


def graded(mc: int, n: int, kappa: float, rng: np.random.Generator, rank: int) -> np.ndarray:
    """``C`` with ``rank`` singular values from 1 down to ``1/kappa``, the others zero."""
    k = min(mc, n)
    U, _ = np.linalg.qr(rng.standard_normal((mc, k)))
    V, _ = np.linalg.qr(rng.standard_normal((n, k)))
    s = np.zeros(k)
    s[:rank] = np.logspace(0, -np.log10(kappa), rank)
    out: np.ndarray = (U * s) @ V.T
    return out


def fit(kind: str, kappa: float, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """A fit of full rank with ``N`` variables: ``C``, ``d`` and the constraints."""
    rng = np.random.default_rng(seed)
    C = graded(20, N, kappa, rng, N)
    xs = rng.uniform(-1.0, 1.0, N)
    noise = 0.0 if kind in ("exact", "wide box") else 1e-3
    d = C @ xs + noise * rng.standard_normal(20)
    if kind == "wide box":  # the solution is inside, the way there may not be
        return C, d, {"lb": -2.0, "ub": 2.0}
    if kind == "box":
        return C, d, {"lb": -0.7, "ub": 0.7}
    if kind == "equalities":
        A = rng.standard_normal((2, N))
        return C, d, {"A": A, "lbA": A @ (0.5 * xs), "ubA": A @ (0.5 * xs)}
    if kind == "rows":
        A = rng.standard_normal((5, N))
        return C, d, {"A": A, "ubA": A @ (0.5 * xs), "lb": -0.7, "ub": 0.7}
    return C, d, {}


def solve_exactly(M: list[list[Fraction]], q: list[Fraction]) -> list[Fraction]:
    """Gauss-Jordan elimination."""
    n = len(q)
    T = [[*row, b] for row, b in zip(M, q, strict=True)]
    for i in range(n):
        p = next(r for r in range(i, n) if T[r][i] != 0)
        T[i], T[p] = T[p], T[i]
        T[i] = [v / T[i][i] for v in T[i]]
        for r in range(n):
            if r != i and T[r][i] != 0:
                T[r] = [a - T[r][i] * b for a, b in zip(T[r], T[i], strict=True)]
    return [row[-1] for row in T]


def error_in_bounds(C: np.ndarray, d: np.ndarray, r: Result, kw: dict[str, Any]) -> float:
    """Error of ``r.x`` in units of what a backward stable method may make on its working set.

    The bound is that of the least-squares problem in the free directions,
    ``ε(κ‖x‖ + κ²‖r‖/‖C‖)``. Asserts that the exact solution of the working set is feasible.
    """
    x = r.x
    lb, ub = np.full(N, kw.get("lb", -np.inf)), np.full(N, kw.get("ub", np.inf))
    A = kw.get("A", np.zeros((0, N)))
    ubA = kw.get("ubA", np.zeros(0))
    free = np.flatnonzero((x > lb) & (x < ub))
    held = np.flatnonzero((x == lb) | (x == ub))
    rows = np.flatnonzero(np.abs(A @ x - ubA) <= 1e-9 * max(1.0, float(np.max(np.abs(x)))))
    f, k = free.size, rows.size
    if f <= k:
        return 0.0  # a vertex: nothing is fitted

    def exact(a: np.ndarray) -> list[list[Fraction]]:
        return [[Fraction(float(v)) for v in row] for row in a]

    CF, AF = exact(C[:, free]), exact(A[np.ix_(rows, free)])
    hold = [Fraction(float(v)) for v in x[held]]
    target = [
        Fraction(float(b)) - sum((c * h for c, h in zip(row, hold, strict=True)), Fraction(0))
        for b, row in zip(d, exact(C[:, held]), strict=True)
    ]
    bound = [
        Fraction(float(b)) - sum((c * h for c, h in zip(row, hold, strict=True)), Fraction(0))
        for b, row in zip(ubA[rows], exact(A[np.ix_(rows, held)]), strict=True)
    ]
    M = [[Fraction(0)] * (f + k) for _ in range(f + k)]
    q = [Fraction(0)] * (f + k)
    for i in range(f):
        for j in range(f):
            M[i][j] = sum((row[i] * row[j] for row in CF), Fraction(0))
        for j in range(k):
            M[i][f + j] = M[f + j][i] = AF[j][i]
        q[i] = sum((row[i] * t for row, t in zip(CF, target, strict=True)), Fraction(0))
    q[f:] = bound
    best = x.copy()
    best[free] = [float(v) for v in solve_exactly(M, q)[:f]]
    assert np.all(best >= lb - 1e-8) and np.all(best <= ub + 1e-8)
    assert np.all(A @ best <= ubA + 1e-8 * max(1.0, float(np.max(np.abs(best)))))
    Z = np.linalg.svd(A[np.ix_(rows, free)])[2][k:].T if k else np.eye(f)
    size = float(np.linalg.norm(C, 2))
    kappa = size / float(np.linalg.svd(C[:, free] @ Z, compute_uv=False)[-1])
    residual = float(np.linalg.norm(C @ best - d))
    allowed = kappa * (np.linalg.norm(x) + np.linalg.norm(d) / size) + kappa**2 * residual / size
    return float(np.max(np.abs(x - best)) / (EPS * allowed))


# --------------------------------------------------------------------------- full rank
@pytest.mark.parametrize("kappa", [1e6, 1e8, 1e9, 1e10, 1e12])
@pytest.mark.parametrize("kind", ["exact", "noisy", "box", "wide box", "equalities"])
def test_the_error_is_that_of_a_stable_method(kind: str, kappa: float) -> None:
    for seed in range(6):
        C, d, kw = fit(kind, kappa, seed)
        r = solve_ls(C, d, **kw)
        # with κ = 1e12, x reaches 1e8 in a noisy fit and 1e6 between equalities: the tolerance of
        # the gap and of a row is then below rounding, and the last bits decide about the status
        assert r.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
        assert r.status is Status.OPTIMAL or (kind in ("noisy", "equalities") and kappa == 1e12)
        if "A" in kw:
            assert r.primal_residual <= 4 * EPS * np.max(np.abs(kw["A"]) @ np.abs(r.x))
        assert error_in_bounds(C, d, r, kw) <= 10.0


@pytest.mark.parametrize("kappa", [1e6, 1e8, 1e10])
def test_inequality_rows(kappa: float) -> None:
    """The Schur factor of the rows limits the accuracy beyond ``κ(C) ≈ 10¹⁰``."""
    for seed in range(6):
        C, d, kw = fit("rows", kappa, seed)
        r = solve_ls(C, d, **kw)
        assert r.status is Status.OPTIMAL
        assert error_in_bounds(C, d, r, kw) <= 100.0


def test_a_step_that_meets_a_bound_is_not_taken_for_rounding() -> None:
    """The last Newton step moves ``x`` by 2 and a bound blocks it: it is a step, no refinement."""
    C, d, kw = fit("wide box", 1e8, 14)
    r = solve_ls(C, d, **kw)
    assert r.status is Status.OPTIMAL
    assert error_in_bounds(C, d, r, kw) <= 10.0


@pytest.mark.parametrize("seed", [0, 6])
def test_long_steps_along_weak_directions_do_not_zigzag(seed: int) -> None:
    """A direct solve from the start takes thousands of iterations between the bounds."""
    C, d, kw = fit("box", 1e10, seed)
    r = solve_ls(C, d, **kw)
    assert r.status is Status.OPTIMAL
    assert r.iterations <= 100


def test_float32_fits_as_well_as_float64() -> None:
    for seed in range(4):
        C, d, kw = fit("box", 1e5, seed)
        r32, r64 = solve_ls(C, d, dtype=np.float32, **kw), solve_ls(C, d, **kw)
        assert r32.status is Status.OPTIMAL
        res32, res64 = (np.linalg.norm(C @ r.x.astype(np.float64) - d) for r in (r32, r64))
        # a bound whose multiplier is below tol_dual = 1e-4 may stay active
        assert res32 <= res64 + 1e-3


# --------------------------------------------------------------------------- dependent columns
@pytest.mark.parametrize("kappa", [1e2, 1e4, 1e6, 1e8])
@pytest.mark.parametrize("mc", [20, 5])
def test_dependent_columns_leave_no_part_of_the_fit(mc: int, kappa: float) -> None:
    """The residual is orthogonal to the range of ``C``, and ``x`` stays of its size."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        rank = 6 if mc == 20 else 5
        C = graded(mc, N, kappa, rng, rank)
        d = C @ rng.uniform(-1.0, 1.0, N)
        r = solve_ls(C, d)
        assert r.status is Status.OPTIMAL
        U = np.linalg.svd(C)[0]
        assert np.linalg.norm(U[:, :rank].T @ (C @ r.x - d)) <= 1e-14
        assert np.max(np.abs(r.x)) <= 10.0


def test_polynomial_classifier_without_regularization() -> None:
    """Soft rows on a Vandermonde matrix (``κ ≈ 10⁸``): separable, so the loss is zero."""
    t = np.linspace(0.0, 1.0, 60)
    noise = np.random.default_rng(1).normal(size=60)
    y = np.where(np.sin(9.0 * t) + 0.3 * noise > 0.0, 1.0, -1.0)
    X = np.vander(t, 12)
    r = solve_svm(X, y, rho=1e-6)
    assert r.status is Status.OPTIMAL
    slack = np.maximum(0.0, 1.0 - y * (X @ r.x))
    gradient = 1e-12 * r.x - X.T @ (y * slack)
    assert np.max(np.abs(gradient)) <= 1e-9


# --------------------------------------------------------------------------- the solver around it
@pytest.mark.parametrize("kappa", [1e2, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10])
@pytest.mark.parametrize("kind", ["box", "rows"])
def test_a_kept_solver_follows_the_target(kind: str, kappa: float) -> None:
    """With active bounds too: the free columns are far better conditioned than ``C``."""
    for seed in range(1, 7):
        C, d, kw = fit(kind, kappa, seed)
        s = Solver(Problem(None, np.zeros(N), C=C, d=d, **kw))
        assert s.solve().status is Status.OPTIMAL
        for noise in (1e-2, 1e-6):
            d2 = d + noise * np.random.default_rng(seed).standard_normal(d.size)
            s.update(d=d2)
            r = s.solve()
            assert r.status is Status.OPTIMAL
            assert error_in_bounds(C, d2, r, kw) <= 10.0


def test_the_iteration_limit_covers_the_finish() -> None:
    C, d, kw = fit("box", 1e10, 0)
    needed = solve_ls(C, d, **kw).events["newton_solves"]
    for limit in (needed - 1, needed - 4):
        r = solve_ls(C, d, options=Options(max_iter=limit), **kw)
        assert r.status is Status.MAX_ITER
        assert r.events["newton_solves"] <= limit
        assert np.all(np.abs(r.x) <= 0.7)


def test_a_failed_finish_leaves_the_point_and_the_working_set() -> None:
    C, d, kw = fit("box", 1e10, 2)
    s = ReferenceSolver(Problem(None, np.zeros(N), C=C, d=d, **kw))
    s.solve()
    e = engine_run(s)
    x, ws = e.w.x.copy(), e.w.ws.copy()
    hnorm = float(np.max(np.asarray(e.H.bn)))  # type: ignore[union-attr]
    # no iteration for either weight, and no limit of the user's
    status = prox.finish_fit(e.H, e.w, hnorm, e.params, 0)
    assert status == 2  # engine.NUMERICAL_ERROR
    np.testing.assert_array_equal(e.w.x, x)
    np.testing.assert_array_equal(e.w.ws, ws)


# --------------------------------------------------------------------------- the metric
def test_the_size_of_a_step_is_read_from_c() -> None:
    rng = np.random.default_rng(3)
    for mc in (12, 4):
        C = rng.standard_normal((mc, 6))
        M = factor_metric(C, np.zeros(mc), np.ones(6), 1.0, np.float64)
        v = np.append(rng.standard_normal(6), 0.0)  # with the slot of Phase I
        assert metric.fit_norm(M, v) == pytest.approx(np.linalg.norm(C @ v[:6]), rel=1e-13)
    assert metric.fit_norm(np.eye(6), v) == 0.0


def test_the_pivots_of_a_factor_are_squares() -> None:
    C = graded(20, N, 1e10, np.random.default_rng(4), N)
    perm, W = np.arange(N, dtype=np.int32), np.zeros((N, N + 1))
    M = factor_metric(C, np.zeros(20), np.ones(N), 1.0, np.float64)
    assert metric.rank_floor(np.eye(N), EPS) == EPS
    assert metric.rank_floor(M, EPS) < 1e-20 < EPS
    assert metric.ldl_inplace(M, perm, N, 0.0, W) == 0  # independent, though κ² ε ≫ 1
    wide = factor_metric(C[:5], np.zeros(5), np.ones(N), 1.0, np.float64)
    assert metric.ldl_inplace(wide, perm, N, 0.0, W) == 6  # more columns than rows
