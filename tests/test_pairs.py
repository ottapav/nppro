"""Accurate residuals: sums in pairs of numbers, checked against exact rational arithmetic."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from inside import csr as to_csr
from nppro import Options, Problem, Solver, Status, kkt_residuals, solve_ls
from nppro._core import pairs
from nppro.testing import random_lp, random_psd_qp, random_qp


def _exact_dot(a: Any, b: Any) -> Fraction:
    return sum(
        (Fraction(float(p)) * Fraction(float(q)) for p, q in zip(a, b, strict=True)), Fraction(0)
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n", [1, 7, 16, 37])
def test_products_match_rational_arithmetic(dtype: Any, n: int) -> None:
    rng = np.random.default_rng(n)
    M = (rng.standard_normal((9, n)) * 10.0 ** rng.uniform(-4, 4, (9, n))).astype(dtype)
    M[rng.random(M.shape) < 0.3] = 0
    x, y = rng.standard_normal(n).astype(dtype), rng.standard_normal(9).astype(dtype)
    eps = float(np.finfo(dtype).eps)
    a, b = np.zeros(pairs.LANES, dtype), np.zeros(pairs.LANES, dtype)
    csr = to_csr(np.hstack([M, np.zeros((9, 1), dtype)]))
    for j in range(9):
        exact = _exact_dot(M[j], x)
        size = float(_exact_dot(abs(M[j]), abs(x)))
        hi, lo = pairs.row_dot(M, j, x, n, a, b)
        assert (
            abs(float(Fraction(float(hi)) + Fraction(float(lo)) - exact)) <= (n * eps) ** 2 * size
        )
        assert pairs.row_dot(csr, j, x, n, a, b)[0] == hi
    up, low = np.zeros(n, dtype), np.zeros(n, dtype)
    pairs.mul_t_add(M, y, n, up, low)
    for i in range(n):
        exact = _exact_dot(M[:, i], y)
        size = float(_exact_dot(abs(M[:, i]), abs(y)))
        error = float(Fraction(float(up[i])) + Fraction(float(low[i])) - exact)
        assert abs(error) <= (9 * eps) ** 2 * size


def _exact_measures(p: Problem, r: Any) -> tuple[float, float, float]:
    """Primal residual, stationarity and gap by their definitions, in rational arithmetic."""
    n, m = p.n, p.m
    A = np.asarray(p.A)
    H = np.zeros((n, n)) if p.H is None else np.asarray(p.H)
    y = [_exact_dot(A[j], r.x) for j in range(m)]
    grad = [_exact_dot(H[i], r.x) + Fraction(float(p.f[i])) for i in range(n)]
    stat = [grad[i] + Fraction(float(r.lam_x[i])) + _exact_dot(A[:, i], r.lam_A) for i in range(n)]
    gap = sum((grad[i] * Fraction(float(r.x[i])) for i in range(n)), Fraction(0))
    primal = Fraction(0)
    x = [Fraction(float(v)) for v in r.x]
    for v, lam, lo, hi in ((x, r.lam_x, p.lb, p.ub), (y, r.lam_A, p.lbA, p.ubA)):
        for k in range(len(v)):
            if np.isfinite(lo[k]):
                primal = max(primal, Fraction(float(lo[k])) - v[k])
                gap += Fraction(float(min(lam[k], 0.0))) * Fraction(float(lo[k]))
            if np.isfinite(hi[k]):
                primal = max(primal, v[k] - Fraction(float(hi[k])))
                gap += Fraction(float(max(lam[k], 0.0))) * Fraction(float(hi[k]))
    return float(primal), float(max((abs(s) for s in stat), default=Fraction(0))), float(abs(gap))


@pytest.mark.parametrize("scale", [1.0, 1e5])
@pytest.mark.parametrize("kind", ["qp", "psd", "lp"])
def test_the_residuals_of_a_result_are_exact(kind: str, scale: float) -> None:
    # a large scale makes the objective about 1e10: plain sums would be off by about 1e-6
    p = {
        "qp": lambda: random_qp(15, 20, seed=2)[0],
        "psd": lambda: random_psd_qp(15, 20, rank=5, seed=2)[0],
        "lp": lambda: random_lp(15, 20, seed=2)[0],
    }[kind]()
    p = Problem(
        p.H,
        np.asarray(p.f) * scale,
        p.A,
        *(np.asarray(b) * scale for b in (p.lb, p.ub, p.lbA, p.ubA)),
    )
    r = Solver(p).solve()
    assert r.status is Status.OPTIMAL
    exact = _exact_measures(p, r)
    k = kkt_residuals(p, r.x, r.lam_x, r.lam_A)
    floor = 1e-25 * scale**2  # both are rounded sums of the terms of the gap
    for own, oracle, true in zip(
        (r.primal_residual, r.dual_residual, r.duality_gap),
        (k.primal, k.stationarity, k.gap), exact, strict=True,
    ):  # fmt: skip
        assert own == pytest.approx(true, rel=1e-10, abs=floor)
        assert oracle == pytest.approx(true, rel=1e-10, abs=floor)


def test_the_status_agrees_with_the_oracle() -> None:
    # absolute tolerances near the rounding of the objective: the status is that of the point
    rng = np.random.default_rng(0)
    seen = set()
    for seed in range(60):
        p = random_qp(10, 12, seed=seed)[0]
        s = 10.0 ** rng.uniform(2, 5)
        p = Problem(
            p.H, np.asarray(p.f) * s, p.A, *(np.asarray(b) * s for b in (p.lb, p.ub, p.lbA, p.ubA))
        )
        r = Solver(p, Options(tol_rel=0.0)).solve()
        k = kkt_residuals(p, r.x, r.lam_x, r.lam_A)
        good = max(k.stationarity, k.gap) <= 1e-9
        assert r.status is (Status.OPTIMAL if good else Status.SUBOPTIMAL), (seed, k)
        seen.add(good)
    assert seen == {True, False}


def test_least_squares_residuals_agree() -> None:
    rng = np.random.default_rng(4)
    C, d = rng.standard_normal((30, 40)), rng.standard_normal(30)  # wide: the data are the factor
    r = solve_ls(C, d, lb=-0.1, ub=0.1)
    k = kkt_residuals(Problem(C.T @ C, -C.T @ d, lb=-0.1, ub=0.1), r.x, r.lam_x)
    assert r.status is Status.OPTIMAL
    assert abs(k.stationarity - r.dual_residual) < 1e-13
