"""Numba kernels against dense numpy (ROADMAP §7.3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from nppro._core import kernels as k

DTYPES = [np.float64, np.float32]
TOL: dict[Any, float] = {np.float64: 1e-10, np.float32: 2e-3}


def upper(rng: np.random.Generator, n: int, dtype: Any) -> np.ndarray:
    """Well-conditioned upper-triangular matrix with positive diagonal."""
    m = np.triu(rng.standard_normal((n, n)) * 0.3)
    m[np.diag_indices(n)] = rng.uniform(1.0, 2.0, n)
    return m.astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_trsv_pair(dtype: Any) -> None:
    rng = np.random.default_rng(0)
    n = 12
    big = np.zeros((20, 20), dtype=dtype)  # solve on the leading block of a larger array
    big[:n, :n] = upper(rng, n, dtype)
    r = big[:n, :n].astype(np.float64)
    b = rng.standard_normal(n).astype(dtype)
    x = b.copy()
    k.trsv_upper(big, n, x)
    np.testing.assert_allclose(x, np.linalg.solve(r, b.astype(np.float64)), rtol=TOL[dtype])
    y = b.copy()
    k.trsv_upper_t(big, n, y)
    np.testing.assert_allclose(y, np.linalg.solve(r.T, b.astype(np.float64)), rtol=TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
def test_gemv_x_and_xt(dtype: Any) -> None:
    rng = np.random.default_rng(1)
    n1, nf, kk = 9, 6, 3
    w = rng.standard_normal((n1, n1 + 4)).astype(dtype)
    x = w[:nf, n1 : n1 + kk].astype(np.float64)
    v = rng.standard_normal(nf).astype(dtype)
    out = np.zeros(kk, dtype=dtype)
    k.gemv_xt(w, nf, kk, v, out)
    np.testing.assert_allclose(out, x.T @ v.astype(np.float64), rtol=TOL[dtype], atol=TOL[dtype])
    lam = rng.standard_normal(kk).astype(dtype)
    out2 = np.zeros(nf, dtype=dtype)
    k.gemv_x(w, nf, kk, lam, out2)
    np.testing.assert_allclose(out2, x @ lam.astype(np.float64), rtol=TOL[dtype], atol=TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rho", [0.0, 0.7])
def test_chol_inplace_on_a_permuted_subset(dtype: Any, rho: float) -> None:
    rng = np.random.default_rng(2)
    n = 10
    q = rng.standard_normal((n, n))
    h = (q @ q.T / n + np.eye(n)).astype(dtype)
    perm = np.array([7, 2, 9, 0, 4], dtype=np.int32)
    nf = len(perm)
    w = np.full((8, 8), np.nan, dtype=dtype)
    assert k.chol_inplace(h, perm, nf, rho, w) == 0
    r = np.triu(w[:nf, :nf]).astype(np.float64)
    ref = h.astype(np.float64)[np.ix_(perm, perm)] + rho * np.eye(nf)
    np.testing.assert_allclose(r.T @ r, ref, rtol=TOL[dtype], atol=TOL[dtype])


def test_chol_inplace_reports_the_failing_pivot() -> None:
    h = np.array([[1.0, 2.0], [2.0, 1.0]])  # indefinite
    perm = np.array([0, 1], dtype=np.int32)
    assert k.chol_inplace(h, perm, 2, 0.0, np.zeros((2, 2))) == 2
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert k.chol_inplace(singular, perm, 2, 0.0, np.zeros((2, 2))) == 2


@pytest.mark.parametrize("dtype", DTYPES)
def test_chud_matches_dense(dtype: Any) -> None:
    rng = np.random.default_rng(3)
    n = 8
    rs = upper(rng, n, dtype)
    v = rng.standard_normal(n).astype(dtype)
    expected = rs.astype(np.float64).T @ rs.astype(np.float64) + np.outer(v, v).astype(np.float64)
    work = v.copy()
    k.chol_update(rs, n, work)
    r = np.triu(rs).astype(np.float64)
    np.testing.assert_allclose(r.T @ r, expected, rtol=TOL[dtype], atol=TOL[dtype])
    assert np.all(np.diag(rs) > 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_chdd_matches_dense_and_reports_breakdown(dtype: Any) -> None:
    rng = np.random.default_rng(4)
    n = 8
    rs = upper(rng, n, dtype)
    s0 = rs.astype(np.float64).T @ rs.astype(np.float64)
    x64 = rng.standard_normal(n)
    x64 *= np.sqrt(0.5 / (x64 @ np.linalg.solve(s0, x64)))  # xᵀS⁻¹x = 0.5: a legal downdate
    x = x64.astype(dtype)
    c, s = np.zeros(n, dtype=dtype), np.zeros(n, dtype=dtype)
    assert k.chol_downdate(rs, n, x, c, s, 1e-8) == 0
    r = np.triu(rs).astype(np.float64)
    np.testing.assert_allclose(
        r.T @ r, s0 - np.outer(x, x).astype(np.float64), rtol=TOL[dtype], atol=TOL[dtype] * 10
    )
    # a downdate that destroys definiteness leaves RS untouched and returns 1
    rs2 = upper(rng, n, dtype)
    before = rs2.copy()
    assert k.chol_downdate(rs2, n, (3.0 * rs2[0]).astype(dtype), c, s, 1e-8) == 1
    np.testing.assert_array_equal(rs2, before)


@pytest.mark.parametrize("p", [0, 3, 6])
def test_delete_column_and_sweep_keep_both_identities(p: int) -> None:
    """After deleting column ``p``: R'ᵀR' = (RᵀR minus row/col p) and R'ᵀX' = (RᵀX minus row p)."""
    rng = np.random.default_rng(5)
    n, kk = 7, 3
    n1 = n
    w = np.zeros((n1, n1 + kk))
    w[:n, :n] = upper(rng, n, np.float64)
    w[:n, n1 : n1 + kk] = rng.standard_normal((n, kk))
    r0 = w[:n, :n].copy()
    x0 = w[:n, n1 : n1 + kk].copy()
    gram = np.delete(np.delete(r0.T @ r0, p, 0), p, 1)
    rtx = np.delete(r0.T @ x0, p, 0)
    k.delete_col_triu(w, p, n)
    k.givens_sweep(w, p, n - 1, n - 1, w, n1, n1 + kk)
    r1 = np.triu(w[: n - 1, : n - 1])
    x1 = w[: n - 1, n1 : n1 + kk]
    np.testing.assert_allclose(r1.T @ r1, gram, atol=1e-12)
    np.testing.assert_allclose(r1.T @ x1, rtx, atol=1e-12)
    # the dropped row carries the rank-one downdate: XᵀX − x₁ᵀx₁ = X'ᵀX'
    drop = w[n - 1, n1 : n1 + kk]
    np.testing.assert_allclose(x0.T @ x0 - np.outer(drop, drop), x1.T @ x1, atol=1e-12)


def test_eps_of_follows_dtype() -> None:
    assert k.machine_eps(np.zeros(1, dtype=np.float64)) == np.finfo(np.float64).eps
    assert k.machine_eps(np.zeros(1, dtype=np.float32)) == pytest.approx(np.finfo(np.float32).eps)


def test_dep_tol2_grows_with_conditioning() -> None:
    well = np.diag([1.0, 1.0, 1.0])
    bad = np.diag([1.0, 1e-5, 1.0])
    assert k.dependent_tol2(well, 3, 1e-4, 2.2e-16) == pytest.approx(1e-8)
    assert k.dependent_tol2(bad, 3, 1e-4, 2.2e-16) == pytest.approx(16 * 2.2e-16 * 1e10)
    assert k.dependent_tol2(well, 0, 1e-4, 2.2e-16) == pytest.approx(1e-8)
