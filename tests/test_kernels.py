"""Numba kernels against dense numpy (ROADMAP §7.3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from nppro.core import kernels as k
from nppro.core import metric

DTYPES = [np.float64, np.float32]
TOL: dict[Any, float] = {np.float64: 1e-10, np.float32: 2e-3}


def dyadic(rng: np.random.Generator, n: int, dtype: Any) -> np.ndarray:
    """Well-conditioned dyadic factor: unit upper ``U`` with the weights ``D`` on the diagonal."""
    m = np.triu(rng.standard_normal((n, n)) * 0.3, 1)
    m[np.diag_indices(n)] = rng.uniform(1.0, 2.0, n)
    return m.astype(dtype)


def unpack(m: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``U`` (float64, unit diagonal) and ``D`` of the dyadic factor in ``m[:n,:n]``."""
    u = np.triu(m[:n, :n].astype(np.float64), 1) + np.eye(n)
    return u, np.diag(m[:n, :n]).astype(np.float64)


def gram(m: np.ndarray, n: int) -> np.ndarray:
    u, d = unpack(m, n)
    out: np.ndarray = (u.T * d) @ u
    return out


@pytest.mark.parametrize("dtype", DTYPES)
def test_unit_solves(dtype: Any) -> None:
    rng = np.random.default_rng(0)
    n = 12
    big = np.zeros((20, 20), dtype=dtype)  # solve on the leading block of a larger array
    big[:n, :n] = dyadic(rng, n, dtype)
    u, d = unpack(big, n)
    b = rng.standard_normal(n).astype(dtype)
    x = b.copy()
    k.trsv_unit(big, n, x)
    np.testing.assert_allclose(x, np.linalg.solve(u, b.astype(np.float64)), rtol=TOL[dtype])
    y = b.copy()
    k.trsv_unit_t(big, n, y)
    np.testing.assert_allclose(y, np.linalg.solve(u.T, b.astype(np.float64)), rtol=TOL[dtype])
    z = b.copy()
    k.ldl_solve(big, n, z)
    ref = np.linalg.solve((u.T * d) @ u, b.astype(np.float64))
    np.testing.assert_allclose(z, ref, rtol=TOL[dtype], atol=TOL[dtype])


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
@pytest.mark.parametrize("n", [5, 8, 21])  # below, at and above the pivot block size
def test_ldl_inplace_on_a_permuted_subset(dtype: Any, rho: float, n: int) -> None:
    rng = np.random.default_rng(2)
    q = rng.standard_normal((n + 4, n + 4))
    h = (q @ q.T / n + np.eye(n + 4)).astype(dtype)
    perm = rng.permutation(n + 4)[:n].astype(np.int32)
    w = np.full((n + 2, n + 2), np.nan, dtype=dtype)
    assert metric.ldl_inplace(h, perm, n, rho, w) == 0
    ref = h.astype(np.float64)[np.ix_(perm, perm)] + rho * np.eye(n)
    np.testing.assert_allclose(gram(w, n), ref, rtol=TOL[dtype], atol=TOL[dtype])
    assert np.all(np.diag(w[:n, :n]) > 0)


def test_ldl_inplace_reports_the_failing_pivot() -> None:
    h = np.array([[1.0, 2.0], [2.0, 1.0]])  # indefinite
    perm = np.array([0, 1], dtype=np.int32)
    assert metric.ldl_inplace(h, perm, 2, 0.0, np.zeros((2, 2))) == 2
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert metric.ldl_inplace(singular, perm, 2, 0.0, np.zeros((2, 2))) == 2


@pytest.mark.parametrize("dtype", DTYPES)
def test_dyadic_add_row_matches_dense(dtype: Any) -> None:
    rng = np.random.default_rng(3)
    n = 8
    rs = dyadic(rng, n, dtype)
    v = rng.standard_normal(n).astype(dtype)
    g = 0.7
    expected = gram(rs, n) + g * np.outer(v, v).astype(np.float64)
    work = v.copy()
    k.dyadic_add_row(rs, n, work, g)
    np.testing.assert_allclose(gram(rs, n), expected, rtol=TOL[dtype], atol=TOL[dtype])
    assert np.all(np.diag(rs) > 0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [0, 1, 3, 4, 5, 8, 11])  # groups of four and what is left over
def test_dyadic_add_rows_matches_dense(dtype: Any, rows: int) -> None:
    rng = np.random.default_rng(5)
    n, p = 7, 3  # p columns of right-hand sides take the same rotations
    w = np.zeros((n, n + p), dtype=dtype)
    w[:, :n] = dyadic(rng, n, dtype)
    w[:, n:] = rng.standard_normal((n, p))
    v = rng.standard_normal((12, n + p + 2)).astype(dtype)  # wider and longer than what is read
    g = rng.uniform(0.0, 3.0, 12).astype(dtype)
    g[2] = 0.0  # no row
    u, d = unpack(w, n)
    full = np.hstack([u, w[:, n:].astype(np.float64)])
    v64 = v[:rows, : n + p].astype(np.float64)
    expected = (full.T * d) @ full + (v64.T * g[:rows]) @ v64
    k.dyadic_add_rows(w, n, v, g, rows, n + p, 0)
    u, d = unpack(w, n)
    full = np.hstack([u, w[:, n:].astype(np.float64)])
    got = (full.T * d) @ full
    tol = TOL[dtype]
    np.testing.assert_allclose(got[:n], expected[:n], rtol=tol, atol=tol)  # XᵀDX loses the rest


@pytest.mark.parametrize("dtype", DTYPES)
def test_dyadic_add_rows_starts_a_factor_from_nothing(dtype: Any) -> None:
    rng = np.random.default_rng(6)
    n = 6
    c = np.triu(rng.standard_normal((n, n)), 2).astype(dtype)  # zero before column 2
    c[:, 4] = 0.0  # and a pivot that stays empty
    w = np.zeros((n, n), dtype=dtype)
    k.dyadic_add_rows(w, n, c.copy(), np.ones(n, dtype=dtype), n, n, 2)
    c64 = c.astype(np.float64)
    np.testing.assert_allclose(gram(w, n), c64.T @ c64, atol=TOL[dtype])
    assert w[4, 4] == 0.0


def test_dyadic_add_rows_does_not_divide_by_an_underflow() -> None:
    v = np.zeros((4, 2), dtype=np.float32)
    v[:, 0] = 1e-30  # its square is zero in float32
    v[:, 1] = 1.0
    w = np.zeros((2, 2), dtype=np.float32)
    k.dyadic_add_rows(w, 2, v, np.ones(4, dtype=np.float32), 4, 2, 0)
    np.testing.assert_array_equal(w, np.diag([0.0, 4.0]))


def test_one_row_without_a_size_or_a_weight_changes_nothing() -> None:
    w = np.zeros((2, 2), dtype=np.float32)
    v = np.array([1e-30, 1.0], dtype=np.float32)  # the square of the first entry is zero
    assert k.dyadic_add_row(w, 2, v, 1.0) == 0.0  # the second pivot takes the whole weight
    np.testing.assert_array_equal(w, np.diag([0.0, 1.0]))
    assert k.dyadic_add_row(w, 2, v, 0.0) == 0.0
    np.testing.assert_array_equal(w, np.diag([0.0, 1.0]))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("g", [1.0, 0.3])
def test_dyadic_remove_row_matches_dense_and_reports_breakdown(dtype: Any, g: float) -> None:
    rng = np.random.default_rng(4)
    n = 8
    rs = dyadic(rng, n, dtype)
    s0 = gram(rs, n)
    x64 = rng.standard_normal(n)
    x64 *= np.sqrt(0.5 / (g * x64 @ np.linalg.solve(s0, x64)))  # g·xᵀS⁻¹x = 0.5: legal
    x = x64.astype(dtype)
    q, sig = np.zeros(n, dtype=dtype), np.zeros(n, dtype=dtype)
    assert k.dyadic_remove_row(rs, n, x, g, q, sig, 1e-8) > 0.0
    expected = s0 - g * np.outer(x, x).astype(np.float64)
    np.testing.assert_allclose(gram(rs, n), expected, rtol=TOL[dtype], atol=TOL[dtype] * 10)
    assert np.all(np.diag(rs) > 0)
    # a downdate that destroys definiteness leaves the factor untouched and returns 0
    rs2 = dyadic(rng, n, dtype)
    before = rs2.copy()
    bad = (3.0 * np.sqrt(np.diag(rs2)[0]) * (np.eye(n)[0] + np.triu(rs2, 1)[0])).astype(dtype)
    assert k.dyadic_remove_row(rs2, n, bad, g, q, sig, 1e-8) == 0.0
    np.testing.assert_array_equal(rs2, before)


@pytest.mark.parametrize("n", [1, 2, 7])
def test_dyadic_delete_keeps_both_identities(n: int) -> None:
    """After deleting column ``p``: UᵀDU loses row/col p, UᵀDX loses row p, XᵀDX loses g xxᵀ."""
    rng = np.random.default_rng(5)
    kk = 3
    n1 = n
    for p in range(n):
        w = np.zeros((n1, n1 + kk))
        w[:n, :n] = dyadic(rng, n, np.float64)
        w[:n, n1 : n1 + kk] = rng.standard_normal((n, kk))
        u0, d0 = unpack(w, n)
        x0 = w[:n, n1 : n1 + kk].copy()
        h = np.delete(np.delete((u0.T * d0) @ u0, p, 0), p, 1)
        udx = np.delete((u0.T * d0) @ x0, p, 0)
        s0 = (x0.T * d0) @ x0
        g = k.dyadic_delete(w, p, n, w, n1, n1 + kk)
        u1, d1 = unpack(w, n - 1)
        x1 = w[: n - 1, n1 : n1 + kk]
        np.testing.assert_allclose((u1.T * d1) @ u1, h, atol=1e-12)
        np.testing.assert_allclose((u1.T * d1) @ x1, udx, atol=1e-12)
        drop = w[n - 1, n1 : n1 + kk]
        np.testing.assert_allclose((x1.T * d1) @ x1, s0 - g * np.outer(drop, drop), atol=1e-12)
        assert np.all(np.tril(w[: n - 1, : n - 1], -1) == 0.0)
        assert g > 0 and np.all(d1 > 0)


def test_eps_of_follows_dtype() -> None:
    assert k.machine_eps(np.zeros(1, dtype=np.float64)) == np.finfo(np.float64).eps
    assert k.machine_eps(np.zeros(1, dtype=np.float32)) == pytest.approx(np.finfo(np.float32).eps)


def test_dependent_tol2_grows_with_conditioning() -> None:
    well = np.diag([1.0, 1.0, 1.0])
    bad = np.diag([1.0, 1e-10, 1.0])  # dyadic weights: κ = √(1/1e-10) = 1e5
    assert k.dependent_tol2(well, 3, 2.2e-16) == pytest.approx(16 * 2.2e-16)
    assert k.dependent_tol2(bad, 3, 2.2e-16) == pytest.approx(16 * 2.2e-16 * 1e10)
    assert k.dependent_tol2(well, 0, 2.2e-16) == pytest.approx(16 * 2.2e-16)


def test_scattered_numbers_fill_the_unit_interval_evenly() -> None:
    values = np.sort([k.scattered(i) for i in range(100)])
    assert values[0] >= 0.0 and values[-1] < 1.0
    assert np.diff(values).max() < 0.03 and np.diff(values).min() > 0.005
