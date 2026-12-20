"""``A`` by compressed rows (``Options(sparse=True)``, ``data.Csr``): bitwise the dense results.

The accessors of ``data.py`` walk the stored entries of a row or a column in the order of the
dense loops, so every sum has the same terms in the same order but the zeros: the two storages
must agree exactly, not within a tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from nppro import Options, Problem, Solver, presolve
from nppro._core import data
from nppro._typing import FloatArray


def _sparse(m: int, n: int, seed: int, density: float = 0.3) -> FloatArray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n)) * (rng.random((m, n)) < density)
    A[0] = 0.0  # an empty row
    A[:, 1] = 0.0  # an empty column
    return A


def _problem(kind: str, seed: int, dtype: type = np.float64) -> Problem:
    n, m = 14, 9
    rng = np.random.default_rng(seed)
    A = _sparse(m, n, seed)
    x0 = rng.uniform(-0.5, 0.5, n)
    b = A @ x0
    M = rng.standard_normal((n, n))
    H = M @ M.T / n + 0.1 * np.eye(n)
    f = rng.standard_normal(n)
    box = {"lb": -np.ones(n), "ub": np.ones(n)}
    if kind == "qp":
        return Problem(H, f, A=A, lbA=b - 0.1, ubA=b + 0.1, dtype=dtype, **box)
    if kind == "equality":  # Phase I writes κ's slot
        return Problem(H, f, A=A, lbA=b, ubA=b, dtype=dtype, **box)
    if kind == "lp":
        return Problem(None, f, A=A, lbA=b - 0.1, ubA=b + 0.1, dtype=dtype, **box)
    if kind == "infeasible":
        lbA = b - 0.1
        lbA[2], A[2] = 10.0 * n, 0.0
        A[2, 3] = 1.0  # A[2]·x = x₃ ≥ 10n, outside the box: a certificate
        return Problem(H, f, A=A, lbA=lbA, ubA=b + 0.1, dtype=dtype, **box)
    C, d = rng.standard_normal((20, n)), rng.standard_normal(20)  # least squares
    return Problem(None, f, A=A, lbA=b - 0.1, ubA=b + 0.1, C=C, d=d, dtype=dtype, **box)


def _same(a: object, b: object) -> None:
    for name in ("status", "iterations"):
        assert getattr(a, name) == getattr(b, name), name
    for name in ("x", "lam_x", "lam_A", "certificate"):
        u, v = getattr(a, name), getattr(b, name)
        assert (u is None and v is None) or np.array_equal(u, v), name


def test_csr_holds_the_nonzeros_and_every_kappa_slot() -> None:
    A = _sparse(6, 8, seed=0)
    A[:, -1] = 0.0
    A[3, -1] = 2.0
    S = data.csr(A)
    assert S.shape == A.shape
    for j in range(A.shape[0]):
        cols = S.indices[S.indptr[j] : S.indptr[j + 1]]
        assert np.all(np.diff(cols) > 0) and cols[-1] == A.shape[1] - 1
        expect = np.union1d(np.flatnonzero(A[j]), [A.shape[1] - 1])
        np.testing.assert_array_equal(cols, expect)
        np.testing.assert_array_equal(S.values[S.indptr[j] : S.indptr[j + 1]], A[j, cols])
    for i in range(A.shape[1]):  # the column index points into the same values
        pos = S.cpos[S.cptr[i] : S.cptr[i + 1]]
        rows = S.crow[S.cptr[i] : S.cptr[i + 1]]
        assert np.all(np.diff(rows) > 0)
        np.testing.assert_array_equal(S.indices[pos], i)
        np.testing.assert_array_equal(S.values[pos], A[rows, i])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_kernels_agree_bitwise(dtype: type) -> None:
    A: FloatArray = _sparse(7, 10, seed=1).astype(dtype)
    S = data.csr(A)
    rng = np.random.default_rng(2)
    x: FloatArray = rng.standard_normal(10).astype(dtype)
    perm = rng.permutation(10).astype(np.int32)  # as the workspace's
    rows = np.array([5, 1, 3], dtype=np.int32)
    for j in range(7):
        for ncols in (10, 9, 4):
            assert data.row_dot(A, j, x, ncols) == data.row_dot(S, j, x, ncols)
            assert data.row_dot_abs0(A, j, x, ncols) == data.row_dot_abs0(S, j, x, ncols)
            assert data.row_norm1(A, j, ncols) == data.row_norm1(S, j, ncols)
        assert data.row_dot_gather(A, j, perm, x, 6) == data.row_dot_gather(S, j, perm, x, 6)
        for i in range(10):
            assert data.entry(A, j, i) == data.entry(S, j, i)
        assert data.kappa(A, j) == data.kappa(S, j)
    for i in range(10):
        u: FloatArray = np.zeros(7, dtype)
        v: FloatArray = np.ones(7, dtype)
        data.column(A, i, u)
        data.column(S, i, v)
        np.testing.assert_array_equal(u, v)
        a = data.column_abs_dot(A, i, rows, x, 3)
        assert a == data.column_abs_dot(S, i, rows, x, 3)
    assert data.max_abs(A) == data.max_abs(S)
    y: FloatArray = rng.standard_normal(7).astype(dtype)
    y[2] = 0.0
    for ncols in (10, 9):
        u, v = np.zeros(7, dtype), np.zeros(7, dtype)
        data.mul(A, x, ncols, u)
        data.mul(S, x, ncols, v)
        np.testing.assert_array_equal(u, v)
        u, v = np.ones(10, dtype), np.ones(10, dtype)
        data.mul_t_add(A, y, ncols, u)
        data.mul_t_add(S, y, ncols, v)
        np.testing.assert_array_equal(u, v)
    data.set_kappa(S, 4, dtype(3.0))
    assert data.kappa(S, 4) == 3.0
    assert data.col_val(S, 9, data.col_end(S, 9) - 3) == 3.0  # row 4 among 7: the column sees it


@pytest.mark.parametrize("kind", ["qp", "equality", "lp", "infeasible", "least_squares"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_solves_agree_bitwise(kind: str, dtype: type) -> None:
    for seed in range(3):
        p = _problem(kind, seed, dtype)
        _same(Solver(p).solve(), Solver(p, Options(sparse=True)).solve())


def test_presolve_fork_and_update_agree_bitwise() -> None:
    p = _problem("qp", 4)
    dense, sparse = Solver(presolve(p)), Solver(presolve(p), Options(sparse=True))
    _same(dense.solve(), sparse.solve())
    _same(dense.update(f=p.f * 0.5).solve(), sparse.update(f=p.f * 0.5).solve())
    d2, s2 = Solver(p), Solver(p, Options(sparse=True))
    d2.solve()
    s2.solve()
    _same(d2.fork().solve(), s2.fork().solve())
    assert isinstance(s2.fork()._w.A, data.Csr)


def test_gathers_leave_the_scratch_row_zero() -> None:
    A = _sparse(5, 9, seed=3)
    S = data.csr(A)
    perm = np.arange(9, dtype=np.int32)[::-1].copy()
    out = np.zeros(9)
    for j in range(5):
        data.row_gather(S, j, perm, 9, out)
        np.testing.assert_array_equal(out, A[j, perm])
        assert not S.row.any()
