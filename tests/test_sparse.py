"""Sparse matrices: ``H``, ``A`` and ``C`` given sparse are kept sparse and stored by rows.

A scipy sparse matrix (or a :class:`~nppro.CsrMatrix`) is kept as a ``CsrMatrix`` by the
problem and stored by the solver as a ``data.Csr``. Its accessors walk the stored entries of a
row or a column in the order of the dense loops, so every sum has the same terms in the same
order but the zeros: sparse and dense input must agree exactly, not within a tolerance.
"""

from __future__ import annotations

from dataclasses import astuple
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

import nppro
from inside import csr, engine_run, python_only
from nppro import (
    CsrMatrix,
    PresolvedProblem,
    Problem,
    Solver,
    certificate_residuals,
    kkt_residuals,
    presolve,
)
from nppro.convex._reference import ReferenceSolver
from nppro.core import data, metric
from nppro.core.arrays import FloatArray
from nppro.testing import sparse_copy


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
    B = _sparse(n, n, seed + 1, density=0.15)
    H = B @ B.T + 0.1 * np.eye(n)  # sparse too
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
    S = csr(A)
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
    S = csr(A)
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


def _given(p: Problem, how: str) -> Problem:
    """``p`` with its matrices given sparse: as scipy matrices, as CsrMatrix, or ``A`` or ``H``."""
    if how == "csr":
        return sparse_copy(p)
    q = sparse_copy(p)
    if how == "scipy":

        def sci(M: Any) -> Any:
            if not isinstance(M, CsrMatrix):
                return M
            return sp.csr_array((M.data, M.indices, M.indptr), shape=M.shape)

        ls = q.C is not None
        return Problem(
            None if ls else sci(q.H), q.f, sci(q.A), q.lb, q.ub, q.lbA, q.ubA,
            C=sci(q.C) if ls else None, d=q.d, dtype=q.dtype,
        )  # fmt: skip
    keep_h = how == "only_A"  # the other one stays dense
    return Problem(
        p.H if keep_h else q.H, p.f, q.A if keep_h else p.A, p.lb, p.ub, p.lbA, p.ubA,
        dtype=p.dtype,
    )  # fmt: skip


@pytest.mark.parametrize("kind", ["qp", "equality", "lp", "infeasible", "least_squares"])
@pytest.mark.parametrize(
    ("dtype", "how"),
    [(np.float64, "scipy"), (np.float64, "csr"), (np.float64, "only_A"),
     pytest.param(np.float64, "only_H", marks=python_only),
     pytest.param(np.float32, "csr", marks=python_only)],
)  # fmt: skip
def test_solves_agree_bitwise(kind: str, dtype: type, how: str) -> None:
    if how.startswith("only") and kind == "least_squares":
        how = "csr"  # it gives C, not H
    for seed in range(3):
        p = _problem(kind, seed, dtype)
        q = _given(p, how)
        if how != "only_H" and p.m:
            assert isinstance(q.A, CsrMatrix)
        _same(Solver(p).solve(), Solver(q).solve())


@python_only  # a sparse H with a dense A
def test_presolve_fork_and_update_agree_bitwise() -> None:
    p = _problem("qp", 4)
    q = sparse_copy(p)
    dense, sparse = (
        ReferenceSolver(presolve(p)),
        ReferenceSolver(presolve(q)),
    )  # presolve: A dense, H sparse
    _same(dense.solve(), sparse.solve())
    _same(dense.update(f=p.f * 0.5).solve(), sparse.update(f=p.f * 0.5).solve())
    d2, s2 = ReferenceSolver(p), ReferenceSolver(q)
    d2.solve()
    s2.solve()
    _same(d2.fork().solve(), s2.fork().solve())
    assert isinstance(engine_run(s2.fork()).H, data.Csr)
    assert isinstance(engine_run(s2.fork()).w.A, data.Csr)


def test_presolve_keeps_a_sparse(tmp_path: object) -> None:
    p = _problem("qp", 7)
    q = sparse_copy(p)
    dense, sparse = presolve(p), presolve(q)
    assert isinstance(sparse.A_reduced, CsrMatrix) and isinstance(dense.A_reduced, np.ndarray)
    np.testing.assert_array_equal(sparse.A_reduced.toarray(), dense.A_reduced)
    assert isinstance(engine_run(ReferenceSolver(sparse)).w.A, data.Csr)
    _same(ReferenceSolver(dense).solve(), ReferenceSolver(sparse).solve())
    assert isinstance(sparse.reduced.A, CsrMatrix)
    path = f"{tmp_path}/pre.npz"
    sparse.save(path)
    back = PresolvedProblem.load(path)
    assert back.A_reduced == sparse.A_reduced
    _same(ReferenceSolver(sparse).solve(), ReferenceSolver(back).solve())
    # every row reduced away: a sparse matrix without rows
    empty = presolve(Problem(np.eye(3), np.ones(3), A=sp.csr_array((2, 3))))
    assert isinstance(empty.A_reduced, CsrMatrix) and empty.m_reduced == 0
    assert ReferenceSolver(empty).solve().ok


@pytest.mark.parametrize("make", [sp.csr_array, sp.csc_matrix, sp.coo_array, CsrMatrix.from_dense])
def test_solve_ls_takes_a_sparse_c(make: Any) -> None:
    p = _problem("least_squares", 8)
    assert isinstance(p.C, np.ndarray) and p.d is not None
    dense = nppro.solve_ls(p.C, p.d, p.A, p.lb, p.ub, p.lbA, p.ubA)
    _same(dense, nppro.solve_ls(make(p.C), p.d, p.A, p.lb, p.ub, p.lbA, p.ubA))


def test_transpose() -> None:
    A = _sparse(6, 8, seed=9)
    S = CsrMatrix.from_dense(A)
    assert S.transpose() == S.T and S.T.T == S
    np.testing.assert_array_equal(S.T.toarray(), A.T)


def test_sparse_input_takes_less_memory() -> None:
    p = Problem(np.eye(50), np.ones(50), A=_sparse(400, 50, seed=0, density=0.02), ubA=1.0)
    dense, sparse = Solver(p), Solver(sparse_copy(p))
    assert sparse.memory_footprint < dense.memory_footprint  # no dense m × n block of A


def test_the_problem_keeps_a_canonical_copy() -> None:
    rows, cols = np.array([0, 1, 1, 0, 1]), np.array([2, 0, 0, 1, 2])
    vals = np.array([1.0, 2.0, 3.0, 0.0, 4.0])  # (1, 0) twice: summed; (0, 1) an explicit zero
    A = sp.coo_array((vals, (rows, cols)), shape=(2, 3))
    p = Problem(None, np.zeros(3), A=A, ubA=1.0)
    assert isinstance(p.A, CsrMatrix) and p.A.nnz == 3
    np.testing.assert_array_equal(p.A.toarray(), A.toarray())
    assert not p.A.data.flags.writeable
    for bad, msg in ((np.nan, "NaN"), (np.inf, "finite")):
        with pytest.raises(ValueError, match=msg):
            Problem(None, np.zeros(3), A=sp.csr_array([[0.0, bad, 1.0]]))
    with pytest.raises(ValueError, match="symmetric"):
        Problem(sp.csr_array([[1.0, 1.0], [0.0, 1.0]]), np.zeros(2))
    H = np.array([[2.0, 1.0], [1.0 + 1e-12, 2.0]])  # rounding-level asymmetry: the symmetric part
    hs = Problem(sp.csr_array(H), np.zeros(2)).H
    assert isinstance(hs, CsrMatrix)
    np.testing.assert_array_equal(hs.toarray(), Problem(H, np.zeros(2)).H)
    assert Problem(sp.csr_array((2, 2)), np.zeros(2)).is_lp


def test_measures_save_and_load_read_sparse_matrices(tmp_path: object) -> None:
    for kind in ("qp", "infeasible", "least_squares"):
        p = _problem(kind, 5)
        q = sparse_copy(p)
        r = Solver(q).solve()
        # the measures use numpy (dense: BLAS, its own order of summation): equal to rounding
        u = astuple(kkt_residuals(q, r.x, r.lam_x, r.lam_A))
        v = astuple(kkt_residuals(p, r.x, r.lam_x, r.lam_A))
        np.testing.assert_allclose(u, v, rtol=1e-12, atol=1e-12)
        a, b = astuple(certificate_residuals(q, r)), astuple(certificate_residuals(p, r))
        assert a[0] == b[0]
        np.testing.assert_allclose(a[1:], b[1:], rtol=1e-12, atol=1e-12)
        assert q.objective(r.x) == pytest.approx(p.objective(r.x), rel=1e-13)
    pre = presolve(sparse_copy(_problem("qp", 6)))
    path = f"{tmp_path}/pre.npz"
    pre.save(path)
    back = PresolvedProblem.load(path)
    assert isinstance(back.H, CsrMatrix) and back.H == pre.H
    _same(Solver(pre).solve(), Solver(back).solve())


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_metric_by_rows_agrees_bitwise(dtype: type) -> None:
    n = 9
    B = _sparse(n, n, seed=4, density=0.3)
    H: FloatArray = (B @ B.T + np.eye(n)).astype(dtype)
    M = CsrMatrix.from_dense(H, dtype)
    S = data.from_rows(M.indptr, M.indices, M.data.copy(), n, False)
    rng = np.random.default_rng(5)
    x: FloatArray = rng.standard_normal(n).astype(dtype)
    x[3] = 0.0
    perm = rng.permutation(n).astype(np.int32)
    for i in range(n):
        assert metric.row_dot(H, i, x, 0.5) == metric.row_dot(S, i, x, 0.5)
        assert metric.row_abs_dot(H, i, x, 0.0) == metric.row_abs_dot(S, i, x, 0.0)
        assert metric.row_norm1(H, i, 0.0) == metric.row_norm1(S, i, 0.0)
        g = metric.row_gather_dot(H, i, perm, x, 6, 0.0)
        assert g == metric.row_gather_dot(S, i, perm, x, 6, 0.0)
        for j in range(n):
            assert metric.entry(H, i, j) == metric.entry(S, i, j)
        u: FloatArray = np.ones(n, dtype)
        v: FloatArray = np.ones(n, dtype)
        metric.column_axpy(H, i, 0.5, u)
        metric.column_axpy(S, i, 0.5, v)
        np.testing.assert_array_equal(u, v)
    for fn in (metric.gradient_term, metric.mul_add):
        u, v = np.ones(n, dtype), np.ones(n, dtype)
        fn(H, x, u)
        fn(S, x, v)
        np.testing.assert_array_equal(u, v)
    W1: FloatArray = np.zeros((n, n), dtype)
    W2: FloatArray = np.zeros((n, n), dtype)
    assert metric.ldl_inplace(H, perm, 7, 0.1, W1) == metric.ldl_inplace(S, perm, 7, 0.1, W2) == 0
    np.testing.assert_array_equal(W1, W2)
    p1, p2 = np.zeros(n, np.int32), np.zeros(n, np.int32)
    assert metric.definiteness(H, p1, -0.01, 0.1, W1) == metric.definiteness(S, p2, -0.01, 0.1, W2)
    assert not S.row.any()


def test_gathers_leave_the_scratch_row_zero() -> None:
    A = _sparse(5, 9, seed=3)
    S = csr(A)
    perm = np.arange(9, dtype=np.int32)[::-1].copy()
    out = np.zeros(9)
    for j in range(5):
        data.row_gather(S, j, perm, 9, out)
        np.testing.assert_array_equal(out, A[j, perm])
        assert not S.row.any()
