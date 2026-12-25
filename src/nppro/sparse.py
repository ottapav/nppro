"""Sparse matrices: :class:`CsrMatrix`, the form in which a :class:`~nppro.Problem` keeps them.

A matrix given as a scipy sparse matrix (or any object with a ``tocsr()`` method that returns
one) is kept sparse: the solver then stores it by compressed rows too. nppro does not import
scipy; it reads the arrays of the matrix and keeps a canonical copy of its own (column indices
sorted within each row, duplicates summed, explicit zeros dropped, read-only).
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nppro._typing import DType, FloatArray

Int64Array = NDArray[np.int64]


class SupportsToCsr(Protocol):
    """A sparse matrix nppro keeps sparse: anything with ``tocsr()`` (scipy's)."""

    def tocsr(self) -> Any:  # noqa: D102 (the protocol of scipy's method)
        ...


class CsrMatrix:
    """A read-only matrix by compressed rows.

    Row ``i`` holds ``data[indptr[i]:indptr[i + 1]]`` at the columns
    ``indices[indptr[i]:indptr[i + 1]]``, which ascend. Explicit zeros are not stored.

    Supports what nppro needs of a matrix: ``M @ x`` for a vector, ``M.T``, ``abs(M)``,
    :meth:`astype`, :meth:`toarray` and :meth:`copy`. Convert it with
    ``scipy.sparse.csr_array((M.data, M.indices, M.indptr), shape=M.shape)``.
    """

    __slots__ = ("data", "indices", "indptr", "shape")

    indptr: Int64Array
    indices: Int64Array
    data: FloatArray
    shape: tuple[int, int]

    def __init__(
        self, indptr: Int64Array, indices: Int64Array, data: FloatArray, shape: tuple[int, int]
    ) -> None:
        for a in (indptr, indices, data):
            a.flags.writeable = False
        self.indptr, self.indices, self.data = indptr, indices, data
        self.shape = (int(shape[0]), int(shape[1]))

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_coo(
        cls, rows: NDArray[Any], cols: NDArray[Any], vals: NDArray[Any], shape: tuple[int, int],
        dtype: DType = np.float64,
    ) -> CsrMatrix:  # fmt: skip
        """Build from triplets: duplicates summed (in the order given), zeros dropped."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        vals = np.asarray(require_real(vals, "vals"), dtype=dtype)
        order = np.lexsort((cols, rows))  # by row, then column; stable for duplicates
        rows, cols, vals = rows[order], cols[order], vals[order]
        if rows.size:
            first = np.ones(rows.size, dtype=bool)
            first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
            starts = np.flatnonzero(first)
            vals = np.add.reduceat(vals, starts) if starts.size < rows.size else vals
            rows, cols = rows[starts], cols[starts]
            keep = vals != 0.0
            rows, cols, vals = rows[keep], cols[keep], vals[keep]
        indptr = np.zeros(shape[0] + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=shape[0]), out=indptr[1:])
        return cls(indptr, cols, np.ascontiguousarray(vals, dtype=dtype), shape)

    @classmethod
    def from_dense(cls, M: NDArray[Any], dtype: DType = np.float64) -> CsrMatrix:
        """Return the nonzeros of the 2-D array ``M``."""
        rows, cols = np.nonzero(M)
        return cls.from_coo(rows, cols, M[rows, cols], M.shape, dtype)

    # ------------------------------------------------------------------ reading
    @property
    def dtype(self) -> np.dtype[Any]:
        """Type of the values."""
        return self.data.dtype

    @property
    def ndim(self) -> int:
        """2, as for a dense matrix."""
        return 2

    @property
    def nnz(self) -> int:
        """Number of stored entries."""
        return int(self.data.size)

    @property
    def T(self) -> CsrMatrix:  # noqa: N802 (as numpy's)
        """The transpose (:meth:`transpose`)."""
        return self.transpose()

    def _row_indices(self) -> Int64Array:
        """Row of every stored entry."""
        return np.repeat(np.arange(self.shape[0], dtype=np.int64), np.diff(self.indptr))

    def toarray(self) -> FloatArray:
        """Return a dense copy."""
        out = np.zeros(self.shape, dtype=self.dtype)
        out[self._row_indices(), self.indices] = self.data
        return out

    def astype(self, dtype: DType) -> CsrMatrix:
        """Return the same entries in ``dtype`` (sharing the structure)."""
        return CsrMatrix(self.indptr, self.indices, self.data.astype(dtype), self.shape)

    def copy(self) -> CsrMatrix:
        """Return a copy (read-only like this one: it only owns its arrays)."""
        return CsrMatrix(self.indptr.copy(), self.indices.copy(), self.data.copy(), self.shape)

    def transpose(self) -> CsrMatrix:
        """Return the transpose as a :class:`CsrMatrix`."""
        return CsrMatrix.from_coo(
            self.indices, self._row_indices(), self.data, self.shape[::-1], self.dtype.type
        )

    def __abs__(self) -> CsrMatrix:
        return CsrMatrix(self.indptr, self.indices, np.abs(self.data), self.shape)

    def __matmul__(self, x: NDArray[Any]) -> NDArray[Any]:
        """``M x`` for a vector ``x``: each row's terms summed in column order."""
        x = np.asarray(x)
        if x.shape != (self.shape[1],):
            raise ValueError(f"cannot multiply {self.shape} by {x.shape}")
        terms = self.data * x[self.indices]
        out = np.zeros(self.shape[0], dtype=terms.dtype)
        np.add.at(out, self._row_indices(), terms)
        return out

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, CsrMatrix)
            and self.shape == other.shape
            and np.array_equal(self.indptr, other.indptr)
            and np.array_equal(self.indices, other.indices)
            and np.array_equal(self.data, other.data)
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"CsrMatrix(shape={self.shape}, nnz={self.nnz}, dtype={self.dtype})"


def require_real(value: Any, name: str) -> Any:
    """Return ``value`` unchanged; raise if it is complex (a cast would drop the imaginary part)."""
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real, got complex values")
    return value


def finite_array(name: str, value: ArrayLike | None, shape: tuple[int, ...]) -> FloatArray:
    """Return ``value`` as finite doubles of ``shape`` (``None``: zeros; a scalar: broadcast)."""
    arr = np.asarray(0.0 if value is None else require_real(value, name), dtype=np.float64)
    if arr.shape not in ((), shape):
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return np.broadcast_to(arr, shape)


def is_sparse(value: Any) -> bool:
    """Whether ``value`` is a sparse matrix nppro keeps sparse (a scipy one, or a CsrMatrix)."""
    return isinstance(value, CsrMatrix) or callable(getattr(value, "tocsr", None))


def as_csr(value: Any, dtype: DType) -> CsrMatrix:
    """Return a canonical :class:`CsrMatrix` of ``value`` (scipy sparse, or a CsrMatrix)."""
    if isinstance(value, CsrMatrix):
        if value.dtype == dtype:
            return value
        return value.astype(dtype)
    S = value.tocsr()
    if len(S.shape) != 2:
        raise ValueError(f"a sparse matrix must be 2-D, got shape {S.shape}")
    m = S.shape[0]
    indptr = np.asarray(S.indptr, dtype=np.int64)
    rows = np.repeat(np.arange(m, dtype=np.int64), np.diff(indptr))
    with np.errstate(invalid="ignore"):
        vals = require_real(np.asarray(S.data), "sparse data").astype(dtype)
    return CsrMatrix.from_coo(rows, S.indices, vals, (m, S.shape[1]), dtype)
