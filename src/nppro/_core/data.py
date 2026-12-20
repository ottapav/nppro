"""Data access: every read of ``A`` by the core (ROADMAP §11.1 item 3, §12.2; MASTER_PLAN E3).

``A`` is ``m × n'``, the last column Phase I's ``κ``. Two storages, chosen by the type of the
argument when the caller compiles (and in plain Python by ``isinstance``), so each compiled
path holds the code of one storage only:

* a dense array;
* a :class:`Csr`: the nonzeros of each row in ascending column order, plus a slot for ``κ`` at
  the end of every row (written by Phase I, zero otherwise).

Only the accessors below have two versions: the walk over the entries of a row or of a column,
one entry, and the ``κ`` slot. The kernels are written once on top of them (apart from the dense
products ``mul`` and ``mul_t_add``, which keep the four-row ``kernels.gemv``). A row is walked
as

    for p in range(row_begin(A, j), row_end(A, j, ncols)):
        i = row_col(A, j, p)
        a = row_val(A, j, p)

which visits the columns below ``ncols`` in ascending order. Dense: ``p`` is the column, every
entry is visited, and the inlined loop is the plain loop over the row. CSR: ``p`` walks the
stored entries in the same order, so every sum has the same terms in the same order but its
zeros, which change no sum: the two storages give **bitwise equal** results. A column is
walked the same way (``col_*``, rows ascending). A gather through ``perm`` (factor order) reads
the row as

    load_row(A, j)
    ... loaded(A, j, i) for the columns i in any order ...
    unload_row(A, j)

Dense: ``loaded`` is the entry, the others do nothing. CSR: ``load_row`` scatters the row into
the scratch ``A.row`` and ``unload_row`` clears it again, ``nnz(row)`` each; ``entry`` (one entry
of any row) searches the sorted row.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from nppro._core import kernels
from nppro._core._jit import by_storage, jit, jit_inline
from nppro._core.kernels import IntArray
from nppro._typing import FloatArray

Int64Array = NDArray[np.int64]  # positions: nnz may pass 2³¹


class Csr(NamedTuple):
    """``A`` by compressed rows, with a column index into the same values.

    Row ``j`` holds ``values[indptr[j]:indptr[j + 1]]`` at columns ``indices[...]``
    (ascending); its last slot is column ``n' − 1`` (``κ``), stored even when zero. Column
    ``i`` holds the positions ``cpos[cptr[i]:cptr[i + 1]]`` of its entries in ``values``, of
    rows ``crow[...]`` (ascending): positions, not copies, so a write of ``κ`` is seen by both.
    ``row`` (``n'``, zero between uses) is the scratch of :func:`load_row`: a solver owns its own.
    """

    indptr: Int64Array
    indices: Int64Array
    values: FloatArray
    cptr: Int64Array
    crow: Int64Array
    cpos: Int64Array
    row: FloatArray
    shape: tuple[int, int]


Matrix = FloatArray | Csr
Index = int | np.integer


def csr(A: FloatArray) -> Csr:
    """Return ``A`` (``m × n'``, dense) as a :class:`Csr`: its nonzeros plus every ``κ`` slot."""
    m, n1 = A.shape
    keep = A != 0.0
    keep[:, n1 - 1] = True
    rows, cols = np.nonzero(keep)  # row-major: rows ascending, columns ascending in each
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=m), out=indptr[1:])
    order = np.argsort(cols, kind="stable")  # by column, rows ascending in each
    cptr = np.zeros(n1 + 1, dtype=np.int64)
    np.cumsum(np.bincount(cols, minlength=n1), out=cptr[1:])
    return Csr(
        indptr=indptr,
        indices=cols.astype(np.int64),
        values=A[rows, cols].copy(),
        cptr=cptr,
        crow=rows[order].astype(np.int64),
        cpos=order.astype(np.int64),
        row=np.zeros(n1, dtype=A.dtype),
        shape=(int(m), int(n1)),
    )


# ---------------------------------------------------------------- the accessors, dense
@jit_inline
def _row_begin_dense(A: FloatArray, j: Index) -> int:
    return 0


@jit_inline
def _row_end_dense(A: FloatArray, j: Index, ncols: Index) -> int:
    return int(ncols)


@jit_inline
def _row_col_dense(A: FloatArray, j: Index, p: Index) -> int:
    return int(p)


@jit_inline
def _row_val_dense(A: FloatArray, j: Index, p: Index) -> float:
    return A[j, p]  # type: ignore[no-any-return]


@jit_inline
def _col_begin_dense(A: FloatArray, i: Index) -> int:
    return 0


@jit_inline
def _col_end_dense(A: FloatArray, i: Index) -> int:
    return int(A.shape[0])


@jit_inline
def _col_row_dense(A: FloatArray, i: Index, p: Index) -> int:
    return int(p)


@jit_inline
def _col_val_dense(A: FloatArray, i: Index, p: Index) -> float:
    return A[p, i]  # type: ignore[no-any-return]


@jit_inline
def _entry_dense(A: FloatArray, j: Index, i: Index) -> float:
    return A[j, i]  # type: ignore[no-any-return]


@jit_inline
def _load_row_dense(A: FloatArray, j: Index) -> None:
    pass


@jit_inline
def _loaded_dense(A: FloatArray, j: Index, i: Index) -> float:
    return A[j, i]  # type: ignore[no-any-return]


@jit_inline
def _unload_row_dense(A: FloatArray, j: Index) -> None:
    pass


@jit_inline
def _kappa_dense(A: FloatArray, j: Index) -> float:
    return A[j, A.shape[1] - 1]  # type: ignore[no-any-return]


@jit_inline
def _set_kappa_dense(A: FloatArray, j: Index, value: float) -> None:
    A[j, A.shape[1] - 1] = value


@jit_inline
def _mul_dense(A: FloatArray, x: FloatArray, ncols: int, out: FloatArray) -> None:
    kernels.gemv(A, x, ncols, out)


@jit_inline
def _mul_t_add_dense(A: FloatArray, y: FloatArray, ncols: int, out: FloatArray) -> None:
    kernels.gemv_t_add(A, y, ncols, out)


# ------------------------------------------------------------------ the accessors, CSR
# Inlined accessors hold no loop: numba's IR checks reject a loop inlined into a large caller,
# so the searches and the products are compiled functions of their own, called from here with
# int64 indices (callers pass int32 and int64: one compiled copy, not two).


@jit
def _csr_row_end(A: Csr, j: Index, ncols: Index) -> int:
    """End of row ``j`` among the columns below ``ncols`` (ascending: drop the tail)."""
    begin = A.indptr[j]
    end = A.indptr[j + 1]
    while end > begin and A.indices[end - 1] >= ncols:
        end -= 1
    return int(end)


@jit
def _csr_entry(A: Csr, j: Index, i: Index) -> float:
    """``A[j, i]``: binary search for column ``i`` in row ``j``."""
    lo = A.indptr[j]
    hi = A.indptr[j + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        if A.indices[mid] < i:
            lo = mid + 1
        else:
            hi = mid
    out = A.values.dtype.type(0)  # the dtype of A, as the dense entry
    if lo < A.indptr[j + 1] and A.indices[lo] == i:
        out = A.values[lo]
    return out  # type: ignore[return-value]


@jit
def _csr_load(A: Csr, j: Index) -> None:
    """Write row ``j`` into the scratch ``A.row``."""
    for p in range(A.indptr[j], A.indptr[j + 1]):
        A.row[A.indices[p]] = A.values[p]


@jit
def _csr_unload(A: Csr, j: Index) -> None:
    """Zero the entries of row ``j`` in ``A.row`` again."""
    for p in range(A.indptr[j], A.indptr[j + 1]):
        A.row[A.indices[p]] = 0.0


@jit
def _csr_mul(A: Csr, x: FloatArray, ncols: Index, out: FloatArray) -> None:
    """``out[j] = Σ_{i<ncols} A[j, i] x[i]`` for every row, columns ascending."""
    for j in range(A.shape[0]):
        s = 0.0
        for p in range(A.indptr[j], _csr_row_end(A, j, ncols)):
            s += A.values[p] * x[A.indices[p]]
        out[j] = s


@jit
def _csr_mul_t_add(A: Csr, y: FloatArray, ncols: Index, out: FloatArray) -> None:
    """``out[i] += Σ_j A[j, i] y[j]`` for ``i < ncols``, rows ascending, ``y[j] = 0`` skipped."""
    for j in range(A.shape[0]):
        yj = y[j]
        if yj != 0.0:
            for p in range(A.indptr[j], _csr_row_end(A, j, ncols)):
                out[A.indices[p]] += A.values[p] * yj


@jit_inline
def _row_begin_csr(A: Csr, j: Index) -> int:
    return int(A.indptr[j])


@jit_inline
def _row_end_csr(A: Csr, j: Index, ncols: Index) -> int:
    return _csr_row_end(A, np.int64(j), np.int64(ncols))


@jit_inline
def _row_col_csr(A: Csr, j: Index, p: Index) -> int:
    return int(A.indices[p])


@jit_inline
def _row_val_csr(A: Csr, j: Index, p: Index) -> float:
    return A.values[p]  # type: ignore[no-any-return]


@jit_inline
def _col_begin_csr(A: Csr, i: Index) -> int:
    return int(A.cptr[i])


@jit_inline
def _col_end_csr(A: Csr, i: Index) -> int:
    return int(A.cptr[i + 1])


@jit_inline
def _col_row_csr(A: Csr, i: Index, p: Index) -> int:
    return int(A.crow[p])


@jit_inline
def _col_val_csr(A: Csr, i: Index, p: Index) -> float:
    return A.values[A.cpos[p]]  # type: ignore[no-any-return]


@jit_inline
def _entry_csr(A: Csr, j: Index, i: Index) -> float:
    return _csr_entry(A, np.int64(j), np.int64(i))


@jit_inline
def _load_row_csr(A: Csr, j: Index) -> None:
    _csr_load(A, np.int64(j))


@jit_inline
def _loaded_csr(A: Csr, j: Index, i: Index) -> float:
    return A.row[i]  # type: ignore[no-any-return]


@jit_inline
def _unload_row_csr(A: Csr, j: Index) -> None:
    _csr_unload(A, np.int64(j))


@jit_inline
def _kappa_csr(A: Csr, j: Index) -> float:
    return A.values[A.indptr[j + 1] - 1]  # type: ignore[return-value]


@jit_inline
def _set_kappa_csr(A: Csr, j: Index, value: float) -> None:
    A.values[A.indptr[j + 1] - 1] = value


@jit_inline
def _mul_csr(A: Csr, x: FloatArray, ncols: int, out: FloatArray) -> None:
    _csr_mul(A, x, np.int64(ncols), out)


@jit_inline
def _mul_t_add_csr(A: Csr, y: FloatArray, ncols: int, out: FloatArray) -> None:
    _csr_mul_t_add(A, y, np.int64(ncols), out)


# ------------------------------------------------------------------------- the accessors
@by_storage(_row_begin_dense, _row_begin_csr)
def row_begin(A: Matrix, j: Index) -> int:
    """First position of row ``j``."""
    if isinstance(A, Csr):
        return _row_begin_csr(A, j)
    return _row_begin_dense(A, j)


@by_storage(_row_end_dense, _row_end_csr)
def row_end(A: Matrix, j: Index, ncols: Index) -> int:
    """End of row ``j`` among the columns below ``ncols``."""
    if isinstance(A, Csr):
        return _row_end_csr(A, j, ncols)
    return _row_end_dense(A, j, ncols)


@by_storage(_row_col_dense, _row_col_csr)
def row_col(A: Matrix, j: Index, p: Index) -> int:
    """Column of position ``p`` of row ``j``."""
    if isinstance(A, Csr):
        return _row_col_csr(A, j, p)
    return _row_col_dense(A, j, p)


@by_storage(_row_val_dense, _row_val_csr)
def row_val(A: Matrix, j: Index, p: Index) -> float:
    """Entry at position ``p`` of row ``j``."""
    if isinstance(A, Csr):
        return _row_val_csr(A, j, p)
    return _row_val_dense(A, j, p)


@by_storage(_col_begin_dense, _col_begin_csr)
def col_begin(A: Matrix, i: Index) -> int:
    """First position of column ``i``."""
    if isinstance(A, Csr):
        return _col_begin_csr(A, i)
    return _col_begin_dense(A, i)


@by_storage(_col_end_dense, _col_end_csr)
def col_end(A: Matrix, i: Index) -> int:
    """End of column ``i``."""
    if isinstance(A, Csr):
        return _col_end_csr(A, i)
    return _col_end_dense(A, i)


@by_storage(_col_row_dense, _col_row_csr)
def col_row(A: Matrix, i: Index, p: Index) -> int:
    """Row of position ``p`` of column ``i``."""
    if isinstance(A, Csr):
        return _col_row_csr(A, i, p)
    return _col_row_dense(A, i, p)


@by_storage(_col_val_dense, _col_val_csr)
def col_val(A: Matrix, i: Index, p: Index) -> float:
    """Entry at position ``p`` of column ``i``."""
    if isinstance(A, Csr):
        return _col_val_csr(A, i, p)
    return _col_val_dense(A, i, p)


@by_storage(_entry_dense, _entry_csr)
def entry(A: Matrix, j: Index, i: Index) -> float:
    """``A[j, i]``."""
    if isinstance(A, Csr):
        return _entry_csr(A, j, i)
    return _entry_dense(A, j, i)


@by_storage(_load_row_dense, _load_row_csr)
def load_row(A: Matrix, j: Index) -> None:
    """Make row ``j`` readable by :func:`loaded` (until :func:`unload_row`)."""
    if isinstance(A, Csr):
        _load_row_csr(A, j)
    else:
        _load_row_dense(A, j)


@by_storage(_loaded_dense, _loaded_csr)
def loaded(A: Matrix, j: Index, i: Index) -> float:
    """``A[j, i]`` of the loaded row ``j``."""
    if isinstance(A, Csr):
        return _loaded_csr(A, j, i)
    return _loaded_dense(A, j, i)


@by_storage(_unload_row_dense, _unload_row_csr)
def unload_row(A: Matrix, j: Index) -> None:
    """End the reads of row ``j`` started by :func:`load_row`."""
    if isinstance(A, Csr):
        _unload_row_csr(A, j)
    else:
        _unload_row_dense(A, j)


@by_storage(_kappa_dense, _kappa_csr)
def kappa(A: Matrix, j: Index) -> float:
    """Entry of row ``j`` in ``κ``'s column (the last)."""
    if isinstance(A, Csr):
        return _kappa_csr(A, j)
    return _kappa_dense(A, j)


@by_storage(_set_kappa_dense, _set_kappa_csr)
def set_kappa(A: Matrix, j: Index, value: float) -> None:
    """Set the entry of row ``j`` in ``κ``'s column."""
    if isinstance(A, Csr):
        _set_kappa_csr(A, j, value)
    else:
        _set_kappa_dense(A, j, value)


@by_storage(_mul_dense, _mul_csr)
def mul(A: Matrix, x: FloatArray, ncols: int, out: FloatArray) -> None:
    """``out[j] = Σ_{i<ncols} A[j, i] x[i]`` for every row."""
    if isinstance(A, Csr):
        _mul_csr(A, x, ncols, out)
    else:
        _mul_dense(A, x, ncols, out)


@by_storage(_mul_t_add_dense, _mul_t_add_csr)
def mul_t_add(A: Matrix, y: FloatArray, ncols: int, out: FloatArray) -> None:
    """``out[i] += Σ_j A[j, i] y[j]`` for ``i < ncols``, rows with ``y[j] = 0`` skipped."""
    if isinstance(A, Csr):
        _mul_t_add_csr(A, y, ncols, out)
    else:
        _mul_t_add_dense(A, y, ncols, out)


# ----------------------------------------------------------------------------- the kernels
# Each keeps the summation order and the starting value of the loop it replaced.


@jit
def row_dot(A: Matrix, j: Index, x: FloatArray, ncols: int) -> float:
    """Return ``Σ_{i<ncols} A[j, i] x[i]``."""
    s = 0.0
    for p in range(row_begin(A, j), row_end(A, j, ncols)):
        s += row_val(A, j, p) * x[row_col(A, j, p)]
    return s


@jit
def row_dot_abs0(A: Matrix, j: Index, x: FloatArray, ncols: int) -> tuple[float, float]:
    """Return ``(s, size)`` as :func:`row_dot_abs` with ``size`` starting at the literal ``0.0``.

    A separate function and not ``size0 = 0.0``: the literal is float64 whatever the dtype of
    ``A`` (the accumulation of the loop this replaces), while the ``size0`` of ``row_dot_abs``
    is the size of a bound, of the dtype of ``A``; one function with both would have two
    specializations per dtype (``tests/test_compile.py``).
    """
    s = 0.0
    size = 0.0
    for p in range(row_begin(A, j), row_end(A, j, ncols)):
        t = row_val(A, j, p) * x[row_col(A, j, p)]
        s += t
        size += abs(t)
    return s, size


@jit
def row_dot_abs(
    A: Matrix, j: Index, x: FloatArray, ncols: int, size0: float
) -> tuple[float, float]:
    """Return ``(s, size)``: ``s = Σ_{i<ncols} A[j, i] x[i]``, ``size = size0 + Σ|A[j, i] x[i]|``.

    ``size0`` is the starting value of the sum of magnitudes (the size of a bound that the
    caller subtracts from ``s``); the terms are added to it in order.
    """
    s = 0.0
    size = size0
    for p in range(row_begin(A, j), row_end(A, j, ncols)):
        t = row_val(A, j, p) * x[row_col(A, j, p)]
        s += t
        size += abs(t)
    return s, size


@jit
def row_norm1(A: Matrix, j: Index, ncols: int) -> float:
    """``Σ_{i<ncols} |A[j, i]|``."""
    s = 0.0
    for p in range(row_begin(A, j), row_end(A, j, ncols)):
        s += abs(row_val(A, j, p))
    return s


@jit
def row_dot_gather_abs(
    A: Matrix, j: Index, perm: IntArray, v: FloatArray, nF: int
) -> tuple[float, float]:
    """Return ``(s, sabs)`` over the free set: ``s = Σ_{r<nF} A[j, perm[r]] v[r]``, ``sabs = Σ|·|``.

    ``v`` is indexed by factor position (``w.d``); ``perm`` maps position to variable.
    """
    s = 0.0
    sabs = 0.0
    load_row(A, j)
    for r in range(nF):
        t = loaded(A, j, perm[r]) * v[r]
        s += t
        sabs += abs(t)
    unload_row(A, j)
    return s, sabs


@jit
def row_gather(A: Matrix, j: Index, perm: IntArray, nF: int, out: FloatArray) -> None:
    """``out[r] = A[j, perm[r]]`` for ``r < nF``: the row of ``A`` on the free set."""
    load_row(A, j)
    for r in range(nF):
        out[r] = loaded(A, j, perm[r])
    unload_row(A, j)


@jit
def row_dot_gather(A: Matrix, j: Index, perm: IntArray, v: FloatArray, nF: int) -> float:
    """``Σ_{r<nF} A[j, perm[r]] v[r]``: a row of ``A`` on the free set times ``v`` (by position)."""
    s = 0.0
    load_row(A, j)
    for r in range(nF):
        s += loaded(A, j, perm[r]) * v[r]
    unload_row(A, j)
    return s


@jit
def row_gather_axpy(
    A: Matrix, j: Index, perm: IntArray, alpha: float, out: FloatArray, nF: int
) -> None:
    """``out[r] += A[j, perm[r]]·alpha`` for ``r < nF`` (``out`` by factor position)."""
    load_row(A, j)
    for r in range(nF):
        out[r] += loaded(A, j, perm[r]) * alpha
    unload_row(A, j)


@jit
def column(A: Matrix, i: Index, out: FloatArray) -> None:
    """``out[j] = A[j, i]`` for every row: column ``i`` of ``A``."""
    out[: A.shape[0]] = 0.0
    for p in range(col_begin(A, i), col_end(A, i)):
        out[col_row(A, i, p)] = col_val(A, i, p)


@jit
def column_abs_dot(A: Matrix, i: Index, rows: IntArray, v: FloatArray, count: int) -> float:
    """``Σ_{q<count} |A[rows[q], i]·v[q]|``: column ``i`` on the listed rows, absolute."""
    s = 0.0
    for q in range(count):
        s += abs(entry(A, rows[q], i) * v[q])
    return s


@jit
def max_abs(A: Matrix) -> float:
    """``max |A[j, i]|`` over every entry (0 for an empty ``A``)."""
    out = 0.0
    for j in range(A.shape[0]):
        for p in range(row_begin(A, j), row_end(A, j, A.shape[1])):
            a = abs(row_val(A, j, p))
            if a > out:
                out = a
    return out
