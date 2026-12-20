"""Data access: products of one row of ``A`` with a vector (ROADMAP §11.1 item 3, §12.2).

These kernels are the second half of the data-access layer (the first is ``kernels.gemv`` and
``gemv_t_add``, which work on whole rows): they read **one row** of ``A`` and sum its terms in a
fixed order, ``i`` ascending, so that a sparse storage can replace them with a loop over the
nonzeros of the row and a dense one and a sparse one agree wherever the zeros are skipped.
Each returns the sum ``s`` and, where the caller needs the rounding bound of that sum, the sum
of the absolute terms.

The summation order and the starting value are those of the loops they replace, so results are
bitwise unchanged.
"""

from __future__ import annotations

import numpy as np

from nppro._core import kernels
from nppro._core._jit import jit, jit_inline
from nppro._core.kernels import IntArray
from nppro._typing import FloatArray


@jit
def row_dot(A: FloatArray, j: int | np.integer, x: FloatArray, ncols: int) -> float:
    """Return ``Σ_{i<ncols} A[j, i] x[i]``."""
    s = 0.0
    for i in range(ncols):
        s += A[j, i] * x[i]
    return s


@jit
def row_dot_abs0(
    A: FloatArray, j: int | np.integer, x: FloatArray, ncols: int
) -> tuple[float, float]:
    """Return ``(s, size)`` as :func:`row_dot_abs` with ``size`` starting at the literal ``0.0``.

    A separate function and not ``size0 = 0.0``: the literal is float64 whatever the dtype of
    ``A`` (the accumulation of the loop this replaces), while the ``size0`` of ``row_dot_abs``
    is the size of a bound, of the dtype of ``A``; one function with both would have two
    specializations per dtype (``tests/test_compile.py``).
    """
    s = 0.0
    size = 0.0
    for i in range(ncols):
        t = A[j, i] * x[i]
        s += t
        size += abs(t)
    return s, size


@jit
def row_dot_abs(
    A: FloatArray, j: int | np.integer, x: FloatArray, ncols: int, size0: float
) -> tuple[float, float]:
    """Return ``(s, size)``: ``s = Σ_{i<ncols} A[j, i] x[i]``, ``size = size0 + Σ|A[j, i] x[i]|``.

    ``size0`` is the starting value of the sum of magnitudes (the size of a bound that the
    caller subtracts from ``s``); the terms are added to it in order.
    """
    s = 0.0
    size = size0
    for i in range(ncols):
        t = A[j, i] * x[i]
        s += t
        size += abs(t)
    return s, size


@jit
def row_dot_gather_abs(
    A: FloatArray, j: int | np.integer, perm: IntArray, v: FloatArray, nF: int
) -> tuple[float, float]:
    """Return ``(s, sabs)`` over the free set: ``s = Σ_{r<nF} A[j, perm[r]] v[r]``, ``sabs = Σ|·|``.

    ``v`` is indexed by factor position (``w.d``); ``perm`` maps position to variable.
    """
    s = 0.0
    sabs = 0.0
    for r in range(nF):
        t = A[j, perm[r]] * v[r]
        s += t
        sabs += abs(t)
    return s, sabs


@jit
def row_gather(
    A: FloatArray, j: int | np.integer, perm: IntArray, nF: int, out: FloatArray
) -> None:
    """``out[r] = A[j, perm[r]]`` for ``r < nF``: the row of ``A`` on the free set."""
    for r in range(nF):
        out[r] = A[j, perm[r]]


@jit
def row_dot_gather(
    A: FloatArray, j: int | np.integer, perm: IntArray, v: FloatArray, nF: int
) -> float:
    """``Σ_{r<nF} A[j, perm[r]] v[r]``: a row of ``A`` on the free set times ``v`` (by position)."""
    s = 0.0
    for r in range(nF):
        s += A[j, perm[r]] * v[r]
    return s


@jit
def column(A: FloatArray, i: int | np.integer, out: FloatArray) -> None:
    """``out[j] = A[j, i]`` for every row: column ``i`` of ``A`` (a column of a CSC storage)."""
    for j in range(A.shape[0]):
        out[j] = A[j, i]


@jit
def column_abs_dot(
    A: FloatArray, i: int | np.integer, rows: IntArray, v: FloatArray, count: int
) -> float:
    """``Σ_{q<count} |A[rows[q], i]·v[q]|``: column ``i`` on the listed rows, absolute."""
    s = 0.0
    for q in range(count):
        s += abs(A[rows[q], i] * v[q])
    return s


@jit
def row_gather_axpy(
    A: FloatArray, j: int | np.integer, perm: IntArray, alpha: float, out: FloatArray, nF: int
) -> None:
    """``out[r] += A[j, perm[r]]·alpha`` for ``r < nF`` (``out`` by factor position)."""
    for r in range(nF):
        out[r] += A[j, perm[r]] * alpha


@jit
def row_norm1(A: FloatArray, j: int | np.integer, ncols: int) -> float:
    """``Σ_{i<ncols} |A[j, i]|``."""
    s = 0.0
    for i in range(ncols):
        s += abs(A[j, i])
    return s


# ------------------------------------------------------------------------- the whole matrix
@jit_inline
def mul(A: FloatArray, x: FloatArray, ncols: int, out: FloatArray) -> None:
    """``out[j] = Σ_{i<ncols} A[j, i] x[i]`` for every row (``kernels.gemv``)."""
    kernels.gemv(A, x, ncols, out)


@jit_inline
def mul_t_add(A: FloatArray, y: FloatArray, ncols: int, out: FloatArray) -> None:
    """``out[i] += Σ_j A[j, i] y[j]`` for ``i < ncols``, rows with ``y[j] = 0`` skipped."""
    kernels.gemv_t_add(A, y, ncols, out)


@jit
def max_abs(A: FloatArray) -> float:
    """``max |A[j, i]|`` over every entry (0 for an empty ``A``), rows in order."""
    out = 0.0
    for j in range(A.shape[0]):
        for i in range(A.shape[1]):
            a = abs(A[j, i])
            if a > out:
                out = a
    return out


# ------------------------------------------------------------ entries of a row, a column, one
# A loop over the entries of row ``j`` with column below ``ncols``,
#
#     for p in range(data.row_begin(A, j), data.row_end(A, j, ncols)):
#         i = data.row_col(A, j, p)
#         a = data.row_val(A, j, p)
#
# visits the columns in ascending order. Dense: ``p`` is the column, every entry is visited, and
# the inlined loop is the loop it replaces. A sparse storage visits its stored entries only, in
# the same order, so every sum keeps its order (a skipped zero term changes no sum). A column
# is walked the same way (``col_*``: rows ascending). These are inlined: they exist for
# structure and compile no code of their own.


@jit_inline
def row_begin(A: FloatArray, j: int | np.integer) -> int:
    """First position of row ``j``."""
    return 0


@jit_inline
def row_end(A: FloatArray, j: int | np.integer, ncols: int | np.integer) -> int:
    """End of row ``j`` among the columns below ``ncols``."""
    return int(ncols)


@jit_inline
def row_col(A: FloatArray, j: int | np.integer, p: int | np.integer) -> int:
    """Column of position ``p`` of row ``j``."""
    return int(p)


@jit_inline
def row_val(A: FloatArray, j: int | np.integer, p: int | np.integer) -> float:
    """Entry at position ``p`` of row ``j``."""
    return A[j, p]  # type: ignore[no-any-return]


@jit_inline
def col_begin(A: FloatArray, i: int | np.integer) -> int:
    """First position of column ``i``."""
    return 0


@jit_inline
def col_end(A: FloatArray, i: int | np.integer) -> int:
    """End of column ``i`` (every row)."""
    return int(A.shape[0])


@jit_inline
def col_row(A: FloatArray, i: int | np.integer, p: int | np.integer) -> int:
    """Row of position ``p`` of column ``i``."""
    return int(p)


@jit_inline
def col_val(A: FloatArray, i: int | np.integer, p: int | np.integer) -> float:
    """Entry at position ``p`` of column ``i``."""
    return A[p, i]  # type: ignore[no-any-return]


@jit_inline
def entry(A: FloatArray, j: int | np.integer, i: int | np.integer) -> float:
    """``A[j, i]`` (a sparse storage searches row ``j``)."""
    return A[j, i]  # type: ignore[no-any-return]


@jit_inline
def kappa(A: FloatArray, j: int | np.integer) -> float:
    """Entry of row ``j`` in the last column, Phase I's ``κ`` (a slot of every row)."""
    return A[j, A.shape[1] - 1]  # type: ignore[no-any-return]


@jit_inline
def set_kappa(A: FloatArray, j: int | np.integer, value: float) -> None:
    """Set the entry of row ``j`` in ``κ``'s column."""
    A[j, A.shape[1] - 1] = value
