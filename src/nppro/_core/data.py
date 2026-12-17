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

from nppro._core._jit import jit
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
