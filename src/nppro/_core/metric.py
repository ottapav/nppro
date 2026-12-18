"""Metric access: every read of ``H`` by the core (ROADMAP §11.1, §12.2).

The core sees the quadratic term only through these functions, as it sees ``A`` through
:mod:`nppro._core.data` and the row kernels: the products with a vector, one entry, one row
summed against a vector (plain, gathered through ``perm``, or in absolute values), one column
added to a vector, and the dyadic factor ``UᵀDU`` of ``H[F,F] + ρI``. ``rows(H)`` is the
number of rows the metric has: ``0`` is the identity metric of a linear program, where every
function here reads nothing.

``H`` is dense and symmetric here. Another storage of the same metric (a factor ``C`` with
``H = CᵀC`` for least squares, a sparse ``H``) replaces these bodies and nothing else. Each
function keeps the summation order and the starting value of the loop it replaced, so results
are bitwise unchanged; where a caller had a running sum, the function takes it as ``s0``. The
accessors are inlined into their callers: they exist for structure, cost nothing, and compile
no specialization of their own for each index type or read-only ``H``.
"""

from __future__ import annotations

import numpy as np

from nppro._core import kernels as k
from nppro._core._jit import jit, jit_inline
from nppro._core.kernels import IntArray
from nppro._typing import FloatArray


@jit_inline
def rows(H: FloatArray) -> int:
    """Return the number of rows of the metric (``0``: the identity metric, no ``H``)."""
    return int(H.shape[0])


@jit_inline
def entry(H: FloatArray, i: int | np.integer, j: int | np.integer) -> float:
    """``H[i, j]`` (``i, j < rows(H)``)."""
    return H[i, j]  # type: ignore[no-any-return]  # in the dtype of H, as the reads it replaced


@jit_inline
def mul(H: FloatArray, x: FloatArray, out: FloatArray) -> None:
    """``out[i] = Σ_{j<nh} H[i, j] x[j]`` for ``i < nh`` (``kernels.gemv``)."""
    k.gemv(H, x, H.shape[0], out)


@jit_inline
def mul_add(H: FloatArray, x: FloatArray, out: FloatArray) -> None:
    """``out += H x``, as ``out[i] += Σ_j H[j, i] x[j]`` with the terms ``x[j] = 0`` skipped.

    ``kernels.gemv_t_add``: row by row of the symmetric ``H``, ``j`` ascending.
    """
    k.gemv_t_add(H, x, H.shape[0], out)


@jit_inline
def row_dot(H: FloatArray, i: int | np.integer, x: FloatArray, s0: float) -> float:
    """``s0 + Σ_{j<nh} H[i, j] x[j]``, ``j`` ascending."""
    s = s0
    for j in range(H.shape[0]):
        s += H[i, j] * x[j]
    return s


@jit_inline
def row_gather_dot(
    H: FloatArray, i: int | np.integer, perm: IntArray, v: FloatArray, count: int, s0: float
) -> float:
    """``s0 + Σ_{t<count} H[i, perm[t]] v[t]``, ``t`` ascending."""
    s = s0
    for t in range(count):
        s += H[i, perm[t]] * v[t]
    return s


@jit_inline
def row_abs_dot(H: FloatArray, i: int | np.integer, x: FloatArray, s0: float) -> float:
    """``s0 + Σ_{j<nh} |H[i, j] x[j]|``, ``j`` ascending (a rounding bound)."""
    s = s0
    for j in range(H.shape[0]):
        s += abs(H[i, j] * x[j])
    return s


@jit_inline
def row_norm1(H: FloatArray, i: int | np.integer, s0: float) -> float:
    """``s0 + Σ_{j<nh} |H[i, j]|``, ``j`` ascending."""
    s = s0
    for j in range(H.shape[0]):
        s += abs(H[i, j])
    return s


@jit_inline
def column_axpy(H: FloatArray, j: int | np.integer, alpha: float, y: FloatArray) -> None:
    """``y[i] += alpha·H[i, j]`` for ``i < nh``."""
    for i in range(H.shape[0]):
        y[i] += alpha * H[i, j]


# --------------------------------------------------------------------------- UᵀDU of H[F,F]
CHOL_BLOCK = 8  # rows of the pivot block of ldl_inplace


@jit
def ldl_inplace(H: FloatArray, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
    """Write the dyadic factor ``U, D`` of ``H[F,F] + rho I`` into ``W[:nF,:nF]``.

    ``F = perm[:nF]``; ``U`` is unit upper triangular, its diagonal holds ``D``. Returns
    ``0`` on success or ``i + 1`` if the pivot ``d_i`` is not positive relative to its
    diagonal entry (matrix not positive definite to working precision).

    Right-looking and blocked: ``CHOL_BLOCK`` pivot rows are factored, then their
    rank-``CHOL_BLOCK`` update ``a_kj −= Σ_q (d_q u_qk) u_qj`` is applied to the trailing
    triangle in one pass, so the trailing rows are read once per block instead of once per
    pivot. No square roots: the pivot is ``d_i`` itself.
    """
    eps = k.machine_eps(W)
    for i in range(nF):
        pi = perm[i]
        for j in range(i, nF):
            W[i, j] = H[pi, perm[j]]
        W[i, i] += rho
        for j in range(i):
            W[i, j] = 0.0
    b = CHOL_BLOCK
    i0 = 0
    while i0 < nF:
        i1 = min(i0 + b, nF)
        # factor the pivot rows i0..i1-1 (their updates from rows < i0 are applied already)
        for i in range(i0, i1):
            rowi = W[i, i:nF]
            for q in range(i0, i):  # updates from the earlier pivot rows of this block
                a = W[q, i] * W[q, q]
                rowq = W[q, i:nF]
                for j in range(rowi.shape[0]):
                    rowi[j] -= a * rowq[j]
            d0 = H[perm[i], perm[i]] + rho
            piv = W[i, i]
            if not (d0 > 0.0 and piv > eps * d0):
                return i + 1
            inv = 1.0 / piv
            right = W[i, i + 1 : nF]
            for j in range(right.shape[0]):
                right[j] *= inv
        # rank-(i1 - i0) update of the trailing rows i1..nF-1
        nb = i1 - i0
        for kk in range(i1, nF):
            rowk = W[kk, kk:nF]
            if nb == CHOL_BLOCK:
                a0 = W[i0, kk] * W[i0, i0]
                a1 = W[i0 + 1, kk] * W[i0 + 1, i0 + 1]
                a2 = W[i0 + 2, kk] * W[i0 + 2, i0 + 2]
                a3 = W[i0 + 3, kk] * W[i0 + 3, i0 + 3]
                a4 = W[i0 + 4, kk] * W[i0 + 4, i0 + 4]
                a5 = W[i0 + 5, kk] * W[i0 + 5, i0 + 5]
                a6 = W[i0 + 6, kk] * W[i0 + 6, i0 + 6]
                a7 = W[i0 + 7, kk] * W[i0 + 7, i0 + 7]
                r0 = W[i0, kk:nF]
                r1 = W[i0 + 1, kk:nF]
                r2 = W[i0 + 2, kk:nF]
                r3 = W[i0 + 3, kk:nF]
                r4 = W[i0 + 4, kk:nF]
                r5 = W[i0 + 5, kk:nF]
                r6 = W[i0 + 6, kk:nF]
                r7 = W[i0 + 7, kk:nF]
                for j in range(rowk.shape[0]):
                    rowk[j] -= (
                        a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j]
                        + a4 * r4[j] + a5 * r5[j] + a6 * r6[j] + a7 * r7[j]
                    )  # fmt: skip
            else:
                for q in range(i0, i1):
                    a = W[q, kk] * W[q, q]
                    rowq = W[q, kk:nF]
                    for j in range(rowk.shape[0]):
                        rowk[j] -= a * rowq[j]
        i0 = i1
    return 0


@jit
def definiteness(
    H: FloatArray, perm: IntArray, shift_strict: float, shift: float, W: FloatArray
) -> int:
    """Classify ``H`` by two factorization attempts on the scratch ``W`` (``perm`` set to identity).

    Returns ``0`` if ``H + shift_strict·I`` factors, else ``1`` if ``H + shift·I`` factors,
    else ``2``.
    """
    n = H.shape[0]
    for i in range(n):
        perm[i] = i
    if ldl_inplace(H, perm, n, shift_strict, W) == 0:
        return 0
    if ldl_inplace(H, perm, n, shift, W) == 0:
        return 1
    return 2
