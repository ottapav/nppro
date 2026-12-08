"""In-place numba kernels for the face factor (ROADMAP §4.4, §7.3).

Every kernel works on views of the workspace, takes all sizes as arguments and
never allocates. ``W`` is row-major and every loop streams along rows.

Two triangular blocks share the same kernels:

* ``R`` is ``W[:nF, :nF]`` (upper triangular), and
* ``RS`` is a separate ``K × K`` upper-triangular array.

The right-hand block ``X`` of ``W`` starts at column ``W.shape[0]`` (= n').
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from nppro._core._jit import jit
from nppro._typing import FloatArray

IntArray = NDArray[np.int32]

_EPS64 = 2.220446049250313e-16
_EPS32 = 1.1920929e-07


@jit
def eps_of(a: FloatArray) -> float:
    """Machine epsilon of the dtype of array ``a`` (float32 or float64)."""
    if a.itemsize == 4:
        return _EPS32
    return _EPS64


@jit
def gamma(k: int, eps: float) -> float:
    """``γ_k = k·eps / (1 − k·eps)``: bound on the relative rounding error of ``k`` terms."""
    return k * eps / (1.0 - k * eps)


@jit
def diag_ratio(M: FloatArray, n: int) -> float:
    """Return ``max M_ii / min M_ii`` over the first ``n`` diagonal entries (1 for ``n = 0``).

    For a triangular factor this is a lower bound of its condition number.
    """
    if n == 0:
        return 1.0
    mx = M[0, 0]
    mn = M[0, 0]
    for i in range(1, n):
        d = M[i, i]
        if d > mx:
            mx = d
        if d < mn:
            mn = d
    return float(mx / mn)


@jit
def dep_tol2(RS: FloatArray, K: int, tau: float, eps: float) -> float:
    """Squared relative threshold below which a new/remaining row counts as dependent.

    ``max(tau², 16·eps·κ²)`` with ``κ = max RS_ii / min RS_ii``. The Schur
    complement squares the conditioning of the active rows, so a fixed ``tau``
    alone would let rounding noise pass for independence when the rows are
    nearly parallel.
    """
    t2 = tau * tau
    if K == 0:
        return t2
    kap = diag_ratio(RS, K)
    floor = 16.0 * eps * kap * kap
    return floor if floor > t2 else t2


# --------------------------------------------------------------------------- triangular solves
@jit
def trsv_upper(M: FloatArray, n: int, b: FloatArray) -> None:
    """Solve ``M[:n,:n] x = b`` in place (back substitution, row dot form)."""
    for i in range(n - 1, -1, -1):
        s = float(b[i])
        for j in range(i + 1, n):
            s -= M[i, j] * b[j]
        b[i] = s / M[i, i]


@jit
def trsv_upper_t(M: FloatArray, n: int, b: FloatArray) -> None:
    """Solve ``M[:n,:n]ᵀ x = b`` in place (forward substitution, row axpy form)."""
    for i in range(n):
        bi = b[i] / M[i, i]
        b[i] = bi
        row = M[i]
        for j in range(i + 1, n):
            b[j] -= row[j] * bi


# --------------------------------------------------------------------------- products with X
@jit
def gemv_xt(W: FloatArray, nF: int, K: int, w: FloatArray, out: FloatArray) -> None:
    """``out[:K] = Xᵀ w[:nF]``, with ``X = W[:nF, c0:c0+K]``."""
    c0 = W.shape[0]
    for q in range(K):
        out[q] = 0.0
    for r in range(nF):
        wr = w[r]
        row = W[r, c0 : c0 + K]
        for q in range(K):
            out[q] += row[q] * wr


@jit
def gemv_x(W: FloatArray, nF: int, K: int, lam: FloatArray, out: FloatArray) -> None:
    """``out[:nF] = X lam[:K]`` (four rows at a time, each sum in its own order)."""
    c0 = W.shape[0]
    r = 0
    while r + 3 < nF:
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for q in range(K):
            lq = lam[q]
            s0 += W[r, c0 + q] * lq
            s1 += W[r + 1, c0 + q] * lq
            s2 += W[r + 2, c0 + q] * lq
            s3 += W[r + 3, c0 + q] * lq
        out[r] = s0
        out[r + 1] = s1
        out[r + 2] = s2
        out[r + 3] = s3
        r += 4
    for r2 in range(r, nF):
        s = 0.0
        for q in range(K):
            s += W[r2, c0 + q] * lam[q]
        out[r2] = s


# --------------------------------------------------------------------------- Cholesky of H[F,F]
CHOL_BLOCK = 8  # rows of the pivot block of chol_inplace


@jit
def chol_inplace(H: FloatArray, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
    """Write the upper Cholesky factor of ``H[F,F] + rho I`` into ``W[:nF,:nF]``.

    ``F = perm[:nF]``. Returns ``0`` on success or ``i + 1`` if the pivot ``i`` is
    not positive relative to its diagonal entry (matrix not positive definite
    to working precision).

    Right-looking and blocked: ``CHOL_BLOCK`` pivot rows are factored, then their
    rank-``CHOL_BLOCK`` update is applied to the trailing triangle in one pass, so the
    trailing rows are read once per block instead of once per pivot. The arithmetic of
    each entry is that of the unblocked algorithm (the same products, the same pivot
    test); only the order of the subtractions changes.
    """
    eps = eps_of(W)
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
            rowi = W[i]
            for q in range(i0, i):  # updates from the earlier pivot rows of this block
                rowq = W[q]
                rqi = rowq[i]
                for j in range(i, nF):
                    rowi[j] -= rqi * rowq[j]
            d0 = H[perm[i], perm[i]] + rho
            piv = W[i, i]
            if not (d0 > 0.0 and piv > eps * d0):
                return i + 1
            rii = math.sqrt(piv)
            W[i, i] = rii
            inv = 1.0 / rii
            for j in range(i + 1, nF):
                rowi[j] *= inv
        # rank-(i1 - i0) update of the trailing rows i1..nF-1
        nb = i1 - i0
        for kk in range(i1, nF):
            rowk = W[kk]
            if nb == CHOL_BLOCK:
                r0 = W[i0]
                r1 = W[i0 + 1]
                r2 = W[i0 + 2]
                r3 = W[i0 + 3]
                r4 = W[i0 + 4]
                r5 = W[i0 + 5]
                r6 = W[i0 + 6]
                r7 = W[i0 + 7]
                a0 = r0[kk]
                a1 = r1[kk]
                a2 = r2[kk]
                a3 = r3[kk]
                a4 = r4[kk]
                a5 = r5[kk]
                a6 = r6[kk]
                a7 = r7[kk]
                for j in range(kk, nF):
                    rowk[j] -= (
                        a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j]
                        + a4 * r4[j] + a5 * r5[j] + a6 * r6[j] + a7 * r7[j]
                    )  # fmt: skip
            else:
                for q in range(i0, i1):
                    rowq = W[q]
                    a = rowq[kk]
                    for j in range(kk, nF):
                        rowk[j] -= a * rowq[j]
        i0 = i1
    return 0


# ----------------------------------------------------------- column deletion, Givens
@jit
def delete_col_triu(M: FloatArray, p: int, n: int) -> None:
    """Delete column ``p`` of the upper-triangular ``M[:n,:n]``, shifting columns left.

    The result has ``n - 1`` columns and sub-diagonal entries ``(r+1, r)`` for
    ``r = p .. n-2``; :func:`givens_sweep` removes them.
    """
    for i in range(n):
        j0 = p if p > i - 1 else i - 1
        for j in range(j0, n - 1):
            M[i, j] = M[i, j + 1]


@jit
def givens_sweep(
    M: FloatArray, p: int, rend: int, ncols: int, X: FloatArray, xc0: int, xc1: int
) -> None:
    """Restore triangular form after :func:`delete_col_triu`.

    For ``r = p .. rend-1`` rotate rows ``r, r+1`` of ``M`` (columns ``r..ncols-1``)
    to zero ``M[r+1, r]`` and apply the same rotation to columns ``xc0..xc1-1`` of
    ``X``. ``X`` may be ``M`` itself (the right-hand block of ``W``) or a dummy
    with an empty column range.
    """
    for r in range(p, rend):
        a = M[r, r]
        b = M[r + 1, r]
        h = math.hypot(a, b)
        if h == 0.0:
            continue
        c = a / h
        s = b / h
        top = M[r]
        bot = M[r + 1]
        for j in range(r, ncols):
            t = c * top[j] + s * bot[j]
            bot[j] = c * bot[j] - s * top[j]
            top[j] = t
        bot[r] = 0.0
        xtop = X[r]
        xbot = X[r + 1]
        for j in range(xc0, xc1):
            t = c * xtop[j] + s * xbot[j]
            xbot[j] = c * xbot[j] - s * xtop[j]
            xtop[j] = t


# --------------------------------------------------------------------------- rank-one up/downdate
@jit
def chud(RS: FloatArray, K: int, v: FloatArray) -> None:
    """Rank-one update: ``RS ← chol(RSᵀRS + v vᵀ)``. ``v[:K]`` is destroyed."""
    for i in range(K):
        a = RS[i, i]
        b = v[i]
        h = math.hypot(a, b)
        c = a / h
        s = b / h
        RS[i, i] = h
        row = RS[i]
        for j in range(i + 1, K):
            t = c * row[j] + s * v[j]
            v[j] = c * v[j] - s * row[j]
            row[j] = t


@jit
def chdd(RS: FloatArray, K: int, x: FloatArray, c: FloatArray, s: FloatArray, tau2: float) -> int:
    """Rank-one downdate: ``RS ← chol(RSᵀRS − x xᵀ)`` (LINPACK ``dchdd`` scheme).

    ``x[:K]`` is read only; ``c`` and ``s`` are scratch vectors of length ``K``.
    Returns ``0`` on success. Returns ``1`` and leaves ``RS`` unchanged if the
    result would be singular to working precision (``1 − ‖RS⁻ᵀx‖² ≤ tau2``).
    """
    for i in range(K):
        s[i] = x[i]
    for i in range(K):  # s = RS⁻ᵀ x
        si = s[i] / RS[i, i]
        s[i] = si
        for j in range(i + 1, K):
            s[j] -= RS[i, j] * si
    nrm2 = 0.0
    for i in range(K):
        nrm2 += s[i] * s[i]
    alpha2 = 1.0 - nrm2
    if not (alpha2 > tau2):
        return 1
    alpha = math.sqrt(alpha2)
    for i in range(K - 1, -1, -1):
        scale = alpha + abs(s[i])
        a = alpha / scale
        b = s[i] / scale
        nn = math.sqrt(a * a + b * b)
        c[i] = a / nn
        s[i] = b / nn
        alpha = scale * nn
    for j in range(K):
        xx = 0.0
        for i in range(j, -1, -1):
            t = c[i] * xx + s[i] * RS[i, j]
            RS[i, j] = c[i] * RS[i, j] - s[i] * xx
            xx = t
    return 0


@jit
def max_abs(M: FloatArray) -> float:
    """Return ``max |M_ij|`` (0 for an empty matrix)."""
    r = 0.0
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a = abs(M[i, j])
            if a > r:
                r = a
    return r


@jit
def definiteness(
    H: FloatArray, perm: IntArray, shift_strict: float, shift: float, W: FloatArray
) -> int:
    """Classify ``H`` by two Cholesky attempts on the scratch ``W`` (``perm`` set to identity).

    Returns ``0`` if ``H + shift_strict·I`` factors, else ``1`` if ``H + shift·I`` factors,
    else ``2``.
    """
    n = H.shape[0]
    for i in range(n):
        perm[i] = i
    if chol_inplace(H, perm, n, shift_strict, W) == 0:
        return 0
    if chol_inplace(H, perm, n, shift, W) == 0:
        return 1
    return 2


@jit
def scale_into(
    M: FloatArray, left: FloatArray, right: FloatArray, c: float, out: FloatArray
) -> None:
    """``out[i, j] = c·left[i]·M[i, j]·right[j]`` for the shape of ``M`` (``out`` may be wider)."""
    for i in range(M.shape[0]):
        li = c * left[i]
        for j in range(M.shape[1]):
            out[i, j] = (li * M[i, j]) * right[j]
