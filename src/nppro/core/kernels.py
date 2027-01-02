"""In-place kernels for the face factor (ROADMAP §4.4, §7.3).

Every kernel works on views of the workspace, takes all sizes as arguments and
never allocates. ``W`` is row-major and every loop streams along rows.

The factors are *dyadic* (square-root free, ``UᵀDU``; V. Peterka's dyadic reduction, as in
the NPPro paper, appendix A): a unit upper-triangular ``U`` whose diagonal entries store the
weights ``D`` instead of the ones. A matrix is the dyadic sum ``Σ_i d_i u_iᵀu_i`` of the rows
``u_i`` of ``U``; rotations combine two rows and their weights and keep that sum. Two blocks
share the kernels:

* ``U, D`` in ``W[:nF, :nF]`` (``UᵀDU = H̄``), and
* ``U_S, D_S`` in the separate ``K × K`` array ``RS``.

The right-hand block ``X`` of ``W`` starts at column ``W.shape[0]`` (= n'). The Cholesky
factor of the same matrix is ``R = D^½ U``; the kernels never form it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from nppro.core.arrays import FloatArray
from nppro.core.jit import jit, jit_entry, jit_inline, plain_int
from nppro.core.settings import ROUNDING, SMALL_WEIGHT

_EPS64 = float(np.finfo(np.float64).eps)
_EPS32 = float(np.finfo(np.float32).eps)

FULL_ROWS = plain_int(0)  # ``first`` of dyadic_add_rows for rows without leading zeros


_GOLDEN: float = 0.6180339887498949


@jit
def machine_eps(a: FloatArray) -> float:
    """Machine epsilon of the dtype of array ``a`` (float32 or float64)."""
    if a.itemsize == 4:
        return _EPS32
    return _EPS64


@jit
def half_digits(eps: float) -> float:
    """``√eps``: a difference that keeps less than this part of its terms is not used.

    The rounding of the terms, ``eps``, is then more than ``√eps`` of the difference: over half of
    its digits are gone. The one rule for what is updated and has to stay accurate: the pivot a
    row leaves behind (:func:`dyadic_remove_row`) and the direction of the projected path. The
    prediction measures its steps instead (``predict._minimize_pass``).
    """
    return math.sqrt(eps)


@jit
def rounding_gamma(k: int, eps: float) -> float:
    """``γ_k = k·eps / (1 − k·eps)``: bound on the relative rounding error of ``k`` terms."""
    return k * eps / (1.0 - k * eps)


@jit
def diag_ratio(M: FloatArray, n: int) -> float:
    """Return ``max M_ii / min M_ii`` over the first ``n`` diagonal entries (1 for ``n = 0``).

    For a dyadic factor the diagonal holds ``D``: the ratio is ``κ²`` of :func:`kappa`.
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
    return mx / mn  # type: ignore[no-any-return]


@jit
def kappa(M: FloatArray, n: int) -> float:
    """Diagonal ratio of ``R = D^½U`` for the dyadic factor ``M[:n,:n]``: ``√(max d / min d)``.

    A lower bound of the condition number of ``R`` (of ``UᵀDU`` it is the square).
    """
    return math.sqrt(diag_ratio(M, n))


@jit
def dependent_tol2(RS: FloatArray, K: int, eps: float) -> float:
    """``ROUNDING·eps·κ²``: squared relative pivot below which a row counts as dependent.

    For a factor updated with the difference ``ρ² = ‖z‖² − ‖t‖²`` alone (``path.py``), ``κ`` of
    :func:`kappa` for ``RS[:K,:K]``. The rounding error of ``ρ²/‖z‖²`` is ``O(eps·κ)``; the
    floor ``eps·κ²`` is deliberately larger, so the rows kept in the factor stay well conditioned.
    """
    return ROUNDING * eps * diag_ratio(RS, K)


@jit
def scattered(k: int) -> float:
    """Distinct, deterministic number of the index ``k`` in [0, 1), without a pattern."""
    return (k * _GOLDEN) % 1.0


# --------------------------------------------------------------------------- triangular solves
@jit_entry
def trsv_unit(M: FloatArray, n: int, b: FloatArray) -> None:
    """Solve ``U x = b`` in place, ``U`` the unit upper triangle of ``M[:n,:n]``.

    Back substitution, four rows at a time from the last: first the columns behind the four, then
    the four among themselves. The rows left over come first, where they are short. The diagonal
    of ``M`` holds ``D`` and is not read.
    """
    i = n - 1
    while i >= n - n % 4:
        s = 0.0
        for j in range(i + 1, n):
            s += M[i, j] * b[j]
        b[i] = b[i] - s
        i -= 1
    i -= 3
    while i >= 0:
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for j in range(i + 4, n):
            bj = b[j]
            s0 += M[i, j] * bj
            s1 += M[i + 1, j] * bj
            s2 += M[i + 2, j] * bj
            s3 += M[i + 3, j] * bj
        b[i + 3] = b[i + 3] - s3
        s2 = s2 + M[i + 2, i + 3] * b[i + 3]
        b[i + 2] = b[i + 2] - s2
        s1 = s1 + M[i + 1, i + 3] * b[i + 3] + M[i + 1, i + 2] * b[i + 2]
        b[i + 1] = b[i + 1] - s1
        s0 = s0 + M[i, i + 3] * b[i + 3] + M[i, i + 2] * b[i + 2] + M[i, i + 1] * b[i + 1]
        b[i] = b[i] - s0
        i -= 4


@jit_entry
def trsv_unit_t(M: FloatArray, n: int, b: FloatArray) -> None:
    """Solve ``Uᵀ x = b`` in place (forward substitution, row axpy form; unit diagonal)."""
    for i in range(n):
        bi = b[i]
        row = M[i, i + 1 : n]
        tail = b[i + 1 : n]
        for j in range(tail.shape[0]):
            tail[j] -= row[j] * bi


@jit
def div_diag(M: FloatArray, n: int, b: FloatArray) -> float:
    """``b ← D⁻¹ b`` with ``D`` the diagonal of ``M[:n,:n]``. Returns ``bᵀD⁻¹b``."""
    total = 0.0
    for i in range(n):
        old = np.float64(b[i])
        b[i] = b[i] / M[i, i]
        total += old * np.float64(b[i])
    return total


@jit
def ldl_solve(M: FloatArray, n: int, b: FloatArray) -> float:
    """``b ← (UᵀDU)⁻¹ b`` for the dyadic factor in ``M[:n,:n]``. Returns ``bᵀ(UᵀDU)⁻¹b``."""
    trsv_unit_t(M, n, b)
    total = div_diag(M, n, b)
    trsv_unit(M, n, b)
    return total


# --------------------------------------------------------------------------- products with X
@jit
def gemv_xt(W: FloatArray, nF: int, K: int, w: FloatArray, out: FloatArray) -> None:
    """``out[:K] = Xᵀ w[:nF]``, with ``X = W[:nF, c0:c0+K]``."""
    c0 = W.shape[0]
    for q in range(K):
        out[q] = 0.0
    o = out[:K]
    for r in range(nF):
        wr = w[r]
        row = W[r, c0 : c0 + K]
        for q in range(K):
            o[q] += row[q] * wr


@jit
def gemv_x(W: FloatArray, nF: int, K: int, lam: FloatArray, out: FloatArray) -> None:
    """``out[:nF] = X lam[:K]`` (:func:`gemv` on the block ``X``)."""
    c0 = W.shape[0]
    gemv(W[:nF, c0 : c0 + K], lam, K, out)


# --------------------------------------------------------------------------- products with the data
# Every product with H or A by whole rows goes through these two kernels: they are the
# data-access layer a sparse storage would replace (ROADMAP §12).
@jit
def gemv(M: FloatArray, x: FloatArray, ncols: int, out: FloatArray) -> None:
    """``out[j] = Σ_{i<ncols} M[j, i] x[i]`` for every row ``j`` of ``M``.

    Four rows at a time: their sums are independent, so interleaving them gives the
    processor four dependency chains, while each sum keeps its order (``i`` ascending).
    Inner loops run over zero-based row slices, the form numba vectorizes.
    """
    m = M.shape[0]
    xs = x[:ncols]
    j = 0
    while j + 3 < m:
        r0 = M[j, :ncols]
        r1 = M[j + 1, :ncols]
        r2 = M[j + 2, :ncols]
        r3 = M[j + 3, :ncols]
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for i in range(xs.shape[0]):
            xi = xs[i]
            s0 += r0[i] * xi
            s1 += r1[i] * xi
            s2 += r2[i] * xi
            s3 += r3[i] * xi
        out[j] = s0
        out[j + 1] = s1
        out[j + 2] = s2
        out[j + 3] = s3
        j += 4
    for j2 in range(j, m):
        r = M[j2, :ncols]
        s = 0.0
        for i in range(xs.shape[0]):
            s += r[i] * xs[i]
        out[j2] = s


@jit
def gemv_sub(M: FloatArray, x: FloatArray, ncols: int, out: FloatArray) -> None:
    """``out[j] -= Σ_{i<ncols} M[j, i] x[i]`` for every row ``j`` of ``M``.

    The reference takes one row at a time: the sums are independent, so the bits are the same.
    """
    for j in range(M.shape[0]):
        s = 0.0
        for i in range(ncols):
            s += M[j, i] * x[i]
        out[j] = out[j] - s


@jit
def gemv_t_add(M: FloatArray, y: FloatArray, ncols: int, out: FloatArray) -> None:
    """``out[i] += Σ_j M[j, i] y[j]`` for ``i < ncols``, rows with ``y[j] = 0`` skipped.

    Row by row (``j`` ascending, contiguous in the row-major ``M``): each ``out[i]``
    receives its terms in the same order as a column-wise sum would.
    """
    for j in range(M.shape[0]):
        yj = y[j]
        if yj == 0.0:
            continue
        row = M[j, :ncols]
        acc = out[:ncols]
        for i in range(row.shape[0]):
            acc[i] += row[i] * yj


# ------------------------------------------------------ dyadic rotations (paper, appendix A)
@jit_inline
def _rotation(a: float, g: float, d: float) -> tuple[float, float, float, float, float]:
    """Return ``a, c, m`` and both new weights of the dyadic rotation of two rows.

    A row ``u`` with leading 1 (weight ``d``) and a row ``v`` with leading ``a`` (weight ``g``)
    become ``c u + m v`` with leading 1 and ``v - a u`` with leading 0. Their dyadic sum
    ``d uᵀu + g vᵀv`` is unchanged (the paper's algorithm 4), and no weight can turn negative.
    The division is done here, not per entry. No rotation (``a = 0, c = 1, m = 0``) if ``v`` has no
    weight or ``a`` no size: ``g a²`` that underflows is zero or has lost its digits, and ``d`` may
    be zero as well. The new weight of ``v`` cannot underflow if ``g`` went through :func:`_settle`.
    """
    number = type(a)  # the constants in the precision of the entries
    t = g * a * a
    if not t > number(SMALL_WEIGHT * SMALL_WEIGHT):
        return number(0.0), number(1.0), number(0.0), g, d
    h = t + d
    c = d / h
    return a, c, a * g / h, g * c, h


@jit_inline
def _settle(v: FloatArray, g: float) -> float:
    """Move a very small weight ``g`` of the row ``v`` into its entries; return the new weight.

    A row that meets a much smaller pivot goes on with a tiny weight and huge entries. Its share
    of the sum is as large as before, but a few such pivots in a row and the weight underflows.
    """
    number = type(g)
    if not (g > 0.0 and g < number(SMALL_WEIGHT)):
        return g
    root = np.sqrt(g)
    for j in range(v.shape[0]):
        v[j] *= root
    return number(1.0)


@jit_inline
def _pass_down(top: FloatArray, bot: FloatArray, a: float, c: float, m: float) -> None:
    """Rotate ``bot`` (``u`` of :func:`_rotation`) and ``top`` (``v``), which change places."""
    for j in range(top.shape[0]):
        x = bot[j]
        y = top[j]
        bot[j] = y - x * a
        top[j] = c * x + m * y


@jit
def dyadic_delete(M: FloatArray, p: int, n: int, X: FloatArray, xc0: int, xc1: int) -> float:
    """Delete column ``p`` of the dyadic factor ``M[:n,:n]`` and restore its form.

    Row ``p`` loses its leading entry and becomes the *carry*. For ``r = p .. n-2`` a rotation
    (:func:`_rotation`) combines the carry in row ``r`` with row ``r+1`` into row ``r`` of the new
    factor and a new carry in row ``r+1`` (its leading 0 is not stored). ``UᵀDU`` and ``UᵀD X``
    lose the column and nothing else. The same rotations are applied to columns ``xc0..xc1-1`` of
    ``X`` (``M`` itself for the right-hand block of ``W``, or an empty range). Returns the weight
    ``g`` of the last carry, row ``n - 1``: its ``U`` part is zero, its ``X`` part ``x`` is the
    term that left the Schur complement, ``XᵀDX`` lost ``g xxᵀ``.
    """
    for i in range(p):  # the rows above lose column p
        for j in range(p, n - 1):
            M[i, j] = M[i, j + 1]
    g = M[p, p]
    for j in range(p, n - 1):
        M[p, j] = M[p, j + 1]
    _settle(X[p, xc0:xc1], g)
    g = _settle(M[p, p : n - 1], g)
    for r in range(p, n - 1):
        d = M[r + 1, r + 1]
        for j in range(r + 1, n - 1):
            M[r + 1, j] = M[r + 1, j + 1]
        a, c, m, g, d = _rotation(M[r, r], g, d)
        M[r, r] = d
        _pass_down(M[r, r + 1 : n - 1], M[r + 1, r + 1 : n - 1], a, c, m)
        _pass_down(X[r, xc0:xc1], X[r + 1, xc0:xc1], a, c, m)
        _settle(X[r + 1, xc0:xc1], g)
        g = _settle(M[r + 1, r + 1 : n - 1], g)
    return np.float64(g)


# ------------------------------------------------------- products with a unit lower triangle
@jit
def trmv_unit(L: FloatArray, x: FloatArray, out: FloatArray) -> None:
    """``out = L x`` for the unit lower triangle of the square ``L`` (diagonal not read).

    Four rows at a time, as :func:`gemv`.
    """
    n = L.shape[0]
    q = 0
    while q + 3 < n:
        t = x[:q]
        r0 = L[q, :q]
        r1 = L[q + 1, :q]
        r2 = L[q + 2, :q]
        r3 = L[q + 3, :q]
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for i in range(t.shape[0]):
            xi = t[i]
            s0 += r0[i] * xi
            s1 += r1[i] * xi
            s2 += r2[i] * xi
            s3 += r3[i] * xi
        out[q] = s0 + x[q]
        out[q + 1] = s1 + L[q + 1, q] * x[q] + x[q + 1]
        out[q + 2] = s2 + L[q + 2, q] * x[q] + L[q + 2, q + 1] * x[q + 1] + x[q + 2]
        s3 += L[q + 3, q] * x[q] + L[q + 3, q + 1] * x[q + 1] + L[q + 3, q + 2] * x[q + 2]
        out[q + 3] = s3 + x[q + 3]
        q += 4
    for q2 in range(q, n):
        s = 0.0
        for i in range(q2):
            s += L[q2, i] * x[i]
        out[q2] = s + x[q2]


@jit
def trmv_unit_t_add(L: FloatArray, y: FloatArray, out: FloatArray) -> None:
    """``out += Lᵀ y``, ``L`` as in :func:`trmv_unit`."""
    for q in range(L.shape[0]):
        yq = y[q]
        out[q] += yq
        row = L[q, :q]
        acc = out[:q]
        for i in range(row.shape[0]):
            acc[i] += row[i] * yq


# --------------------------------------------------------------------------- rank-one up/downdate
@jit
def dyadic_add_row(W: FloatArray, n: int, v: FloatArray, g: float) -> float:
    """Rotate the row ``v`` with weight ``g ≥ 0`` into the factor ``W[:n, :v.size]``.

    ``UᵀDU`` gains ``g vᵀv``; ``v`` is destroyed. The row is the carry of a chain of rotations
    (:func:`_rotation`) against the rows of the factor. A pivot of weight zero takes the rest of
    the row and leaves none to carry (Gentleman 1973). Columns beyond ``n`` (a right-hand side)
    take the same rotations; ``v[n:]`` is then what the row leaves in them, with the weight
    returned.
    """
    carry: Any = W.dtype.type(g)  # the weights in the precision of the factor
    carry = _settle(v, carry)
    for i in range(n):
        a, c, m, carry, d = _rotation(v[i], carry, W[i, i])
        if a == 0.0:
            continue
        W[i, i] = d
        row = W[i, i + 1 : v.shape[0]]
        rest = v[i + 1 :]
        for j in range(row.shape[0]):
            x = row[j]
            y = rest[j]
            rest[j] = y - x * a
            row[j] = c * x + m * y
        carry = _settle(rest, carry)
    return np.float64(carry)


@jit
def _add_four(
    W: FloatArray, n: int, V: FloatArray, g: FloatArray, q: int, nc: int, first: int
) -> None:
    """:func:`dyadic_add_rows` for the rows ``q .. q+3``.

    The rotations of four calls of :func:`dyadic_add_row` in another order: a pivot takes all four
    rows before the next pivot does. A row of the factor is then read and written once for four
    rows, and the divisions are done once per rotation, not per entry. Four because the
    coefficients of four rotations fit the 16 vector registers of AVX2 (3 to 5 rows measure alike).
    """
    g0 = _settle(V[q, first:nc], g[q])
    g1 = _settle(V[q + 1, first:nc], g[q + 1])
    g2 = _settle(V[q + 2, first:nc], g[q + 2])
    g3 = _settle(V[q + 3, first:nc], g[q + 3])
    for i in range(first, n):
        d = W[i, i]
        a0, c0, m0, g0, d = _rotation(V[q, i], g0, d)
        a1, c1, m1, g1, d = _rotation(V[q + 1, i], g1, d)
        a2, c2, m2, g2, d = _rotation(V[q + 2, i], g2, d)
        a3, c3, m3, g3, d = _rotation(V[q + 3, i], g3, d)
        if a0 == 0.0 and a1 == 0.0 and a2 == 0.0 and a3 == 0.0:
            continue
        W[i, i] = d
        row = W[i, i + 1 : nc]
        v0 = V[q, i + 1 : nc]
        v1 = V[q + 1, i + 1 : nc]
        v2 = V[q + 2, i + 1 : nc]
        v3 = V[q + 3, i + 1 : nc]
        for j in range(row.shape[0]):
            x = row[j]
            y = v0[j]
            v0[j] = y - x * a0
            x = c0 * x + m0 * y
            y = v1[j]
            v1[j] = y - x * a1
            x = c1 * x + m1 * y
            y = v2[j]
            v2[j] = y - x * a2
            x = c2 * x + m2 * y
            y = v3[j]
            v3[j] = y - x * a3
            row[j] = c3 * x + m3 * y
        g0, g1, g2, g3 = _settle(v0, g0), _settle(v1, g1), _settle(v2, g2), _settle(v3, g3)


@jit
def dyadic_add_rows(
    W: FloatArray, n: int, V: FloatArray, g: FloatArray, rows: int, nc: int, first: int
) -> None:
    """Rotate ``rows`` rows ``V[q, :nc]`` with weights ``g[q] ≥ 0`` into the factor ``W[:n, :nc]``.

    Any number of rows, what :func:`dyadic_add_row` does for one of them; how they are grouped is
    this kernel's own matter. The rows are zero before column ``first``. A row of weight zero
    is no row. Destroys ``V`` and ``g``; ``V`` must be a contiguous array of its own.
    """
    grouped = rows - rows % 4
    for q in range(0, grouped, 4):
        _add_four(W, n, V, g, q, nc, first)
    for q in range(grouped, rows):
        dyadic_add_row(W, n, V[q, :nc], np.float64(g[q]))


@jit
def dyadic_remove_row(
    W: FloatArray, n: int, v: FloatArray, g: float, q: FloatArray, sig: FloatArray, tau2: float
) -> float:
    """Take the row ``v`` with weight ``g > 0`` out of the factor ``W[:n, :v.size]``.

    The inverse of :func:`dyadic_add_row`, square-root free. ``v`` is read only; ``q`` (the
    length of ``v``) and ``sig`` (``n``) are scratch. Returns ``α² = 1 − g vᵀ(UᵀDU)⁻¹v``, or
    ``0`` and leaves ``W`` unchanged if the result would be singular to working precision:
    ``α² ≤ tau2`` (the test of LINPACK ``dchdd``, of which this is the dyadic form) or a zero
    pivot. Columns beyond ``n`` (a right-hand side) are updated with the rest; ``q[n:]`` is
    then the residual of the row in them, before the row left.

    With ``q = U⁻ᵀv`` and ``σ_k = α²/g + Σ_{j≥k} q_j²/d_j`` (sums of positive terms, from
    the last row back; Gill, Golub, Murray and Saunders 1974, method C2), the new factor is
    ``d̄_k = d_k σ_{k+1}/σ_k`` and ``ū_k = (σ_k/σ_{k+1}) u_k − (q_k/d_k/σ_{k+1}) y⁽ᵏ⁾``, where
    ``y⁽¹⁾ = v`` and ``y⁽ᵏ⁺¹⁾ = y⁽ᵏ⁾ − q_k u_k``. Every ``d̄_k`` is a ratio of positive
    numbers: rounding cannot make it negative.
    """
    for i in range(n):
        q[i] = v[i]
    trsv_unit_t(W, n, q)
    s2 = 0.0
    for i in range(n):
        if not W[i, i] > 0.0:
            return 0.0
        s2 += q[i] * q[i] / W[i, i]
    alpha2 = 1.0 - g * s2
    if not (alpha2 > tau2):
        return 0.0
    last = alpha2 / g
    acc = last
    for i in range(n - 1, -1, -1):
        acc += q[i] * q[i] / W[i, i]
        sig[i] = acc
    for i in range(v.shape[0]):
        q[i] = v[i]  # y⁽¹⁾
    for kk in range(n):
        dk = W[kk, kk]
        sk = sig[kk]
        sk1 = sig[kk + 1] if kk + 1 < n else last
        qk = q[kk]
        a = W.dtype.type(qk)
        c = W.dtype.type(sk / sk1)
        m = W.dtype.type(qk / dk / sk1)
        row = W[kk, kk + 1 : v.shape[0]]
        rest = q[kk + 1 : v.shape[0]]
        for j in range(row.shape[0]):
            x = row[j]
            y = rest[j]
            rest[j] = y - x * a
            row[j] = c * x - m * y
        W[kk, kk] = dk * (sk1 / sk)
    return alpha2


@jit_entry
def scale_into(
    M: FloatArray, left: FloatArray, right: FloatArray, c: float, out: FloatArray
) -> None:
    """``out[i, j] = c·left[i]·M[i, j]·right[j]`` for the shape of ``M`` (``out`` may be wider)."""
    for i in range(M.shape[0]):
        li = c * left[i]
        for j in range(M.shape[1]):
            out[i, j] = (li * M[i, j]) * right[j]
