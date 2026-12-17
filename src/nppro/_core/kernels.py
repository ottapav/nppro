"""In-place numba kernels for the face factor (ROADMAP §4.4, §7.3).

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

import numpy as np
from numpy.typing import NDArray

from nppro._core._jit import jit
from nppro._typing import FloatArray

IntArray = NDArray[np.int32]

_EPS64 = 2.220446049250313e-16
_EPS32 = 1.1920929e-07


@jit
def machine_eps(a: FloatArray) -> float:
    """Machine epsilon of the dtype of array ``a`` (float32 or float64)."""
    if a.itemsize == 4:
        return _EPS32
    return _EPS64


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
    return float(mx / mn)


@jit
def kappa(M: FloatArray, n: int) -> float:
    """Diagonal ratio of ``R = D^½U`` for the dyadic factor ``M[:n,:n]``: ``√(max d / min d)``.

    A lower bound of the condition number of ``R`` (of ``UᵀDU`` it is the square).
    """
    return math.sqrt(diag_ratio(M, n))


@jit
def dependent_tol2_from_kappa(kappa: float, tau: float, eps: float) -> float:
    """``max(tau², 16·eps·κ²)``: squared relative pivot below which a row counts as dependent.

    The pivot of a new row is ``ρ² = ‖z‖² − ‖t‖²``, its Schur complement on the face
    (``d`` of the new row of ``R_S``); ``κ`` estimates ``cond(R_S)``. The rounding error of
    ``ρ²/‖z‖²`` is ``O(eps·κ)``; the floor ``eps·κ²`` is deliberately larger, so the rows
    kept in the factor stay well conditioned.
    Measured (M8): ``16·eps·κ`` solves QBRANDY and QGROW15, whose rows with a relative
    residual near 1e-4 are otherwise declared dependent and leave their bounds, but loses
    QPCBLEND and QADLITTL to stalling on the worse conditioned factor. Rows declared
    dependent are checked against the direction instead (``face.prove``).
    """
    t2 = tau * tau
    floor = 16.0 * eps * kappa * kappa
    return floor if floor > t2 else t2


@jit
def evidenced_tol2(kappa: float, eps: float) -> float:
    """``16·eps·κ``: squared relative pivot for a ``DEPENDENT`` row that blocked a step.

    Such a row travelled ``tol`` beyond its bound along a direction of the face
    (``rules.activate``): either it is not in the span of the factor rows, or the
    direction carries the error of the factor rows it is built from. Its pivot is measured
    under the rounding floor alone (relative error ``O(eps·κ)``), without the conditioning
    margin of :func:`dependent_tol2_from_kappa` (the square): a pivot above it is accepted. One
    below it cannot be told from 0 (``DEP_MEASURED``, ``face._add_rows``); the direction then
    decides (``face.prove``).
    """
    return 16.0 * eps * kappa


@jit
def dependent_tol2(RS: FloatArray, K: int, tau: float, eps: float) -> float:
    """:func:`dependent_tol2_from_kappa` with ``κ`` of :func:`kappa` for ``RS[:K,:K]``."""
    if K == 0:
        return tau * tau
    return dependent_tol2_from_kappa(kappa(RS, K), tau, eps)


# --------------------------------------------------------------------------- triangular solves
@jit
def trsv_unit(M: FloatArray, n: int, b: FloatArray) -> None:
    """Solve ``U x = b`` in place, ``U`` the unit upper triangle of ``M[:n,:n]``.

    Back substitution, row dot form; the diagonal of ``M`` holds ``D`` and is not read.
    """
    for i in range(n - 1, -1, -1):
        s = float(b[i])
        for j in range(i + 1, n):
            s -= M[i, j] * b[j]
        b[i] = s


@jit
def trsv_unit_t(M: FloatArray, n: int, b: FloatArray) -> None:
    """Solve ``Uᵀ x = b`` in place (forward substitution, row axpy form; unit diagonal)."""
    for i in range(n):
        bi = b[i]
        row = M[i, i + 1 : n]
        tail = b[i + 1 : n]
        for j in range(tail.shape[0]):
            tail[j] -= row[j] * bi


@jit
def div_diag(M: FloatArray, n: int, b: FloatArray) -> None:
    """``b ← D⁻¹ b`` with ``D`` the diagonal of ``M[:n,:n]``."""
    for i in range(n):
        b[i] = b[i] / M[i, i]


@jit
def ldl_solve(M: FloatArray, n: int, b: FloatArray) -> None:
    """``b ← (UᵀDU)⁻¹ b`` for the dyadic factor in ``M[:n,:n]``."""
    trsv_unit_t(M, n, b)
    div_diag(M, n, b)
    trsv_unit(M, n, b)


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
    eps = machine_eps(W)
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


# ------------------------------------------------------ dyadic rotations (paper, appendix A)
@jit
def dyadic_delete(M: FloatArray, p: int, n: int, X: FloatArray, xc0: int, xc1: int) -> float:
    """Delete column ``p`` of the dyadic factor ``M[:n,:n]`` and restore its form.

    Row ``p`` loses its leading entry and becomes the *carry* (weight ``d_p``, leading entry
    in column ``p``). For ``r = p .. n-2`` one dyadic rotation (the paper's algorithm 4,
    without recursion) combines the carry (row ``r``, weight ``g_i``, leading ``a``) with
    row ``r+1`` (leading 1, weight ``g_j``) into a factor row with leading 1 and weight
    ``h_i = g_i a² + g_j`` and a new carry ``x_i − a x_j`` of weight ``h_j = g_i g_j / h_i``
    with leading 0. The dyadic sum of all rows, hence ``UᵀDU`` and ``UᵀD X``, is unchanged.
    The same rotation is applied to columns ``xc0..xc1-1`` of ``X`` (``M`` itself for the
    right-hand block of ``W``, or an empty range). Returns the weight ``g`` of the last
    carry, row ``n - 1``: its ``U`` part is zero, its ``X`` part ``x`` is the term that left
    the Schur complement, ``XᵀDX`` lost ``g xxᵀ``.
    """
    for i in range(p):  # the rows above lose column p
        for j in range(p, n - 1):
            M[i, j] = M[i, j + 1]
    gi = M[p, p]
    for j in range(p, n - 1):
        M[p, j] = M[p, j + 1]
    for r in range(p, n - 1):
        gj = M[r + 1, r + 1]
        for j in range(r + 1, n - 1):
            M[r + 1, j] = M[r + 1, j + 1]
        a = M[r, r]
        hi = gi * a * a + gj
        hj = gi * (gj / hi)
        nu = a * gi
        top = M[r, r + 1 : n - 1]
        bot = M[r + 1, r + 1 : n - 1]
        for j in range(top.shape[0]):
            xi = top[j]
            xj = bot[j]
            bot[j] = xi - xj * a
            top[j] = (gj * xj + nu * xi) / hi
        M[r, r] = hi
        M[r + 1, r] = 0.0
        xtop = X[r, xc0:xc1]
        xbot = X[r + 1, xc0:xc1]
        for j in range(xtop.shape[0]):
            xi = xtop[j]
            xj = xbot[j]
            xbot[j] = xi - xj * a
            xtop[j] = (gj * xj + nu * xi) / hi
        gi = hj
    return float(gi)


# ------------------------------------------- the orthogonal row factor X = V U_S (face.py)
@jit
def dyadic_delete_cols(RS: FloatArray, p: int, K: int, rec: FloatArray, at: int) -> int:
    """Delete column ``p`` of ``RS[:K,:K]``, recording the rotations for the columns of ``V``.

    The rotations of :func:`dyadic_delete` on the rows of ``U_S``. Each is recorded in ``rec``
    from entry ``at`` on as four numbers ``(r, a, c₁, c₂)`` for :func:`apply_col_rotations`:
    the carry (row ``r``, weight ``g_i``, leading ``a``, column ``v_i`` of ``V``) and row
    ``r+1`` (weight ``g_j``, column ``v_j``) become rows of weights ``h_i = g_i a² + g_j`` and
    ``h_j = g_i g_j/h_i``, and the columns ``v_j + a v_i`` and ``c₁v_i − c₂v_j`` with
    ``c₁ = g_j/h_i``, ``c₂ = a g_i/h_i``: ``Σ_r v_r u_r`` (= ``X``) is unchanged, and the new
    columns are ``D``-orthogonal with squared ``D``-norms ``h_i``, ``h_j``. The last carry, a
    zero row of ``U_S``, leaves with its column. Returns the new end of ``rec``.
    """
    for i in range(p):  # the rows above lose column p
        for j in range(p, K - 1):
            RS[i, j] = RS[i, j + 1]
    gi = RS[p, p]
    for j in range(p, K - 1):
        RS[p, j] = RS[p, j + 1]
    for r in range(p, K - 1):
        gj = RS[r + 1, r + 1]
        for j in range(r + 1, K - 1):
            RS[r + 1, j] = RS[r + 1, j + 1]
        a = RS[r, r]
        hi = gi * a * a + gj
        hj = gi * (gj / hi)
        nu = a * gi
        top = RS[r, r + 1 : K - 1]
        bot = RS[r + 1, r + 1 : K - 1]
        for j in range(top.shape[0]):
            xi = top[j]
            xj = bot[j]
            bot[j] = xi - xj * a
            top[j] = (gj * xj + nu * xi) / hi
        RS[r, r] = hi
        RS[r + 1, r] = 0.0
        rec[at] = r
        rec[at + 1] = a
        rec[at + 2] = gj / hi
        rec[at + 3] = nu / hi
        at += 4
        gi = hj
    return at


@jit
def apply_col_rotations(W: FloatArray, nF: int, c0: int, rec: FloatArray, end: int) -> None:
    """Apply the column rotations recorded by :func:`dyadic_delete_cols` to ``V = W[:nF, c0:]``.

    One pass over the rows of ``V``, each taking every recorded rotation in order: a batch of
    row removals reads ``V`` once. Four rows at a time: four independent chains.
    """
    i = 0
    while i + 3 < nF:
        r0 = W[i, c0:]
        r1 = W[i + 1, c0:]
        r2 = W[i + 2, c0:]
        r3 = W[i + 3, c0:]
        for e in range(0, end, 4):
            r = int(rec[e])
            a = rec[e + 1]
            c1 = rec[e + 2]
            c2 = rec[e + 3]
            x0, y0 = r0[r], r0[r + 1]
            x1, y1 = r1[r], r1[r + 1]
            x2, y2 = r2[r], r2[r + 1]
            x3, y3 = r3[r], r3[r + 1]
            r0[r] = y0 + a * x0
            r1[r] = y1 + a * x1
            r2[r] = y2 + a * x2
            r3[r] = y3 + a * x3
            r0[r + 1] = c1 * x0 - c2 * y0
            r1[r + 1] = c1 * x1 - c2 * y1
            r2[r + 1] = c1 * x2 - c2 * y2
            r3[r + 1] = c1 * x3 - c2 * y3
        i += 4
    for i2 in range(i, nF):
        row = W[i2, c0:]
        for e in range(0, end, 4):
            r = int(rec[e])
            a = rec[e + 1]
            vi = row[r]
            vj = row[r + 1]
            row[r] = vj + a * vi
            row[r + 1] = rec[e + 2] * vi - rec[e + 3] * vj


@jit
def rank_one_update_coef(RS: FloatArray, K: int, t: FloatArray, g: float, coef: FloatArray,
                         diag: FloatArray) -> None:  # fmt: skip
    """``D_S + g ttᵀ = MᵀD̄M`` (``g > 0``; Gill, Golub, Murray and Saunders 1974, method C1).

    ``M`` is unit upper triangular with ``M_kj = coef_k t_j`` right of the diagonal; writes
    ``coef`` and ``D̄`` (``diag``). Every weight is a sum of positive terms.
    """
    beta = g
    for k in range(K):
        dk = RS[k, k]
        tk = t[k]
        dbar = dk + beta * tk * tk
        coef[k] = beta * tk / dbar
        diag[k] = dbar
        beta = beta * (dk / dbar)


@jit
def rank_one_downdate_coef(
    RS: FloatArray, K: int, t: FloatArray, g: float, coef: FloatArray, diag: FloatArray,
    tau2: float,
) -> int:  # fmt: skip
    """``D_S − g ttᵀ = MᵀD̄M`` (``g > 0``; method C2 of the same paper), as :func:`ldl_downdate`.

    With ``σ_k = α²/g + Σ_{j≥k} t_j²/d_j`` (sums of positive terms, from the last row
    back): ``d̄_k = d_k σ_{k+1}/σ_k`` and ``M_kj = −t_k t_j/(d_k σ_{k+1})``. Returns ``1``,
    writing nothing, if ``α² = 1 − g tᵀD_S⁻¹t ≤ tau2`` (the rows became dependent), else 0.
    """
    s2 = 0.0
    for k in range(K):
        s2 += t[k] * t[k] / RS[k, k]
    alpha2 = 1.0 - g * s2
    if not (alpha2 > tau2):
        return 1
    sig = alpha2 / g
    for k in range(K - 1, -1, -1):
        dk = RS[k, k]
        sk = sig + t[k] * t[k] / dk  # σ_k from σ_{k+1}
        diag[k] = dk * (sig / sk)
        coef[k] = -t[k] / (dk * sig)
        sig = sk
    return 0


@jit
def rank_one_apply(
    RS: FloatArray, K: int, t: FloatArray, coef: FloatArray, diag: FloatArray, W: FloatArray,
    nF: int, c0: int, z: FloatArray,
) -> None:  # fmt: skip
    """``V ← V M⁻¹``, ``U_S ← M U_S``, ``D_S ← D̄`` for ``M_kj = coef_k t_j`` (``j > k``).

    ``X = V U_S`` is unchanged and ``VᵀDV`` becomes ``D̄`` when ``MᵀD̄M`` is the Gram matrix
    of the columns of ``V`` (see the ``*_coef`` kernels). ``V M⁻¹`` is one pass over the rows
    of ``V = W[:nF, c0:c0+K]`` with a running sum, ``M U_S`` one pass over ``U_S`` from the
    last row up with the running row ``z`` (length ``K``): ``O(nF·K + K²)``.
    """
    # row i: a_{j+1} = a_j (1 − t_j coef_j) + v'_j coef_j and v_j = v'_j − t_j a_j, one
    # multiply-add on the chain per entry; eight rows at a time: eight independent chains
    i = 0
    while i + 7 < nF:
        r0 = W[i, c0 : c0 + K]
        r1 = W[i + 1, c0 : c0 + K]
        r2 = W[i + 2, c0 : c0 + K]
        r3 = W[i + 3, c0 : c0 + K]
        r4 = W[i + 4, c0 : c0 + K]
        r5 = W[i + 5, c0 : c0 + K]
        r6 = W[i + 6, c0 : c0 + K]
        r7 = W[i + 7, c0 : c0 + K]
        a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0.0
        for j in range(K):
            tj = t[j]
            cj = coef[j]
            mj = 1.0 - tj * cj
            x0, x1, x2, x3 = r0[j], r1[j], r2[j], r3[j]
            x4, x5, x6, x7 = r4[j], r5[j], r6[j], r7[j]
            r0[j] = x0 - tj * a0
            r1[j] = x1 - tj * a1
            r2[j] = x2 - tj * a2
            r3[j] = x3 - tj * a3
            r4[j] = x4 - tj * a4
            r5[j] = x5 - tj * a5
            r6[j] = x6 - tj * a6
            r7[j] = x7 - tj * a7
            a0 = a0 * mj + x0 * cj
            a1 = a1 * mj + x1 * cj
            a2 = a2 * mj + x2 * cj
            a3 = a3 * mj + x3 * cj
            a4 = a4 * mj + x4 * cj
            a5 = a5 * mj + x5 * cj
            a6 = a6 * mj + x6 * cj
            a7 = a7 * mj + x7 * cj
        i += 8
    for i2 in range(i, nF):
        row = W[i2, c0 : c0 + K]
        acc = 0.0
        for j in range(K):
            x = row[j]
            row[j] = x - t[j] * acc
            acc = acc * (1.0 - t[j] * coef[j]) + x * coef[j]
    for j in range(K):
        z[j] = 0.0
    for k in range(K - 1, -1, -1):  # z = Σ_{j>k} t_j U_S[j, :] (the old rows)
        ck = coef[k]
        tk = t[k]
        row = RS[k, k + 1 : K]
        zt = z[k + 1 : K]
        for j in range(row.shape[0]):
            old = row[j]
            row[j] = old + ck * zt[j]
            zt[j] += tk * old
        z[k] += tk
    for k in range(K):
        RS[k, k] = diag[k]


# --------------------------------------------------------------------------- rank-one up/downdate
@jit
def ldl_update(RS: FloatArray, K: int, v: FloatArray, g: float) -> None:
    """Rank-one update ``U_SᵀD_SU_S ← U_SᵀD_SU_S + g v vᵀ`` (``g > 0``). ``v[:K]`` is destroyed.

    The row ``v`` with weight ``g`` is the carry of a chain of dyadic rotations against the
    rows of the factor (:func:`dyadic_delete`): all weights stay positive.
    """
    for i in range(K):
        a = v[i]
        if a == 0.0:
            continue
        d = RS[i, i]
        hi = g * a * a + d
        hj = g * (d / hi)
        nu = a * g
        row = RS[i, i + 1 : K]
        vt = v[i + 1 : K]
        for j in range(row.shape[0]):
            xi = vt[j]
            xj = row[j]
            vt[j] = xi - xj * a
            row[j] = (d * xj + nu * xi) / hi
        RS[i, i] = hi
        g = hj


@jit
def ldl_downdate(
    RS: FloatArray, K: int, x: FloatArray, g: float, q: FloatArray, sig: FloatArray, tau2: float
) -> int:
    """Rank-one downdate ``U_SᵀD_SU_S ← U_SᵀD_SU_S − g x xᵀ`` (``g > 0``), square-root free.

    ``x[:K]`` is read only; ``q`` and ``sig`` are scratch vectors of length ``K``. Returns
    ``0`` on success. Returns ``1`` and leaves ``RS`` unchanged if the result would be
    singular to working precision: ``α² = 1 − g xᵀS⁻¹x ≤ tau2`` (the test of LINPACK
    ``dchdd``, of which this is the dyadic form).

    With ``q = U⁻ᵀx`` and ``σ_k = α²/g + Σ_{j≥k} q_j²/d_j`` (sums of positive terms, from
    the last row back; Gill, Golub, Murray and Saunders 1974, method C2), the new factor is
    ``d̄_k = d_k σ_{k+1}/σ_k`` and ``ū_k = (σ_k u_k − (q_k/d_k) y⁽ᵏ⁾)/σ_{k+1}``, where
    ``y⁽¹⁾ = x`` and ``y⁽ᵏ⁺¹⁾ = y⁽ᵏ⁾ − q_k u_k``. Every ``d̄_k`` is a ratio of positive
    numbers: rounding cannot make it negative.
    """
    for i in range(K):
        q[i] = x[i]
    trsv_unit_t(RS, K, q)
    s2 = 0.0
    for i in range(K):
        s2 += q[i] * q[i] / RS[i, i]
    alpha2 = 1.0 - g * s2
    if not (alpha2 > tau2):
        return 1
    last = alpha2 / g
    acc = last
    for i in range(K - 1, -1, -1):
        acc += q[i] * q[i] / RS[i, i]
        sig[i] = acc
    for i in range(K):
        q[i] = x[i]  # y⁽¹⁾
    for kk in range(K):
        dk = RS[kk, kk]
        sk = sig[kk]
        sk1 = sig[kk + 1] if kk + 1 < K else last
        qk = q[kk]
        coef = qk / dk
        row = RS[kk, kk + 1 : K]
        yt = q[kk + 1 : K]
        for j in range(row.shape[0]):
            u = row[j]
            row[j] = (sk * u - coef * yt[j]) / sk1
            yt[j] -= qk * u
        RS[kk, kk] = dk * (sk1 / sk)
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


@jit
def scale_into(
    M: FloatArray, left: FloatArray, right: FloatArray, c: float, out: FloatArray
) -> None:
    """``out[i, j] = c·left[i]·M[i, j]·right[j]`` for the shape of ``M`` (``out`` may be wider)."""
    for i in range(M.shape[0]):
        li = c * left[i]
        for j in range(M.shape[1]):
            out[i, j] = (li * M[i, j]) * right[j]
