"""Metric access: every read of ``H`` by the core (ROADMAP §11.1, §12.2).

The core sees the quadratic term only through these functions, as it sees ``A`` through
:mod:`nppro._core.data` and the row kernels: the products with a vector, one entry, one row
summed against a vector (plain, gathered through ``perm``, or in absolute values), one column
added to a vector, the dyadic factor ``UᵀDU`` of ``H[F,F] + ρI``, and the pivot of a variable
that joins it. ``rows(H)`` is the number of rows the metric has: ``0`` is the identity metric
of a linear program, where every function here reads nothing.

Two storages, chosen by the type of the argument when the caller compiles (and in plain
Python by ``isinstance``), so each compiled path holds the code of one storage only:

* a dense symmetric ``H`` (an array). Each function keeps the summation order and the
  starting value of the loop it replaced, so its results are those of the core before this
  layer; where a caller had a running sum, the function takes it as ``s0``.
* a :class:`Factor` of least squares, ``½‖Cx − d‖²`` (``H = CᵀC``, ``C`` has ``mc`` rows).
  The gradient term ``Cᵀ(Cx − d)``, the face factor and the pivot of a joining variable come
  from ``C`` (below);
  the other reads, which steer the search but do not set the accuracy of the solution (the
  path, the update of the gradient between refreshes), read the formed ``CᵀC``, or ``C``
  itself if it has at most a quarter as many rows as columns (``low``: then no ``n × n``
  array exists, and a read costs ``mc`` instead of one entry or ``n``). The rounding bounds
  read ``|C|ᵀ|C|`` and ``|C|ᵀ|d|``.

A caller that reads many rows against one vector (``row_dot``, ``row_gather_dot``,
``row_abs_dot``) first calls the matching ``prepare_*`` with that vector: a low-rank factor
forms its product with ``C`` there once (``mc`` entries), and each row is then one dot of
length ``mc``. For a dense ``H`` (and a factor with its ``CᵀC``) ``prepare_*`` does nothing.

The gradient term of a :class:`Factor` subtracts ``d`` in the space of the fit: its rounding
error ``δr`` reaches the step only as ``(CᵀC)⁻¹Cᵀδr = C⁺δr``, of norm ``κ(C)/‖C‖``, while
the error of ``CᵀCx − Cᵀd`` (a difference in the space of ``x``) is amplified by ``κ(C)²``.
With the QR factor, the Newton steps of the engine are then corrected seminormal steps
(Björck), and the solution is accurate to about ``κ(C)·ε``.

The face factor of a :class:`Factor` is the dyadic QR of ``[C[:, F]; √ρ I]``, built row by
row with positive weights (:func:`_add_row`): no pivot can turn negative, and its
accuracy is set by ``κ(C)``, not by ``κ(CᵀC) = κ(C)²``. A variable joining the factor gets
the Schur complement as the sum of squares ``‖r‖² + ρ‖z‖² + ρ`` of the regularized least
squares fit ``z`` of its column on ``C[:, F]`` (residual ``r``, one corrected seminormal
step), not as the difference ``d₀ − ‖U⁻ᵀh‖²_D`` that cancels.

The accessors are inlined into their callers: they exist for structure, cost nothing, and
compile no specialization of their own for each index type or read-only ``H``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from nppro._core import data
from nppro._core import kernels as k
from nppro._core._jit import by_storage, jit, jit_inline
from nppro._core.data import Csr
from nppro._core.kernels import IntArray
from nppro._typing import FloatArray


class Factor(NamedTuple):
    """The metric ``H = CᵀC`` of least squares, with the arrays its functions use.

    ``C`` (``mc × n``) and ``d`` (``mc``) are the data. ``H = CᵀC`` and ``B = |C|ᵀ|C|`` are
    formed once (``n × n``) for the reads that steer the search, unless ``low``
    (``4·mc ≤ n``: then both are ``0 × 0`` and the reads use ``C``). ``cn`` holds
    ``‖C[:, i]‖²``, ``bn`` the row sums of ``|C|ᵀ|C|`` and ``e = |C|ᵀ|d|``, for the pivots and
    the rounding bounds. ``r``, ``u`` (``mc``), ``z`` and ``s`` (``n``) are scratch vectors of
    this metric: a solver owns its own.
    """

    H: FloatArray
    B: FloatArray
    C: FloatArray
    d: FloatArray
    e: FloatArray
    cn: FloatArray
    bn: FloatArray
    r: FloatArray
    u: FloatArray
    z: FloatArray
    s: FloatArray
    low: bool


Metric = FloatArray | Factor | Csr


# --------------------------------------------------------------------------- dense H
@jit_inline
def _rows_dense(H: FloatArray) -> int:
    return int(H.shape[0])


@jit_inline
def _extra_terms_dense(H: FloatArray) -> int:
    return np.int64(0)  # type: ignore[return-value]  # a plain 0 types as a literal (own copy)


@jit_inline
def _entry_dense(H: FloatArray, i: int | np.integer, j: int | np.integer) -> float:
    return H[i, j]  # type: ignore[no-any-return]  # in the dtype of H, as the reads it replaced


@jit_inline
def _gradient_term_dense(H: FloatArray, x: FloatArray, out: FloatArray) -> None:
    k.gemv(H, x, H.shape[0], out)


@jit_inline
def _offset_norm_dense(H: FloatArray) -> float:
    return 0.0


@jit_inline
def _refines_by_step_dense(H: FloatArray) -> bool:
    return False


@jit_inline
def _mul_add_dense(H: FloatArray, x: FloatArray, out: FloatArray) -> None:
    k.gemv_t_add(H, x, H.shape[0], out)


@jit_inline
def _row_dot_dense(H: FloatArray, i: int | np.integer, x: FloatArray, s0: float) -> float:
    s = s0
    for j in range(H.shape[0]):
        s += H[i, j] * x[j]
    return s


@jit_inline
def _row_gather_dot_dense(
    H: FloatArray, i: int | np.integer, perm: IntArray, v: FloatArray, count: int, s0: float
) -> float:
    s = s0
    for t in range(count):
        s += H[i, perm[t]] * v[t]
    return s


@jit_inline
def _row_abs_dot_dense(H: FloatArray, i: int | np.integer, x: FloatArray, s0: float) -> float:
    s = s0
    for j in range(H.shape[0]):
        s += abs(H[i, j] * x[j])
    return s


@jit_inline
def _row_norm1_dense(H: FloatArray, i: int | np.integer, s0: float) -> float:
    s = s0
    for j in range(H.shape[0]):
        s += abs(H[i, j])
    return s


@jit_inline
def _column_axpy_dense(H: FloatArray, j: int | np.integer, alpha: float, y: FloatArray) -> None:
    for i in range(H.shape[0]):
        y[i] += alpha * H[i, j]


@jit_inline
def _prepare_dot_dense(H: FloatArray, x: FloatArray) -> None:
    return None


@jit_inline
def _prepare_gather_dense(H: FloatArray, perm: IntArray, v: FloatArray, count: int) -> None:
    return None


@jit_inline
def _join_pivot_dense(
    H: FloatArray, i: int | np.integer, perm: IntArray, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    return g


CHOL_BLOCK = 8  # rows of the pivot block of the dense factor


@jit
def _ldl_dense(H: FloatArray, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
    """Write the dyadic factor ``U, D`` of ``H[F,F] + rho I`` into ``W[:nF,:nF]``.

    ``F = perm[:nF]``; ``U`` is unit upper triangular, its diagonal holds ``D``. Returns
    ``0`` on success or ``i + 1`` if the pivot ``d_i`` is not positive relative to its
    diagonal entry (matrix not positive definite to working precision).

    Right-looking and blocked: ``CHOL_BLOCK`` pivot rows are factored, then their
    rank-``CHOL_BLOCK`` update ``a_kj −= Σ_q (d_q u_qk) u_qj`` is applied to the trailing
    triangle in one pass, so the trailing rows are read once per block instead of once per
    pivot. No square roots: the pivot is ``d_i`` itself.
    """
    for i in range(nF):
        pi = perm[i]
        for j in range(i, nF):
            W[i, j] = H[pi, perm[j]]
        W[i, i] += rho
        for j in range(i):
            W[i, j] = 0.0
    return _eliminate(H, perm, nF, rho, W)


@jit
def _eliminate(H: Metric, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
    """Factor ``W[:nF,:nF]``, filled with the upper triangle of ``H[F,F] + rho I``, in place.

    The elimination of :func:`_ldl_dense` (any storage of ``H`` that fills ``W``: the
    pivot test reads the diagonal of ``H``).
    """
    eps = k.machine_eps(W)
    b = CHOL_BLOCK
    i0 = 0
    while i0 < nF:
        i1 = min(i0 + b, nF)
        # factor the pivot rows i0..i1-1 (their updates from rows < i0 are applied already)
        for i in range(i0, i1):
            rowi = W[i, i:nF]
            for q in range(i0, i):  # updates from the earlier pivot rows of this block
                a = W[q, i] * W[q, q]
                if a == 0.0:
                    continue
                rowq = W[q, i:nF]
                for j in range(rowi.shape[0]):
                    rowi[j] -= a * rowq[j]
            d0 = entry(H, perm[i], perm[i]) + rho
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
                if (a0 == 0.0 and a1 == 0.0 and a2 == 0.0 and a3 == 0.0
                        and a4 == 0.0 and a5 == 0.0 and a6 == 0.0 and a7 == 0.0):  # fmt: skip
                    continue  # a sparse H: nothing of this block reaches row kk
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
                    if a == 0.0:
                        continue
                    rowq = W[q, kk:nF]
                    for j in range(rowk.shape[0]):
                        rowk[j] -= a * rowq[j]
        i0 = i1
    return 0


@jit
def _definiteness_dense(
    H: FloatArray, perm: IntArray, shift_strict: float, shift: float, W: FloatArray
) -> int:
    n = H.shape[0]
    for i in range(n):
        perm[i] = i
    if _ldl_dense(H, perm, n, shift_strict, W) == 0:
        return 0
    if _ldl_dense(H, perm, n, shift, W) == 0:
        return 1
    return 2


# --------------------------------------------------------------------------- H = CᵀC
@jit_inline
def _rows_factor(H: Factor) -> int:
    return int(H.C.shape[1])


@jit_inline
def _extra_terms_factor(H: Factor) -> int:
    return int(H.C.shape[0])  # Cᵀ(Cx − d) sums mc terms more per component than H x


@jit_inline
def _product(C: FloatArray, x: FloatArray, u: FloatArray) -> None:
    """``u = C x``, the columns with ``x_j = 0`` skipped."""
    for q in range(u.shape[0]):
        u[q] = 0.0
    for j in range(C.shape[1]):
        xj = x[j]
        if xj != 0.0:
            for q in range(u.shape[0]):
                u[q] += C[q, j] * xj


@jit_inline
def _column_dot(C: FloatArray, i: int | np.integer, u: FloatArray) -> float:
    """``Σ_q C[q, i] u[q]``."""
    s = 0.0
    for q in range(C.shape[0]):
        s += C[q, i] * u[q]
    return s


@jit_inline
def _entry_factor(H: Factor, i: int | np.integer, j: int | np.integer) -> float:
    s = 0.0
    if H.low:
        for q in range(H.C.shape[0]):
            s += H.C[q, i] * H.C[q, j]
    else:
        s += H.H[i, j]
    return s


@jit_inline
def _gradient_term_factor(H: Factor, x: FloatArray, out: FloatArray) -> None:
    n = H.C.shape[1]
    r = H.r
    k.gemv(H.C, x, n, r)
    for q in range(r.shape[0]):  # r = C x − d: the cancellation, in the space of the fit
        r[q] -= H.d[q]
    for i in range(n):
        out[i] = 0.0
    k.gemv_t_add(H.C, r, n, out)  # out = Cᵀ r


@jit_inline
def _refines_by_step_factor(H: Factor) -> bool:
    return True


@jit_inline
def _offset_norm_factor(H: Factor) -> float:
    out = 0.0
    for i in range(H.e.shape[0]):
        out = max(out, H.e[i])
    return out


@jit_inline
def _mul_add_factor(H: Factor, x: FloatArray, out: FloatArray) -> None:
    n = H.C.shape[1]
    if H.low:
        _product(H.C, x, H.r)  # r = C x
        k.gemv_t_add(H.C, H.r, n, out)  # out += Cᵀ r
    else:
        k.gemv_t_add(H.H, x, n, out)


@jit_inline
def _prepare_dot_factor(H: Factor, x: FloatArray) -> None:
    if H.low:
        _product(H.C, x, H.u)


@jit_inline
def _prepare_gather_factor(H: Factor, perm: IntArray, v: FloatArray, count: int) -> None:
    if H.low:  # u = Σ_t C[:, perm[t]] v[t]
        u, C = H.u, H.C
        for q in range(u.shape[0]):
            u[q] = 0.0
        for t in range(count):
            vt = v[t]
            if vt != 0.0:
                col = perm[t]
                for q in range(u.shape[0]):
                    u[q] += C[q, col] * vt


@jit_inline
def _prepare_abs_factor(H: Factor, x: FloatArray) -> None:
    if H.low:  # u = |C||x|
        u, C = H.u, H.C
        for q in range(u.shape[0]):
            s = 0.0
            for j in range(C.shape[1]):
                s += abs(C[q, j] * x[j])
            u[q] = s


@jit_inline
def _row_dot_factor(H: Factor, i: int | np.integer, x: FloatArray, s0: float) -> float:
    s = s0
    if H.low:
        s += _column_dot(H.C, i, H.u)  # after prepare_dot(H, x)
    else:
        s = _row_dot_dense(H.H, i, x, s0)
    return s


@jit_inline
def _row_gather_dot_factor(
    H: Factor, i: int | np.integer, perm: IntArray, v: FloatArray, count: int, s0: float
) -> float:
    s = s0
    if H.low:
        s += _column_dot(H.C, i, H.u)  # after prepare_gather(H, perm, v, count)
    else:
        s = _row_gather_dot_dense(H.H, i, perm, v, count, s0)
    return s


@jit_inline
def _row_abs_dot_factor(H: Factor, i: int | np.integer, x: FloatArray, s0: float) -> float:
    # |C|ᵀ(|C||x| + |d|) bounds the rounding of Cᵀ(Cx − d)
    s = s0 + H.e[i]
    if H.low:  # after prepare_abs(H, x)
        for q in range(H.C.shape[0]):
            s += abs(H.C[q, i]) * H.u[q]
    else:
        s = _row_abs_dot_dense(H.B, i, x, s)
    return s  # type: ignore[no-any-return]


@jit_inline
def _row_norm1_factor(H: Factor, i: int | np.integer, s0: float) -> float:
    return s0 + H.bn[i]  # type: ignore[no-any-return]


@jit_inline
def _column_axpy_factor(H: Factor, j: int | np.integer, alpha: float, y: FloatArray) -> None:
    if H.low:
        C = H.C
        for i in range(C.shape[1]):  # y += alpha·Cᵀ C[:, j]
            s = 0.0
            for q in range(C.shape[0]):
                s += C[q, i] * C[q, j]
            y[i] += alpha * s
    else:
        _column_axpy_dense(H.H, j, alpha, y)


@jit_inline
def _add_row(W: FloatArray, n: int, v: FloatArray) -> None:
    """Add ``v vᵀ`` (weight one) to the dyadic factor ``W[:n, :n]``; ``v[:n]`` is destroyed.

    :func:`kernels.ldl_update` with zero weights allowed: a pivot of weight zero takes the
    rest of the row (weight ``g a²``) and leaves none to carry, so the loop stops there
    instead of dividing ``0/0`` at the next zero pivot.
    """
    g = 1.0
    for i in range(n):
        a = v[i]
        if a == 0.0:
            continue
        d = W[i, i]
        hi = g * a * a + d
        cbar = d / hi  # Gentleman's c̄ = d/d′ and s̄ = g·a/d′: no division in the loop
        sbar = (a * g) / hi
        row = W[i, i + 1 : n]
        vt = v[i + 1 : n]
        for j in range(row.shape[0]):
            xi = vt[j]
            xj = row[j]
            vt[j] = xi - xj * a
            row[j] = cbar * xj + sbar * xi
        W[i, i] = hi
        g = g * cbar
        if g == 0.0:
            break


@jit
def _ldl_factor(H: Factor, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
    """Write the dyadic QR of ``[C[:, F]; √ρ I]`` into ``W[:nF, :nF]`` (``UᵀDU = C_FᵀC_F + ρI``).

    Starts from ``U = I, D = ρ`` and adds the rows of ``C`` one at a time with weight one
    (:func:`_add_row`, square-root-free Givens rotations, Gentleman 1973). Every
    weight stays non-negative; with ``ρ = 0`` a pivot starts at zero and takes the first row
    that reaches it. Returns ``0``, or ``i + 1`` if pivot ``i`` is not positive relative to
    ``‖C[:, F_i]‖² + ρ`` (the columns are dependent to working precision), as the dense
    factor does.
    """
    eps = k.machine_eps(W)
    for i in range(nF):
        for j in range(nF):
            W[i, j] = 0.0
        W[i, i] = rho
    t = H.z
    C = H.C
    for q in range(C.shape[0]):
        for r in range(nF):
            t[r] = C[q, perm[r]]
        _add_row(W, nF, t)
    for i in range(nF):
        d0 = H.cn[perm[i]] + rho  # ‖C[:, F_i]‖² + ρ
        if not (d0 > 0.0 and W[i, i] > eps * d0):
            return i + 1
    return 0


@jit
def _join_pivot_factor(
    H: Factor, i: int | np.integer, perm: IntArray, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    """Return the pivot of variable ``i`` joining the factor, ``‖r‖² + ρ‖z‖² + ρ``.

    ``u = U⁻ᵀ h`` with ``h = C_Fᵀ c`` (``c = C[:, i]``), as the caller computed it; the fit
    is ``z = H̄_F⁻¹ h = U⁻¹ D⁻¹ u``, its residual ``r = c − C_F z``, and one corrected
    seminormal step (Björck) ``z += H̄_F⁻¹(C_Fᵀ r − ρ z)`` refines it before ``r`` is formed
    again. The Schur complement ``‖c‖² + ρ − hᵀH̄_F⁻¹h`` equals ``‖r‖² + ρ‖z‖² + ρ``: a sum of
    non-negative terms, at least ``ρ``. ``g`` (the difference form) is not used.
    """
    z, s, r, C = H.z, H.s, H.r, H.C
    mc = C.shape[0]
    for t in range(nF):
        z[t] = u[t] / W[t, t]
    k.trsv_unit(W, nF, z)
    for step in range(2):
        for q in range(mc):  # r = c − C_F z
            v = C[q, i]
            for t in range(nF):
                v -= C[q, perm[t]] * z[t]
            r[q] = v
        if step == 1:
            break
        for t in range(nF):  # s = C_Fᵀ r − ρ z, then z += H̄_F⁻¹ s
            v = -rho * z[t]
            col = perm[t]
            for q in range(mc):
                v += C[q, col] * r[q]
            s[t] = v
        k.trsv_unit_t(W, nF, s)
        for t in range(nF):
            s[t] /= W[t, t]
        k.trsv_unit(W, nF, s)
        for t in range(nF):
            z[t] += s[t]
    out = rho
    for q in range(mc):
        out += r[q] * r[q]
    for t in range(nF):
        out += rho * z[t] * z[t]
    return out


DIRECT_MARGIN = 100.0  # a factor is solved directly if every pivot d_i > 100·ε·‖C[:, i]‖²


@jit
def _definiteness_factor(
    H: Factor, perm: IntArray, shift_strict: float, shift: float, W: FloatArray
) -> int:
    """``0`` if the QR of ``C`` (``ρ = 0``) has every pivot ``d_i > 100·ε·‖C[:, i]‖²``, else ``1``.

    ``CᵀC`` is positive semidefinite by construction (never ``2``). The pivots ``d_i = R_ii²``
    of the column order ``1..n`` compare with ``‖c_i‖²`` as ``1/κ(C)²`` does, so the test
    asks for about ``κ(C)² ε < 1/100``: where the engine's Newton steps from ``Cᵀ(Cx − d)``
    (corrected seminormal steps) converge to the accuracy of the QR factor. The dense test
    (``H − ρ/100·I`` positive definite) stops at ``κ(C)² < 10⁸``, much earlier.
    """
    n = H.C.shape[1]
    for i in range(n):
        perm[i] = i
    if _ldl_factor(H, perm, n, 0.0, W) != 0:
        return 1
    eps = k.machine_eps(W)
    for i in range(n):
        if not W[i, i] > DIRECT_MARGIN * eps * H.cn[i]:
            return 1
    return 0


# --------------------------------------------------------------------------- the interface
# ------------------------------------------------------------------- H by compressed rows
# A data.Csr without the κ slot (n × n). Every read keeps the order of the dense one: rows by
# their stored entries in column order, gathers (factor order) through the scratch row, a
# column by the column index. The searches and products are data's compiled CSR functions.


@jit_inline
def _rows_csr(H: Csr) -> int:
    return int(H.shape[0])


@jit_inline
def _extra_terms_csr(H: Csr) -> int:
    return np.int64(0)  # type: ignore[return-value]  # a plain 0 types as a literal (own copy)


@jit_inline
def _entry_csr(H: Csr, i: int | np.integer, j: int | np.integer) -> float:
    return data.csr_entry(H, np.int64(i), np.int64(j))


@jit_inline
def _gradient_term_csr(H: Csr, x: FloatArray, out: FloatArray) -> None:
    data.csr_mul(H, x, np.int64(H.shape[0]), out)


@jit_inline
def _offset_norm_csr(H: Csr) -> float:
    return 0.0


@jit_inline
def _refines_by_step_csr(H: Csr) -> bool:
    return False


@jit_inline
def _mul_add_csr(H: Csr, x: FloatArray, out: FloatArray) -> None:
    data.csr_mul_t_add(H, x, np.int64(H.shape[0]), out)


@jit_inline
def _row_dot_csr(H: Csr, i: int | np.integer, x: FloatArray, s0: float) -> float:
    s = s0
    for p in range(H.indptr[i], H.indptr[i + 1]):
        s += H.values[p] * x[H.indices[p]]
    return s


@jit_inline
def _row_gather_dot_csr(
    H: Csr, i: int | np.integer, perm: IntArray, v: FloatArray, count: int, s0: float
) -> float:
    data.csr_load(H, np.int64(i))
    s = s0
    for t in range(count):
        s += H.row[perm[t]] * v[t]
    data.csr_unload(H, np.int64(i))
    return s


@jit_inline
def _row_abs_dot_csr(H: Csr, i: int | np.integer, x: FloatArray, s0: float) -> float:
    s = s0
    for p in range(H.indptr[i], H.indptr[i + 1]):
        s += abs(H.values[p] * x[H.indices[p]])
    return s


@jit_inline
def _row_norm1_csr(H: Csr, i: int | np.integer, s0: float) -> float:
    s = s0
    for p in range(H.indptr[i], H.indptr[i + 1]):
        s += abs(H.values[p])
    return s


@jit_inline
def _column_axpy_csr(H: Csr, j: int | np.integer, alpha: float, y: FloatArray) -> None:
    for p in range(H.cptr[j], H.cptr[j + 1]):
        y[H.crow[p]] += alpha * H.values[H.cpos[p]]


@jit_inline
def _prepare_dot_csr(H: Csr, x: FloatArray) -> None:
    return None


@jit_inline
def _prepare_gather_csr(H: Csr, perm: IntArray, v: FloatArray, count: int) -> None:
    return None


@jit_inline
def _join_pivot_csr(
    H: Csr, i: int | np.integer, perm: IntArray, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    return g


@jit
def _ldl_csr(H: Csr, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
    """:func:`_ldl_dense` of a CSR ``H``: each row of the block is loaded once."""
    for i in range(nF):
        pi = np.int64(perm[i])
        data.csr_load(H, pi)
        for j in range(i, nF):
            W[i, j] = H.row[perm[j]]
        data.csr_unload(H, pi)
        W[i, i] += rho
        for j in range(i):
            W[i, j] = 0.0
    return _eliminate(H, perm, nF, rho, W)


@jit
def _definiteness_csr(
    H: Csr, perm: IntArray, shift_strict: float, shift: float, W: FloatArray
) -> int:
    n = H.shape[0]
    for i in range(n):
        perm[i] = i
    if _ldl_csr(H, perm, n, shift_strict, W) == 0:
        return 0
    if _ldl_csr(H, perm, n, shift, W) == 0:
        return 1
    return 2


@by_storage(_rows_dense, (Factor, _rows_factor), (Csr, _rows_csr))
def rows(H: Metric) -> int:
    """Return the number of rows of the metric (``0``: the identity metric, no ``H``)."""
    if isinstance(H, Csr):
        return _rows_csr(H)
    if isinstance(H, Factor):
        return _rows_factor(H)
    return _rows_dense(H)


@by_storage(_extra_terms_dense, (Factor, _extra_terms_factor), (Csr, _extra_terms_csr))
def extra_terms(H: Metric) -> int:
    """Terms per component of the gradient's product beyond those of ``H x`` (rounding)."""
    if isinstance(H, Csr):
        return _extra_terms_csr(H)
    if isinstance(H, Factor):
        return _extra_terms_factor(H)
    return _extra_terms_dense(H)


@by_storage(_entry_dense, (Factor, _entry_factor), (Csr, _entry_csr))
def entry(H: Metric, i: int | np.integer, j: int | np.integer) -> float:
    """``H[i, j]`` (``i, j < rows(H)``), in the dtype of ``H``."""
    if isinstance(H, Csr):
        return _entry_csr(H, i, j)
    if isinstance(H, Factor):
        return _entry_factor(H, i, j)
    return _entry_dense(H, i, j)


@by_storage(_gradient_term_dense, (Factor, _gradient_term_factor), (Csr, _gradient_term_csr))
def gradient_term(H: Metric, x: FloatArray, out: FloatArray) -> None:
    """``out[i]`` for ``i < nh``: ``(H x)_i`` (``kernels.gemv``), or ``(Cᵀ(Cx − d))_i``.

    The gradient is this plus ``ρx + fk``; for least squares ``fk`` holds only the linear
    term outside the fit, and ``−Cᵀd`` is never formed.
    """
    if isinstance(H, Csr):
        return _gradient_term_csr(H, x, out)
    if isinstance(H, Factor):
        return _gradient_term_factor(H, x, out)
    return _gradient_term_dense(H, x, out)


@by_storage(_refines_by_step_dense, (Factor, _refines_by_step_factor), (Csr, _refines_by_step_csr))
def refines_by_step(H: Metric) -> bool:
    """Whether the engine refines the optimum by its Newton steps (a factor) or stops at ``φ``.

    For least squares the gradient's rounding (``Cᵀδr``) hides an error ``e`` of ``x`` along
    a direction of small singular value ``σ``: its signal ``σ²e`` is far below ``φ``'s noise,
    while the Newton step from ``Cᵀ(Cx − d)`` still corrects ``e`` (a corrected seminormal
    step). The engine takes such steps at the optimum while they at least halve.
    """
    if isinstance(H, Csr):
        return _refines_by_step_csr(H)
    if isinstance(H, Factor):
        return _refines_by_step_factor(H)
    return _refines_by_step_dense(H)


@by_storage(_offset_norm_dense, (Factor, _offset_norm_factor), (Csr, _offset_norm_csr))
def offset_norm(H: Metric) -> float:
    """``‖|C|ᵀ|d|‖∞``, the part of the gradient term's rounding bound not scaled by ``x``.

    ``0`` for a dense ``H``.
    """
    if isinstance(H, Csr):
        return _offset_norm_csr(H)
    if isinstance(H, Factor):
        return _offset_norm_factor(H)
    return _offset_norm_dense(H)


@by_storage(_mul_add_dense, (Factor, _mul_add_factor), (Csr, _mul_add_csr))
def mul_add(H: Metric, x: FloatArray, out: FloatArray) -> None:
    """``out += H x``, as ``out[i] += Σ_j H[j, i] x[j]`` with the terms ``x[j] = 0`` skipped.

    ``kernels.gemv_t_add``: row by row of the symmetric ``H``, ``j`` ascending.
    """
    if isinstance(H, Csr):
        return _mul_add_csr(H, x, out)
    if isinstance(H, Factor):
        return _mul_add_factor(H, x, out)
    return _mul_add_dense(H, x, out)


@by_storage(_prepare_dot_dense, (Factor, _prepare_dot_factor), (Csr, _prepare_dot_csr))
def prepare_dot(H: Metric, x: FloatArray) -> None:
    """Prepare :func:`row_dot` against ``x`` (a low-rank factor forms ``u = C x``)."""
    if isinstance(H, Csr):
        return _prepare_dot_csr(H, x)
    if isinstance(H, Factor):
        return _prepare_dot_factor(H, x)
    return _prepare_dot_dense(H, x)


@by_storage(_prepare_gather_dense, (Factor, _prepare_gather_factor), (Csr, _prepare_gather_csr))
def prepare_gather(H: Metric, perm: IntArray, v: FloatArray, count: int) -> None:
    """Prepare :func:`row_gather_dot` against ``v`` on ``perm[:count]``."""
    if isinstance(H, Csr):
        return _prepare_gather_csr(H, perm, v, count)
    if isinstance(H, Factor):
        return _prepare_gather_factor(H, perm, v, count)
    return _prepare_gather_dense(H, perm, v, count)


@by_storage(_prepare_dot_dense, (Factor, _prepare_abs_factor), (Csr, _prepare_dot_csr))
def prepare_abs(H: Metric, x: FloatArray) -> None:
    """Prepare :func:`row_abs_dot` against ``x`` (a low-rank factor forms ``u = |C||x|``)."""
    if isinstance(H, Csr):
        return _prepare_dot_csr(H, x)
    if isinstance(H, Factor):
        return _prepare_abs_factor(H, x)
    return _prepare_dot_dense(H, x)


@by_storage(_row_dot_dense, (Factor, _row_dot_factor), (Csr, _row_dot_csr))
def row_dot(H: Metric, i: int | np.integer, x: FloatArray, s0: float) -> float:
    """``s0 + Σ_{j<nh} H[i, j] x[j]``, ``j`` ascending (after ``prepare_dot(H, x)``)."""
    if isinstance(H, Csr):
        return _row_dot_csr(H, i, x, s0)
    if isinstance(H, Factor):
        return _row_dot_factor(H, i, x, s0)
    return _row_dot_dense(H, i, x, s0)


@by_storage(_row_gather_dot_dense, (Factor, _row_gather_dot_factor), (Csr, _row_gather_dot_csr))
def row_gather_dot(
    H: Metric, i: int | np.integer, perm: IntArray, v: FloatArray, count: int, s0: float
) -> float:
    """``s0 + Σ_{t<count} H[i, perm[t]] v[t]``, ``t`` ascending (after ``prepare_gather``)."""
    if isinstance(H, Csr):
        return _row_gather_dot_csr(H, i, perm, v, count, s0)
    if isinstance(H, Factor):
        return _row_gather_dot_factor(H, i, perm, v, count, s0)
    return _row_gather_dot_dense(H, i, perm, v, count, s0)


@by_storage(_row_abs_dot_dense, (Factor, _row_abs_dot_factor), (Csr, _row_abs_dot_csr))
def row_abs_dot(H: Metric, i: int | np.integer, x: FloatArray, s0: float) -> float:
    """``s0 + Σ_{j<nh} |H[i, j] x[j]|``, ``j`` ascending (after ``prepare_abs(H, x)``).

    The rounding bound of component ``i`` of the gradient term; for a factor
    ``(|C|ᵀ(|C||x| + |d|))_i``.
    """
    if isinstance(H, Csr):
        return _row_abs_dot_csr(H, i, x, s0)
    if isinstance(H, Factor):
        return _row_abs_dot_factor(H, i, x, s0)
    return _row_abs_dot_dense(H, i, x, s0)


@by_storage(_row_norm1_dense, (Factor, _row_norm1_factor), (Csr, _row_norm1_csr))
def row_norm1(H: Metric, i: int | np.integer, s0: float) -> float:
    """``s0 + Σ_{j<nh} |H[i, j]|``, ``j`` ascending (a rounding bound; ``|C|ᵀ|C|``)."""
    if isinstance(H, Csr):
        return _row_norm1_csr(H, i, s0)
    if isinstance(H, Factor):
        return _row_norm1_factor(H, i, s0)
    return _row_norm1_dense(H, i, s0)


@by_storage(_column_axpy_dense, (Factor, _column_axpy_factor), (Csr, _column_axpy_csr))
def column_axpy(H: Metric, j: int | np.integer, alpha: float, y: FloatArray) -> None:
    """``y[i] += alpha·H[i, j]`` for ``i < nh``."""
    if isinstance(H, Csr):
        return _column_axpy_csr(H, j, alpha, y)
    if isinstance(H, Factor):
        return _column_axpy_factor(H, j, alpha, y)
    return _column_axpy_dense(H, j, alpha, y)


@by_storage(_ldl_dense, (Factor, _ldl_factor), (Csr, _ldl_csr))
def ldl_inplace(H: Metric, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
    """Write the dyadic factor ``U, D`` of ``H[F,F] + rho I`` into ``W[:nF,:nF]``.

    ``F = perm[:nF]``; ``U`` is unit upper triangular, its diagonal holds ``D``. Returns
    ``0`` on success or ``i + 1`` if pivot ``d_i`` is not positive relative to its diagonal
    entry (not positive definite to working precision). Dense: blocked right-looking
    ``LDLᵀ``; factor: the dyadic QR of ``[C[:, F]; √ρ I]``.
    """
    if isinstance(H, Csr):
        return _ldl_csr(H, perm, nF, rho, W)
    if isinstance(H, Factor):
        return _ldl_factor(H, perm, nF, rho, W)
    return _ldl_dense(H, perm, nF, rho, W)


@by_storage(_join_pivot_dense, (Factor, _join_pivot_factor), (Csr, _join_pivot_csr))
def join_pivot(
    H: Metric, i: int | np.integer, perm: IntArray, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    """Return the pivot of variable ``i`` joining the factor of ``H[F,F] + ρI`` (``F = perm[:nF]``).

    ``u = U⁻ᵀ H[F, i]`` and ``g = H[i, i] + ρ − Σ u_t²/d_t`` are the caller's. Dense: ``g``;
    factor: the same Schur complement as a sum of squares (:func:`_join_pivot_factor`).
    """
    if isinstance(H, Csr):
        return _join_pivot_csr(H, i, perm, nF, W, u, rho, g)
    if isinstance(H, Factor):
        return _join_pivot_factor(H, i, perm, nF, W, u, rho, g)
    return _join_pivot_dense(H, i, perm, nF, W, u, rho, g)


@by_storage(_definiteness_dense, (Factor, _definiteness_factor), (Csr, _definiteness_csr))
def definiteness(
    H: Metric, perm: IntArray, shift_strict: float, shift: float, W: FloatArray
) -> int:
    """Classify ``H`` by two factorization attempts on the scratch ``W`` (``perm`` set to identity).

    Returns ``0`` if ``H + shift_strict·I`` factors, else ``1`` if ``H + shift·I`` factors,
    else ``2``. A factor is classified by the QR of ``C`` (:func:`_definiteness_factor`).
    """
    if isinstance(H, Csr):
        return _definiteness_csr(H, perm, shift_strict, shift, W)
    if isinstance(H, Factor):
        return _definiteness_factor(H, perm, shift_strict, shift, W)
    return _definiteness_dense(H, perm, shift_strict, shift, W)
