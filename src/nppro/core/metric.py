"""Metric access: every read of ``H`` by the core (ROADMAP §11.1, §12.2).

The core sees the quadratic term only through these functions, as it sees ``A`` through
:mod:`nppro.core.data` and the row kernels: the products with a vector, one entry, one row
summed against a vector (plain, gathered through ``perm``, or in absolute values), one column
added to a vector, the dyadic factor ``UᵀDU`` of ``H[F,F] + ρI``, and the pivot of a variable
that joins it. ``rows(H)`` is the number of rows the metric has: ``0`` is the identity metric
of a linear program, where every function here reads nothing.

Three storages, chosen by the type of the argument when the caller compiles (and in plain
Python by ``isinstance``), so each compiled path holds the code of one storage only:

* a dense symmetric ``H`` (an array). Each function keeps the summation order and the
  starting value of the loop it replaced, so its results are those of the core before this
  layer; where a caller had a running sum, the function takes it as ``s0``.
* a :class:`Factor` of least squares, ``½‖G^½(Cx − d)‖²`` (``H = CᵀGC``, ``C`` has ``mc``
  rows). A tall fit is held as its dyadic QR (``C = U``, ``G = D``). ``H`` is never formed:
  every read goes through ``C``, stored as ``Cᵀ`` so that a column is contiguous. The
  rounding bounds read ``|C|ᵀG|C|`` and ``|C|ᵀG|d|``;
* a sparse symmetric ``H`` by compressed rows (:class:`~nppro.core.data.Csr`), read in the order
  of the dense one.

A caller that reads many rows against one vector (``row_dot``, ``row_gather_dot``,
``row_abs_dot``) first calls the matching ``prepare_*`` with that vector: a factor forms its
product with ``C`` there once, and each row is then one dot with a column of ``C``. For a
dense ``H`` ``prepare_*`` does nothing.

The gradient term of a :class:`Factor` subtracts ``d`` in the space of the fit: its rounding
error ``δr`` reaches the step only as ``(CᵀC)⁻¹Cᵀδr = C⁺δr``, of norm ``κ(C)/‖C‖``, while
the error of ``CᵀCx − Cᵀd`` (a difference in the space of ``x``) is amplified by ``κ(C)²``.
With the QR factor, the Newton steps of the engine are then corrected seminormal steps
(Björck), and the solution is accurate to about ``κ(C)·ε``: they contract by about that factor
in the norm of the fit (:func:`fit_norm`), so also where ``κ(C)²ε`` is far above one.

The face factor of a :class:`Factor` is the dyadic QR of ``[C[:, F]; √ρ I]``, built row by
row with positive weights (:func:`kernels.dyadic_add_rows`): no pivot can turn negative, and its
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

from nppro.core import data, kernels, pairs
from nppro.core.arrays import FloatArray, Int32Array
from nppro.core.data import Csr
from nppro.core.jit import by_storage, jit, jit_entry, jit_inline
from nppro.core.settings import (
    FACTOR_DIRECT_MARGIN,
    FACTOR_RANK,
)


class Factor(NamedTuple):
    """The metric ``H = CᵀGC`` of least squares, ``G = diag(g)``, and its arrays.

    The fit is ``½‖G^½(Cx − d)‖²``. A tall fit is held as its dyadic QR: ``C = U`` unit
    upper triangular (``n × n``, ``tri``) with the weights ``g = D`` and the rotated target
    ``d``. Otherwise ``C`` and ``d`` are the data and ``g = 1``. ``H`` is never formed: every
    read goes through ``Ct = Cᵀ`` (``n × mc``), where a column of ``C``, what a variable
    reads, is one contiguous row. ``cn`` holds ``diag(H)``, ``bn`` the row sums of
    ``|C|ᵀG|C|`` and ``e = |C|ᵀG|d|``, for the pivots and the rounding bounds; ``b = CᵀGd`` is
    the linear term of the fit, read only for the size of the terms of the objective
    (:func:`fit_target`). ``rest`` (one entry) is ``½`` of the residual sum of squares that no ``x``
    can fit and the QR of a tall fit leaves out (:func:`fit_cost`). ``r``, ``u`` (``mc``), ``z``
    and ``s`` (``n``) are scratch vectors of this metric, ``block`` and ``weights`` scratch for the
    rows of ``C`` on their way into a factor: a solver owns its own.
    """

    Ct: FloatArray
    g: FloatArray
    d: FloatArray
    e: FloatArray
    b: FloatArray
    cn: FloatArray
    bn: FloatArray
    rest: FloatArray
    r: FloatArray
    u: FloatArray
    z: FloatArray
    s: FloatArray
    block: FloatArray
    weights: FloatArray
    tri: bool


Metric = FloatArray | Factor | Csr


@jit_entry
def describe(H: Factor) -> None:
    """Fill ``cn`` and ``bn``, which follow from ``C`` and ``g``, and the terms of ``d``."""
    n, mc = H.Ct.shape
    for q in range(mc):
        s = 0.0
        for i in range(n):
            s += abs(H.Ct[i, q])
        H.u[q] = H.g[q] * s
    for i in range(n):
        ci = H.Ct[i, : i + 1] if H.tri else H.Ct[i, :]
        square = 0.0
        size = 0.0
        for q in range(ci.shape[0]):
            square += H.g[q] * ci[q] * ci[q]
            size += abs(ci[q]) * H.u[q]
        H.cn[i] = square
        H.bn[i] = size
    describe_target(H)


@jit_entry
def describe_target(H: Factor) -> None:
    """Fill ``b`` and ``e``, which follow from the target ``d``."""
    for i in range(H.Ct.shape[0]):
        ci = H.Ct[i, : i + 1] if H.tri else H.Ct[i, :]
        term = 0.0
        size = 0.0
        for q in range(ci.shape[0]):
            t = ci[q] * (H.g[q] * H.d[q])
            term += t
            size += abs(t)
        H.b[i] = term
        H.e[i] = size


@jit_entry
def load_triangle(H: Factor, W: FloatArray) -> None:
    """Make ``H``, a triangle, the fit whose rows ``[C | d]`` are reduced to ``W = UᵀDU``.

    ``W`` is the matrix of a :class:`~nppro.core.rows.RowFactor`: the target is its last column,
    and its last weight the residual sum of squares of the best fit, of which ``rest`` takes ``½``.
    """
    n = H.Ct.shape[0]
    for i in range(n):
        for q in range(n):
            H.Ct[i, q] = W[q, i] if q < i else 0.0
        H.Ct[i, i] = 1.0
        H.g[i] = W[i, i]
        H.d[i] = W[i, n]
    H.rest[0] = 0.5 * W[n, n]
    describe(H)


def triangle(H: Factor) -> tuple[FloatArray, FloatArray] | None:
    """Return the triangle ``U`` and the weights of a tall fit, ``None`` for data ``C``."""
    return (H.Ct.T, H.g) if H.tri else None


def held_rows(H: Factor) -> tuple[FloatArray, FloatArray]:
    """Return the scaled rows ``C`` and target ``d`` of a fit that is no triangle."""
    return np.ascontiguousarray(H.Ct.T, dtype=np.float64), H.d


def set_target(H: Factor, d: FloatArray, rest: float) -> None:
    """Replace the target: scaled, and rotated as the rows of a tall fit are (``rest`` is left)."""
    H.d[:] = d
    H.rest[0] = rest
    describe_target(H)


def fork(H: Metric) -> Metric:
    """Return ``H`` for another solver: the entries are shared, target and scratch are its own."""
    if isinstance(H, Factor):
        return H._replace(
            d=H.d.copy(), e=H.e.copy(), b=H.b.copy(), rest=H.rest.copy(), r=np.zeros_like(H.r),
            u=np.zeros_like(H.u), z=np.zeros_like(H.z), s=np.zeros_like(H.s),
            block=np.zeros_like(H.block), weights=np.zeros_like(H.weights),
        )  # fmt: skip
    if isinstance(H, Csr):
        return H._replace(row=np.zeros_like(H.row))
    return H


# --------------------------------------------------------------------------- dense H
@jit_inline
def _rows_dense(H: FloatArray) -> int:
    return int(H.shape[0])


@jit_inline
def _entries_dense(H: FloatArray) -> FloatArray:
    return H


@jit_inline
def _max_abs_dense(H: FloatArray) -> float:
    return data.max_abs(H)


@jit_inline
def _extra_terms_dense(H: FloatArray) -> int:
    return np.int64(0)  # type: ignore[return-value]  # a plain 0 types as a literal (own copy)


@jit_inline
def _entry_dense(H: FloatArray, i: int | np.integer, j: int | np.integer) -> float:
    return H[i, j]  # type: ignore[no-any-return]  # in the dtype of H, as the reads it replaced


@jit_inline
def _gradient_term_dense(H: FloatArray, x: FloatArray, out: FloatArray) -> None:
    kernels.gemv(H, x, H.shape[0], out)


@jit_inline
def _add_term_dense(
    H: FloatArray, x: FloatArray, hi: FloatArray, lo: FloatArray, a: FloatArray, b: FloatArray
) -> None:
    pairs.mul_t_add(H, x, H.shape[0], hi, lo)


@jit_inline
def _fit_norm_dense(H: FloatArray, v: FloatArray) -> float:
    return 0.0


@jit_inline
def _fit_cost_dense(H: FloatArray, x: FloatArray) -> float:
    return 0.0


@jit_inline
def _rank_floor_dense(H: FloatArray, eps: float) -> float:
    return eps


@jit_inline
def _offset_norm_dense(H: FloatArray) -> float:
    return 0.0


@jit_inline
def _fit_target_dense(H: FloatArray) -> FloatArray:
    return H.reshape(H.size)[:0]


@jit_inline
def _refines_by_step_dense(H: FloatArray) -> bool:
    return False


@jit_inline
def _mul_add_dense(H: FloatArray, x: FloatArray, out: FloatArray) -> None:
    kernels.gemv_t_add(H, x, H.shape[0], out)


@jit_inline
def _row_dot_dense(H: FloatArray, i: int | np.integer, x: FloatArray, s0: float) -> float:
    s = s0
    for j in range(H.shape[0]):
        s += H[i, j] * x[j]
    return s


@jit_inline
def _row_gather_dot_dense(
    H: FloatArray, i: int | np.integer, perm: Int32Array, v: FloatArray, count: int, s0: float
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
def _prepare_gather_dense(H: FloatArray, perm: Int32Array, v: FloatArray, count: int) -> None:
    return None


@jit_inline
def _join_pivot_dense(
    H: FloatArray, i: int | np.integer, perm: Int32Array, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    return g


CHOL_BLOCK = 8  # rows of the pivot block of the dense factor


@jit
def _gather_dense(H: FloatArray, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> None:
    empty = H.shape[0] == 0  # an LP: H = 0
    for i in range(nF):
        pi = perm[i]
        for j in range(i, nF):
            W[i, j] = 0.0 if empty else H[pi, perm[j]]
        W[i, i] += rho


@jit
def _ldl_dense(H: FloatArray, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> int:
    """Write the dyadic factor ``U, D`` of ``H[F,F] + rho I`` into ``W[:nF,:nF]``.

    ``F = perm[:nF]``; ``U`` is unit upper triangular, its diagonal holds ``D``. Returns
    ``0`` on success or ``i + 1`` if the pivot ``d_i`` is not positive relative to its
    diagonal entry (matrix not positive definite to working precision).

    Right-looking and blocked: ``CHOL_BLOCK`` pivot rows are factored, then their
    rank-``CHOL_BLOCK`` update ``a_kj −= Σ_q (d_q u_qk) u_qj`` is applied to the trailing
    triangle in one pass, so the trailing rows are read once per block instead of once per
    pivot. No square roots: the pivot is ``d_i`` itself.
    """
    _gather_dense(H, perm, nF, rho, W)
    return eliminate(H, perm, nF, rho, W)


@jit
def eliminate(H: Metric, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> int:
    """Factor ``W[:nF,:nF]``, filled by :func:`gather` (or more, as ``predict._build``), in place.

    The elimination of :func:`_ldl_dense` (any storage of ``H`` that fills ``W``: the
    pivot test reads the diagonal of ``H``).
    """
    eps = kernels.machine_eps(W)
    nh = rows(H)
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
            d0 = (entry(H, perm[i], perm[i]) if perm[i] < nh else 0.0) + rho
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
def _definiteness_dense(
    H: FloatArray, perm: Int32Array, shift_strict: float, shift: float, W: FloatArray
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
    return int(H.Ct.shape[0])


@jit_inline
def _entries_factor(H: Factor) -> FloatArray:
    return H.Ct


@jit
def _max_abs_factor(H: Factor) -> float:
    out = 0.0  # max|CᵀGC| is on the diagonal
    for i in range(H.cn.shape[0]):
        out = max(out, H.cn[i])
    return out


@jit_inline
def _extra_terms_factor(H: Factor) -> int:
    return int(H.Ct.shape[1])  # Cᵀ(Cx − d) sums mc terms more per component than H x


@jit_inline
def _apply(H: Factor, x: FloatArray, out: FloatArray) -> None:
    """``out = C x``."""
    for q in range(out.shape[0]):
        out[q] = 0.0
    if H.tri:
        kernels.trmv_unit_t_add(H.Ct, x, out)
    else:
        kernels.gemv_t_add(H.Ct, x, H.Ct.shape[1], out)


@jit_inline
def _apply_t(H: Factor, y: FloatArray, out: FloatArray) -> None:
    """``out = Cᵀ y``."""
    if H.tri:
        kernels.trmv_unit(H.Ct, y, out)
    else:
        kernels.gemv(H.Ct, y, H.Ct.shape[1], out)


@jit_inline
def _height(H: Factor, i: int | np.integer) -> int:
    """Entries of column ``i`` of ``C`` that may be nonzero."""
    return int(i) + 1 if H.tri else int(H.Ct.shape[1])


@jit_inline
def _column_dot(H: Factor, i: int | np.integer, u: FloatArray) -> float:
    """``Σ_q C[q, i] u[q]``."""
    col = H.Ct[i, : _height(H, i)]
    s = 0.0
    for q in range(col.shape[0]):
        s += col[q] * u[q]
    return s


@jit_inline
def _entry_factor(H: Factor, i: int | np.integer, j: int | np.integer) -> float:
    s = 0.0
    for q in range(min(_height(H, i), _height(H, j))):
        s += H.g[q] * H.Ct[i, q] * H.Ct[j, q]
    return s


@jit_inline
def _gradient_term_factor(H: Factor, x: FloatArray, out: FloatArray) -> None:
    r = H.r
    _apply(H, x, r)
    for q in range(r.shape[0]):  # r = G (C x − d): the cancellation, in the space of the fit
        r[q] = H.g[q] * (r[q] - H.d[q])
    _apply_t(H, r, out)  # out = Cᵀ r


@jit_inline
def _add_term_factor(
    H: Factor, x: FloatArray, hi: FloatArray, lo: FloatArray, a: FloatArray, b: FloatArray
) -> None:
    r, u = H.r, H.u  # r + u = G (C x − d)
    for q in range(r.shape[0]):
        r[q] = 0.0
        u[q] = 0.0
    for i in range(H.Ct.shape[0]):
        pairs.add_scaled(H.Ct[i], x[i], _height(H, i), r, u)
    split = pairs.splitter(x)
    for q in range(r.shape[0]):
        s, e = pairs.two_sum(r[q], -H.d[q])
        p, c = pairs.two_product(H.g[q], s, split)
        r[q], u[q] = pairs.two_sum(p, c + H.g[q] * (e + u[q]))
    for i in range(H.Ct.shape[0]):
        s, e = pairs.row_dot(H.Ct, i, r, _height(H, i), a, b)
        hi[i], c = pairs.two_sum(hi[i], s)
        lo[i] += c + e + _column_dot(H, i, u)


@jit_inline
def _refines_by_step_factor(H: Factor) -> bool:
    return True


@jit
def _fit_norm_factor(H: Factor, v: FloatArray) -> float:
    r = H.r
    _apply(H, v[: H.Ct.shape[0]], r)
    s = 0.0
    for q in range(r.shape[0]):
        s += H.g[q] * r[q] * r[q]
    return np.sqrt(s)  # type: ignore[no-any-return]


@jit
def _fit_cost_factor(H: Factor, x: FloatArray) -> float:
    r = H.r
    _apply(H, x[: H.Ct.shape[0]], r)
    s = 0.0
    for q in range(r.shape[0]):
        miss = r[q] - H.d[q]
        s += H.g[q] * miss * miss
    return 0.5 * s + H.rest[0]  # type: ignore[no-any-return]


@jit_inline
def _rank_floor_factor(H: Factor, eps: float) -> float:
    return (FACTOR_RANK * eps) * (FACTOR_RANK * eps)


@jit_inline
def _offset_norm_factor(H: Factor) -> float:
    out = 0.0
    for i in range(H.e.shape[0]):
        out = max(out, H.e[i])
    return out


@jit_inline
def _fit_target_factor(H: Factor) -> FloatArray:
    return H.b


@jit_inline
def _add_apply_t(H: Factor, y: FloatArray, out: FloatArray) -> None:
    """``out += Cᵀ y``."""
    s = H.s
    _apply_t(H, y, s)
    for i in range(s.shape[0]):
        out[i] += s[i]


@jit_inline
def _mul_add_factor(H: Factor, x: FloatArray, out: FloatArray) -> None:
    r = H.r
    _apply(H, x, r)
    for q in range(r.shape[0]):
        r[q] *= H.g[q]
    _add_apply_t(H, r, out)  # out += Cᵀ G C x


@jit_inline
def _prepare_dot_factor(H: Factor, x: FloatArray) -> None:
    u = H.u  # u = G C x
    _apply(H, x, u)
    for q in range(u.shape[0]):
        u[q] *= H.g[q]


@jit_inline
def _prepare_gather_factor(H: Factor, perm: Int32Array, v: FloatArray, count: int) -> None:
    u = H.u  # u = G Σ_t C[:, perm[t]] v[t]
    for q in range(u.shape[0]):
        u[q] = 0.0
    for t in range(count):
        vt = v[t]
        if vt != 0.0:
            i = perm[t]
            col = H.Ct[i, : _height(H, i)]
            for q in range(col.shape[0]):
                u[q] += col[q] * vt
    for q in range(u.shape[0]):
        u[q] *= H.g[q]


@jit_inline
def _prepare_abs_factor(H: Factor, x: FloatArray) -> None:
    u = H.u  # u = G |C||x|
    for q in range(u.shape[0]):
        u[q] = 0.0
    for i in range(H.Ct.shape[0]):
        xi = abs(x[i])
        if xi != 0.0:
            col = H.Ct[i, : _height(H, i)]
            for q in range(col.shape[0]):
                u[q] += abs(col[q]) * xi
    for q in range(u.shape[0]):
        u[q] *= H.g[q]


@jit_inline
def _row_dot_factor(H: Factor, i: int | np.integer, x: FloatArray, s0: float) -> float:
    return s0 + _column_dot(H, i, H.u)  # after prepare_dot


@jit_inline
def _row_gather_dot_factor(
    H: Factor, i: int | np.integer, perm: Int32Array, v: FloatArray, count: int, s0: float
) -> float:
    return s0 + _column_dot(H, i, H.u)  # after prepare_gather


@jit_inline
def _row_abs_dot_factor(H: Factor, i: int | np.integer, x: FloatArray, s0: float) -> float:
    # |C|ᵀG(|C||x| + |d|) bounds the rounding of CᵀG(Cx − d)
    s = s0 + H.e[i]  # after prepare_abs(H, x)
    col = H.Ct[i, : _height(H, i)]
    for q in range(col.shape[0]):
        s += abs(col[q]) * H.u[q]
    return s  # type: ignore[no-any-return]


@jit_inline
def _row_norm1_factor(H: Factor, i: int | np.integer, s0: float) -> float:
    return s0 + H.bn[i]  # type: ignore[no-any-return]


@jit_inline
def _column_axpy_factor(H: Factor, j: int | np.integer, alpha: float, y: FloatArray) -> None:
    r = H.r  # y += Cᵀ (alpha G C[:, j])
    for q in range(r.shape[0]):
        r[q] = alpha * H.g[q] * H.Ct[j, q]
    _add_apply_t(H, r, y)


@jit
def _gather_factor(H: Factor, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> None:
    for i in range(nF):
        for j in range(i, nF):
            W[i, j] = _entry_factor(H, perm[i], perm[j])
        W[i, i] += rho


@jit
def _ldl_factor(H: Factor, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> int:
    """Write the dyadic QR of ``[G^½C[:, F]; √ρ I]`` into ``W[:nF, :nF]`` (``UᵀDU = H_F + ρI``).

    Starts from ``U = I, D = ρ`` and rotates the rows of ``C`` in with their weights
    (:func:`kernels.dyadic_add_rows`). Every weight stays non-negative; with ``ρ = 0`` a
    pivot starts at zero and takes the first row that reaches it. Returns ``0``, or
    ``i + 1`` if pivot ``i`` is not positive relative to ``H[F_i, F_i] + ρ`` (the columns
    are dependent to working precision, :func:`rank_floor`), as the dense factor does.
    """
    floor = _rank_floor_factor(H, kernels.machine_eps(W))
    if rho == 0.0 and nF > H.Ct.shape[1]:
        return int(H.Ct.shape[1]) + 1  # more columns than rows
    for i in range(nF):
        for j in range(nF):
            W[i, j] = 0.0
        W[i, i] = rho
    Ct, V, g = H.Ct, H.block, H.weights
    for begin in range(0, Ct.shape[1], V.shape[0]):
        count = min(V.shape[0], Ct.shape[1] - begin)
        for r in range(nF):
            col = Ct[perm[r]]
            for q in range(count):
                V[q, r] = col[begin + q]
        for q in range(count):
            g[q] = H.g[begin + q]
        kernels.dyadic_add_rows(W, nF, V, g, count, nF, kernels.FULL_ROWS)
    for i in range(nF):
        d0 = H.cn[perm[i]] + rho
        if not (d0 > 0.0 and W[i, i] > floor * d0):
            return i + 1
    return 0


@jit
def _join_pivot_factor(
    H: Factor, i: int | np.integer, perm: Int32Array, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    """Return the pivot of variable ``i`` joining the factor, ``‖r‖² + ρ‖z‖² + ρ``.

    ``u = U⁻ᵀ h`` with ``h = C_Fᵀ c`` (``c = C[:, i]``), as the caller computed it; the fit
    is ``z = H̄_F⁻¹ h = U⁻¹ D⁻¹ u``, its residual ``r = c − C_F z``, and one corrected
    seminormal step (Björck) ``z += H̄_F⁻¹(C_Fᵀ r − ρ z)`` refines it before ``r`` is formed
    again. The Schur complement ``‖c‖² + ρ − hᵀH̄_F⁻¹h`` equals ``‖r‖² + ρ‖z‖² + ρ``: a sum of
    non-negative terms, at least ``ρ``. ``g`` (the difference form) is not used.
    """
    z, s, r, Ct = H.z, H.s, H.r, H.Ct
    mc = Ct.shape[1]
    for t in range(nF):
        z[t] = u[t]
    kernels.div_diag(W, nF, z)
    kernels.trsv_unit(W, nF, z)
    for step in range(2):
        for q in range(mc):  # r = c − C_F z
            r[q] = Ct[i, q]
        for t in range(nF):
            col = Ct[perm[t]]
            zt = z[t]
            for q in range(mc):
                r[q] -= col[q] * zt
        if step == 1:
            break
        for q in range(mc):
            r[q] *= H.g[q]
        for t in range(nF):  # s = C_Fᵀ G r − ρ z, then z += H̄_F⁻¹ s
            v = -rho * z[t]
            col = Ct[perm[t]]
            for q in range(mc):
                v += col[q] * r[q]
            s[t] = v
        kernels.ldl_solve(W, nF, s)
        for t in range(nF):
            z[t] += s[t]
    out = rho
    for q in range(mc):
        out += H.g[q] * r[q] * r[q]
    for t in range(nF):
        out += rho * z[t] * z[t]
    return out


@jit
def _definiteness_factor(
    H: Factor, perm: Int32Array, shift_strict: float, shift: float, W: FloatArray
) -> int:
    """``0`` if every pivot of the QR of ``C`` (``ρ = 0``) is well above rounding, else ``1``.

    ``CᵀC`` is positive semidefinite by construction (never ``2``). The lengths ``√d_i = R_ii``
    of the column order ``1..n`` compare with ``‖c_i‖`` as ``1/κ(C)`` does, so the test
    ``√d_i > 10·√ε·‖c_i‖`` (``FACTOR_DIRECT_MARGIN``) asks for about ``κ(C)² ε < 1/100``. That
    is not where the engine's Newton steps from ``Cᵀ(Cx − d)`` lose the accuracy of the QR factor
    (``κ(C) ε < 1/100``, :func:`fit_norm`), but where they get long enough to zigzag between
    bounds: beyond, the proximal loop finds the face and ends with a direct solve
    (:func:`prox.finish_fit`). The test of a formed ``H`` (``DIRECT_MARGIN``) stops at about
    ``κ(H) < 10¹¹``.
    """
    n = H.Ct.shape[0]
    least = FACTOR_DIRECT_MARGIN * np.sqrt(kernels.machine_eps(W))
    if H.tri:  # C = U is its own QR: the pivots are the weights
        for i in range(n):
            if not H.g[i] > least * least * H.cn[i]:
                return 1
        return 0
    for i in range(n):
        perm[i] = i
    if _ldl_factor(H, perm, n, 0.0, W) != 0:
        return 1
    for i in range(n):
        if not W[i, i] > least * least * H.cn[i]:
            return 1
    return 0


# --------------------------------------------------------------------------- H by compressed rows
# A data.Csr without the κ slot (n × n). Every read keeps the order of the dense one: rows by
# their stored entries in column order, gathers (factor order) through the scratch row, a
# column by the column index. The searches and products are data's compiled CSR functions.


@jit_inline
def _rows_csr(H: Csr) -> int:
    return int(H.shape[0])


@jit_inline
def _entries_csr(H: Csr) -> Csr:
    return H


@jit_inline
def _max_abs_csr(H: Csr) -> float:
    return data.max_abs(H)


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
def _add_term_csr(
    H: Csr, x: FloatArray, hi: FloatArray, lo: FloatArray, a: FloatArray, b: FloatArray
) -> None:
    pairs.mul_t_add(H, x, H.shape[0], hi, lo)


@jit_inline
def _fit_norm_csr(H: Csr, v: FloatArray) -> float:
    return 0.0


@jit_inline
def _fit_cost_csr(H: Csr, x: FloatArray) -> float:
    return 0.0


@jit_inline
def _rank_floor_csr(H: Csr, eps: float) -> float:
    return eps


@jit_inline
def _offset_norm_csr(H: Csr) -> float:
    return 0.0


@jit_inline
def _fit_target_csr(H: Csr) -> FloatArray:
    return H.values[:0]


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
    H: Csr, i: int | np.integer, perm: Int32Array, v: FloatArray, count: int, s0: float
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
def _prepare_gather_csr(H: Csr, perm: Int32Array, v: FloatArray, count: int) -> None:
    return None


@jit_inline
def _join_pivot_csr(
    H: Csr, i: int | np.integer, perm: Int32Array, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    return g


@jit
def _gather_csr(H: Csr, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> None:
    """:func:`_gather_dense` of a CSR ``H``: each row of the block is loaded once."""
    for i in range(nF):
        pi = np.int64(perm[i])
        data.csr_load(H, pi)
        for j in range(i, nF):
            W[i, j] = H.row[perm[j]]
        data.csr_unload(H, pi)
        W[i, i] += rho


@jit
def _ldl_csr(H: Csr, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> int:
    _gather_csr(H, perm, nF, rho, W)
    return eliminate(H, perm, nF, rho, W)


@jit
def _definiteness_csr(
    H: Csr, perm: Int32Array, shift_strict: float, shift: float, W: FloatArray
) -> int:
    n = H.shape[0]
    for i in range(n):
        perm[i] = i
    if _ldl_csr(H, perm, n, shift_strict, W) == 0:
        return 0
    if _ldl_csr(H, perm, n, shift, W) == 0:
        return 1
    return 2


# --------------------------------------------------------------------------- the interface
@by_storage(_rows_dense, (Factor, _rows_factor), (Csr, _rows_csr))
def rows(H: Metric) -> int:
    """Return the number of rows of the metric (``0``: the identity metric, no ``H``)."""
    if isinstance(H, Csr):
        return _rows_csr(H)
    if isinstance(H, Factor):
        return _rows_factor(H)
    return _rows_dense(H)


@by_storage(_entries_dense, (Factor, _entries_factor), (Csr, _entries_csr))
def entries(H: Metric) -> data.Matrix:
    """``H`` as a matrix for the row walks of :mod:`nppro.core.data` (``ldl.py``).

    A least-squares factor has no ``H`` to walk: it gives an array of the same type as a dense
    ``H``, for the compiler only. No plan is made for it, so nothing reads it.
    """
    if isinstance(H, Csr):
        return _entries_csr(H)
    if isinstance(H, Factor):
        return _entries_factor(H)
    return _entries_dense(H)


@by_storage(_max_abs_dense, (Factor, _max_abs_factor), (Csr, _max_abs_csr))
def max_abs(H: Metric) -> float:
    """``max |H[i, j]|`` (``0`` without rows)."""
    if isinstance(H, Csr):
        return _max_abs_csr(H)
    if isinstance(H, Factor):
        return _max_abs_factor(H)
    return _max_abs_dense(H)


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


@by_storage(_add_term_dense, (Factor, _add_term_factor), (Csr, _add_term_csr))
def add_term(
    H: Metric, x: FloatArray, hi: FloatArray, lo: FloatArray, a: FloatArray, b: FloatArray
) -> None:
    """``hi + lo +=`` the :func:`gradient_term`, accurately (:mod:`nppro.core.pairs`).

    ``a``, ``b`` are scratch (``pairs.LANES`` entries each).
    """
    if isinstance(H, Csr):
        _add_term_csr(H, x, hi, lo, a, b)
    elif isinstance(H, Factor):
        _add_term_factor(H, x, hi, lo, a, b)
    else:
        _add_term_dense(H, x, hi, lo, a, b)


@by_storage(_refines_by_step_dense, (Factor, _refines_by_step_factor), (Csr, _refines_by_step_csr))
def refines_by_step(H: Metric) -> bool:
    """Whether the engine refines the optimum by its Newton steps (a factor) or stops at ``φ``.

    For least squares the gradient's rounding (``Cᵀδr``) hides an error ``e`` of ``x`` along
    a direction of small singular value ``σ``: its signal ``σ²e`` is far below ``φ``'s noise,
    while the Newton step from ``Cᵀ(Cx − d)`` still corrects ``e`` (a corrected seminormal
    step). The engine takes such steps at the optimum while they at least halve in
    :func:`fit_norm`.
    """
    if isinstance(H, Csr):
        return _refines_by_step_csr(H)
    if isinstance(H, Factor):
        return _refines_by_step_factor(H)
    return _refines_by_step_dense(H)


@by_storage(_fit_norm_dense, (Factor, _fit_norm_factor), (Csr, _fit_norm_csr))
def fit_norm(H: Metric, v: FloatArray) -> float:
    """Return ``‖G^½Cv‖ = √(vᵀHv)`` for a step ``v`` (by variable), formed from ``C``.

    The size of a refining step (:func:`refines_by_step`; other storages do not refine: 0). A
    corrected seminormal step divides the error by about ``1/(κ(C)·ε)`` in this norm (Björck),
    however large ``κ(C)²`` is. In ``x`` its first steps may grow: the rounding of ``Cᵀr`` reaches
    ``x`` as ``κ(C)²ε``.
    """
    if isinstance(H, Csr):
        return _fit_norm_csr(H, v)
    if isinstance(H, Factor):
        return _fit_norm_factor(H, v)
    return _fit_norm_dense(H, v)


@by_storage(_fit_cost_dense, (Factor, _fit_cost_factor), (Csr, _fit_cost_csr))
def fit_cost(H: Metric, x: FloatArray) -> float:
    """Return ``½‖G^½(Cx − d)‖²`` over all rows of the fit (0 for the other storages).

    A sum of squares, not ``½xᵀHx − dᵀGCx + ½‖d‖²``, which cancels where the fit is good.
    """
    if isinstance(H, Csr):
        return _fit_cost_csr(H, x)
    if isinstance(H, Factor):
        return _fit_cost_factor(H, x)
    return _fit_cost_dense(H, x)


@by_storage(_rank_floor_dense, (Factor, _rank_floor_factor), (Csr, _rank_floor_csr))
def rank_floor(H: Metric, eps: float) -> float:
    """Relative pivot ``d_i/H̄_ii`` of the face factor up to which column ``i`` is dependent.

    ``eps`` for a formed ``H``, whose entries carry that error. The pivots of a
    :class:`Factor` are sums of squares of what is left of a column of ``C``, known to about
    ``eps`` before they are squared: ``(FACTOR_RANK·eps)²``.
    """
    if isinstance(H, Csr):
        return _rank_floor_csr(H, eps)
    if isinstance(H, Factor):
        return _rank_floor_factor(H, eps)
    return _rank_floor_dense(H, eps)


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


@by_storage(_fit_target_dense, (Factor, _fit_target_factor), (Csr, _fit_target_csr))
def fit_target(H: Metric) -> FloatArray:
    """``CᵀGd``, what :func:`gradient_term` subtracts from ``Hx``; empty without a fit.

    The linear term of a least-squares problem written as a QP is ``f − CᵀGd``. The scales of the
    relative tolerances are taken from that form, so that they do not depend on how the problem
    was given (:func:`rules.linear_norm`, :func:`rules.objective_terms`).
    """
    if isinstance(H, Csr):
        return _fit_target_csr(H)
    if isinstance(H, Factor):
        return _fit_target_factor(H)
    return _fit_target_dense(H)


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
    """Prepare :func:`row_dot` against ``x`` (a factor forms ``u = G C x``)."""
    if isinstance(H, Csr):
        return _prepare_dot_csr(H, x)
    if isinstance(H, Factor):
        return _prepare_dot_factor(H, x)
    return _prepare_dot_dense(H, x)


@by_storage(_prepare_gather_dense, (Factor, _prepare_gather_factor), (Csr, _prepare_gather_csr))
def prepare_gather(H: Metric, perm: Int32Array, v: FloatArray, count: int) -> None:
    """Prepare :func:`row_gather_dot` against ``v`` on ``perm[:count]``."""
    if isinstance(H, Csr):
        return _prepare_gather_csr(H, perm, v, count)
    if isinstance(H, Factor):
        return _prepare_gather_factor(H, perm, v, count)
    return _prepare_gather_dense(H, perm, v, count)


@by_storage(_prepare_dot_dense, (Factor, _prepare_abs_factor), (Csr, _prepare_dot_csr))
def prepare_abs(H: Metric, x: FloatArray) -> None:
    """Prepare :func:`row_abs_dot` against ``x`` (a factor forms ``u = G |C||x|``)."""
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
    H: Metric, i: int | np.integer, perm: Int32Array, v: FloatArray, count: int, s0: float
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
    """``s0 + Σ_{j<nh} |H[i, j]|``, ``j`` ascending (a rounding bound; ``|C|ᵀG|C|``)."""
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


@by_storage(_gather_dense, (Factor, _gather_factor), (Csr, _gather_csr))
def gather(H: Metric, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> None:
    """Write the upper triangle of ``H[F,F] + ρI`` into ``W[:nF,:nF]`` (``F = perm[:nF]``)."""
    if isinstance(H, Csr):
        _gather_csr(H, perm, nF, rho, W)
    elif isinstance(H, Factor):
        _gather_factor(H, perm, nF, rho, W)
    else:
        _gather_dense(H, perm, nF, rho, W)


@by_storage(_ldl_dense, (Factor, _ldl_factor), (Csr, _ldl_csr))
def ldl_inplace(H: Metric, perm: Int32Array, nF: int, rho: float, W: FloatArray) -> int:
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
    H: Metric, i: int | np.integer, perm: Int32Array, nF: int, W: FloatArray,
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
    H: Metric, perm: Int32Array, shift_strict: float, shift: float, W: FloatArray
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
