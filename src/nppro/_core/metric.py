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
  path, the update of the gradient between refreshes, the scaling), read the formed
  ``CᵀC``, and the rounding bounds read ``|C|ᵀ|C|`` and ``|C|ᵀ|d|``.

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

import functools
import inspect
from collections.abc import Callable
from typing import Any, NamedTuple, TypeVar

import numpy as np
from numba.core import types
from numba.extending import overload

from nppro._core import kernels as k
from nppro._core._jit import jit, jit_inline
from nppro._core.kernels import IntArray
from nppro._typing import FloatArray


class Factor(NamedTuple):
    """The metric ``H = CᵀC`` of least squares, with the arrays its functions use.

    ``C`` (``mc × n``) and ``d`` (``mc``) are the data; ``H`` (``n × n``) is ``CᵀC`` formed
    once, for the reads that steer the search; ``B = |C|ᵀ|C|`` and ``e = |C|ᵀ|d|`` are for
    the rounding bounds. ``r`` (``mc``), ``z`` and ``s`` (``n``) are scratch vectors of this
    metric: a solver owns its own.
    """

    H: FloatArray
    B: FloatArray
    C: FloatArray
    d: FloatArray
    e: FloatArray
    r: FloatArray
    z: FloatArray
    s: FloatArray


Metric = FloatArray | Factor
F = TypeVar("F", bound=Callable[..., Any])


def _by_storage(dense: Callable[..., Any], factor: Callable[..., Any]) -> Callable[[F], F]:
    """Make the decorated stub call ``dense`` on an array and ``factor`` on a :class:`Factor`.

    The stub gives the signature (its body is not run). In plain Python the choice is an
    ``isinstance`` test; in compiled code a numba ``overload`` makes it when the caller is
    typed, and inlines the call, so a compiled path holds one branch only.
    """

    def decorate(stub: F) -> F:
        names = list(inspect.signature(stub).parameters)
        p, h = ", ".join(names), names[0]
        ns: dict[str, Any] = {"dense": dense, "factor": factor, "Factor": Factor, "types": types}
        exec(  # the source is built from the stub's own parameter names
            f"def run({p}):\n"
            f"    return (factor if isinstance({h}, Factor) else dense)({p})\n"
            f"def typed({p}):\n"
            f"    if isinstance({h}, types.Array):\n"
            f"        def impl({p}):\n"
            f"            return dense({p})\n"
            f"    else:\n"
            f"        def impl({p}):\n"
            f"            return factor({p})\n"
            f"    return impl\n",
            ns,
        )
        overload(ns["run"], inline="always")(ns["typed"])
        return functools.update_wrapper(ns["run"], stub)  # type: ignore[return-value]

    return decorate


# --------------------------------------------------------------------------- dense H
@jit_inline
def _rows_dense(H: FloatArray) -> int:
    return int(H.shape[0])


@jit_inline
def _extra_terms_dense(H: FloatArray) -> int:
    return 0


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
def _rows_factor(M: Factor) -> int:
    return int(M.H.shape[0])


@jit_inline
def _extra_terms_factor(M: Factor) -> int:
    return int(M.C.shape[0])  # Cᵀ(Cx) sums mc terms more per component than H x


@jit_inline
def _entry_factor(M: Factor, i: int | np.integer, j: int | np.integer) -> float:
    return M.H[i, j]  # type: ignore[no-any-return]


@jit_inline
def _gradient_term_factor(M: Factor, x: FloatArray, out: FloatArray) -> None:
    n = M.H.shape[0]
    r = M.r
    k.gemv(M.C, x, n, r)
    for q in range(r.shape[0]):  # r = C x − d: the cancellation, in the space of the fit
        r[q] -= M.d[q]
    for i in range(n):
        out[i] = 0.0
    k.gemv_t_add(M.C, r, n, out)  # out = Cᵀ r


@jit_inline
def _refines_by_step_factor(M: Factor) -> bool:
    return True


@jit_inline
def _offset_norm_factor(M: Factor) -> float:
    out = 0.0
    for i in range(M.e.shape[0]):
        out = max(out, M.e[i])
    return out


@jit_inline
def _mul_add_factor(M: Factor, x: FloatArray, out: FloatArray) -> None:
    k.gemv_t_add(M.H, x, M.H.shape[0], out)


@jit_inline
def _row_dot_factor(M: Factor, i: int | np.integer, x: FloatArray, s0: float) -> float:
    return _row_dot_dense(M.H, i, x, s0)


@jit_inline
def _row_gather_dot_factor(
    M: Factor, i: int | np.integer, perm: IntArray, v: FloatArray, count: int, s0: float
) -> float:
    return _row_gather_dot_dense(M.H, i, perm, v, count, s0)


@jit_inline
def _row_abs_dot_factor(M: Factor, i: int | np.integer, x: FloatArray, s0: float) -> float:
    # |C|ᵀ(|C||x| + |d|) bounds the rounding of Cᵀ(Cx − d)
    return _row_abs_dot_dense(M.B, i, x, s0 + M.e[i])


@jit_inline
def _row_norm1_factor(M: Factor, i: int | np.integer, s0: float) -> float:
    return _row_norm1_dense(M.B, i, s0)


@jit_inline
def _column_axpy_factor(M: Factor, j: int | np.integer, alpha: float, y: FloatArray) -> None:
    _column_axpy_dense(M.H, j, alpha, y)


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
        hj = g * (d / hi)
        nu = a * g
        row = W[i, i + 1 : n]
        vt = v[i + 1 : n]
        for j in range(row.shape[0]):
            xi = vt[j]
            xj = row[j]
            vt[j] = xi - xj * a
            row[j] = (d * xj + nu * xi) / hi
        W[i, i] = hi
        g = hj
        if g == 0.0:
            return


@jit
def _ldl_factor(M: Factor, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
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
    t = M.z
    C = M.C
    for q in range(C.shape[0]):
        for r in range(nF):
            t[r] = C[q, perm[r]]
        _add_row(W, nF, t)
    for i in range(nF):
        d0 = M.B[perm[i], perm[i]] + rho  # ‖C[:, F_i]‖² + ρ
        if not (d0 > 0.0 and W[i, i] > eps * d0):
            return i + 1
    return 0


@jit
def _join_pivot_factor(
    M: Factor, i: int | np.integer, perm: IntArray, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    """Return the pivot of variable ``i`` joining the factor, ``‖r‖² + ρ‖z‖² + ρ``.

    ``u = U⁻ᵀ h`` with ``h = C_Fᵀ c`` (``c = C[:, i]``), as the caller computed it; the fit
    is ``z = H̄_F⁻¹ h = U⁻¹ D⁻¹ u``, its residual ``r = c − C_F z``, and one corrected
    seminormal step (Björck) ``z += H̄_F⁻¹(C_Fᵀ r − ρ z)`` refines it before ``r`` is formed
    again. The Schur complement ``‖c‖² + ρ − hᵀH̄_F⁻¹h`` equals ``‖r‖² + ρ‖z‖² + ρ``: a sum of
    non-negative terms, at least ``ρ``. ``g`` (the difference form) is not used.
    """
    z, s, r, C = M.z, M.s, M.r, M.C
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
    M: Factor, perm: IntArray, shift_strict: float, shift: float, W: FloatArray
) -> int:
    """``0`` if the QR of ``C`` (``ρ = 0``) has every pivot ``d_i > 100·ε·‖C[:, i]‖²``, else ``1``.

    ``CᵀC`` is positive semidefinite by construction (never ``2``). The pivots ``d_i = R_ii²``
    of the column order ``1..n`` compare with ``‖c_i‖²`` as ``1/κ(C)²`` does, so the test
    asks for about ``κ(C)² ε < 1/100``: where the engine's Newton steps from ``Cᵀ(Cx − d)``
    (corrected seminormal steps) converge to the accuracy of the QR factor. The dense test
    (``H − ρ/100·I`` positive definite) stops at ``κ(C)² < 10⁸``, much earlier.
    """
    n = M.H.shape[0]
    for i in range(n):
        perm[i] = i
    if _ldl_factor(M, perm, n, 0.0, W) != 0:
        return 1
    eps = k.machine_eps(W)
    for i in range(n):
        if not W[i, i] > DIRECT_MARGIN * eps * M.B[i, i]:
            return 1
    return 0


# --------------------------------------------------------------------------- the interface
@_by_storage(_rows_dense, _rows_factor)
def rows(H: Metric) -> int:
    """Return the number of rows of the metric (``0``: the identity metric, no ``H``)."""
    raise NotImplementedError


@_by_storage(_extra_terms_dense, _extra_terms_factor)
def extra_terms(H: Metric) -> int:
    """Terms per component of the gradient's product beyond those of ``H x`` (rounding)."""
    raise NotImplementedError


@_by_storage(_entry_dense, _entry_factor)
def entry(H: Metric, i: int | np.integer, j: int | np.integer) -> float:
    """``H[i, j]`` (``i, j < rows(H)``), in the dtype of ``H``."""
    raise NotImplementedError


@_by_storage(_gradient_term_dense, _gradient_term_factor)
def gradient_term(H: Metric, x: FloatArray, out: FloatArray) -> None:
    """``out[i]`` for ``i < nh``: ``(H x)_i`` (``kernels.gemv``), or ``(Cᵀ(Cx − d))_i``.

    The gradient is this plus ``ρx + fk``; for least squares ``fk`` holds only the linear
    term outside the fit, and ``−Cᵀd`` is never formed.
    """
    raise NotImplementedError


@_by_storage(_refines_by_step_dense, _refines_by_step_factor)
def refines_by_step(H: Metric) -> bool:
    """Whether the engine refines the optimum by its Newton steps (a factor) or stops at ``φ``.

    For least squares the gradient's rounding (``Cᵀδr``) hides an error ``e`` of ``x`` along
    a direction of small singular value ``σ``: its signal ``σ²e`` is far below ``φ``'s noise,
    while the Newton step from ``Cᵀ(Cx − d)`` still corrects ``e`` (a corrected seminormal
    step). The engine takes such steps at the optimum while they at least halve.
    """
    raise NotImplementedError


@_by_storage(_offset_norm_dense, _offset_norm_factor)
def offset_norm(H: Metric) -> float:
    """``‖|C|ᵀ|d|‖∞``, the part of the gradient term's rounding bound not scaled by ``x``.

    ``0`` for a dense ``H``.
    """
    raise NotImplementedError


@_by_storage(_mul_add_dense, _mul_add_factor)
def mul_add(H: Metric, x: FloatArray, out: FloatArray) -> None:
    """``out += H x``, as ``out[i] += Σ_j H[j, i] x[j]`` with the terms ``x[j] = 0`` skipped.

    ``kernels.gemv_t_add``: row by row of the symmetric ``H``, ``j`` ascending.
    """
    raise NotImplementedError


@_by_storage(_row_dot_dense, _row_dot_factor)
def row_dot(H: Metric, i: int | np.integer, x: FloatArray, s0: float) -> float:
    """``s0 + Σ_{j<nh} H[i, j] x[j]``, ``j`` ascending."""
    raise NotImplementedError


@_by_storage(_row_gather_dot_dense, _row_gather_dot_factor)
def row_gather_dot(
    H: Metric, i: int | np.integer, perm: IntArray, v: FloatArray, count: int, s0: float
) -> float:
    """``s0 + Σ_{t<count} H[i, perm[t]] v[t]``, ``t`` ascending."""
    raise NotImplementedError


@_by_storage(_row_abs_dot_dense, _row_abs_dot_factor)
def row_abs_dot(H: Metric, i: int | np.integer, x: FloatArray, s0: float) -> float:
    """``s0 + Σ_{j<nh} |H[i, j] x[j]|``, ``j`` ascending.

    The rounding bound of component ``i`` of the gradient term; for a factor
    ``(|C|ᵀ(|C||x| + |d|))_i``.
    """
    raise NotImplementedError


@_by_storage(_row_norm1_dense, _row_norm1_factor)
def row_norm1(H: Metric, i: int | np.integer, s0: float) -> float:
    """``s0 + Σ_{j<nh} |H[i, j]|``, ``j`` ascending (a rounding bound; ``|C|ᵀ|C|``)."""
    raise NotImplementedError


@_by_storage(_column_axpy_dense, _column_axpy_factor)
def column_axpy(H: Metric, j: int | np.integer, alpha: float, y: FloatArray) -> None:
    """``y[i] += alpha·H[i, j]`` for ``i < nh``."""
    raise NotImplementedError


@_by_storage(_ldl_dense, _ldl_factor)
def ldl_inplace(H: Metric, perm: IntArray, nF: int, rho: float, W: FloatArray) -> int:
    """Write the dyadic factor ``U, D`` of ``H[F,F] + rho I`` into ``W[:nF,:nF]``.

    ``F = perm[:nF]``; ``U`` is unit upper triangular, its diagonal holds ``D``. Returns
    ``0`` on success or ``i + 1`` if pivot ``d_i`` is not positive relative to its diagonal
    entry (not positive definite to working precision). Dense: blocked right-looking
    ``LDLᵀ``; factor: the dyadic QR of ``[C[:, F]; √ρ I]``.
    """
    raise NotImplementedError


@_by_storage(_join_pivot_dense, _join_pivot_factor)
def join_pivot(
    H: Metric, i: int | np.integer, perm: IntArray, nF: int, W: FloatArray,
    u: FloatArray, rho: float, g: float,
) -> float:  # fmt: skip
    """Return the pivot of variable ``i`` joining the factor of ``H[F,F] + ρI`` (``F = perm[:nF]``).

    ``u = U⁻ᵀ H[F, i]`` and ``g = H[i, i] + ρ − Σ u_t²/d_t`` are the caller's. Dense: ``g``;
    factor: the same Schur complement as a sum of squares (:func:`_join_pivot_factor`).
    """
    raise NotImplementedError


@_by_storage(_definiteness_dense, _definiteness_factor)
def definiteness(
    H: Metric, perm: IntArray, shift_strict: float, shift: float, W: FloatArray
) -> int:
    """Classify ``H`` by two factorization attempts on the scratch ``W`` (``perm`` set to identity).

    Returns ``0`` if ``H + shift_strict·I`` factors, else ``1`` if ``H + shift·I`` factors,
    else ``2``. A factor is classified by the QR of ``C`` (:func:`_definiteness_factor`).
    """
    raise NotImplementedError
