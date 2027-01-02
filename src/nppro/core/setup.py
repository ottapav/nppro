"""Setup of the workspace matrices: scaling of sparse rows and the least-squares factor.

Plain Python on NumPy that runs outside the solve loop, from the constructor of
:class:`~nppro.Solver` and from its updates. NumPy works by element here; the sums are compiled
loops (:func:`metric.describe`, :mod:`nppro.core.rows`), but for :func:`compressed_target`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from nppro.core import data, kernels, metric, rows, settings
from nppro.core.arrays import DType, FloatArray
from nppro.core.rows import RowFactor, Tree


def scale_rows(S: data.Csr, left: FloatArray, right: FloatArray, c: float) -> None:
    """Scale ``S`` in place as ``kernels.scale_into``: ``(c·left_i·s_ij)·right_j`` (κ unscaled)."""
    rows = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
    r = np.append(right.astype(np.float64), 1.0)  # κ's column (its slots are zero here)
    li = c * left.astype(np.float64)[rows]
    S.values[:] = (li * S.values.astype(np.float64)) * r[np.minimum(S.indices, r.size - 1)]


def scaled(
    M: data.Matrix, left: FloatArray, right: FloatArray, c: float, out: FloatArray | None = None
) -> data.Matrix:
    """Return ``c·diag(left)·M·diag(right)``: a ``Csr`` in place, an array in ``out`` (or new)."""
    if isinstance(M, data.Csr):
        scale_rows(M, left, right, c)
        return M
    M = np.ascontiguousarray(M)  # by rows, as the workspace holds it
    out = np.empty(M.shape, dtype=M.dtype) if out is None else out
    kernels.scale_into(M, left, right, c, out)
    return out


def factor_metric(
    C: FloatArray, d: FloatArray, D: FloatArray, c: float, dt: DType
) -> metric.Factor:
    """Return the scaled least-squares metric: ``C̃ = √c·C·D``, ``d̃ = √c·d``.

    Then ``½‖C̃x̃ − d̃‖² = c·½‖Cx − d‖²`` for ``x = D x̃``, and ``C̃ᵀC̃ = c·DHD`` as for ``H``.
    A tall ``C̃`` (more rows than columns) is replaced by its dyadic QR ``U, G``
    (:class:`~nppro.core.rows.RowFactor`, no ``Q``) and ``d̃`` by the rotated target ``e``:
    ``½‖Cx − d‖² = ½‖G^½(Ux − e)‖² + const``, so the accuracy is the same and every read
    costs at most ``n`` instead of ``mc``.
    """
    if C.shape[0] > C.shape[1]:
        return triangular_metric(row_factor(C, d, D, c), dt)
    Cs = (np.sqrt(c) * C.astype(np.float64) * D.astype(np.float64)).astype(dt)
    ds = (np.sqrt(c) * d.astype(np.float64)).astype(dt)
    H = _metric(np.ascontiguousarray(Cs.T), np.ones(Cs.shape[0], dtype=dt), ds, tri=False)
    metric.describe(H)
    return H


def row_factor(C: FloatArray, d: FloatArray, D: FloatArray, c: float) -> RowFactor:
    """Return the row factor of ``[C̃ | d̃]``, in float64."""
    R = RowFactor.allocate(D, math.sqrt(c))
    insert(R, C, d)
    return R


def begin_rows(fit: metric.Factor, D: FloatArray, c: float) -> RowFactor:
    """Return the row factor of the rows of ``fit``: of few rows, which it holds as they are."""
    n = D.size
    R = RowFactor.allocate(np.ones(n), 1.0)  # they are scaled
    insert(R, *metric.held_rows(fit))
    return R._replace(scale=D.astype(np.float64), s=math.sqrt(c))


def insert(R: RowFactor, C: FloatArray, d: FloatArray) -> None:
    """Rotate all rows of ``[C | d]``, in the units of the problem, into ``R``."""
    count, n = C.shape
    target = np.array(d, dtype=np.float64)  # (one type of array for the compiled call)
    rows.add(R, rows.readonly_rows(C), target, np.arange(count), Tree.allocate(count, n))


def withdraw(R: RowFactor, C: FloatArray, d: FloatArray) -> bool:
    """Take all rows of ``[C | d]`` out of ``R``; if it is singular then, ``False`` (``R`` lost)."""
    target = np.array(d, dtype=np.float64)
    return rows.remove(R, rows.readonly_rows(C), target, np.arange(C.shape[0]))


def triangular_metric(R: RowFactor, dt: DType) -> metric.Factor:
    """Return a metric with the rows held in ``R`` (:func:`metric.load_triangle`)."""
    n = R.scale.size
    H = _metric(np.zeros((n, n), dtype=dt), np.zeros(n, dtype=dt), np.zeros(n, dtype=dt), tri=True)
    metric.load_triangle(H, R.W)
    return H


def _metric(Ct: FloatArray, g: FloatArray, d: FloatArray, tri: bool) -> metric.Factor:
    """Return the metric of ``Cᵀ``, the weights and the target; ``describe`` fills the rest."""
    n, mc = Ct.shape
    zeros = [np.zeros(size, dtype=Ct.dtype) for size in (n, n, n, n, 1, mc, mc, n, n)]
    e, b, cn, bn, rest, r, u, z, s = zeros
    return metric.Factor(
        Ct=Ct, g=g, d=d, e=e, b=b, cn=cn, bn=bn, rest=rest, r=r, u=u, z=z, s=s,
        block=np.zeros((settings.FIT_BLOCK, n), dtype=Ct.dtype),
        weights=np.zeros(settings.FIT_BLOCK, dtype=Ct.dtype), tri=tri,
    )  # fmt: skip


def _sum(first: FloatArray, terms: FloatArray) -> FloatArray:
    """Return ``first + terms[0] + terms[1] + …`` in this order, as a loop adds (NumPy does not)."""
    out: FloatArray = np.add.accumulate(np.concatenate([first[None], terms]), axis=0)[-1]
    return out


def add_terms(M: FloatArray, V: FloatArray, g: FloatArray) -> FloatArray:
    """Return ``M + Σ g_q v_q v_qᵀ`` for the rows ``v_q`` of ``V``, symmetric to the bit."""
    wide = V.astype(np.float64)
    above = np.zeros(M.shape)
    for v, weight in zip(wide, g, strict=True):
        above += np.outer(v * weight, v)
    dt = M.dtype
    out: FloatArray = 0.5 * ((M + above.astype(dt)) + (M + above.T.astype(dt)))
    return out


def set_target(H: metric.Factor, C: Any, d: FloatArray, D: FloatArray, c: float) -> None:
    """Replace the target ``d`` of the metric that :func:`factor_metric` made of ``C``."""
    held = metric.triangle(H)
    if held is None:
        metric.set_target(H, np.sqrt(c) * d.astype(np.float64), 0.0)
        return
    rows = C if isinstance(C, np.ndarray) else C.toarray()
    target = compressed_target(*held, rows, d, D, c)  # the metric holds the QR of a tall C
    if target is None:  # C near rank deficient: the row factor of [C̃ | d̃], as at setup
        W = row_factor(rows, d, D, c).W
        target = W[:-1, -1], 0.5 * W[-1, -1]
    metric.set_target(H, *target)


def compressed_target(
    U: FloatArray, g: FloatArray, C: Any, d: FloatArray, D: FloatArray, c: float
) -> tuple[FloatArray, float] | None:
    """Return the rotated target ``e`` for the factor ``U, g`` of ``C̃ = √c·C·D``, without ``Q``.

    And ``½`` of the residual sum of squares of the fit, which ``U, g, e`` leave out.

    ``UᵀGU = C̃ᵀC̃``, so ``e`` solves ``UᵀG e = C̃ᵀd̃`` (the seminormal equations), with a relative
    error of about ``κ(C)·ε``. The correction ``δe`` from the residual ``r`` of the fit
    ``x = U⁻¹e`` shows it, ``|δe|/|e|``, and has the same relative error itself (Björck): what is
    left is about ``|δe|/|e|·|r|``. A factor of ``[C̃ | d̃]`` makes an error of ``ε·|d̃|``, whatever
    the conditioning. Where more than ``TARGET_ERROR`` times that is left, the result is ``None``,
    and the caller takes ``e`` from the row factor, as at setup. With active bounds the solution is
    that of fewer columns, which may be far better conditioned than ``C``: there the error of ``e``
    would show.
    Every sum has the order of ``setup.hpp``.
    """
    s, n, dt = math.sqrt(c), U.shape[0], U.dtype
    D, C, d = D.astype(np.float64), C.astype(np.float64), d.astype(np.float64)
    U, g = U.astype(np.float64), g.astype(np.float64)
    zero = np.zeros(1)

    def solve_t(v: FloatArray) -> FloatArray:  # (UᵀG)⁻¹ C̃ᵀ v
        out = s * D * _sum(np.zeros(n), C * v[:, None])
        for i in range(1, n):
            out[i] = _sum(out[i : i + 1], -(U[:i, i] * out[:i])[:, None])[0]
        return out / g

    with np.errstate(all="ignore"):  # a singular C: the test below fails then
        e = solve_t(s * d)
        x = e.copy()
        for i in range(n - 2, -1, -1):  # U⁻¹e
            x[i] = _sum(x[i : i + 1], -(U[i, i + 1 :] * x[i + 1 :])[:, None])[0]
        x *= D
        r = s * (d - _sum(np.zeros(d.size), (C * x).T))
        de = solve_t(r)
        correction = _sum(zero, (g * de * de)[:, None])[0]
        size = _sum(zero, (g * e * e)[:, None])[0]
        rest = _sum(zero, (r * r)[:, None])[0]
        total = _sum(zero, ((s * d) * (s * d))[:, None])[0]
        limit = settings.TARGET_ERROR * float(np.finfo(dt).eps)
        if math.sqrt(correction) * math.sqrt(rest) <= limit * math.sqrt(total) * math.sqrt(size):
            return e + de, 0.5 * max(rest - correction, 0.0)
    return None
