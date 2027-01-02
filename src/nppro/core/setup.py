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


def set_target(H: metric.Factor, C: Any, d: FloatArray, D: FloatArray, c: float) -> None:
    """Replace the target ``d`` of the metric that :func:`factor_metric` made of ``C``."""
    held = metric.triangle(H)
    if held is None:
        metric.set_target(H, np.sqrt(c) * d, 0.0)
        return
    target = compressed_target(*held, C, d, D, c)  # the metric holds the QR of a tall C
    if target is None:  # C near rank deficient: the row factor of [C̃ | d̃], as at setup
        W = row_factor(C if isinstance(C, np.ndarray) else C.toarray(), d, D, c).W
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
    ``C`` is the data matrix of the problem, dense or sparse (``@``, ``.T``, ``astype``).
    """
    scale, n = np.sqrt(c), U.shape[0]
    D = D.astype(np.float64)
    C = C.astype(np.float64)
    target = scale * d
    Ud = np.ascontiguousarray(U, dtype=np.float64)  # one compiled kernel per dtype

    def solve_t(v: FloatArray) -> FloatArray:  # (UᵀG)⁻¹ C̃ᵀ v
        out: FloatArray = scale * D * (C.T @ v)
        kernels.trsv_unit_t(Ud, n, out)
        out /= g
        return out

    if np.all(g > 0.0):
        e = solve_t(target)
        x = e.copy()
        kernels.trsv_unit(Ud, n, x)
        r = target - scale * (C @ (D * x))
        de = solve_t(r)
        root = np.sqrt(g.astype(np.float64))
        step = root * de  # orthogonal to the residual of the fit
        left = np.linalg.norm(step) * np.linalg.norm(r)
        limit = settings.TARGET_ERROR * np.finfo(U.dtype).eps * np.linalg.norm(target)
        if left <= limit * np.linalg.norm(root * e):
            return e + de, 0.5 * max(float(r @ r) - float(step @ step), 0.0)
    return None
