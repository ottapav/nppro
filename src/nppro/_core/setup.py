"""Setup of the workspace matrices: scaling of sparse rows and the least-squares factor.

Plain Python on NumPy that runs outside the solve loop, from the constructor of
:class:`~nppro.api.Solver` and from its updates. NumPy works by element here; the sums are compiled
loops (:func:`metric.describe`, :mod:`nppro._core.rows`), but for :func:`compressed_target`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from nppro._core import data, kernels, metric
from nppro._core.rows import RowFactor
from nppro._typing import DType, FloatArray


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
    out = np.empty(M.shape, dtype=M.dtype) if out is None else out  # row-major, whatever M is
    kernels.scale_into(M, left, right, c, out)
    return out


def factor_metric(
    C: FloatArray, d: FloatArray, D: FloatArray, c: float, dt: DType
) -> metric.Factor:
    """Return the scaled least-squares metric: ``C̃ = √c·C·D``, ``d̃ = √c·d``.

    Then ``½‖C̃x̃ − d̃‖² = c·½‖Cx − d‖²`` for ``x = D x̃``, and ``C̃ᵀC̃ = c·DHD`` as for ``H``.
    A tall ``C̃`` (more rows than columns) is replaced by its dyadic QR ``U, G``
    (:class:`~nppro._core.rows.RowFactor`, no ``Q``) and ``d̃`` by the rotated target ``e``:
    ``½‖Cx − d‖² = ½‖G^½(Ux − e)‖² + const``, so the accuracy is the same and every read
    costs at most ``n`` instead of ``mc``.
    """
    if C.shape[0] > C.shape[1]:
        return triangular_metric(row_factor(C, d, D, c), dt)
    Cs = (np.sqrt(c) * C.astype(np.float64) * D.astype(np.float64)).astype(dt)
    ds = (np.sqrt(c) * d.astype(np.float64)).astype(dt)
    return _metric(Cs, np.ones(Cs.shape[0], dtype=dt), ds, tri=False)


def row_factor(C: FloatArray, d: FloatArray, D: FloatArray, c: float) -> RowFactor:
    """Return the row factor of ``[C̃ | d̃]``, in float64."""
    R = RowFactor(D, math.sqrt(c))
    R.add(C, d.astype(np.float64))
    return R


def triangular_metric(R: RowFactor, dt: DType) -> metric.Factor:
    """Return the metric of the rows held in ``R``."""
    U, g, e = R.arrays()
    return _metric(U.astype(dt), g.astype(dt), e.astype(dt), tri=True, rest=R.rest)


def _metric(
    C: FloatArray, g: FloatArray, d: FloatArray, tri: bool, rest: float = 0.0
) -> metric.Factor:
    mc, n = C.shape
    zeros = [np.zeros(size, dtype=C.dtype) for size in (n, n, n, n, mc, mc, n, n)]
    e, b, cn, bn, r, u, z, s = zeros
    H = metric.Factor(
        Ct=np.ascontiguousarray(C.T), g=g, d=d, e=e, b=b, cn=cn, bn=bn,
        rest=np.full(1, rest, dtype=C.dtype), r=r, u=u, z=z, s=s, tri=tri,
    )  # fmt: skip
    metric.describe(H)
    return H


def set_target(H: metric.Factor, C: Any, d: FloatArray, D: FloatArray, c: float) -> None:
    """Replace the target ``d`` of the metric that :func:`factor_metric` made of ``C``."""
    held = metric.triangle(H)
    if held is None:
        metric.set_target(H, np.sqrt(c) * d, 0.0)
        return
    target = compressed_target(*held, C, d, D, c)  # the metric holds the QR of a tall C
    if target is None:  # C near rank deficient: the row factor of [C̃ | d̃], as at setup
        R = row_factor(C if isinstance(C, np.ndarray) else C.toarray(), d, D, c)
        target = R.arrays()[2], R.rest
    metric.set_target(H, *target)


def compressed_target(
    U: FloatArray, g: FloatArray, C: Any, d: FloatArray, D: FloatArray, c: float
) -> tuple[FloatArray, float] | None:
    """Return the rotated target ``e`` for the factor ``U, g`` of ``C̃ = √c·C·D``, without ``Q``.

    And ``½`` of the residual sum of squares of the fit, which ``U, g, e`` leave out.

    ``UᵀGU = C̃ᵀC̃``, so ``e`` solves ``UᵀG e = C̃ᵀd̃`` (the seminormal equations), whose
    error grows with ``κ(C)²``. One correction from the residual of the fit ``x = U⁻¹e``
    brings it to ``κ(C)`` (Björck). The error left is about the square of the relative
    correction, so a correction above ``√ε`` (``C`` near rank deficient) is not trusted: ``None``,
    and the caller takes ``e`` from the row factor of ``[C̃ | d̃]``, as at setup.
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
        tol = math.sqrt(np.finfo(U.dtype).eps)
        if np.linalg.norm(root * de) <= tol * np.linalg.norm(root * e):
            step = root * de  # orthogonal to the residual of the fit
            return e + de, 0.5 * max(float(r @ r) - float(step @ step), 0.0)
    return None
