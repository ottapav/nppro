"""Setup of the workspace matrices: scaling of sparse rows and the least-squares factor.

Plain Python on NumPy that runs outside the solve loop; :mod:`nppro.api` calls it from the
:class:`~nppro.api.Solver` constructor and from ``update``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from nppro._core import data, kernels, metric
from nppro._core.rows import RowFactor, readonly_rows
from nppro._typing import DType, FloatArray


def scale_rows(S: data.Csr, left: FloatArray, right: FloatArray, c: float) -> None:
    """Scale ``S`` in place as ``kernels.scale_into``: ``(c·left_i·s_ij)·right_j`` (κ unscaled)."""
    rows = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
    r = np.append(right.astype(np.float64), 1.0)  # κ's column (its slots are zero here)
    li = c * left.astype(np.float64)[rows]
    S.values[:] = (li * S.values.astype(np.float64)) * r[np.minimum(S.indices, r.size - 1)]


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
    R.add(readonly_rows(C), d.astype(np.float64))
    return R


def triangular_metric(R: RowFactor, dt: DType) -> metric.Factor:
    """Return the metric of the rows held in ``R``."""
    U, g, e = R.arrays()
    return _metric(U.astype(dt), g.astype(dt), e.astype(dt), tri=True)


def _metric(C: FloatArray, g: FloatArray, d: FloatArray, tri: bool) -> metric.Factor:
    dt = C.dtype
    mc, n = C.shape
    absC = np.abs(C)
    return metric.Factor(
        Ct=np.ascontiguousarray(C.T),
        g=g,
        d=d,
        e=(absC.T @ (g * np.abs(d))).astype(dt),
        b=(C.T @ (g * d)).astype(dt),
        cn=np.einsum("q,qi,qi->i", g, C, C).astype(dt),
        bn=(absC.T @ (g * absC.sum(axis=1))).astype(dt),
        r=np.zeros(mc, dtype=dt),
        u=np.zeros(mc, dtype=dt),
        z=np.zeros(n, dtype=dt),
        s=np.zeros(n, dtype=dt),
        tri=tri,
    )


def compressed_target(
    U: FloatArray, g: FloatArray, C: Any, d: FloatArray, D: FloatArray, c: float
) -> FloatArray | None:
    """Return the rotated target ``e`` for the factor ``U, g`` of ``C̃ = √c·C·D``, without ``Q``.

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
        de = solve_t(target - scale * (C @ (D * x)))
        root = np.sqrt(g.astype(np.float64))
        tol = math.sqrt(np.finfo(U.dtype).eps)
        if np.linalg.norm(root * de) <= tol * np.linalg.norm(root * e):
            return e + de
    return None
