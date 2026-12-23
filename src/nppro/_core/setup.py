"""Setup of the workspace matrices: scaling of sparse rows and the least-squares factor.

Plain Python on NumPy that runs outside the solve loop; :mod:`nppro.api` calls it from the
:class:`~nppro.api.Solver` constructor and from ``update``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from nppro._core import data, kernels, metric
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
    (:func:`kernels.dyadic_qr`, no ``Q``) and ``d̃`` by the rotated target ``e``:
    ``½‖Cx − d‖² = ½‖G^½(Ux − e)‖² + const``, so the accuracy is the same and every read
    costs at most ``n`` instead of ``mc``.
    """
    Cs = (np.sqrt(c) * C.astype(np.float64) * D.astype(np.float64)).astype(dt)
    ds = (np.sqrt(c) * d.astype(np.float64)).astype(dt)
    mc, n = Cs.shape
    tri = mc > n
    if tri:
        U, g, e = triangle(Cs, ds)
        Cs, ds, mc = U.astype(dt), e.astype(dt), n
        gs: FloatArray = g.astype(dt)
    else:
        gs = np.ones(mc, dtype=dt)
    absC = np.abs(Cs)
    return metric.Factor(
        Ct=np.ascontiguousarray(Cs.T),
        g=gs,
        d=ds,
        e=(absC.T @ (gs * np.abs(ds))).astype(dt),
        cn=np.einsum("q,qi,qi->i", gs, Cs, Cs).astype(dt),
        bn=(absC.T @ (gs * absC.sum(axis=1))).astype(dt),
        r=np.zeros(mc, dtype=dt),
        u=np.zeros(mc, dtype=dt),
        z=np.zeros(n, dtype=dt),
        s=np.zeros(n, dtype=dt),
        tri=tri,
    )


def triangle(C: FloatArray, d: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``U, g, e`` of the dyadic QR of ``[C | d]``, computed in float64."""
    n = C.shape[1]
    M = np.ascontiguousarray(np.column_stack([C, d]).astype(np.float64))
    W = np.zeros((n, n + 1))
    kernels.dyadic_qr(M, n, W, np.zeros(n + 1))
    U = np.triu(W[:, :n], 1)
    np.fill_diagonal(U, 1.0)
    return U, np.diagonal(W).copy(), W[:, n].copy()


def compressed_target(
    U: FloatArray, g: FloatArray, C: Any, d: FloatArray, D: FloatArray, c: float
) -> FloatArray | None:
    """Return the rotated target ``e`` for the factor ``U, g`` of ``C̃ = √c·C·D``, without ``Q``.

    ``UᵀGU = C̃ᵀC̃``, so ``e`` solves ``UᵀG e = C̃ᵀd̃`` (the seminormal equations), whose
    error grows with ``κ(C)²``. One correction from the residual of the fit ``x = U⁻¹e``
    brings it to ``κ(C)`` (Björck). The error left is about the square of the relative
    correction, so a correction above ``√ε`` (``C`` near rank deficient) is not trusted: ``None``,
    and the caller takes ``e`` from the dyadic QR of ``[C̃ | d̃]``, as at setup.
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
