"""Residuals of the original problem at the end of a solve (ROADMAP M7 item 3).

The engine decides with the residuals of the paper on the scaled problem; the
caller wants them in the units of its own problem, as benchmarks measure them.
:func:`residuals` computes them from the point and the multipliers, without allocating. The
sums are carried in pairs (:mod:`nppro._core.pairs`), so the values are those of the point, not
of the rounding of their evaluation, and the status can rest on them. The scaling is by powers
of two: evaluated on the scaled data they are exactly those of the user's data
(:func:`nppro.kkt_residuals` uses the same sums on the latter). For least squares ``H`` is the
factor the engine works with, which has the rounding error of its factorization.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from nppro._core import certificate, metric, pairs, rules, scaling
from nppro._core._jit import jit
from nppro._core.metric import Metric
from nppro._core.scaling import Scaling
from nppro._core.workspace import DEPENDENT, FREE, Workspace
from nppro._typing import FloatArray

INF = float("inf")


class Output(NamedTuple):
    """The buffers a solve writes, in the units of the problem held in the workspace.

    ``cert`` and ``ws`` hold the variables first, then the rows, without the κ slot. An empty
    ``ws``: the working set is not copied (a presolved problem maps ``w.ws`` itself).
    """

    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    cert: FloatArray
    ws: NDArray[np.int8]


class Measures(NamedTuple):
    """The quality of a point in the units of the problem (:func:`residuals`)."""

    primal: float  # largest violation of lb ≤ x ≤ ub and lbA ≤ A x ≤ ubA
    dual: float  # ‖r‖∞, r = H x + f + lam_x + Aᵀ lam_A
    gap: float  # |xᵀHx + fᵀx + Σ bound·multiplier| over the finite bounds
    dual_scale: float  # max(‖f‖∞, ‖H x + f‖∞): the relative tolerance multiplies it
    gap_scale: float  # max(|fᵀx|, |xᵀHx|): likewise
    objective: float  # ½xᵀHx + fᵀx, or ½‖Cx − d‖² + fᵀx


@jit
def _bound(lam: float, lo: float, hi: float) -> float:
    """Return the bound that the multiplier ``λ`` belongs to, 0 if it is infinite."""
    if lam > 0.0 and hi < INF:
        return hi
    if lam < 0.0 and lo > -INF:
        return lo
    return lam - lam  # zero in the precision of the data


@jit
def residuals(H: Metric, w: Workspace, scale: Scaling) -> Measures:
    """Return the residuals, their scales and the objective of the unscaled problem.

    The gap is evaluated as ``|xᵀr − Σ multiplier·(value − bound)|`` (:mod:`nppro._core.pairs`), the
    scales and the objective from the gradient ``w.g = H x + f``. For least squares ``H`` and ``f``
    are those of the problem as a QP, ``CᵀC`` and ``f − Cᵀd`` (:func:`rules.objective_terms`).
    """
    D, E, c = scale.D, scale.E, scale.c
    n = D.shape[0]
    m = E.shape[0]
    r, low = w.tmp, w.hd  # scratch
    a, b = w.sb[0], w.sb[1]  # scratch
    for i in range(n):
        r[i] = w.f[i]
        low[i] = 0.0
    pairs.add(w.lam_x, n, r, low)
    metric.add_term(H, w.x, r, low, a, b)
    pairs.mul_t_add(w.A, w.lam_A, n, r, low)
    primal = 0.0
    dual = 0.0
    gap = 0.0
    fnorm = 0.0
    gnorm = 0.0
    target = metric.fit_target(H)
    for i in range(n):
        v = max(w.lb[i] - w.x[i], w.x[i] - w.ub[i], 0.0) * D[i]
        primal = max(primal, v)
        s = r[i] + low[i]
        dual = max(dual, abs(s) / (c * D[i]))
        gap += w.x[i] * s
        if w.lam_x[i] != 0.0:
            gap -= w.lam_x[i] * (w.x[i] - _bound(w.lam_x[i], w.lb[i], w.ub[i]))
        fnorm = max(fnorm, abs(w.f[i] - (target[i] if i < target.shape[0] else 0.0)) / (c * D[i]))
        gnorm = max(gnorm, abs(w.g[i]) / (c * D[i]))
    for j in range(m):
        y, e = pairs.row_dot(w.A, j, w.x, n, a, b)
        v = max((w.lbA[j] - y) - e, (y - w.ubA[j]) + e, 0.0) / E[j]
        primal = max(primal, v)
        if w.lam_A[j] != 0.0:
            gap -= w.lam_A[j] * ((y - _bound(w.lam_A[j], w.lbA[j], w.ubA[j])) + e)
    lin, quad = rules.objective_terms(H, w, w.f, n)
    size = max(abs(lin), abs(quad)) / c
    if metric.refines_by_step(H):
        objective = metric.fit_cost(H, w.x)
        for i in range(n):
            objective += np.float64(w.f[i]) * np.float64(w.x[i])
    else:
        objective = 0.5 * quad + lin
    return Measures(primal, dual, abs(gap) / c, max(fnorm, gnorm), size, objective / c)


@jit
def write_outputs(w: Workspace, scale: Scaling, ray: bool, out: Output) -> bool:
    """Unscale the point, the multipliers and the certificate, and copy the working set.

    ``ray``: the certificate is a ray, else multipliers. Returns whether it is not zero.
    """
    D, E, c = scale.D, scale.E, scale.c
    n = D.shape[0]
    scaling.unscale(D, E, c, w.x, w.lam_x, w.lam_A, out.x, out.lam_x, out.lam_A)
    scaling.unscale_certificate(D, E, c, ray, w.cert, out.cert)
    if out.ws.shape[0] > 0:
        for i in range(n):
            out.ws[i] = w.ws[i]
        for j in range(E.shape[0]):
            code = w.ws[n + 1 + j]
            # an active row outside the factor is reported with the public code DEPENDENT
            out.ws[n + j] = DEPENDENT if code != FREE and w.rpos[j] < 0 else code
    return not certificate.is_zero(w)
