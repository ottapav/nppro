"""Residuals of the original problem at the end of a solve (docs/history.md M7 item 3).

The engine decides with the residuals of the paper on the scaled problem; the
caller wants them in the units of its own problem, as benchmarks measure them.
:func:`residuals` computes them from the point and the multipliers, without allocating. The
sums are carried in pairs (:mod:`nppro.core.pairs`), so the values are those of the point, not
of the rounding of their evaluation, and the status can rest on them. The scaling is by powers
of two: evaluated on the scaled data they are exactly those of the user's data
(:func:`nppro.kkt_residuals` uses the same sums on the latter). For least squares ``H`` is the
factor the engine works with, which has the rounding error of its factorization.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from nppro.core import certificate, data, metric, pairs, rules, scaling, wset
from nppro.core.arrays import FloatArray, Int8Array
from nppro.core.jit import jit
from nppro.core.metric import Metric
from nppro.core.scaling import Scaling
from nppro.core.settings import INF
from nppro.core.workspace import Workspace, eps_of


class Output(NamedTuple):
    """The buffers a solve writes, in the units of the problem held in the workspace.

    ``cert`` and ``ws`` hold the variables first, then the rows, without the κ slot. An empty
    ``ws``: the working set is not copied (a presolved problem maps ``w.ws`` itself).
    """

    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    cert: FloatArray
    ws: Int8Array


class Measures(NamedTuple):
    """The quality of a point in the units of the problem (:func:`residuals`)."""

    primal: float  # largest violation of lb ≤ x ≤ ub and lbA ≤ A x ≤ ubA
    violation: float  # likewise, but relative to max(1, |bound|)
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
def add_violation(primal: float, violation: float, v: float, bound: float) -> tuple[float, float]:
    """Return the largest violation, and relative to ``max(1, |bound|)``, with one more.

    ``v`` is by how much a value is beyond the ``bound`` (not: ``v ≤ 0``).
    """
    if not v > 0.0:
        return primal, violation
    return max(primal, v), max(violation, v / max(1.0, abs(bound)))


@jit
def residuals(H: Metric, w: Workspace, scale: Scaling) -> Measures:
    """Return the residuals, their scales and the objective of the unscaled problem.

    The gap is evaluated as ``|xᵀr − Σ multiplier·(value − bound)|`` (:mod:`nppro.core.pairs`), the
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
    violation = 0.0
    dual = 0.0
    gap = 0.0
    fnorm = 0.0
    gnorm = 0.0
    target = metric.fit_target(H)
    for i in range(n):
        unit = np.float64(D[i])
        primal, violation = add_violation(
            primal, violation, (w.lb[i] - w.x[i]) * unit, w.lb[i] * unit
        )
        primal, violation = add_violation(
            primal, violation, (w.x[i] - w.ub[i]) * unit, w.ub[i] * unit
        )
        s = r[i] + low[i]
        dual = max(dual, abs(s) / (c * D[i]))
        gap += w.x[i] * s
        if w.lam_x[i] != 0.0:
            gap -= w.lam_x[i] * (w.x[i] - _bound(w.lam_x[i], w.lb[i], w.ub[i]))
        fnorm = max(fnorm, abs(w.f[i] - (target[i] if i < target.shape[0] else 0.0)) / (c * D[i]))
        gnorm = max(gnorm, abs(w.g[i]) / (c * D[i]))
    data.mul(w.A, w.x, n, w.dy)
    rounding = 2.0 * (n + 2) * eps_of(w) * n * data.max_abs(w.A) * rules.norm_inf(w.x, n)
    for j in range(m):
        inside = w.lbA[j] + rounding < w.dy[j] < w.ubA[j] - rounding  # whatever rounding hides
        if inside and w.lam_A[j] == 0.0:
            continue  # it adds nothing
        y, e = pairs.row_dot(w.A, j, w.x, n, a, b)
        unit = np.float64(E[j])
        primal, violation = add_violation(
            primal, violation, ((w.lbA[j] - y) - e) / unit, w.lbA[j] / unit
        )
        primal, violation = add_violation(
            primal, violation, ((y - w.ubA[j]) + e) / unit, w.ubA[j] / unit
        )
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
    return Measures(primal, violation, dual, abs(gap) / c, max(fnorm, gnorm), size, objective / c)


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
            out.ws[n + j] = wset.public_code(w.ws[n + 1 + j], w.dep[j])
    return not certificate.is_zero(w)
