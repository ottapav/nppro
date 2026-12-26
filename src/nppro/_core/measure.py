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

import numpy as np
from numpy.typing import NDArray

from nppro._core import metric, pairs, scaling
from nppro._core._jit import jit
from nppro._core.metric import Metric
from nppro._core.workspace import DEPENDENT, FREE, Workspace
from nppro._typing import FloatArray

INF = float("inf")


@jit
def _bound(lam: float, lo: float, hi: float) -> float:
    """Return the bound that the multiplier ``λ`` belongs to, 0 if it is infinite."""
    if lam > 0.0 and hi < INF:
        return hi
    if lam < 0.0 and lo > -INF:
        return lo
    return lam - lam  # zero in the precision of the data


@jit
def residuals(
    H: Metric, w: Workspace, D: FloatArray, E: FloatArray, c: float
) -> tuple[float, float, float, float, float]:
    """Return ``(primal, dual, gap, dual_scale, gap_scale)`` of the unscaled problem.

    * ``primal``: largest violation of ``lb ≤ x ≤ ub`` and ``lbA ≤ A x ≤ ubA``;
    * ``dual``: ``‖r‖∞`` with ``r = H x + f + lam_x + Aᵀ lam_A``;
    * ``gap``: ``|xᵀHx + fᵀx + Σ bound·multiplier|`` over the finite bounds, evaluated as
      ``|xᵀr − Σ multiplier·(value − bound)|`` (:mod:`nppro._core.pairs`);
    * ``dual_scale = max(‖f‖∞, ‖H x + f‖∞)`` and ``gap_scale = max(|fᵀx|, |xᵀHx|)``, the
      sizes the relative tolerance multiplies (from ``w.g = H x + f``).
    """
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
    lin = 0.0
    quad = 0.0
    for i in range(n):
        v = max(w.lb[i] - w.x[i], w.x[i] - w.ub[i], 0.0) * D[i]
        primal = max(primal, v)
        s = r[i] + low[i]
        dual = max(dual, abs(s) / (c * D[i]))
        gap += w.x[i] * s
        if w.lam_x[i] != 0.0:
            gap -= w.lam_x[i] * (w.x[i] - _bound(w.lam_x[i], w.lb[i], w.ub[i]))
        fnorm = max(fnorm, abs(w.f[i]) / (c * D[i]))
        gnorm = max(gnorm, abs(w.g[i]) / (c * D[i]))
        lin += w.f[i] * w.x[i]
        quad += (w.g[i] - w.f[i]) * w.x[i]
    for j in range(m):
        y, e = pairs.row_dot(w.A, j, w.x, n, a, b)
        v = max((w.lbA[j] - y) - e, (y - w.ubA[j]) + e, 0.0) / E[j]
        primal = max(primal, v)
        if w.lam_A[j] != 0.0:
            gap -= w.lam_A[j] * ((y - _bound(w.lam_A[j], w.lbA[j], w.ubA[j])) + e)
    return primal, dual, abs(gap) / c, max(fnorm, gnorm), max(abs(lin), abs(quad)) / c


@jit
def write_outputs(
    H: Metric,
    w: Workspace,
    D: FloatArray,
    E: FloatArray,
    c: float,
    ray: bool,
    out_x: FloatArray,
    out_lam_x: FloatArray,
    out_lam_A: FloatArray,
    out_cert: FloatArray,
    out_ws: NDArray[np.int8],
    copy_ws: bool,
) -> tuple[float, float, float, float, float, float, bool]:
    """Everything the API needs after a solve, in one compiled call.

    Unscales ``x``, the multipliers and the certificate into the output buffers, copies
    the working set (``copy_ws``, without the κ slot) and returns
    ``(primal, dual, gap, dual_scale, gap_scale, objective, has_certificate)``. The
    objective is ``(½ x̃ᵀH̃x̃ + f̃ᵀx̃)/c`` from the gradient that the residuals use; with
    scaling by powers of two it equals ``½xᵀHx + fᵀx`` of the problem (no product with
    ``H`` here). For least squares it is right up to a constant (:func:`metric.target_cost`).
    """
    n = D.shape[0]
    scaling.unscale(D, E, c, w.x, w.lam_x, w.lam_A, out_x, out_lam_x, out_lam_A)
    has_cert = False
    for i in range(w.cert.shape[0]):
        if w.cert[i] != 0.0:
            has_cert = True
            break
    scaling.unscale_certificate(D, E, c, ray, w.cert, out_cert)
    if copy_ws:
        for i in range(n):
            out_ws[i] = w.ws[i]
        for j in range(E.shape[0]):
            code = w.ws[n + 1 + j]
            # an active row outside the factor is reported with the public code DEPENDENT
            out_ws[n + j] = DEPENDENT if code != FREE and w.rpos[j] < 0 else code
    primal, dual, gap, dscale, gscale = residuals(H, w, D, E, c)
    lin = 0.0
    quad = 0.0
    for i in range(n):
        lin += w.f[i] * w.x[i]
        quad += (w.g[i] - w.f[i]) * w.x[i]
    value = 0.5 * quad + lin
    if metric.refines_by_step(H):
        value += metric.target_cost(H, w.x)
    return primal, dual, gap, dscale, gscale, value / c, has_cert
