"""Residuals of the original problem at the end of a solve (ROADMAP M7 item 3).

The engine decides with the residuals of the paper on the scaled problem; the
caller wants them in the units of its own problem, as benchmarks measure them.
:func:`residuals` computes them from the workspace after :func:`engine.finalize`
(``g = H̃x̃ + f̃``, multipliers of the scaled problem) and the scaling of
:mod:`nppro._core.scaling`, without allocating.
"""

from __future__ import annotations

from nppro._core._jit import jit
from nppro._core.workspace import Workspace
from nppro._typing import FloatArray

INF = float("inf")


@jit
def residuals(
    w: Workspace, D: FloatArray, E: FloatArray, c: float
) -> tuple[float, float, float, float, float]:
    """Return ``(primal, dual, gap, dual_scale, gap_scale)`` of the unscaled problem.

    * ``primal``: largest violation of ``lb ≤ x ≤ ub`` and ``lbA ≤ A x ≤ ubA``;
    * ``dual``: ``‖H x + f + lam_x + Aᵀ lam_A‖∞``;
    * ``gap``: ``|xᵀHx + fᵀx + Σ bound·multiplier|`` over the finite bounds;
    * ``dual_scale = max(‖f‖∞, ‖H x + f‖∞)`` and ``gap_scale = max(|fᵀx|, |xᵀHx|)``, the
      sizes the relative tolerance multiplies.
    """
    n = D.shape[0]
    m = E.shape[0]
    primal = 0.0
    for i in range(n):
        v = max(w.lb[i] - w.x[i], w.x[i] - w.ub[i], 0.0) * D[i]
        primal = max(primal, v)
    dual = 0.0
    fnorm = 0.0
    gnorm = 0.0
    lin = 0.0
    quad = 0.0
    bound_terms = 0.0
    for i in range(n):
        s = w.g[i] + w.lam_x[i]
        for j in range(m):
            s += w.A[j, i] * w.lam_A[j]
        dual = max(dual, abs(s) / (c * D[i]))
        fnorm = max(fnorm, abs(w.f[i]) / (c * D[i]))
        gnorm = max(gnorm, abs(w.g[i]) / (c * D[i]))
        lin += w.f[i] * w.x[i]
        quad += (w.g[i] - w.f[i]) * w.x[i]
        lam = w.lam_x[i]
        if lam > 0.0 and w.ub[i] < INF:
            bound_terms += lam * w.ub[i]
        elif lam < 0.0 and w.lb[i] > -INF:
            bound_terms += lam * w.lb[i]
    for j in range(m):
        y = 0.0
        for i in range(n):
            y += w.A[j, i] * w.x[i]
        v = max(w.lbA[j] - y, y - w.ubA[j], 0.0) / E[j]
        primal = max(primal, v)
        lam = w.lam_A[j]
        if lam > 0.0 and w.ubA[j] < INF:
            bound_terms += lam * w.ubA[j]
        elif lam < 0.0 and w.lbA[j] > -INF:
            bound_terms += lam * w.lbA[j]
    gap = abs(lin + quad + bound_terms) / c
    return primal, dual, gap, max(fnorm, gnorm), max(abs(lin), abs(quad)) / c
