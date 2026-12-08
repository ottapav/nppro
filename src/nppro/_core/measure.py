"""Residuals of the original problem at the end of a solve (ROADMAP M7 item 3).

The engine decides with the residuals of the paper on the scaled problem; the
caller wants them in the units of its own problem, as benchmarks measure them.
:func:`residuals` computes them from the workspace after :func:`engine.finalize`
(``g = H̃x̃ + f̃``, multipliers of the scaled problem) and the scaling of
:mod:`nppro._core.scaling`, without allocating.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from nppro._core import kernels, scaling
from nppro._core._jit import jit
from nppro._core.workspace import DEPENDENT, FREE, Workspace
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
    r = w.tmp  # scratch: g + lam_x + Aᵀ lam_A, the stationarity residual
    for i in range(n):
        r[i] = w.g[i] + w.lam_x[i]
    kernels.gemv_t_add(w.A, w.lam_A, n, r)
    y = w.dy  # scratch: A x
    kernels.gemv(w.A, w.x, n, y)
    for i in range(n):
        s = r[i]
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
        v = max(w.lbA[j] - y[j], y[j] - w.ubA[j], 0.0) / E[j]
        primal = max(primal, v)
        lam = w.lam_A[j]
        if lam > 0.0 and w.ubA[j] < INF:
            bound_terms += lam * w.ubA[j]
        elif lam < 0.0 and w.lbA[j] > -INF:
            bound_terms += lam * w.lbA[j]
    gap = abs(lin + quad + bound_terms) / c
    return primal, dual, gap, max(fnorm, gnorm), max(abs(lin), abs(quad)) / c


@jit
def write_outputs(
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
    ``H`` here).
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
    primal, dual, gap, dscale, gscale = residuals(w, D, E, c)
    lin = 0.0
    quad = 0.0
    for i in range(n):
        lin += w.f[i] * w.x[i]
        quad += (w.g[i] - w.f[i]) * w.x[i]
    return primal, dual, gap, dscale, gscale, (0.5 * quad + lin) / c, has_cert
