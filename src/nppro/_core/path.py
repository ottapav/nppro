"""Projected line search of a box-only pass: many bounds per Newton direction (ROADMAP §4.3, D4).

The thesis' projected line search (Alg. 4) follows the piecewise linear path
``x(α) = P(x + α d)`` of the Newton direction ``d`` of the face and stops at its first local
minimizer, so one Newton solve can activate many variables. :func:`rules.ratio_test` stops at
the first breakpoint instead and the engine solves again on the new face (the H-metric
projection, D4): one solve and one factor update, ``O(n_F²)`` each, per bound. With no
active affine row the Euclidean projection is cheap, because it only zeroes the component
``d_i`` of the variable that has reached its bound. The engine uses this search when there are
no rows (``m = 0``) and the metric is ``H + ρI`` (a QP); affine rows, LP and Bland's rule
(after a stall) keep the ratio test.

On a segment (between two breakpoints, ``d`` the current direction, ``g`` the gradient at its
start) the objective is ``φ + s·gᵀd + ½s²·dᵀ(H + ρI)d``; the search stops at the minimizer of
the segment if it lies inside, else it passes the breakpoint, fixes that variable and goes on.
It also stops if the slope after fixing a variable is not negative (a local minimizer at the
breakpoint) or no variable moves. The first segment is the Newton step: its minimizer is the
step 1 exactly (``g_Fᵀd = −dᵀ(H + ρI)d``), which is also the unblocked step of the ratio-test
route. The objective is strictly lower than at the start whenever ``d`` was a descent direction.
"""

from __future__ import annotations

import numpy as np

from nppro._core._jit import jit
from nppro._core.kernels import gemv_t_add
from nppro._core.rules import breakpoint_of
from nppro._core.workspace import FREE, LOWER, NF, UPPER, Workspace
from nppro._core.wset import margin, set_code
from nppro._typing import FloatArray

INF = float("inf")


@jit
def _activate(w: Workspace, k: int, code: int) -> None:
    """Make variable ``k`` active at the bound ``code`` (``LOWER``/``UPPER``).

    One int64 index for the callee: ``perm`` holds int32, and a second argument type would
    compile a second copy of ``set_code`` (the compile-once test).
    """
    set_code(w, k, code)


@jit
def search(
    H: FloatArray, w: Workspace, rho: float, tol_primal: float, tol_dual: float
) -> tuple[bool, int, float]:
    """Move ``x`` along the projected path of the Newton direction ``w.d`` and fix what it hits.

    Needs ``w.d``/``w.hd`` of :func:`face.newton_direction` (no active rows: ``hd = (H + ρI)d``
    on the free variables, ``= −g`` there). The variables that reach a bound (passed
    breakpoints and ties within ``tol_primal·max(1, |bound|)`` at the end) are snapped to it
    and join the working set; the factor follows in :func:`face.transition`.

    ``x`` and ``g`` are updated once, at the end, from the displacement ``Δx`` of the whole path
    (``g += (H + ρI)Δx``, a pass over the rows of ``H``); until then they hold the values at
    the start. At the breakpoint of variable ``i`` the search needs only its own terms of the
    slope and the curvature, ``(H̃d)_i`` and the gradient ``g_i`` there. They follow from the
    variables fixed before it, each a sum over those (``O(#fixed)``; their breakpoints are kept
    in ``hd``).

    Returns ``(progress, fixed, length)``: whether the objective fell by more than
    ``tol_dual·max(1, |obj|)`` (the stall test of :func:`rules.step`), the number of variables
    fixed, and the path parameter reached (1 for an unblocked Newton step; 0 if a variable
    was already at its bound along ``d``).

    Scratch (the factor holds nothing in them between iterations): ``dv`` (the direction by
    variable, then the displacement), ``tmp`` (the variables fixed, as floats, the same trick
    as ``face._add_rows``), ``w`` (the breakpoint of each position, ``inf`` once passed) and
    ``hd`` (overwritten by the breakpoint of a position once it is passed).
    """
    n1 = w.W.shape[0]
    nF = w.cnt[NF]
    nh = H.shape[0]
    g = w.g
    x = w.x
    dv = w.dv
    log = w.tmp
    alpha = w.w
    obj = 0.0
    for i in range(n1):
        obj += 0.5 * (w.fk[i] + g[i]) * x[i]
        dv[i] = 0.0
    slope = 0.0
    curv = 0.0
    for r in range(nF):
        i = w.perm[r]
        di = w.d[r]
        dv[i] = di
        slope += g[i] * di
        curv += di * w.hd[r]
        alpha[r] = breakpoint_of(x[i], w.lo[i], w.hi[i], di, 0.0) if di != 0.0 else INF
    a_cur = 0.0
    decrease = 0.0
    fixed = 0
    first = True
    moving = nF
    while True:
        j = -1
        a_next = INF
        for r in range(nF):
            if alpha[r] < a_next:
                a_next = alpha[r]
                j = r
        if first:
            a_star = 1.0  # the Newton step on the face
        elif curv > 0.0:
            a_star = -slope / curv
        else:
            a_star = INF
        seg = a_next - a_cur
        if j < 0 or a_star <= seg:  # the minimizer of this segment lies inside it
            length = a_star if a_star < INF else 0.0
            decrease -= length * slope + 0.5 * length * length * curv
            a_cur += length
            break
        decrease -= seg * slope + 0.5 * seg * seg * curv
        slope += seg * curv
        a_cur = a_next
        first = False
        i = w.perm[j]
        di = dv[i]
        su = 0.0  # Σ d_k H[k, i] and Σ d_k (a_cur − a_k) H[k, i] over the variables fixed before
        sg = 0.0
        for t in range(fixed):
            v = int(log[t])
            rv = w.pos[v]
            h = H[i, v] * w.d[rv]
            su += h
            sg += h * (a_cur - w.hd[rv])
        u0 = w.hd[j]
        slope -= di * (g[i] + a_cur * u0 - sg)  # zero d_i: the slope and curvature lose it
        curv += di * (di * (H[i, i] + rho) - 2.0 * (u0 - su))
        w.hd[j] = a_cur
        log[fixed] = float(i)
        fixed += 1
        dv[i] = 0.0
        alpha[j] = INF
        moving -= 1
        if slope >= 0.0 or moving == 0:
            break
    for r in range(nF):  # the variables still moving: their displacement, or a tie at a bound
        i = w.perm[r]
        di = dv[i]
        if di == 0.0:
            continue
        lo = w.lo[i]
        hi = w.hi[i]
        xi = x[i] + a_cur * di
        if (di < 0.0 and lo > -INF and xi - lo <= margin(tol_primal, lo)) or (
            di > 0.0 and hi < INF and hi - xi <= margin(tol_primal, hi)
        ):
            log[fixed] = float(i)
            fixed += 1
        else:
            dv[i] = a_cur * di
    for t in range(fixed):  # the fixed ones go to their bound exactly
        i = int(log[t])
        up = w.d[w.pos[i]] > 0.0
        bound = w.hi[i] if up else w.lo[i]
        dv[i] = bound - x[i]
        x[i] = bound
        _activate(w, np.int64(i), UPPER if up else LOWER)  # type: ignore[arg-type]
    gemv_t_add(H, dv, nh, g)  # g += H Δx (the rows of H are the columns: H is symmetric)
    for i in range(nh):
        g[i] += rho * dv[i]
    for r in range(nF):
        i = w.perm[r]
        if w.ws[i] == FREE:
            x[i] += dv[i]
    return decrease > margin(tol_dual, obj), fixed, a_cur
