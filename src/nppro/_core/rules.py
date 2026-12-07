"""Pure decision rules of the active-set loop (ROADMAP §6.2, §6.4).

Small compiled functions on the workspace: the box ratio test, the activation
of blocking variables, the chopped residual and the release of wrongly signed
constraints. They know nothing about the loop or about the factor; the engine
combines them. M3 adds the affine counterparts.

Multiplier convention: ``H x + f + lam_x + Aᵀ lam_A = 0`` and ``lam_x = −g``
(box-only), so at a variable fixed at its lower bound the gradient must be
non-negative, and at an upper bound non-positive. A violation of that sign is
the chopped residual ``β``.
"""

from __future__ import annotations

from nppro._core._jit import jit
from nppro._core.workspace import FIXED, FREE, LOWER, NF, UPPER, Workspace
from nppro._typing import FloatArray

INF = float("inf")


@jit
def norm_inf(v: FloatArray, n: int) -> float:
    """Return ``max |v[:n]|`` (0 for ``n = 0``)."""
    out = 0.0
    for i in range(n):
        a = abs(v[i])
        if a > out:
            out = a
    return out


@jit
def free_residual_norm(w: Workspace) -> float:
    """Return ``‖φ‖∞`` from the last ``solve``: ``φ = −(Hd)_F`` (position-indexed)."""
    return norm_inf(w.hd, w.cnt[NF])


@jit
def face_gradient_norm(w: Workspace) -> float:
    """Return ``max |g_i|`` over the free variables (``φ`` at a face minimizer, box-only)."""
    out = 0.0
    for r in range(w.cnt[NF]):
        a = abs(w.g[w.perm[r]])
        if a > out:
            out = a
    return out


@jit
def chopped_residual_norm(w: Workspace, n: int) -> float:
    """Return ``‖β_x‖∞``, the largest wrong-sign gradient at an active bound (box-only)."""
    out = 0.0
    for i in range(n):
        c = w.ws[i]
        v = 0.0
        if c == LOWER:
            v = -w.g[i]
        elif c == UPPER:
            v = w.g[i]
        if v > out:
            out = v
    return out


@jit
def release_box(w: Workspace, n: int, tol: float, single: bool) -> int:
    """Release variables whose gradient has the wrong sign by more than ``tol``.

    With ``single`` set only the violator of lowest index is released (Bland's
    rule, used after a stall). Returns the number of released variables.
    """
    count = 0
    for i in range(n):
        c = w.ws[i]
        v = 0.0
        if c == LOWER:
            v = -w.g[i]
        elif c == UPPER:
            v = w.g[i]
        if v > tol:
            w.ws[i] = FREE
            count += 1
            if single:
                break
    return count


@jit
def max_step_box(w: Workspace) -> tuple[float, int]:
    """Largest ``α ≥ 0`` with ``x + α d`` inside the box, over the free variables.

    Returns ``(α, r)`` where ``r`` is the factor position of the variable that
    limits the step (``-1`` and ``inf`` if none does).
    """
    alpha = INF
    arg = -1
    for r in range(w.cnt[NF]):
        i = w.perm[r]
        dr = w.d[r]
        a = INF
        if dr < 0.0:
            lo = w.lb[i]
            if lo > -INF:
                a = (lo - w.x[i]) / dr
        elif dr > 0.0:
            hi = w.ub[i]
            if hi < INF:
                a = (hi - w.x[i]) / dr
        if a < 0.0:
            a = 0.0
        if a < alpha:
            alpha = a
            arg = r
    return alpha, arg


@jit
def activate_blocking(H: FloatArray, w: Workspace, n: int, arg: int, tol: float) -> int:
    """Fix the free variables that sit at a bound after a blocked step.

    The variable at position ``arg`` is always fixed; any other free variable
    that moved toward a bound and ended within ``tol·max(1, |bound|)`` of it is
    fixed too (ties). Each fixed variable is snapped to its bound, and the
    gradient is corrected for the snap. Returns the number of fixed variables.
    """
    count = 0
    for r in range(w.cnt[NF]):
        i = w.perm[r]
        dr = w.d[r]
        code = 0
        bound = 0.0
        lo = w.lb[i]
        hi = w.ub[i]
        if dr < 0.0 and lo > -INF and (r == arg or w.x[i] - lo <= tol * max(1.0, abs(lo))):
            code = LOWER
            bound = lo
        elif dr > 0.0 and hi < INF and (r == arg or hi - w.x[i] <= tol * max(1.0, abs(hi))):
            code = UPPER
            bound = hi
        if code != 0:
            delta = bound - w.x[i]
            if delta != 0.0:
                w.x[i] = bound
                for j in range(n):
                    w.g[j] += delta * H[j, i]
            w.ws[i] = code
            count += 1
    return count


@jit
def mark_fixed(w: Workspace, n: int) -> None:
    """Mark equality variables (``lb == ub``) as ``FIXED`` and snap them to the bound."""
    for i in range(n):
        if w.lb[i] == w.ub[i]:
            w.x[i] = w.lb[i]
            w.ws[i] = FIXED
