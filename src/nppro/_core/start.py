"""Feasible start (ROADMAP §6.5). M2: the box part; M4 adds the Phase I LP."""

from __future__ import annotations

from nppro._core._jit import jit
from nppro._core.workspace import FIXED, FREE, LOWER, UPPER, Workspace

INF = float("inf")


@jit
def box_start(w: Workspace, n: int, tol: float) -> bool:
    """Clip ``x`` into the box and derive the working set from the clipped point.

    Variables within ``tol·max(1, |bound|)`` of a bound become active (and are
    snapped to it), equalities (``lb == ub``) become ``FIXED``, the rest are
    free. The κ slot (index ``n``) is pinned at zero and ``FIXED``. Returns
    ``False`` if some ``lb > ub`` (the problem is infeasible).
    """
    for i in range(n):
        lo = w.lb[i]
        hi = w.ub[i]
        if lo > hi:
            return False
        xi = w.x[i]
        if xi < lo:
            xi = lo
        elif xi > hi:
            xi = hi
        code = FREE
        if lo == hi:
            code = FIXED
        elif lo > -INF and xi <= lo + tol * max(1.0, abs(lo)):
            code = LOWER
            xi = lo
        elif hi < INF and xi >= hi - tol * max(1.0, abs(hi)):
            code = UPPER
            xi = hi
        w.x[i] = xi
        w.ws[i] = code
    w.x[n] = 0.0
    w.lb[n] = 0.0
    w.ub[n] = 0.0
    w.ws[n] = FIXED
    return True
