"""Feasible start (ROADMAP §6.5). M2: the box part; M3: classify the rows; M4: Phase I LP."""

from __future__ import annotations

from nppro._core import rules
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


ROWS_OK: int = 0
ROWS_VIOLATED: int = 1  # x is outside some row bound: a Phase I is needed (M4)
ROWS_INCONSISTENT: int = 2  # some lbA > ubA: the problem is infeasible


@jit
def row_start(w: Workspace, n: int, tol: float) -> int:
    """Compute ``y = A x`` and derive the row part of the working set from it.

    A row within ``tol·max(1, |bound|)`` of a bound becomes active, an equality
    (``lbA == ubA``) becomes ``FIXED``, the rest are inactive. Returns
    ``ROWS_OK``, ``ROWS_VIOLATED`` when ``x`` lies outside a row bound by more
    than that tolerance, or ``ROWS_INCONSISTENT`` when some ``lbA > ubA``.
    """
    n1 = w.W.shape[0]
    rules.row_activity(w, n)
    out = ROWS_OK
    for j in range(w.A.shape[0]):
        lo = w.lbA[j]
        hi = w.ubA[j]
        if lo > hi:
            return ROWS_INCONSISTENT
        yj = w.y[j]
        code = FREE
        below = lo > -INF and yj < lo - tol * max(1.0, abs(lo))
        above = hi < INF and yj > hi + tol * max(1.0, abs(hi))
        if below or above:
            out = ROWS_VIOLATED
        elif lo == hi:
            code = FIXED
        elif lo > -INF and yj <= lo + tol * max(1.0, abs(lo)):
            code = LOWER
        elif hi < INF and yj >= hi - tol * max(1.0, abs(hi)):
            code = UPPER
        w.ws[n1 + j] = code
    return out
