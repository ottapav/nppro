"""Changes of the working set, in one place.

``w.ws`` holds, for each constraint ``k`` (variable ``k < n'``, row ``j = k − n'``), whether it
is active and at which bound (``LOWER``, ``UPPER``, ``FIXED`` for an equality or a pinned
constraint; ``FREE`` = inactive). For an active row, ``w.dep`` records what was measured about
it on the current face (``workspace.DEP_*``); whether it is in the factor is ``w.rpos[j] >= 0``
(``face.py``). Every change of a code goes through :func:`set_code`, so ``ws`` and ``dep`` stay
in step (:func:`relabel` only names the bound of an active constraint anew), and the code of an
active constraint is always the bound it sits at: callers pass the side, equalities become
``FIXED`` here.
"""

from __future__ import annotations

from nppro._core._jit import jit, plain_int
from nppro._core.settings import INF
from nppro._core.workspace import (
    DEP_BLOCKED,
    DEP_FLOOR,
    DEP_MEASURED,
    DEP_NONE,
    DEP_UNRESOLVED,
    DEPENDENT,
    FIXED,
    FREE,
    LOWER,
    UPPER,
    Workspace,
    n_vars,
)

# The codes as numpy scalars, for constant arguments of set_code (a Python int constant would
# compile one copy of it per value: see engine.P_*).
TO_FREE, TO_LOWER, TO_UPPER, TO_FIXED = map(plain_int, (FREE, LOWER, UPPER, FIXED))


@jit
def set_code(w: Workspace, k: int, code: int) -> None:
    """Make constraint ``k`` active at the bound ``code`` (``LOWER``/``UPPER``/``FIXED``) or free.

    An equality (``lo == hi``) is always ``FIXED``. A row that changes starts as a candidate
    for the factor: an equality under the rounding test alone (``DEP_BLOCKED``), an inequality
    under the conditioning test (``DEP_NONE``).
    """
    if code == FREE:
        w.ws[k] = FREE
    else:
        w.ws[k] = FIXED if w.lo[k] == w.hi[k] else code
    n1 = n_vars(w)
    if k >= n1:
        w.dep[k - n1] = DEP_BLOCKED if w.ws[k] == FIXED else DEP_NONE


@jit
def relabel(w: Workspace, k: int, code: int) -> None:
    """Name the bound of the active constraint ``k`` anew, after its range changed around it.

    It stays active, so what was measured about it stays true (``dep`` is kept).
    """
    w.ws[k] = code


@jit
def public_code(code: int, dep: int) -> int:
    """Return the code of a row in ``Result.working_set``: ``DEPENDENT`` if it was found so.

    From what was measured (``dep``), not from the factor, which a solve may drop at its end.
    """
    if code != FREE and dep in (DEP_FLOOR, DEP_MEASURED, DEP_UNRESOLVED):
        return DEPENDENT
    return code


@jit
def margin(tol: float, bound: float) -> float:
    """Distance within which a value counts as "at" ``bound``: ``tol·max(1, |bound|)``."""
    return tol * max(1.0, abs(bound))


@jit
def toward(value: float, lo: float, hi: float, s: float, tol: float) -> int:
    """Return the bound a constraint moving at rate ``s`` has reached (within margin), or FREE.

    ``LOWER`` if ``s < 0`` and ``value − lo ≤ margin(tol, lo)``, ``UPPER`` if ``s > 0`` and
    ``hi − value ≤ margin(tol, hi)`` (at the bound, or beyond it). The tie test of every
    activation: the ratio test's (``rules.activate``) and the projected path's.
    """
    if s < 0.0:
        if lo > -INF and value - lo <= margin(tol, lo):
            return LOWER
    elif s > 0.0 and hi < INF and hi - value <= margin(tol, hi):
        return UPPER
    return FREE


@jit
def at_bound(value: float, lo: float, hi: float, tol: float) -> int:
    """Return the bound ``value`` is at (within ``margin``; the lower one first), or ``FREE``."""
    if lo > -INF and value - lo <= margin(tol, lo):
        return LOWER
    if hi < INF and hi - value <= margin(tol, hi):
        return UPPER
    return FREE
