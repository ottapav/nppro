"""Changes of the working set, in one place.

``w.ws`` holds, for each constraint ``k`` (variable ``k < n'``, row ``j = k − n'``), whether it
is active and at which bound (``LOWER``, ``UPPER``, ``FIXED`` for an equality or a pinned
constraint; ``FREE`` = inactive). For an active row, ``w.dep`` records what was measured about
it on the current face (``workspace.DEP_*``); whether it is in the factor is ``w.rpos[j] >= 0``
(``face.py``). Every change of a code goes through :func:`set_code`, so ``ws`` and ``dep`` stay
in step, and the code of an active constraint is always the bound it sits at: callers pass
the side, equalities become ``FIXED`` here.
"""

from __future__ import annotations

from nppro._core._jit import jit, plain_int
from nppro._core.workspace import DEP_NONE, FIXED, FREE, LOWER, UPPER, Workspace

# The codes as numpy scalars, for constant arguments of set_code (a Python int constant would
# compile one copy of it per value: see engine.P_*).
TO_FREE, TO_LOWER, TO_UPPER, TO_FIXED = map(plain_int, (FREE, LOWER, UPPER, FIXED))


@jit
def set_code(w: Workspace, k: int, code: int) -> None:
    """Make constraint ``k`` active at the bound ``code`` (``LOWER``/``UPPER``/``FIXED``) or free.

    An equality (``lo == hi``) is always ``FIXED``. A row that changes starts as a candidate
    for the factor (``DEP_NONE``).
    """
    if code == FREE:
        w.ws[k] = FREE
    else:
        w.ws[k] = FIXED if w.lo[k] == w.hi[k] else code
    n1 = w.W.shape[0]
    if k >= n1:
        w.dep[k - n1] = DEP_NONE


@jit
def margin(tol: float, bound: float) -> float:
    """Distance within which a value counts as "at" ``bound``: ``tol·max(1, |bound|)``."""
    return tol * max(1.0, abs(bound))
