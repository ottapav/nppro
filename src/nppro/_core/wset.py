"""Changes of the working set of the affine rows, in one place.

``w.ws`` holds, for each constraint, whether it is active and at which bound (``LOWER``,
``UPPER``, ``FIXED`` for an equality or a pinned row; ``FREE`` = inactive). For an active
row, ``w.dep`` records what was measured about it on the current face (``workspace.DEP_*``);
whether it is in the factor is ``w.rpos[j] >= 0`` (``face.py``). Every change of a row's
membership goes through :func:`set_row`, so the two arrays stay in step, and the code of an
active row is always the bound it sits at: callers pass the side, equalities become
``FIXED`` here.
"""

from __future__ import annotations

from nppro._core._jit import jit, plain_int
from nppro._core.workspace import DEP_NONE, FIXED, FREE, LOWER, UPPER, Workspace

# The codes as numpy scalars, for constant arguments of set_row (a Python int constant would
# compile one copy of it per value: see engine.P_*).
TO_FREE, TO_LOWER, TO_UPPER, TO_FIXED = map(plain_int, (FREE, LOWER, UPPER, FIXED))


@jit
def set_row(w: Workspace, j: int, code: int) -> None:
    """Make row ``j`` active at the bound ``code`` (``LOWER``/``UPPER``/``FIXED``), or ``FREE``.

    A row that becomes active starts as a candidate for the factor (``DEP_NONE``); an
    equality (``lbA == ubA``) is always ``FIXED``.
    """
    n1 = w.W.shape[0]
    if code == FREE:
        w.ws[n1 + j] = FREE
    else:
        w.ws[n1 + j] = FIXED if w.lbA[j] == w.ubA[j] else code
    w.dep[j] = DEP_NONE


@jit
def off_factor(w: Workspace, j: int) -> bool:
    """Whether row ``j`` is outside the factor (inactive or dependent): its ``y`` is tracked."""
    return bool(w.rpos[j] < 0)
