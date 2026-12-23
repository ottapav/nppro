"""Timers around the parts of the engine, compiled in with ``NPPRO_PROFILE=1`` (else nothing).

``Workspace.prof`` holds the seconds of part ``k`` at ``[k]`` and its number of calls at
``[N_PARTS + k]``; ``PROFILE_PARTS`` names the parts in that order, and the index constants
below follow it. The indices are numpy scalars, not Python ints: numba types an int constant
passed as an argument as a literal, and :func:`timer_stop` would compile one copy per part.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from nppro._core._jit import PROFILE, clock, jit, plain_int

if TYPE_CHECKING:
    from nppro._core.workspace import Workspace

PROFILE_PARTS: tuple[str, ...] = (
    "transition", "rebuild", "solve", "residuals", "gradient", "row_activity", "ratio_test",
    "step", "activate", "release", "restore", "virtual", "finalize", "outer_loop", "start",
    "fix_var", "free_var", "add_row", "remove_row", "retest", "path", "predict",
)  # fmt: skip
N_PARTS: int = len(PROFILE_PARTS)

(
    P_TRANSITION, P_REBUILD, P_SOLVE, P_RESIDUALS, P_GRADIENT, P_ROWS, P_RATIO,
    P_STEP, P_ACTIVATE, P_RELEASE, P_RESTORE, P_VIRTUAL, P_FINALIZE, P_OUTER, P_START,
    P_FIX, P_FREE, P_ADD, P_REMOVE, P_RETEST, P_PATH, P_PREDICT,
) = map(plain_int, range(N_PARTS))  # fmt: skip


@jit
def timer_start() -> float:
    """Start a timer (``NPPRO_PROFILE=1``; otherwise compiled to nothing)."""
    if PROFILE:
        return clock()
    return 0.0


@jit
def timer_stop(w: Workspace, part: int, t0: float) -> None:
    """Add the time since ``t0`` and one call to ``part`` of ``w.prof`` (``NPPRO_PROFILE=1``)."""
    if PROFILE:
        w.prof[part] += clock() - t0
        w.prof[N_PARTS + part] += 1.0
