"""Exact detection of a cycling run (Brent's algorithm on the state of the engine).

The engine is deterministic: from the same iterate, working set and discrete state it
takes the same steps. If the state at the start of an iteration equals an earlier one
bit for bit, the run repeats that stretch for ever. Brent's scheme keeps one snapshot,
replaced at iterations 1, 2, 4, 8, ... after the start of a run, and compares the current
state with it, so a cycle of length ``λ`` that starts after ``μ`` iterations is found within
about ``4·max(μ, 2λ)`` iterations, at the price of one copy of ``x`` and of the working
set (two arrays of the workspace) and, in the common case, a comparison that ends at
the first differing entry. A cycle is reported at the second return to the snapshot, so a
refactorization or a perturbation that changes the rounding of the one stretch is not mistaken
for a cycle.

The compared state is the iterate ``x`` (including the slot ``κ``), the working set, and the
discrete state that steers the engine: the stall count (capped where the Bland rule takes over),
the number of bound perturbations, whether the bounds are perturbed and whether proportioning
is held (:func:`state_key`). Iterations between a proportioning release and the next step of
positive length are not observed: there the engine also reads the marks ``w.rel`` of the
release, which the compared state does not hold. The observed iterations still form a
deterministic sequence (each release sets its marks afresh), so a cycle of the run is a cycle
of that sequence.
"""

from __future__ import annotations

import numpy as np

from nppro._core._jit import jit
from nppro._core.workspace import (
    CYC_HITS,
    CYC_KEY,
    CYC_LEN,
    CYC_POWER,
    CYCLED,
    Workspace,
)

CONFIRM: int = 2  # returns to the snapshot that make a cycle
KEY_STALL_CAP: int = 64  # stall counts above this are one state (the engine saturates at N_STALL)


@jit
def state_key(
    stall: int, perturbations: int | np.int64, perturbed: bool | np.bool_, hold: bool | np.bool_
) -> int:
    """Encode the discrete state of the engine in one integer."""
    s = stall if stall < KEY_STALL_CAP else KEY_STALL_CAP
    key = (s * 16 + perturbations) * 2 + (1 if perturbed else 0)
    return int(key * 2 + (1 if hold else 0))


@jit
def reset(w: Workspace) -> None:
    """Forget the snapshot (start of a run)."""
    w.cnt[CYC_POWER] = 0
    w.cnt[CYC_LEN] = 0
    w.cnt[CYC_HITS] = 0
    w.cnt[CYC_KEY] = 0
    w.cnt[CYCLED] = 0


@jit
def _equal(w: Workspace, key: int) -> bool:
    """Whether the current state equals the snapshot exactly (first difference ends it)."""
    if w.cnt[CYC_KEY] != key:
        return False
    ws = w.ws
    snap_ws = w.snap_ws
    for i in range(ws.shape[0]):
        if ws[i] != snap_ws[i]:
            return False
    x = w.x
    snap_x = w.snap_x
    for i in range(x.shape[0]):  # noqa: SIM110 (explicit loop: compiled, ends at the first difference)
        if x[i] != snap_x[i]:
            return False
    return True


@jit
def observe(w: Workspace, key: int) -> bool:
    """Record the state at the start of an iteration; return ``True`` if the run cycles."""
    if w.cnt[CYC_POWER] > 0 and _equal(w, key):
        w.cnt[CYC_HITS] += 1
        if w.cnt[CYC_HITS] >= CONFIRM:
            w.cnt[CYCLED] = 1
            return True
    w.cnt[CYC_LEN] += 1
    if w.cnt[CYC_LEN] >= w.cnt[CYC_POWER]:
        w.snap_x[:] = w.x
        w.snap_ws[:] = w.ws
        w.cnt[CYC_KEY] = key
        w.cnt[CYC_POWER] = 1 if w.cnt[CYC_POWER] == 0 else 2 * w.cnt[CYC_POWER]
        w.cnt[CYC_LEN] = 0
        w.cnt[CYC_HITS] = 0
    return False
