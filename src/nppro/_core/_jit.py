"""Typed wrapper around ``numba.njit`` so that mypy keeps the signatures."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any, cast

import numba

# NPPRO_TRACE=1 compiles the engine's iteration log in (engine.TRACE) and, because a
# cached compilation would not see the switch, turns the on-disk cache off.
TRACE: bool = os.environ.get("NPPRO_TRACE", "0") == "1"
# NPPRO_PROFILE=1 compiles timers around the parts of the engine in (engine.tick/tock): the
# time and the number of calls of each part add up in Workspace.prof. Cache off, as above.
PROFILE: bool = os.environ.get("NPPRO_PROFILE", "0") == "1"


def jit[F: Callable[..., Any]](fn: F) -> F:
    """Compile ``fn`` in nopython mode with on-disk caching (no-op if JIT is off)."""
    return cast("F", numba.njit(cache=not (TRACE or PROFILE))(fn))


@jit
def clock() -> float:
    """``time.perf_counter()`` from compiled code (object mode: about 0.3 µs a call)."""
    with numba.objmode(t="float64"):
        t = time.perf_counter()
    return t
