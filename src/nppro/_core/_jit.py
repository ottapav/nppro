"""Typed wrapper around ``numba.njit`` so that mypy keeps the signatures."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numba
import numpy as np

# NPPRO_TRACE=1 compiles the engine's iteration log in (engine.TRACE) and, because a
# cached compilation would not see the switch, turns the on-disk cache off.
TRACE: bool = os.environ.get("NPPRO_TRACE", "0") == "1"
# NPPRO_PROFILE=1 compiles timers around the parts of the engine in (profile.timer_start and
# timer_stop): the time and the number of calls of each part add up in Workspace.prof.
# Cache off, as above.
PROFILE: bool = os.environ.get("NPPRO_PROFILE", "0") == "1"
# NPPRO_CHECK=1 compiles the working-set invariant checks in (invariants.check, every
# iteration; diagnostics only). Cache off, as above.
CHECK: bool = os.environ.get("NPPRO_CHECK", "0") == "1"


def _drop_stale_cache() -> None:
    """Delete the on-disk cache of ``_core`` when any of its sources changed.

    numba keys a cached function on its own source file only, so after an edit of a
    callee in another module a caller would run stale machine code. A digest of every
    ``_core`` source is kept next to the cache; on a mismatch the cache is emptied
    before anything is compiled. Read-only installs are left alone (their sources do
    not change).
    """
    core = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(core.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    cache = core / "__pycache__"
    stamp = cache / "nppro_core.sha256"
    value = digest.hexdigest()
    try:
        if stamp.read_text() == value:
            return
    except OSError:
        pass
    try:
        cache.mkdir(exist_ok=True)
        for f in cache.glob("*.nb[ic]"):
            f.unlink(missing_ok=True)
        stamp.write_text(value)
    except OSError:
        pass


_drop_stale_cache()


def jit[F: Callable[..., Any]](fn: F) -> F:
    """Compile ``fn`` in nopython mode with on-disk caching (no-op if JIT is off).

    ``nogil=True``: compiled code does not hold the GIL, so solvers in different threads
    run in parallel (a :class:`~nppro.Solver` itself is not thread-safe).
    """
    return cast("F", numba.njit(cache=not (TRACE or PROFILE or CHECK), nogil=True)(fn))


def jit_inline[F: Callable[..., Any]](fn: F) -> F:
    """:func:`jit`, inlined into every caller at numba IR level (``inline="always"``).

    For functions that exist for structure, not reuse: a call that numba does not inline
    passes every array of its arguments with a reference count each, about 10 ns per array, so
    about 0.5 µs for the workspace (ROADMAP §7.1). An inlined function costs nothing.
    """
    return cast(
        "F", numba.njit(cache=not (TRACE or PROFILE or CHECK), nogil=True, inline="always")(fn)
    )


# Not ``jit``: an object-mode block under ``nogil=True`` makes numba warn. The callers hold no
# GIL; this call takes it for the moment the clock is read (and a pending signal handler runs).
@numba.njit(cache=not (TRACE or PROFILE or CHECK))
def clock() -> float:
    """``time.perf_counter()`` from compiled code (object mode: about 0.3 µs a call)."""
    with numba.objmode(t="float64"):
        t = time.perf_counter()
    return t


# numba types a Python int/bool constant passed as an argument as a *literal*, so every
# distinct value would compile its own copy of the callee. numpy scalars are typed plainly
# (int64, bool). These are declared int/bool for mypy; at run time they are numpy scalars.
TRUE: bool = cast("bool", np.True_)
FALSE: bool = cast("bool", np.False_)


def plain_int(value: int) -> int:
    """Return ``value`` as an ``int64`` scalar (not a numba literal as a compiled argument)."""
    return cast("int", np.int64(value))
