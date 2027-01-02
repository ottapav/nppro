"""What compiles the functions of the core: numba, or nothing where the C++ port runs.

Typed wrappers around ``numba.njit``, so that mypy keeps the signatures. With the C++ core
(:mod:`nppro.core.backend`) numba is not imported: Python calls the port at each
:func:`jit_entry`, and the functions behind them stay plain Python that nothing calls.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import time
import types as pytypes
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np

from nppro.core.backend import cpp

if cpp is None:
    import numba
    from numba.core import types
    from numba.extending import overload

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
if cpp is not None and (TRACE or PROFILE or CHECK):
    raise ImportError("NPPRO_TRACE, NPPRO_PROFILE and NPPRO_CHECK need NPPRO_BACKEND=numba")


def _drop_stale_cache() -> None:
    """Delete the on-disk cache of ``core`` when any of its sources changed.

    numba keys a cached function on its own source file only, so after an edit of a
    callee in another module a caller would run stale machine code. A digest of every
    ``core`` source is kept next to the cache; on a mismatch every cache of the package is emptied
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
        for f in core.parent.rglob("*.nb[ic]"):  # also of nppro.discrete, which calls the core
            f.unlink(missing_ok=True)
        stamp.write_text(value)
    except OSError:
        pass


if cpp is None:
    _drop_stale_cache()


def _compile[F: Callable[..., Any]](fn: F, **options: Any) -> F:
    if cpp is not None:
        return fn
    return cast("F", numba.njit(cache=not (TRACE or PROFILE or CHECK), **options)(fn))


def jit[F: Callable[..., Any]](fn: F) -> F:
    """Compile ``fn`` in nopython mode with on-disk caching (no-op if JIT is off).

    ``nogil=True``: compiled code does not hold the GIL, so solvers in different threads
    run in parallel (a :class:`~nppro.Solver` itself is not thread-safe).
    """
    return _compile(fn, nogil=True)


def jit_entry[F: Callable[..., Any]](fn: F) -> F:
    """:func:`jit` for a function that Python calls: the C++ core has one of the same name."""
    if cpp is None:
        return jit(fn)
    module = getattr(cpp, fn.__module__.rsplit(".", 1)[1], None)
    found = getattr(module, fn.__name__, None)
    if found is None:  # a build without NPPRO_REFERENCE: a released wheel
        return cast("F", _left_out(fn.__name__))
    return cast("F", found)


class LeftOutError(ImportError):
    """A function of the reference was called that this build of the C++ core leaves out."""


def _left_out(name: str) -> Callable[..., Any]:
    def missing(*args: Any) -> Any:
        raise LeftOutError(
            f"this build of nppro has no compiled {name}: only the tests of the reference call it; "
            "build with -C cmake.define.NPPRO_REFERENCE=ON"
        )

    return missing


def jit_inline[F: Callable[..., Any]](fn: F) -> F:
    """:func:`jit`, inlined into every caller at numba IR level (``inline="always"``).

    For functions that exist for structure, not reuse: a call that numba does not inline
    passes every array of its arguments with a reference count each, about 10 ns per array, so
    about 0.5 µs for the workspace (ROADMAP §7.1). An inlined function costs nothing, but a
    struct among its arguments is copied, with the same reference counts: inside a loop a helper
    takes the scalars it needs, inlined or not. Around the
    engine it also saves compile time: every compiled layer optimizes the code of all layers
    below it again (about a tenth of the first compilation each).
    """
    return _compile(fn, nogil=True, inline="always")


# Not ``jit``: an object-mode block under ``nogil=True`` makes numba warn. The callers hold no
# GIL; this call takes it for the moment the clock is read (and a pending signal handler runs).
@_compile
def clock() -> float:
    """``time.perf_counter()`` from compiled code (object mode: about 0.3 µs a call)."""
    with numba.objmode(t="float64"):
        t = time.perf_counter()
    return t  # noqa: RET504 - an object-mode block hands over a variable


# numba types a Python int/bool constant passed as an argument as a *literal*, so every
# distinct value would compile its own copy of the callee. numpy scalars are typed plainly
# (int64, bool). These are declared int/bool for mypy; at run time they are numpy scalars.
TRUE: bool = cast("bool", np.True_)
FALSE: bool = cast("bool", np.False_)


def plain_int(value: int) -> int:
    """Return ``value`` as an ``int64`` scalar (not a numba literal as a compiled argument)."""
    return cast("int", np.int64(value))


# ---------------------------------------------------------------- a choice of storage
F = TypeVar("F", bound=Callable[..., Any])


def _bare(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Return the Python function behind ``fn`` without its annotations.

    numba compares the parameters of an overload's typing and implementing functions,
    annotations included, and the two versions annotate their first argument differently.
    """
    py = getattr(fn, "py_func", fn)
    out = pytypes.FunctionType(
        py.__code__, py.__globals__, py.__name__, py.__defaults__, py.__closure__
    )
    out.__qualname__ = py.__qualname__
    return out


def by_storage(
    dense: Callable[..., Any], *others: tuple[type, Callable[..., Any]]
) -> Callable[[F], F]:
    """Make the decorated function run ``dense`` on an array, ``impl`` on an instance of ``cls``.

    ``others`` are ``(cls, impl)`` pairs, one per other storage of the matrix: ``H``
    (``metric.py``: an array, a least-squares ``Factor`` or a ``data.Csr``) and ``A``
    (``data.py``: an array or a ``data.Csr``). The decorated function is the plain-Python
    choice: its body tests its first argument with ``isinstance`` and calls the matching
    implementation with its own parameters. In compiled code a numba ``overload`` makes the
    choice when the caller is typed and returns the chosen function itself as the
    implementation, which numba inlines once: a compiled path holds one branch only, with no
    call in between (a wrapper that calls an inlined function is inlined twice, which numba's
    IR checks reject in large callers). All take the same parameter names, and the body must
    name every implementation; both are checked here.
    """

    def decorate(fn: F) -> F:
        if cpp is not None:
            return fn
        names = list(inspect.signature(fn).parameters)
        for impl in (dense, *(impl for _, impl in others)):
            py = getattr(impl, "py_func", impl)
            got = list(inspect.signature(py).parameters)
            if got != names:
                raise TypeError(f"{fn.__name__}: {py.__name__} takes {got}, not {names}")
            if py.__name__ not in fn.__code__.co_names:
                raise TypeError(f"{fn.__name__}: its body does not call {py.__name__}")
        d_py = _bare(dense)
        by_class = {cls: _bare(impl) for cls, impl in others}

        def typed(*args: Any) -> Callable[..., Any] | None:
            if isinstance(args[0], types.Array):
                return d_py
            cls = getattr(args[0], "instance_class", None)
            return None if cls is None else by_class.get(cls)

        typed.__signature__ = inspect.signature(d_py)  # type: ignore[attr-defined]
        overload(fn, inline="always")(typed)
        return fn

    return decorate
