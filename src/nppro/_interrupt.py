"""Ctrl-C support for ``Solver.solve`` (status ``INTERRUPTED``).

Compiled code cannot be interrupted by Python's default SIGINT handler: no bytecode runs
in it, so the handler would wait until the solve returns. While a solve runs in the main
thread the default handler is therefore replaced by one that only sets a flag in the
workspace, and the engine polls that flag every ``settings.ENGINE_TIME_CHECK`` iterations through a
call into Python (which is also what lets the handler run). A handler installed by the
application, ``SIG_IGN`` and any other thread are left alone: the solve is then not
interruptible, as before.
"""

from __future__ import annotations

import signal
import threading
from types import FrameType, TracebackType
from typing import Any

import numpy as np

from nppro._core.workspace import INTERRUPT

__all__ = ["sigint_flag"]


class sigint_flag:  # noqa: N801 (used like a function: ``with sigint_flag(cnt) as on:``)
    """Context manager: route SIGINT to ``counters[INTERRUPT]``; yields whether it did."""

    __slots__ = ("_active", "_counters", "_enabled", "_previous")

    def __init__(self, counters: np.ndarray, *, enabled: bool = True) -> None:
        self._counters = counters
        self._enabled = enabled
        self._active = False
        self._previous: Any = None

    def _handler(self, signum: int, frame: FrameType | None) -> None:
        self._counters[INTERRUPT] = 1

    def __enter__(self) -> bool:
        if not self._enabled or threading.current_thread() is not threading.main_thread():
            return False
        previous = signal.getsignal(signal.SIGINT)
        if previous is not signal.default_int_handler:
            return False
        signal.signal(signal.SIGINT, self._handler)
        self._previous = previous
        self._active = True
        return True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._active:
            signal.signal(signal.SIGINT, self._previous)
            self._active = False
