"""Typed wrapper around ``numba.njit`` so that mypy keeps the signatures."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numba


def jit[F: Callable[..., Any]](fn: F) -> F:
    """Compile ``fn`` in nopython mode with on-disk caching (no-op if JIT is off)."""
    return cast("F", numba.njit(cache=True)(fn))
