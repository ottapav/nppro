"""Calls of the C++ port through ``cpp/tests/core_calls.hpp``, compared with the reference.

For ``test_cpp_kernels.py`` and ``test_cpp_metric.py``. They run where the port has been built::

    cmake --preset gcc && cmake --build --preset gcc
    NPPRO_CPP_BUILD=build/gcc pytest tests/test_cpp_kernels.py tests/test_cpp_metric.py
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nppro.core.data import Csr
from nppro.core.metric import Factor

__all__ = ["LIBRARIES", "call", "check", "library", "require_build"]

_BUILD = os.environ.get("NPPRO_CPP_BUILD")
#: One library for each instruction set.
LIBRARIES = sorted(Path(_BUILD).resolve().glob("cpp/tests/libcore_calls_*.so")) if _BUILD else []


def require_build() -> None:
    """Skip the module that calls this unless there is a build, and numba to compare it with."""
    if _BUILD is None:
        pytest.skip("NPPRO_CPP_BUILD names no build of the C++ port", allow_module_level=True)
    if os.environ.get("NUMBA_DISABLE_JIT") == "1":
        pytest.skip("the compiled code is the reference", allow_module_level=True)
    assert LIBRARIES, f"no library of core calls in {_BUILD}"


class _Args(ctypes.Structure):
    """``CoreArgs`` of ``cpp/tests/core_calls.hpp``."""

    _fields_ = [
        ("array", ctypes.c_void_p * 32),
        ("rows", ctypes.c_ssize_t * 32),
        ("cols", ctypes.c_ssize_t * 32),
        ("integer", ctypes.c_ssize_t * 16),
        ("number", ctypes.c_double * 8),
        ("bits", ctypes.c_int),
        ("single", ctypes.c_int),
        ("storage", ctypes.c_char),
        ("result", ctypes.c_double * 2),
    ]


def library(path: Path) -> ctypes.CDLL:
    """Load a library of core calls."""
    return ctypes.CDLL(str(path))


def _leaves(v: Any) -> Iterator[Any]:
    """Yield the arrays and numbers of an argument: a struct stands as its fields."""
    if isinstance(v, tuple):
        for x in v:
            yield from _leaves(x)
    else:
        yield v


def _copy(v: Any, seen: dict[int, Any]) -> Any:
    """Copy an argument; an array that occurs twice stays one."""
    if isinstance(v, np.ndarray):
        return seen.setdefault(id(v), v.copy())
    if hasattr(v, "_fields"):
        return type(v)(*(_copy(x, seen) for x in v))
    return v


def call(lib: ctypes.CDLL, name: str, args: tuple[Any, ...]) -> tuple[float, float]:
    """Call ``module.name`` of the port, which writes the arrays in place; return its result."""
    c = _Args(bits=64, storage=b"d")
    if isinstance(args[0], (Csr, Factor)):
        c.storage = b"s" if isinstance(args[0], Csr) else b"f"
    arrays = integers = numbers = 0
    typed = False
    for a in _leaves(args):
        if isinstance(a, np.ndarray):
            c.array[arrays] = a.ctypes.data
            c.rows[arrays], c.cols[arrays] = a.shape[-2:] if a.ndim > 1 else (a.size, 1)
            if a.dtype.kind == "f" and not typed:  # the first one: H may be float32, W not
                c.bits, typed = 8 * a.itemsize, True
            arrays += 1
        elif isinstance(a, (bool, int)):
            c.integer[integers] = a
            integers += 1
        else:
            c.number[numbers] = a
            c.single |= isinstance(a, np.float32)
            numbers += 1
    assert lib.core_call(name.encode(), ctypes.byref(c)) == 0, f"{name} is not ported"
    return c.result[0], c.result[1]


def check(lib: ctypes.CDLL, reference: Any, name: str, args: tuple[Any, ...]) -> Any:
    """Make the call in both; the result and every array must have the same bits."""
    ours, theirs = (
        tuple(_copy(v, seen) for v in args) for seen in (dict[int, Any](), dict[int, Any]())
    )
    returned = getattr(reference, name)(*ours)
    full = f"{reference.__name__.rsplit('.', 1)[1]}.{name}"
    result = call(lib, full, theirs)
    if returned is not None:
        expected = returned if isinstance(returned, tuple) else (returned,)
        np.testing.assert_array_equal(result[: len(expected)], expected, err_msg=full)
    for k, (a, b) in enumerate(zip(_leaves(ours), _leaves(theirs), strict=True)):
        if isinstance(a, np.ndarray):
            assert a.tobytes() == b.tobytes(), f"{full}: array {k} differs"
    return returned
