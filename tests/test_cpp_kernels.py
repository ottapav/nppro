"""The kernels of the C++ port against the compiled reference, on random arguments (class A).

The recorded calls (``cpp/tests/test_kernels.cpp``) hold every kernel at one size. Here the sizes
vary, so that every remainder of the unrolled loops occurs. Runs where the port has been built::

    cmake --preset gcc && cmake --build --preset gcc
    NPPRO_CPP_BUILD=build/gcc pytest tests/test_cpp_kernels.py
"""

from __future__ import annotations

import ctypes
import inspect
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nppro.core import kernels
from nppro.core.arrays import DType, FloatArray

BUILD = os.environ.get("NPPRO_CPP_BUILD")
if BUILD is None:
    pytest.skip("NPPRO_CPP_BUILD does not name a build of the C++ port", allow_module_level=True)
if os.environ.get("NUMBA_DISABLE_JIT") == "1":
    pytest.skip("the compiled code is the reference", allow_module_level=True)

ROUNDS = 150
LIBRARIES = sorted(Path(BUILD).resolve().glob("cpp/tests/libkernel_calls_*.so"))


class KernelArgs(ctypes.Structure):
    """``KernelArgs`` of ``cpp/tests/kernel_calls.hpp``."""

    _fields_ = [
        ("array", ctypes.c_void_p * 4),
        ("rows", ctypes.c_ssize_t * 4),
        ("cols", ctypes.c_ssize_t * 4),
        ("integer", ctypes.c_ssize_t * 4),
        ("number", ctypes.c_double * 3),
    ]


def _call(library: ctypes.CDLL, name: str, args: tuple[Any, ...]) -> float:
    c = KernelArgs()
    arrays = integers = numbers = 0
    bits = 64
    for a in args:
        if isinstance(a, np.ndarray):
            c.array[arrays] = a.ctypes.data
            c.rows[arrays], c.cols[arrays] = a.shape if a.ndim == 2 else (a.size, 1)
            bits = 8 * a.itemsize
            arrays += 1
        elif isinstance(a, int):
            c.integer[integers] = a
            integers += 1
        else:
            c.number[numbers] = a
            numbers += 1
    result = ctypes.c_double()
    assert library.kernel_call(name.encode(), bits, ctypes.byref(c), ctypes.byref(result)) == 0
    return result.value


def _cases(rng: np.random.Generator, dtype: DType) -> dict[str, tuple[Any, ...]]:
    """One call of every kernel that takes arrays, with random sizes."""
    n, p = int(rng.integers(1, 80)), int(rng.integers(1, 40))
    m, rows = int(rng.integers(1, 40)), int(rng.integers(1, 11))
    k, first = int(rng.integers(0, n)), int(rng.integers(0, n))
    eps = float(np.finfo(dtype).eps)

    def draw(*shape: int) -> FloatArray:
        out: FloatArray = np.asarray(rng.standard_normal(shape), dtype=dtype)
        return out

    def factor(size: int, width: int) -> FloatArray:
        M = np.triu(draw(size, width) / np.sqrt(size), 1)
        M[np.arange(size), np.arange(size)] = np.exp(draw(size))
        out: FloatArray = M.astype(dtype)
        return out

    W, L = factor(n, n + p), np.ascontiguousarray(factor(n, n).T)
    y = draw(m)
    y[rng.random(m) < 0.3] = 0.0  # rows that are skipped
    entering = draw(rows, n + p)
    entering[:, :first] = 0.0
    weights = np.asarray(np.exp(draw(rows)) * (rng.random(rows) < 0.8), dtype=dtype)
    v = draw(n + p)
    with_v = W.copy()
    kernels.dyadic_add_row(with_v, n, v.copy(), 1.0)
    return {
        "machine_eps": (W,),
        "diag_ratio": (W, n),
        "kappa": (W, n),
        "dependent_tol2": (W, n, 1e-9, eps),
        "trsv_unit": (W, n, draw(n)),
        "trsv_unit_t": (W, n, draw(n)),
        "div_diag": (W, n, draw(n)),
        "ldl_solve": (W, n, draw(n)),
        "gemv_xt": (W, n, p, draw(n), draw(p)),
        "gemv_x": (W, n, p, draw(p), draw(n)),
        "gemv": (draw(m, n), draw(n), n, draw(m)),
        "gemv_t_add": (draw(m, n), y, n, draw(n)),
        "dyadic_delete": (W, k, n, W, n, n + p),  # one matrix twice, as in the solver
        "trmv_unit": (L, draw(n), draw(n)),
        "trmv_unit_t_add": (L, draw(n), draw(n)),
        "dyadic_add_row": (W, n, draw(n + p), 0.5),
        "dyadic_add_rows": (W, n, entering, weights, rows, n + p, first),
        "dyadic_remove_row": (with_v, n, v, 1.0, draw(n + p), draw(n), eps),
        "scale_into": (draw(m, n), draw(m), draw(n), 0.25, draw(m, n)),
    }


def _cases_with_small_weights(rng: np.random.Generator) -> dict[str, tuple[Any, ...]]:
    """The kernels that rotate, with weights that would underflow (``kernels._settle``)."""
    cases = _cases(rng, np.float64)
    W, n = cases["dyadic_delete"][0].copy(), cases["dyadic_delete"][2]
    size = 10.0 ** -rng.uniform(0, 95, n)
    W[np.arange(n), np.arange(n)] = 1.0
    W[:n] *= 1.0 / size[:, None]  # rows of ordinary size with small leading entries
    W[np.arange(n), np.arange(n)] = size**2
    _, k, _, _, begin, end = cases["dyadic_delete"]
    _, _, V, g, rows, nc, first = cases["dyadic_add_rows"]
    small = 10.0 ** -rng.uniform(0, 140, rows)
    return {
        "dyadic_delete": (W, k, n, W, begin, end),
        "dyadic_add_row": (W, n, V[0] / small[0], float(small[0] ** 2)),
        "dyadic_add_rows": (W, n, V / small[:, None], g * small**2, rows, nc, first),
    }


def _copies(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Copy the arrays; one that occurs twice stays one."""
    copies = {id(a): a.copy() for a in args if isinstance(a, np.ndarray)}
    return tuple(copies.get(id(a), a) for a in args)


def test_every_kernel_with_arrays_is_compared() -> None:
    names = {
        name
        for name, f in vars(kernels).items()
        if hasattr(f, "py_func") and not name.startswith("_")
        if "FloatArray" in str(inspect.signature(f.py_func))
    }
    assert set(_cases(np.random.default_rng(0), np.float64)) == names


def test_the_build_has_the_libraries() -> None:
    assert LIBRARIES, f"no library of kernel calls in {BUILD}"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("path", LIBRARIES, ids=lambda p: p.stem.rsplit("_", 1)[1])
def test_the_port_gives_the_bits_of_the_reference(path: Path, dtype: DType) -> None:
    library = ctypes.CDLL(str(path))
    rng = np.random.default_rng(7)
    for i in range(2 * ROUNDS):
        small = i >= ROUNDS and dtype is np.float64
        cases = _cases_with_small_weights(rng) if small else _cases(rng, dtype)
        for name, args in cases.items():
            ours, theirs = _copies(args), _copies(args)
            returned = getattr(kernels, name)(*ours)
            result = _call(library, name, theirs)
            assert returned is None or returned == result, name
            for a, b in zip(ours, theirs, strict=True):
                if isinstance(a, np.ndarray):
                    assert a.tobytes() == b.tobytes(), name
