"""Calls of the C++ port through ``cpp/tests/core_calls.hpp``, compared with the reference.

For the tests ``test_cpp_*.py``. They run where the port has been built::

    cmake --preset gcc && cmake --build --preset gcc
    NPPRO_CPP_BUILD=build/gcc NPPRO_BACKEND=numba pytest tests/test_cpp_*.py

Several builds are separated as in ``PATH``: numba then compiles the reference only once.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inside import PARTS
from nppro.core import data, metric
from nppro.core.arrays import DType, FloatArray
from nppro.core.data import Csr, Matrix
from nppro.core.metric import Factor, Metric
from nppro.core.settings import FIT_BLOCK
from nppro.core.workspace import Workspace

__all__ = [
    "EACH", "EACH_NPPRO", "Draw", "call", "check", "library", "matrices", "metrics",
    "require_build", "sparse", "symmetric",
]  # fmt: skip

_BUILD = os.environ.get("NPPRO_CPP_BUILD")


def _each(name: str) -> pytest.MarkDecorator:
    """Run a test with the library ``name`` (``path``) of each build and instruction set."""
    paths = [
        path
        for build in (_BUILD.split(os.pathsep) if _BUILD else [])
        for path in sorted(Path(build).resolve().glob(f"cpp/tests/lib{name}_*.so"))
    ]
    assert paths or not _BUILD, f"no {name} in {_BUILD}"
    return pytest.mark.parametrize(
        "path", paths, ids=lambda p: f"{p.parents[2].name}_{p.stem.rsplit('_', 1)[1]}"
    )


#: Run a test with each library of core calls, and with each library of the C interface.
EACH, EACH_NPPRO = _each("core_calls"), _each("nppro")


def require_build(*, numba: bool = True) -> None:
    """Skip the module that calls this unless there is a build, and ``numba`` to compare it with."""
    if _BUILD is None:
        pytest.skip("NPPRO_CPP_BUILD names no build of the C++ port", allow_module_level=True)
    if numba and not PARTS:
        pytest.skip("needs NPPRO_BACKEND=numba", allow_module_level=True)


class _Args(ctypes.Structure):
    """``CoreArgs`` of ``cpp/tests/core_calls.hpp``."""

    _fields_ = [
        ("array", ctypes.c_void_p * 72),
        ("rows", ctypes.c_ssize_t * 72),
        ("cols", ctypes.c_ssize_t * 72),
        ("integer", ctypes.c_ssize_t * 20),
        ("number", ctypes.c_double * 20),
        ("bits", ctypes.c_int),
        ("single", ctypes.c_int),
        ("storage", ctypes.c_char),
        ("storage_a", ctypes.c_char),
        ("result", ctypes.c_double * 20),
    ]


def library(path: Path) -> ctypes.CDLL:
    """Load a library of core calls."""
    return ctypes.CDLL(str(path))


def _leaves(v: Any) -> Iterator[Any]:
    """Yield the arrays and numbers of an argument: a struct stands as its fields.

    A workspace stands as its sizes, its ``A`` by compressed rows and its buffers.
    """
    if isinstance(v, Workspace):
        yield from (v.x.size - 1, v.y.size)
        if isinstance(v.A, Csr):
            yield from _leaves(v.A)
        yield from (v.fbuf, v.ibuf, v.bbuf, v.cnt, v.plan)
    elif isinstance(v, tuple):
        for x in v:
            yield from _leaves(x)
    else:
        yield v


def _copy(v: Any, seen: dict[int, Any]) -> Any:
    """Copy an argument; an array that occurs twice, or ``A`` of the workspace, stays one."""
    if id(v) in seen:
        return seen[id(v)]
    if isinstance(v, Workspace):
        restore, parts = v.__reduce__()
        out = restore(*(_copy(x, {}) for x in parts))
        seen[id(v.A)] = out.A
        return out
    if isinstance(v, np.ndarray):
        return seen.setdefault(id(v), v.copy())
    if hasattr(v, "_fields"):
        return type(v)(*(_copy(x, seen) for x in v))
    return v


def _copies(args: tuple[Any, ...]) -> tuple[Any, ...]:
    seen: dict[int, Any] = {}
    done = {k: _copy(v, seen) for k, v in enumerate(args) if isinstance(v, Workspace)}
    return tuple(done[k] if k in done else _copy(v, seen) for k, v in enumerate(args))


def _storage(v: Any) -> bytes:
    return b"s" if isinstance(v, Csr) else b"f" if isinstance(v, Factor) else b"d"


def call(lib: ctypes.CDLL, name: str, args: tuple[Any, ...]) -> tuple[float, ...]:
    """Call ``module.name`` of the port, which writes the arrays in place; return its result."""
    c = _Args(bits=64, storage=_storage(args[0]), storage_a=b"d")
    for a in args:  # A of the workspace, which the port does not take again, or the second matrix
        if isinstance(a, Workspace):
            c.storage_a = _storage(a.A)
            args = tuple(v for v in args if v is not a.A)
    if len(args) > 1 and isinstance(args[1], Csr):
        c.storage_a = b"s"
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
    return tuple(c.result)


def _bits(a: Any) -> bytes:
    """Return the bytes of an array; every NaN is the same, as its sign means nothing."""
    out: bytes = (
        np.where(np.isnan(a), a.dtype.type(np.nan), a) if a.dtype.kind == "f" else a
    ).tobytes()
    return out


def check(lib: ctypes.CDLL, reference: Any, name: str, args: tuple[Any, ...]) -> Any:
    """Make the call in both; the result and every array must have the same bits.

    The arguments are not changed. ``name`` may be private in the reference (``_count``).
    """
    ours, theirs = _copies(args), _copies(args)
    returned = getattr(reference, name)(*ours)
    full = f"{reference.__name__.rsplit('.', 1)[1]}.{name.lstrip('_')}"
    result = call(lib, full, theirs)
    if returned is not None:
        expected = tuple(_leaves(returned))
        np.testing.assert_array_equal(result[: len(expected)], expected, err_msg=full)
    for k, (a, b) in enumerate(zip(_leaves(ours), _leaves(theirs), strict=True)):
        if isinstance(a, np.ndarray):
            assert _bits(a) == _bits(b), f"{full}: array {k} differs"
    return returned


# --------------------------------------------------------------------------- random arguments
class Draw:
    """Random arrays of one precision."""

    def __init__(self, rng: np.random.Generator, dtype: DType) -> None:
        self.rng = rng
        self.dtype = dtype

    def __call__(self, *shape: int) -> FloatArray:
        x = self.rng.standard_normal(shape) * (self.rng.random(shape) < 0.85)  # some zeros
        out: FloatArray = np.asarray(x, dtype=self.dtype)
        return out

    def size(self, low: int, high: int) -> int:
        return int(self.rng.integers(low, high))

    def scalars(self) -> tuple[Any, ...]:
        """A number in double precision, and one in the precision of the arrays."""
        return float(self.rng.standard_normal()), self.dtype(self.rng.standard_normal())

    def perm(self, n: int) -> Any:
        return self.rng.permutation(n).astype(np.int32)


def sparse(M: FloatArray, kappa: bool) -> Csr:
    """``M`` by compressed rows; ``kappa``: its last column is a slot of every row."""
    body = M[:, :-1] if kappa else M
    row, col = np.nonzero(body)
    indptr = np.zeros(M.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(row, minlength=M.shape[0]), out=indptr[1:])
    out = data.from_rows(indptr, col.astype(np.int64), body[row, col], body.shape[1], kappa)
    if kappa:
        for j in range(M.shape[0]):
            data.set_kappa(out, j, M[j, -1])
    return out


def matrices(draw: Draw) -> Iterator[tuple[Matrix, int, int]]:
    """``A`` in both storages: dense with a few zeros, sparse with many."""
    m, n = draw.size(1, 25), draw.size(1, 45)
    M = draw(m, n)
    yield M, m, n
    yield sparse(M * (draw.rng.random((m, n)) < 0.4), kappa=True), m, n


def symmetric(draw: Draw, n: int, rank: int) -> FloatArray:
    B = draw(rank, n)
    out: FloatArray = (B.T @ B).astype(draw.dtype)
    return np.asarray((out + out.T) / 2, dtype=draw.dtype)


def least_squares(draw: Draw, n: int, mc: int, tri: bool) -> Factor:
    """Return a fit of ``mc`` rows, or a triangle; the scratch holds numbers, not zeros.

    Two columns of the rows are often close to each other, by anything down to rounding.
    """
    if tri:
        mc = n
    Ct = np.tril(draw(n, n), -1) + np.eye(n, dtype=draw.dtype) if tri else draw(n, mc)
    if not tri and n > 1 and draw.rng.random() < 0.5:
        Ct[n - 1] = Ct[0] + 10.0 ** draw.rng.uniform(-17, -1) * draw(mc)
    weight = np.exp(draw(mc)) if tri else np.ones(mc)
    H = Factor(
        Ct=np.ascontiguousarray(Ct, dtype=draw.dtype), g=np.asarray(weight, dtype=draw.dtype),
        d=draw(mc), e=draw(n), b=draw(n), cn=draw(n), bn=draw(n), rest=abs(draw(1)), r=draw(mc),
        u=draw(mc), z=draw(n), s=draw(n), block=draw(FIT_BLOCK, n), weights=draw(FIT_BLOCK),
        tri=tri,
    )  # fmt: skip
    metric.describe(H)
    return H


def metrics(draw: Draw) -> Iterator[tuple[Metric, int]]:
    """``H`` in every storage, and the empty one of a linear program."""
    n = draw.size(1, 30)
    rank = n + 3 if draw.rng.random() < 0.7 else draw.size(1, n + 1)  # definite, or only semi
    H = symmetric(draw, n, rank)
    yield H, n
    thin = np.asarray(H * (abs(H) > 0.8) + 3.0 * np.eye(n), dtype=draw.dtype)
    yield sparse(thin, kappa=False), n
    yield least_squares(draw, n, draw.size(1, 50), tri=False), n
    yield least_squares(draw, n, 0, tri=True), n
