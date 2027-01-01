"""What several test files need of the inside: engine state, storage, the core, allocations."""

from __future__ import annotations

import importlib

import numba
import numpy as np
import pytest

from nppro import Solver
from nppro.convex._engine_run import EngineRun
from nppro.convex._reference import ReferenceSolver
from nppro.core import data
from nppro.core.arrays import FloatArray
from nppro.core.backend import BACKEND

#: A solve is compiled, by numba or as C++.
JIT = BACKEND == "cpp" or not getattr(numba.config, "DISABLE_JIT", False)
#: So are the functions behind it, one by one. (The C++ core offers those only that Python calls.)
PARTS = JIT and BACKEND == "numba"
#: Checks a property of the machine code: allocation, speed.
compiled_only = pytest.mark.skipif(not JIT, reason="a property of compiled code")
#: Replaces a function or constant that compiled code has built in, or needs a compiled variant that
#: is not worth a minute in every job (``test_compile.py`` compiles them all).
python_only = pytest.mark.skipif(JIT, reason="needs NPPRO_BACKEND=numba NUMBA_DISABLE_JIT=1")

_rtsys = importlib.import_module("numba.core.runtime").rtsys
importlib.import_module("numba.core.runtime._nrt_python").memsys_enable_stats()


def allocations() -> int:
    """Number of allocations that compiled code has made so far."""
    return int(_rtsys.get_allocation_stats().alloc)


def engine_run(solver: Solver | ReferenceSolver) -> EngineRun:
    """The workspace, scaled data, weights and output buffers of a solver of the reference."""
    assert isinstance(solver, ReferenceSolver)
    return solver._eng


def csr(A: FloatArray) -> data.Csr:
    """Return the dense ``A`` (``m × n'``, the last column ``κ``) as a ``Csr``."""
    m, n1 = A.shape
    rows, cols = np.nonzero(A[:, : n1 - 1])
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=m), out=indptr[1:])
    out = data.from_rows(indptr, cols.astype(np.int64), A[rows, cols], n1 - 1, True)
    out.values[out.indptr[1:] - 1] = A[:, n1 - 1]
    return out
