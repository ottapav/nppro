"""The one place where tests reach into the solver: its engine state and its sparse storage."""

from __future__ import annotations

import numpy as np

from nppro import Solver
from nppro.convex._engine_run import EngineRun
from nppro.core import data
from nppro.core.arrays import FloatArray


def engine_run(solver: Solver) -> EngineRun:
    """The workspace, scaled data, weights and output buffers of ``solver``."""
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
