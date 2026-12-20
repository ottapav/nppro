"""Zero array allocation inside the compiled face operations (ROADMAP §8).

Crossing from Python into compiled code wraps each argument array in a small
reference-counted header (a fixed cost per call). Allocations *inside* compiled
code would grow with the amount of work, so the test runs a compiled driver
loop and checks that the number of runtime allocations does not depend on the
number of operations performed.
"""

from __future__ import annotations

import importlib
from typing import Any

import numba
import numpy as np
import pytest

from nppro._core import face
from nppro._core.workspace import FIXED, LOWER, UPPER, Workspace

_nrt = importlib.import_module("numba.core.runtime._nrt_python")
rtsys = importlib.import_module("numba.core.runtime").rtsys
_nrt.memsys_enable_stats()

pytestmark = pytest.mark.skipif(
    getattr(numba.config, "DISABLE_JIT", False),
    reason="allocation behaviour is a property of compiled code",
)


@numba.njit
def drive(H, A, w, tau, reps, i, j):  # type: ignore[no-untyped-def]
    """Exercise every face operation ``reps`` times."""
    for _ in range(reps):
        face.newton_direction(H, A, w)
        face.fix_var(H, w, i, tau)
        face.free_var(H, A, w, i, 0.0)
        face.remove_rows(w)
        face._add_rows(A, w, tau, H.shape[0] > 0, face.ROWS_NEW, 1, face.NO_COUNT)
        face.transition(H, A, w, 0.0, tau)
    face.reset(H, A, w, 0.0, tau)
    return 0


def runtime_allocations() -> int:
    return int(rtsys.get_allocation_stats().alloc)


def build(n: int, m: int, hmetric: bool, dtype: Any) -> tuple[Any, Workspace]:
    rng = np.random.default_rng(0)
    w = Workspace.allocate(n, m, dtype)
    w.A_dense[:] = rng.standard_normal((m, n + 1))
    q = rng.standard_normal((n, n))
    h = (q @ q.T / n + np.eye(n)).astype(dtype) if hmetric else np.zeros((0, 0), dtype=dtype)
    if hmetric:
        w.ws[n] = FIXED
    w.ws[: n // 4] = LOWER
    w.ws[n + 1 : n + 1 + m // 2] = UPPER
    assert face.reset(h, w.A, w, 0.0, 1e-4) == face.OK
    w.g[:] = rng.standard_normal(n + 1)
    return h, w


@pytest.mark.parametrize("hmetric", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_compiled_operations_do_not_allocate(hmetric: bool, dtype: Any) -> None:
    n, m = 40, 12
    h, w = build(n, m, hmetric, dtype)
    i = int(w.perm[0])  # a free variable
    j = int(w.rows[0])  # an active, independent row
    drive(h, w.A, w, 1e-4, 1, i, j)  # compile
    counts = []
    for reps in (1, 10, 50):
        before = runtime_allocations()
        drive(h, w.A, w, 1e-4, reps, i, j)
        counts.append(runtime_allocations() - before)
    assert counts[0] == counts[1] == counts[2], counts


def test_python_side_peak_does_not_grow_with_n() -> None:
    import tracemalloc

    peaks = []
    for n in (20, 200):
        h, w = build(n, n // 4, True, np.float64)
        i, j = int(w.perm[0]), int(w.rows[0])
        drive(h, w.A, w, 1e-4, 1, i, j)
        tracemalloc.start()
        drive(h, w.A, w, 1e-4, 5, i, j)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert max(peaks) < 64 * 1024
    assert peaks[1] < 2 * peaks[0] + 4096, peaks
