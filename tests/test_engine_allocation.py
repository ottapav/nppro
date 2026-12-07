"""The engine allocates nothing inside compiled code (ROADMAP §8)."""

from __future__ import annotations

import importlib
import tracemalloc
from typing import Any

import numba
import numpy as np
import pytest

from nppro._core import engine, start
from nppro._core.workspace import Workspace
from nppro.testing import random_qp
from planted import feasible_start

_nrt = importlib.import_module("numba.core.runtime._nrt_python")
rtsys = importlib.import_module("numba.core.runtime").rtsys
_nrt.memsys_enable_stats()

pytestmark = pytest.mark.skipif(
    getattr(numba.config, "DISABLE_JIT", False),
    reason="allocation behaviour is a property of compiled code",
)


def prepared(n: int, seed: int, active: float, m: int = 0) -> tuple[Any, Workspace]:
    problem, planted = random_qp(n, m, seed=seed, active_fraction=active)
    w = Workspace.allocate(n, m)
    w.f[:n] = problem.f
    w.lb[:n] = problem.lb
    w.ub[:n] = problem.ub
    if m:
        assert problem.A is not None
        w.A[:, :n] = problem.A
        w.lbA[:] = problem.lbA
        w.ubA[:] = problem.ubA
        w.x[:n] = feasible_start(problem, planted, np.random.default_rng(seed), "vertex")
    assert start.box_start(w, n, 1e-9)
    assert start.row_start(w, n, 1e-9) == start.ROWS_OK
    assert problem.H is not None
    return problem.H, w


def run(h: Any, w: Workspace) -> int:
    return int(engine.run(h, w, 0.0, 1e-4, 1e-9, 1e-9, 1.0, 1.0, 10_000, 100))


def allocations(h: Any, w: Workspace) -> tuple[int, int]:
    before = int(rtsys.get_allocation_stats().alloc)
    run(h, w)
    return int(rtsys.get_allocation_stats().alloc) - before, int(w.cnt[2])


def test_allocation_count_does_not_depend_on_the_amount_of_work() -> None:
    n = 60
    h0, w0 = prepared(n, 1, 0.05)
    run(*prepared(n, 0, 0.5))  # compile
    easy, easy_iters = allocations(h0, w0)
    h1, w1 = prepared(n, 2, 0.95)
    hard, hard_iters = allocations(h1, w1)
    assert hard_iters > easy_iters + 10  # genuinely more work
    assert easy == hard


def test_python_side_peak_is_small_and_flat() -> None:
    peaks = []
    for n in (20, 300):
        h, w = prepared(n, 4, 0.5)
        run(h, w)  # compile / warm
        h, w = prepared(n, 4, 0.5)
        tracemalloc.start()
        run(h, w)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert max(peaks) < 64 * 1024
    assert peaks[1] < 2 * peaks[0] + 4096, peaks


def test_allocation_count_with_affine_rows_does_not_depend_on_the_work() -> None:
    n, m = 60, 40
    run(*prepared(n, 0, 0.5, m))  # compile
    easy, easy_iters = allocations(*prepared(n, 1, 0.05, m))
    hard, hard_iters = allocations(*prepared(n, 2, 0.95, m))
    assert hard_iters > easy_iters + 5  # genuinely more work
    assert easy == hard
