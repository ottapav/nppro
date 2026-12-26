"""The engine allocates nothing inside compiled code (ROADMAP §8)."""

from __future__ import annotations

import importlib
import tracemalloc
from typing import Any

import numba
import numpy as np
import pytest

from inside import engine_run
from nppro import Options, Problem, Result, Solver, Status
from nppro._core import engine, refinement, start
from nppro._core._jit import TRUE
from nppro._core.workspace import OUTER_ITER, Params, Workspace
from nppro.testing import (
    random_infeasible,
    random_lp,
    random_psd_qp,
    random_qp,
    random_unbounded_lp,
    random_unbounded_psd_qp,
)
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
    w.fk[:n] = problem.f
    w.lb[:n] = problem.lb
    w.ub[:n] = problem.ub
    if m:
        assert isinstance(problem.A, np.ndarray)
        w.A_dense[:, :n] = problem.A
        w.lbA[:] = problem.lbA
        w.ubA[:] = problem.ubA
        w.x[:n] = feasible_start(problem, planted, np.random.default_rng(seed), "vertex")
    assert start.box_start(w, n, 1e-9)
    assert start.row_start(w, 1e-9) == start.ROWS_OK
    assert problem.H is not None
    return problem.H, w


def run(h: Any, w: Workspace) -> int:
    params = Params(
        tau_dep=1e-4, tol_primal=1e-9, tol_dual=1e-9, tol_rel=1e-9,
        gamma_x=1.0, gamma_y=1.0, refactor_every=100,
    )  # fmt: skip
    return int(engine.iterate(h, w, 0.0, params, 10_000, TRUE, TRUE, TRUE))


def allocations(h: Any, w: Workspace) -> tuple[int, int]:
    before = int(rtsys.get_allocation_stats().alloc)
    run(h, w)
    return int(rtsys.get_allocation_stats().alloc) - before, int(w.cnt[2])


@pytest.mark.parametrize("m", [0, 20])
def test_allocation_count_does_not_depend_on_the_amount_of_work(m: int) -> None:
    n = 60
    h0, w0 = prepared(n, 1, 0.05, m)
    run(*prepared(n, 0, 0.5, m))  # compile
    easy, easy_iters = allocations(h0, w0)
    h1, w1 = prepared(n, 2, 0.95, m)
    hard, hard_iters = allocations(h1, w1)
    if m:  # a box-only run follows the projected path (path.py): few iterations at any activity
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


def measured_solve(solver: Solver, x0: Any = None) -> tuple[int, Result]:
    """Run ``Solver.solve`` and count the runtime allocations it caused (in the compiled driver)."""
    before = int(rtsys.get_allocation_stats().alloc)
    result = solver.solve(x0)
    return int(rtsys.get_allocation_stats().alloc) - before, result


def test_lp_solve_allocation_count_does_not_depend_on_the_work() -> None:
    n, m = 60, 40
    opts = Options(predict=False)  # a predicted LP takes about one iteration
    measured_solve(Solver(random_lp(n, m, seed=0)[0], opts))  # compile
    counts, iterations = set(), []
    for seed in range(1, 8):
        count, r = measured_solve(Solver(random_lp(n, m, seed=seed)[0], opts))
        assert r.status is Status.OPTIMAL
        counts.add(count)
        iterations.append(r.iterations)
    assert max(iterations) > min(iterations) + 5  # genuinely different amounts of work
    assert len(counts) == 1, counts


def test_phase1_allocation_count_does_not_depend_on_the_work() -> None:
    n, m = 60, 40
    problem, planted = random_lp(n, m, seed=3)
    opts = Options(predict=False)  # a prediction replaces Phase I
    measured_solve(Solver(problem, opts))  # compile
    without, r_without = measured_solve(Solver(problem, opts), planted.x)  # a feasible start
    with_p1, r_with = measured_solve(Solver(problem, opts))  # from the origin
    assert r_without.phase1_iterations == 0
    assert r_with.phase1_iterations > 5
    assert r_without.status is r_with.status is Status.OPTIMAL
    assert without == with_p1


def test_certificate_paths_allocate_like_any_other_solve() -> None:
    n, m = 40, 30
    measured_solve(Solver(random_lp(n, m, seed=0)[0]))  # compile
    optimal, _ = measured_solve(Solver(random_lp(n, m, seed=4)[0]))
    infeasible, r_inf = measured_solve(Solver(random_infeasible(n, m, seed=4)[0]))
    unbounded, r_unb = measured_solve(Solver(random_unbounded_lp(n, m, seed=4)[0]))
    assert r_inf.status is Status.INFEASIBLE
    assert r_unb.status is Status.UNBOUNDED
    assert optimal == infeasible == unbounded


def test_updating_and_resolving_allocates_the_same_every_time() -> None:
    problem, _ = random_qp(50, 20, seed=6)
    solver = Solver(problem)
    measured_solve(solver)  # compile
    counts = set()
    for k in range(5):
        solver.update(f=problem.f * (1.0 + 0.1 * k))
        counts.add(measured_solve(solver)[0])
    assert len(counts) == 1


def test_proximal_passes_allocate_nothing_beyond_the_first() -> None:
    n, m = 40, 20
    opts = Options(prox_rho=1e-2)  # a large weight: the number of passes varies
    measured_solve(Solver(random_psd_qp(n, m, rank=n // 2, seed=0)[0], opts))  # compile
    counts, passes = set(), []
    for seed in range(1, 12):
        # the compiled solve alone, with tolerances that ask for no refinement (a fixed cost)
        s = Solver(random_psd_qp(n, m, rank=n // 2, seed=seed)[0], opts)
        e = engine_run(s)
        before = int(rtsys.get_allocation_stats().alloc)
        code = refinement.minimize_refined(
            e.H, e.H0, e.w, e.weights, e.params, e.max_iter, e.scaling, e.raw, 1.0, 1.0
        ).code
        counts.add(int(rtsys.get_allocation_stats().alloc) - before)
        assert code == engine.OPTIMAL
        passes.append(int(e.w.cnt[OUTER_ITER]))
    assert max(passes) > min(passes)  # a different number of proximal passes
    assert len(counts) == 1, counts


@pytest.mark.parametrize("kind", ["penalized", "soft"])
def test_the_loops_around_the_engine_allocate_nothing_per_pass(kind: str) -> None:
    n, m = 12, 8

    def problem(seed: int) -> Problem:
        rng = np.random.default_rng(seed)
        C, y, A = rng.standard_normal((60, n)), 3 * rng.standard_normal(60), rng.random((m, n))
        if kind == "soft":
            return Problem(None, np.zeros(n), A, -1.0, ubA=0.3, C=C, lbC=y - 0.1, ubC=y + 0.1)
        rows: dict[str, Any] = {"lbA": 0.5, "ubA": 0.6, "wA": 5.0 * rng.random(m)}
        return Problem(C.T @ C, -C.T @ y, A, 0.0, wx=1.0, **rows)

    opts = Options(predict=False)
    measured_solve(Solver(problem(0), opts))  # compile
    counts, passes = set(), []
    for seed in range(1, 30):
        s = Solver(problem(seed), opts)
        count, r = measured_solve(s)
        assert r.status is Status.OPTIMAL
        counts.add(count)
        passes.append(engine_run(s).counts.passes)
    assert max(passes) > min(passes)
    assert len(counts) == 1, counts


def test_the_unbounded_semidefinite_path_allocates_like_the_others() -> None:
    n, m = 30, 15
    optimal, _ = measured_solve(Solver(random_psd_qp(n, m, rank=10, seed=2)[0]))
    unbounded, r = measured_solve(Solver(random_unbounded_psd_qp(n, m, rank=10, seed=2)[0]))
    assert r.status is Status.UNBOUNDED
    assert optimal == unbounded
