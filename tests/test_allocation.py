"""Compiled code allocates nothing that grows with the work (ROADMAP §5).

Crossing from Python into compiled code wraps each argument array in a small reference-counted
header, a fixed cost per call. An allocation *inside* would come once per iteration, so whole solves
that take different numbers of iterations must count the same.
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from inside import allocations, compiled_only, engine_run
from nppro import Options, Problem, Result, Solver, Status, presolve
from nppro.core import presolve_map
from nppro.testing import (
    random_infeasible,
    random_lp,
    random_psd_qp,
    random_qp,
    random_unbounded_lp,
    random_unbounded_psd_qp,
)
from planted import add_reducible_rows

pytestmark = compiled_only
OFF = Options(predict=False)  # a predicted solve takes few iterations


def measured(solver: Solver, x0: Any = None) -> tuple[int, Result]:
    """The allocations of a solve and its result."""
    before = allocations()
    result = solver.solve(x0)
    return allocations() - before, result


def presolved_lp(seed: int) -> Any:
    problem, planted = random_lp(40, 25, seed=seed)
    return presolve(add_reducible_rows(problem, planted, np.random.default_rng(seed))[0])


def penalized(seed: int) -> Problem:
    rng = np.random.default_rng(seed)
    C, y, A = rng.standard_normal((60, 12)), 3 * rng.standard_normal(60), rng.random((8, 12))
    weights: dict[str, Any] = {"wx": 1.0, "wA": 5.0 * rng.random(8)}
    return Problem(C.T @ C, -C.T @ y, A, 0.0, lbA=0.5, ubA=0.6, **weights)


def soft(seed: int) -> Problem:
    rng = np.random.default_rng(seed)
    C, y, A = rng.standard_normal((60, 12)), 3 * rng.standard_normal(60), rng.random((8, 12))
    return Problem(None, np.zeros(12), A, -1.0, ubA=0.3, C=C, lbC=y - 0.1, ubC=y + 0.1)


def passes(solver: Solver, result: Result) -> int:
    return engine_run(solver).counts.passes


def iterations(solver: Solver, result: Result) -> int:
    return result.iterations


FAMILIES: dict[str, tuple[Callable[[int], Any], Options, Callable[..., int], int]] = {
    # problem of a seed, options, the measure of the work, the least spread of it
    "box": (lambda s: random_qp(60, 0, seed=s, active_fraction=0.1 * s)[0], OFF, iterations, 1),
    "qp": (lambda s: random_qp(60, 40, seed=s, active_fraction=0.1 * s)[0], OFF, iterations, 10),
    "lp": (lambda s: random_lp(60, 40, seed=s)[0], OFF, iterations, 5),
    "predicted": (lambda s: random_lp(60, 40, seed=s)[0], Options(), lambda s, r:
                  r.events["prediction_solves"], 1),
    "presolved": (presolved_lp, OFF, iterations, 3),
    "penalized": (penalized, OFF, passes, 1),
    "soft": (soft, OFF, passes, 1),
}  # fmt: skip


@pytest.mark.parametrize("family", FAMILIES)
def test_the_count_does_not_depend_on_the_work(family: str) -> None:
    make, options, effort, spread = FAMILIES[family]
    measured(Solver(make(0), options))  # compile
    counts, work = set(), []
    for seed in range(1, 10):
        solver = Solver(make(seed), options)
        count, result = measured(solver)
        assert result.status is Status.OPTIMAL
        counts.add(count)
        work.append(effort(solver, result))
    assert max(work) >= min(work) + spread, work  # genuinely different amounts of work
    assert len(counts) == 1, counts


def test_every_way_through_a_solve_counts_the_same() -> None:
    n, m = 40, 30
    problem, planted = random_lp(n, m, seed=3)
    problems = {
        Status.OPTIMAL: problem,
        Status.INFEASIBLE: random_infeasible(n, m, seed=4)[0],
        Status.UNBOUNDED: random_unbounded_lp(n, m, seed=4)[0],
    }
    solvers = {status: Solver(p, OFF) for status, p in problems.items()}
    measured(solvers[Status.OPTIMAL])  # compile
    counts = set()
    for status, solver in solvers.items():
        count, result = measured(solver)
        assert result.status is status
        counts.add(count)
    with_phase_one, cold = measured(Solver(problem, OFF))
    without, warm = measured(Solver(problem, OFF), planted.x)
    assert cold.phase1_iterations > 5 and warm.phase1_iterations == 0
    assert counts == {with_phase_one, without}


def test_an_update_and_a_solve_count_the_same_every_time() -> None:
    problem, _ = random_qp(50, 20, seed=6)
    solver = Solver(problem)
    measured(solver)  # compile
    counts = set()
    for k in range(5):
        solver.update(f=problem.f * (1.0 + 0.1 * k))
        counts.add(measured(solver)[0])
    assert len(counts) == 1


def test_a_ray_of_a_semidefinite_problem_counts_like_a_solution() -> None:
    n, m = 30, 15
    optimal, _ = measured(Solver(random_psd_qp(n, m, rank=10, seed=2)[0]))
    unbounded, result = measured(Solver(random_unbounded_psd_qp(n, m, rank=10, seed=2)[0]))
    assert result.status is Status.UNBOUNDED
    assert optimal == unbounded


def test_python_allocates_vectors_and_no_matrix() -> None:
    n, m = 200, 50
    solver = Solver(random_qp(n, m, seed=4)[0])
    solver.solve()
    tracemalloc.start()
    solver.solve(np.zeros(n))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20 * 8 * (n + m)  # the solution, the multipliers and their residuals


def test_the_data_map_and_postsolve_count_the_same() -> None:
    def per_call(seed: int, infeasible: bool) -> list[int]:
        problem, planted = random_qp(30, 20, seed=seed)
        problem, planted = add_reducible_rows(
            problem, planted, np.random.default_rng(seed), parallel=6
        )
        pre = presolve(problem)
        n, mr, m = problem.n, pre.m_reduced, problem.m
        ms = presolve_map.MapState.allocate(n, mr)
        lb, ub = problem.lb.copy(), problem.ub.copy()
        lbA, ubA = problem.lbA.copy(), problem.ubA.copy()
        if infeasible:
            lb[0], ub[0] = 1.0, 0.0
        olb, oub, olbA, oubA = np.empty(n), np.empty(n), np.empty(mr), np.empty(mr)
        vx, vy = np.zeros(n), np.zeros(mr)
        ox, oy, ws = np.zeros(n), np.zeros(m), np.zeros(m + n, dtype=np.int8)
        ws_red = np.zeros(n + 1 + mr, dtype=np.int8)
        dep_red = np.zeros(mr, dtype=np.int8)
        calls = (
            lambda: presolve_map.apply(pre.map, ms, lb, ub, lbA, ubA, olb, oub, olbA, oubA, 1e-9),
            lambda: presolve_map.farkas(pre.map, ms, lbA, 2, 0, n, np.zeros(n + m)),
            lambda: presolve_map.postsolve_dual(pre.map, ms, vx, vy, ox, oy),
            lambda: presolve_map.postsolve_ray(pre.map, vx, vy, ox, oy),
            lambda: presolve_map.postsolve_ws(
                pre.map, ms, lb, ub, lbA, ubA, ws_red, dep_red, n + 1, ws
            ),
        )
        out = []
        for call in calls:
            call()
            before = allocations()
            call()
            out.append(allocations() - before)
        return out

    first = per_call(0, False)
    assert per_call(1, False) == first == per_call(2, True)
