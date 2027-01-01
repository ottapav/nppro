"""Node operations of the Solver for ``nppro.discrete`` (MASTER_PLAN §4.1): set_bounds,
snapshot/restore, fork, checkpoint/rollback."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from inside import engine_run
from nppro import NodeState, Problem, Solver, Status, presolve, solve_qp
from nppro.convex._reference import ReferenceSolver
from nppro.convex.result import STAT_NAMES
from nppro.testing import random_qp

N, M = 14, 8


def _solver(seed: int = 1, *, presolved: bool = False) -> tuple[Solver, Problem]:
    problem, _ = random_qp(N, M, seed=seed)
    if presolved:
        return Solver(presolve(problem)), problem
    return Solver(problem), problem


def _fresh(problem: Problem, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    assert problem.H is not None
    r = solve_qp(problem.H, problem.f, problem.A, lb, ub, problem.lbA, problem.ubA)
    assert r.status is Status.OPTIMAL
    return r.x.copy()


@pytest.mark.parametrize("presolved", [False, True])
def test_set_bounds_equals_a_fresh_solve(presolved: bool) -> None:
    solver, problem = _solver(presolved=presolved)
    x = solver.solve().x.copy()
    i = int(np.argmax(np.abs(x)))
    lb, ub = problem.lb.copy(), problem.ub.copy()
    ub[i] = x[i] - 0.25 * abs(x[i]) - 0.01 if x[i] > 0 else ub[i]
    lb[i] = x[i] + 0.25 * abs(x[i]) + 0.01 if x[i] <= 0 else lb[i]
    solver.set_bounds([i], lb=lb[i], ub=ub[i])
    r = solver.solve()
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, _fresh(problem, lb, ub), atol=1e-7)


def test_set_bounds_validates() -> None:
    solver, _ = _solver()
    with pytest.raises(ValueError, match="out of range"):
        solver.set_bounds([N], ub=0.0)
    with pytest.raises(ValueError, match="integer"):
        solver.set_bounds([0.5], ub=0.0)
    with pytest.raises(ValueError, match="NaN"):
        solver.set_bounds([0], ub=np.nan)
    solver.set_bounds([], ub=0.0)  # no-op


def test_inverted_bounds_are_infeasible() -> None:
    solver, _ = _solver()
    solver.set_bounds([2], lb=1.0, ub=0.0)
    assert solver.solve().status is Status.INFEASIBLE


def test_snapshot_restore_round_trip() -> None:
    solver, _ = _solver()
    solver.solve()
    state = solver.snapshot()
    assert isinstance(state, NodeState)
    assert state.x.shape == (N,)
    x0 = solver.solve().x.copy()
    solver.solve(x0=np.zeros(N))  # move the iterate elsewhere
    solver.restore(state)
    r = solver.solve()
    assert r.status is Status.OPTIMAL
    assert r.iterations <= 1  # the restored point is the optimum: nothing left to do
    np.testing.assert_allclose(r.x, x0, atol=1e-9)
    with pytest.raises(ValueError, match="shape"):
        solver.restore(NodeState(np.zeros(N + 1), state.ws))


@pytest.mark.parametrize("presolved", [False, True])
def test_fork_is_independent_and_equal(presolved: bool) -> None:
    solver, problem = _solver(presolved=presolved)
    a = solver.solve().x.copy()
    twin = solver.fork()
    again = twin.solve()
    assert again.refactorizations == 0 and again.iterations <= 1  # with the factor of the parent
    np.testing.assert_allclose(twin.solve().x, a, atol=1e-9)
    twin.set_bounds([0], ub=problem.lb[0] + 1e-3 if np.isfinite(problem.lb[0]) else 0.0)
    twin.solve()
    np.testing.assert_allclose(solver.solve().x, a, atol=1e-9)  # the parent did not change


def test_a_fork_of_the_reference_shares_what_does_not_change() -> None:
    solver = ReferenceSolver(random_qp(N, M, seed=1)[0])
    a, b = engine_run(solver), engine_run(solver.fork())
    assert b.H is a.H and b.D is a.D
    assert b.w.fbuf is not a.w.fbuf


def test_fork_after_update_copies_the_current_data() -> None:
    solver, problem = _solver()
    f = problem.f + 0.5
    solver.update(f=f)
    twin = solver.fork()
    np.testing.assert_allclose(twin.solve().x, solver.solve().x, atol=1e-9)


@pytest.mark.parametrize("presolved", [False, True])
def test_checkpoint_rollback_restores_state_and_bounds(presolved: bool) -> None:
    solver, _ = _solver(presolved=presolved)
    solver.reserve_checkpoints(2)
    parent = solver.solve().x.copy()
    solver.checkpoint(0)
    # explore a child, then come back
    i = int(np.argmax(np.abs(parent)))
    solver.set_bounds([i], lb=parent[i] + 0.1, ub=parent[i] + 0.1 + 1.0)
    child = solver.solve().x.copy()
    assert abs(child[i] - parent[i]) > 0.05
    solver.rollback(0)
    r = solver.solve()
    assert r.status is Status.OPTIMAL
    assert r.iterations <= 1  # the factor and the iterate are those of the parent
    np.testing.assert_allclose(r.x, parent, atol=1e-9)


@pytest.mark.parametrize("kind", ["target", "ranges", "weights"])
def test_rollback_keeps_the_data_that_a_checkpoint_does_not_hold(kind: str) -> None:
    rng = np.random.default_rng(3)
    C, A, d = rng.normal(size=(12, 5)), rng.normal(size=(4, 5)), rng.normal(size=12)
    data: dict[str, Any] = {"A": A, "lbA": np.full(4, 0.5)}
    if kind == "weights":
        data |= {"H": C.T @ C, "wA": np.full(4, 0.01)}
        change: dict[str, Any] = {"wA": np.full(4, 9.0)}
    elif kind == "ranges":
        data |= {"H": None, "C": C, "lbC": d, "ubC": d + 1.0}
        change = {"lbC": d + 2.0, "ubC": d + 4.0}
    else:
        data |= {"H": None, "C": C, "d": d}
        change = {"d": d + 2.0}
    solver = Solver(Problem(f=np.ones(5), **data)).reserve_checkpoints(1)
    first = solver.solve().objective
    solver.checkpoint(0)
    solver.update(f=np.zeros(5), lbA=np.full(4, -1.0), **change).solve()
    solver.rollback(0)
    want = Solver(Problem(f=np.ones(5), **(data | change))).solve()
    assert solver.solve().objective == pytest.approx(want.objective, abs=1e-8)
    assert abs(want.objective - first) > 1e-3


def test_a_refused_change_keeps_the_solution() -> None:
    solver, _ = _solver()
    solver.reserve_checkpoints(1)
    v = np.ones(solver.solve().x.size)
    want = solver.gradient(v).f.copy()
    state = solver.snapshot()
    refused: dict[str, Callable[[], object]] = {
        "f must not": lambda: solver.update(f=v * np.nan),
        "semidefinite": lambda: solver.update(f=0.0 * v, H=-np.eye(v.size)),
        "out of range": lambda: solver.set_bounds([v.size], 0.0),
        "state.x": lambda: solver.restore(NodeState(v[:-1], state.ws)),
        "not reserved": lambda: solver.rollback(1),
    }
    for message, change in refused.items():
        with pytest.raises(ValueError, match=message):
            change()
        np.testing.assert_array_equal(solver.gradient(v).f, want)


def test_checkpoint_slots_must_be_reserved() -> None:
    solver, _ = _solver()
    with pytest.raises(ValueError, match="not reserved"):
        solver.checkpoint(0)
    solver.reserve_checkpoints(1)
    solver.checkpoint(0)
    with pytest.raises(ValueError, match="not reserved"):
        solver.rollback(1)
    with pytest.raises(ValueError, match="non-negative"):
        solver.reserve_checkpoints(-1)


def test_result_stats_count_events_and_reset_every_solve() -> None:
    solver, _ = _solver()
    r = solver.solve()
    assert r.stats is not None and r.stats.shape == (len(STAT_NAMES),)
    assert list(r.events) == list(STAT_NAMES)
    assert all(v >= 0 for v in r.events.values())
    assert r.copy().stats is not r.stats
    again = solver.solve()  # at the optimum: nothing to release
    assert again.events["releases"] <= r.events["releases"] or r.events["releases"] == 0
    assert again.stats is not None
    assert not again.stats.flags.writeable
