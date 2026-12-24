"""Phase I: a feasible start found by the engine itself (ROADMAP §6.5)."""

from __future__ import annotations

import numpy as np
import pytest

from nppro import (
    Options,
    Problem,
    Solver,
    Status,
    certificate_residuals,
    kkt_residuals,
    solve_qp,
)
from nppro.testing import random_infeasible, random_qp
from planted import add_redundant_rows, feasible_start

PHASE_ONE = Options(predict=False)  # a predicted working set makes Phase I unnecessary


def test_start_inside_the_rows_needs_no_phase_one() -> None:
    r = solve_qp(np.eye(2), [-2.0, -2.0], A=[[1.0, 1.0]], ubA=1.0, x0=[0.0, 0.0])
    assert r.status is Status.OPTIMAL
    assert r.phase1_iterations == 0


def test_start_outside_the_rows_runs_phase_one() -> None:
    r = solve_qp(np.eye(2), [0.0, 0.0], A=[[1.0, 1.0]], lbA=1.0, x0=[0.0, 0.0], options=PHASE_ONE)
    assert r.status is Status.OPTIMAL
    assert r.phase1_iterations >= 1
    np.testing.assert_allclose(r.x, [0.5, 0.5], atol=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_qp_from_the_origin_reaches_the_planted_solution(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(3, 40)), int(rng.integers(1, 40))
    problem, planted = random_qp(n, m, seed=seed, active_fraction=0.6, equality_fraction=0.2)
    r = Solver(problem, PHASE_ONE).solve()  # x = 0 violates rows at will
    assert r.status is Status.OPTIMAL, r.message
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6 * (1 + np.max(np.abs(planted.x))))
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).is_optimal(1e-7)


def test_phase_one_with_redundant_rows() -> None:
    rng = np.random.default_rng(3)
    for seed in range(8):
        base, planted = random_qp(15, 12, seed=seed, active_fraction=0.7)
        problem = add_redundant_rows(base, planted, rng, 6)
        r = Solver(problem, PHASE_ONE).solve()
        assert r.status is Status.OPTIMAL, r.message
        assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-6


def test_start_far_outside_the_box_is_clipped() -> None:
    problem, planted = random_qp(10, 5, seed=1)
    r = Solver(problem).solve(x0=np.full(10, 1e6))
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6 * (1 + np.max(np.abs(planted.x))))


def test_a_start_on_the_solution_and_a_start_in_phase_one_agree() -> None:
    rng = np.random.default_rng(0)
    problem, planted = random_qp(25, 20, seed=4, active_fraction=0.5)
    a = Solver(problem).solve(feasible_start(problem, planted, rng, "planted")).copy()
    b = Solver(problem, PHASE_ONE).solve().copy()
    assert a.phase1_iterations == 0
    assert b.phase1_iterations > 0
    np.testing.assert_allclose(a.x, b.x, atol=1e-7)


def test_inconsistent_row_bounds_are_infeasible_without_a_certificate() -> None:
    problem = Problem(np.eye(2), [0.0, 0.0], [[1.0, 1.0]], lbA=2.0, ubA=1.0)
    r = Solver(problem).solve()
    assert r.status is Status.INFEASIBLE
    assert r.certificate is None
    assert certificate_residuals(problem, r).kind == "inverted_bounds"


def test_inconsistent_box_bounds_are_infeasible() -> None:
    problem = Problem(np.eye(2), [0.0, 0.0], lb=[0.0, 2.0], ub=[1.0, 1.0])
    r = Solver(problem).solve()
    assert r.status is Status.INFEASIBLE


@pytest.mark.parametrize("seed", range(10))
def test_infeasible_rows_are_detected_by_phase_one_with_a_farkas_vector(seed: int) -> None:
    problem, _ = random_infeasible(12, 15, seed=seed, qp=bool(seed % 2))
    r = Solver(problem).solve()
    assert r.status is Status.INFEASIBLE
    assert r.certificate is not None
    assert certificate_residuals(problem, r).is_valid(1e-6)
    assert r.objective == np.inf


def test_phase_one_iterations_are_reported_apart_from_the_main_run() -> None:
    problem, _ = random_qp(30, 25, seed=6, active_fraction=0.6)
    r = Solver(problem, PHASE_ONE).solve()
    assert r.phase1_iterations > 0
    assert r.iterations > 0
