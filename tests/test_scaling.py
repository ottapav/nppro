"""Scaling, the residuals of the original problem and their use (ROADMAP M7 items 3 and 5)."""

from __future__ import annotations

import numpy as np
import pytest

from nppro import Options, Problem, Solver, Status, certificate_residuals, kkt_residuals
from nppro._core import scaling, settings
from nppro.sparse import CsrMatrix
from nppro.testing import (
    random_infeasible,
    random_lp,
    random_psd_qp,
    random_qp,
    random_unbounded_lp,
)


def badly_scaled(problem: Problem, seed: int) -> Problem:
    """The same problem in other units: variables, rows and cost scaled by up to 1e±3."""
    rng = np.random.default_rng(seed)
    n, m = problem.n, problem.m
    d = 10.0 ** rng.uniform(-3, 3, n)  # x = d·x'
    e = 10.0 ** rng.uniform(-3, 3, m)
    cost = 10.0 ** rng.uniform(-3, 3)
    assert isinstance(problem.A, np.ndarray) and not isinstance(problem.H, CsrMatrix)
    H = None if problem.H is None else cost * d[:, None] * problem.H * d[None, :]
    return Problem(
        H, cost * d * problem.f, e[:, None] * problem.A * d[None, :],
        problem.lb / d, problem.ub / d, e * problem.lbA, e * problem.ubA,
    )  # fmt: skip


def test_scaling_factors_are_powers_of_two_and_equilibrate() -> None:
    problem = badly_scaled(random_qp(20, 12, seed=1)[0], seed=1)
    assert isinstance(problem.A, np.ndarray) and not isinstance(problem.H, CsrMatrix)
    D, E, c = scaling.compute(problem.H, problem.A, problem.f)
    for v in (D, E, np.array([c])):
        assert np.all(np.log2(v) == np.round(np.log2(v)))
    assert problem.H is not None
    kkt = np.block([[problem.H, problem.A.T], [problem.A, np.zeros((12, 12))]])
    s = np.concatenate([D, E])
    scaled = np.abs(s[:, None] * kkt * s[None, :])
    norms = np.max(scaled, axis=1)
    assert np.max(np.abs(np.log2(norms))) <= 1.5  # within a factor 2√2 of one
    assert np.max(np.abs(np.log2(np.max(np.abs(kkt), axis=1)))) > 5  # and it was far before


def test_an_empty_row_or_column_keeps_the_unit_factor() -> None:
    A = np.array([[0.0, 0.0, 0.0], [1e4, 0.0, 0.0]])
    D, E, _ = scaling.compute(None, A, np.array([1.0, 0.0, 0.0]))
    assert E[0] == 1.0
    assert D[1] == D[2] == 1.0


@pytest.mark.parametrize("seed", range(4))
def test_a_scaled_solve_returns_the_solution_of_the_original_problem(seed: int) -> None:
    for make in (random_qp, random_lp):
        problem = badly_scaled(make(25, 15, seed=seed)[0], seed)
        on = Solver(problem).solve().copy()
        off = Solver(problem, Options(scaling=False)).solve()
        assert on.status is Status.OPTIMAL
        k = kkt_residuals(problem, on.x, on.lam_x, on.lam_A)
        assert k.max <= 1e-6 * max(1.0, float(np.max(np.abs(problem.f))))
        if off.status is Status.OPTIMAL:
            assert on.objective == pytest.approx(off.objective, rel=1e-7, abs=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_certificates_of_a_scaled_solve_hold_for_the_original_problem(seed: int) -> None:
    infeasible = badly_scaled(random_infeasible(20, 12, seed=seed)[0], seed)
    r = Solver(infeasible).solve()
    assert r.status is Status.INFEASIBLE
    assert certificate_residuals(infeasible, r).is_valid(1e-6)
    unbounded = badly_scaled(random_unbounded_lp(20, 12, seed=seed)[0], seed)
    r = Solver(unbounded).solve()
    assert r.status is Status.UNBOUNDED
    assert certificate_residuals(unbounded, r).is_valid(1e-6)


def test_the_reported_residuals_are_those_of_the_problem() -> None:
    problems = [
        badly_scaled(random_qp(18, 10, seed=5)[0], 5),
        badly_scaled(random_lp(18, 10, seed=5)[0], 5),
        random_psd_qp(18, 10, rank=6, seed=5)[0],
    ]
    for problem in problems:
        r = Solver(problem).solve()
        assert r.status is Status.OPTIMAL
        k = kkt_residuals(problem, r.x, r.lam_x, r.lam_A)
        scale = max(1.0, float(np.max(np.abs(problem.f))))
        assert r.primal_residual == pytest.approx(k.primal, abs=1e-12 * scale)
        assert r.dual_residual == pytest.approx(k.stationarity, rel=1e-6, abs=1e-12 * scale)
        assert r.duality_gap == pytest.approx(k.gap, rel=1e-6, abs=1e-9 * scale)


def test_absolute_tolerances_are_met_in_the_units_of_the_problem() -> None:
    problem = badly_scaled(random_qp(30, 20, seed=7)[0], 7)
    r = Solver(problem, Options(tol_primal=1e-8, tol_dual=1e-8, tol_rel=0.0)).solve()
    assert r.status is Status.OPTIMAL
    assert r.dual_residual <= 1e-8
    assert r.duality_gap <= 1e-8


def test_infeasible_and_unbounded_results_report_infinite_residuals() -> None:
    r = Solver(random_infeasible(10, 6, seed=1)[0]).solve()
    assert r.status is Status.INFEASIBLE
    assert r.primal_residual == r.dual_residual == r.duality_gap == np.inf


def test_update_and_warm_start_work_in_the_units_of_the_problem() -> None:
    problem = badly_scaled(random_qp(15, 8, seed=2)[0], 2)
    solver = Solver(problem)
    first = solver.solve().copy()
    f2 = problem.f * 1.5
    lb2 = np.minimum(problem.lb, first.x - 1.0)
    again = solver.update(f=f2, lb=lb2).solve(first.x)
    fresh = Solver(Problem(problem.H, f2, problem.A, lb2, problem.ub, problem.lbA, problem.ubA))
    expected = fresh.solve()
    assert again.status is expected.status is Status.OPTIMAL
    assert again.objective == pytest.approx(expected.objective, rel=1e-8, abs=1e-9)


def test_the_solver_keeps_its_own_copy_of_h() -> None:
    problem, _ = random_qp(6, 3, seed=0)
    assert isinstance(problem.H, np.ndarray)
    H = problem.H.copy()
    solver = Solver(Problem(H, problem.f, problem.A, problem.lb, problem.ub, problem.lbA,
                            problem.ubA))  # fmt: skip
    expected = solver.solve().objective
    H *= 2.0  # the caller's array changes after setup
    solver.update(f=problem.f)
    assert solver.solve().objective == pytest.approx(expected)


def test_the_memory_footprint_formula_matches_the_arrays() -> None:
    for make, qp in ((random_qp, True), (random_lp, False)):
        problem, _ = make(9, 5, seed=1)
        assert Solver(problem).memory_footprint == Solver.estimate_footprint(9, 5, qp=qp)


def test_options_validate_tol_rel_and_cap_the_internal_primal_tolerance() -> None:
    with pytest.raises(ValueError, match="tol_rel"):
        Options(tol_rel=-1.0)
    assert Options(tol_rel=0.0)._relative_tolerance(np.float64) == 0.0
    assert Options(tol_dual=1e-7)._relative_tolerance(np.float64) == 1e-7
    assert Options(tol_primal=1e-3)._internal_primal_tolerance(np.float64) == 1e-9
    assert Options(tol_primal=1e-12)._internal_primal_tolerance(np.float64) == 1e-12


def test_scaling_limits_are_powers_of_two() -> None:
    # _pow2 clips to the limits, so a limit that is not a power of two would make the
    # scaling inexact exactly when it binds (a cost of 1e14, ICULS1)
    from nppro._core import scaling

    for limit in (*settings.COST_LIMITS, *settings.SCALE_LIMITS):
        mantissa, _ = np.frexp(limit)
        assert mantissa == 0.5, limit
    _, _, c = scaling.compute(None, np.zeros((0, 1)), np.array([1e14]))
    assert c == settings.COST_LIMITS[0]
