"""QPs with affine constraints through the public API (docs/history.md M3)."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import nppro
from nppro import Options, Solver, Status, kkt_residuals, solve_qp
from nppro._core import engine
from nppro._core.workspace import DEPENDENT, FIXED, LOWER, UPPER
from nppro.testing import random_qp
from planted import add_redundant_rows, feasible_start


def codes(r: nppro.Result) -> Any:
    assert r.working_set is not None
    return r.working_set


def solve(problem: nppro.Problem, x0: Any = None, **kw: Any) -> nppro.Result:
    assert problem.H is not None
    return solve_qp(
        problem.H, problem.f, problem.A, problem.lb, problem.ub, problem.lbA, problem.ubA,
        x0=x0, **kw,
    )  # fmt: skip


def assert_solved(problem: nppro.Problem, r: nppro.Result, planted: Any, tol: float = 1e-5) -> None:
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < tol
    scale = 1.0 + float(np.max(np.abs(planted.x)))
    assert float(np.max(np.abs(r.x - planted.x))) < tol * scale


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(0, 2**31),
    n=st.integers(1, 40),
    m=st.integers(1, 60),
    log_cond=st.floats(0.0, 4.0),
    active=st.floats(0.0, 1.0),
    degenerate=st.sampled_from([0.0, 0.5]),
    equality=st.sampled_from([0.0, 0.3]),
    mode=st.sampled_from(["planted", "vertex", "blend"]),
)
def test_planted_solutions_are_recovered(
    seed: int,
    n: int,
    m: int,
    log_cond: float,
    active: float,
    degenerate: float,
    equality: float,
    mode: str,
) -> None:
    problem, planted = random_qp(
        n, m, seed=seed, cond=10.0**log_cond, active_fraction=active,
        degenerate_fraction=degenerate, equality_fraction=equality,
    )  # fmt: skip
    x0 = feasible_start(problem, planted, np.random.default_rng(seed), mode)
    r = solve(problem, x0)
    assert_solved(problem, r, planted)
    assert float(np.max(np.abs(r.lam_A - planted.lam_A))) < 1e-4 * (
        1.0 + float(np.max(np.abs(planted.lam_A)))
    )


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(0, 2**31),
    n=st.integers(2, 40),
    m=st.integers(2, 30),
    active=st.floats(0.2, 1.0),
    extra=st.integers(1, 40),
    mode=st.sampled_from(["planted", "vertex", "blend"]),
)
def test_redundant_rows_do_not_change_the_solution(
    seed: int, n: int, m: int, active: float, extra: int, mode: str
) -> None:
    """Duplicated, scaled and summed active rows give dependent active sets."""
    rng = np.random.default_rng(seed)
    base, planted = random_qp(n, m, seed=seed, active_fraction=active, equality_fraction=0.2)
    problem = add_redundant_rows(base, planted, rng, extra)
    r = solve(problem, feasible_start(problem, planted, rng, mode))
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-5
    assert float(np.max(np.abs(r.x - planted.x))) < 1e-5 * (1.0 + float(np.max(np.abs(planted.x))))


def test_redundant_rows_are_reported_as_dependent() -> None:
    # x1 + x2 <= 1 three times, all active at the solution: only one is independent
    a = np.array([[1.0, 1.0], [2.0, 2.0], [1.0, 1.0]])
    r = solve_qp(np.eye(2), [-2.0, -2.0], A=a, ubA=[1.0, 2.0, 1.0])
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, [0.5, 0.5], atol=1e-9)
    rows = codes(r)[2:]
    assert (rows == DEPENDENT).sum() == 2
    assert (rows == UPPER).sum() == 1
    np.testing.assert_allclose(a.T @ r.lam_A, [1.5, 1.5], atol=1e-9)  # the force is shared


def test_equality_constraints_and_bounds_together() -> None:
    # min ½‖x‖² − 3x₀ − x₁ − x₂  s.t.  x₀ + x₁ + x₂ = 1, x ≥ 0
    a = np.ones((1, 3))
    r = solve_qp(np.eye(3), [-3.0, -1.0, -1.0], A=a, lb=0.0, lbA=1.0, ubA=1.0, x0=[1.0, 0.0, 0.0])
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, [1.0, 0.0, 0.0], atol=1e-9)
    assert codes(r)[3] == FIXED
    assert codes(r)[1] == LOWER
    assert codes(r)[2] == LOWER


def test_wide_and_tall_constraint_matrices() -> None:
    for n, m in ((5, 300), (300, 5), (50, 50)):
        problem, planted = random_qp(n, m, seed=n + m, active_fraction=0.4)
        r = solve(problem, feasible_start(problem, planted, np.random.default_rng(1), "vertex"))
        assert_solved(problem, r, planted)


def test_rows_with_one_infinite_side_and_free_rows() -> None:
    problem, planted = random_qp(8, 12, seed=11, infinite_fraction=0.9, active_fraction=0.3)
    assert_solved(problem, solve(problem, planted.x), planted)


def test_float32_with_affine_rows() -> None:
    problem, planted = random_qp(20, 15, seed=3, cond=1e2, dtype=np.float32)
    x0 = feasible_start(problem, planted, np.random.default_rng(3), "blend").astype(np.float32)
    r = solve(problem, x0, dtype=np.float32)
    assert r.status is Status.OPTIMAL, r.message
    assert r.x.dtype == np.float32
    assert float(np.max(np.abs(r.x - planted.x))) < 1e-2 * (1.0 + float(np.max(np.abs(planted.x))))


def test_inconsistent_rows_are_infeasible() -> None:
    r = solve_qp(np.eye(2), [0.0, 0.0], A=[[1.0, 1.0]], lbA=2.0, ubA=1.0)
    assert r.status is Status.INFEASIBLE


def test_start_violating_the_rows_runs_phase_one() -> None:
    r = solve_qp(
        np.eye(2), [0.0, 0.0], A=[[1.0, 1.0]], lbA=1.0, x0=[0.0, 0.0],
        options=Options(predict=False),
    )  # fmt: skip
    assert r.status is Status.OPTIMAL, r.message
    assert r.phase1_iterations >= 1
    np.testing.assert_allclose(r.x, [0.5, 0.5], atol=1e-9)


def test_start_is_clipped_then_checked_against_the_rows() -> None:
    r = solve_qp(np.eye(2), [-5.0, -5.0], A=[[1.0, 1.0]], ubA=1.5, ub=1.0, x0=[9.0, -9.0])
    assert r.status is Status.OPTIMAL  # clipped to (1, -9)? rows allow it: 1 - 9 = -8 <= 1.5
    np.testing.assert_allclose(r.x, [0.75, 0.75], atol=1e-9)


def test_iteration_limit_is_reported() -> None:
    problem, planted = random_qp(30, 30, seed=5, active_fraction=0.8)
    x0 = feasible_start(problem, planted, np.random.default_rng(0), "vertex")
    r = solve(problem, x0, options=Options(max_iter=1))
    assert r.status is Status.MAX_ITER


def test_degenerate_vertex_with_many_rows_through_one_point() -> None:
    # 40 rows all active at the optimum in R³: only 3 can be independent
    rng = np.random.default_rng(0)
    n, m = 3, 40
    a = rng.standard_normal((m, n))
    a[:, 0] = (
        np.abs(a[:, 0]) + 0.5
    )  # all rows point the same way along e₀: the feasible cone is not empty
    xs = np.array([0.3, -0.2, 0.5])
    f = -a.T @ rng.uniform(0.1, 1.0, m) - xs  # -∇f(x*) lies in the cone of the rows (H = I)
    for x0 in (xs, xs - [0.2, 0.0, 0.0]):  # at the vertex, and strictly inside the cone
        r = solve_qp(np.eye(n), f, A=a, ubA=a @ xs, x0=x0)
        assert r.status is Status.OPTIMAL
        np.testing.assert_allclose(r.x, xs, atol=1e-7)
        ws = codes(r)[n:]
        assert (np.isin(ws, (LOWER, UPPER, FIXED))).sum() <= n  # at most n rows in the factor
        assert ((ws == DEPENDENT) | np.isin(ws, (LOWER, UPPER, FIXED))).sum() >= n  # the vertex


@pytest.mark.skipif(
    not getattr(numba.config, "DISABLE_JIT", False), reason="patches a compile-time constant"
)
def test_the_virtual_perturbation_everywhere_reaches_the_same_solutions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``N_VIRTUAL = 0`` every point is treated as degenerate (single releases, no path)."""
    monkeypatch.setattr(engine, "ENGINE_N_VIRTUAL", 0)
    rng = np.random.default_rng(2)
    for seed in range(15):
        base, planted = random_qp(12, 14, seed=seed, active_fraction=0.7, equality_fraction=0.2)
        problem = add_redundant_rows(base, planted, rng, 6)
        r = solve(problem, feasible_start(problem, planted, rng, "vertex"))
        assert r.status is Status.OPTIMAL, r.message
        assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-5


def test_an_unreachable_tolerance_ends_at_the_rounding_floor_not_at_the_budget() -> None:
    # the progress invariant: Newton steps that no longer shrink the residual stop the run
    problem, planted = random_qp(30, 15, seed=4)
    r = Solver(problem, Options(tol_dual=1e-300, tol_rel=0.0, max_iter=10_000)).solve()
    # a tolerance below the rounding floor cannot be met, and the status says so
    assert r.status is Status.SUBOPTIMAL
    assert not r.ok
    assert r.iterations < 200
    assert r.objective == pytest.approx(planted.objective, rel=1e-9, abs=1e-9)


def test_optimal_means_the_unscaled_residuals_are_within_the_tolerances() -> None:
    problem, _ = random_qp(30, 15, seed=4)
    r = Solver(problem, Options(tol_dual=1e-6, tol_rel=0.0)).solve()
    assert r.status is Status.OPTIMAL and r.ok
    assert r.dual_residual <= 1e-6


def test_suboptimal_names_the_limiting_term_and_keeps_the_solution() -> None:
    problem, planted = random_qp(30, 15, seed=4)
    r = Solver(problem, Options(tol_dual=1e-300, tol_rel=0.0)).solve()
    assert r.status is Status.SUBOPTIMAL
    assert "dual residual" in r.message or "duality gap" in r.message
    assert "tolerance" in r.message
    assert r.certificate is not None  # multipliers and certificate are delivered as for OPTIMAL
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-6
    assert r.objective == pytest.approx(planted.objective, rel=1e-9, abs=1e-9)


@pytest.mark.skipif(
    not getattr(numba.config, "DISABLE_JIT", False), reason="patches a compiled function"
)
def test_the_work_of_a_restart_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # The degenerate problems of the test sets no longer restart (the virtual perturbation,
    # 2026-12-16): the first attempt is made to fail after doing its work.
    from nppro._core import driver

    real = driver._attempt
    calls: list[int] = []

    def first_fails(*args: Any) -> int:
        status = real(*args)
        calls.append(status)
        return engine.NUMERICAL_ERROR if len(calls) == 1 else status

    monkeypatch.setattr(driver, "_attempt", first_fails)
    problem, planted = random_qp(20, 12, seed=3)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL
    assert r.restarts == 1
    assert r.restart_iterations > 0  # the iterations of the discarded attempt
    assert r.objective == pytest.approx(planted.objective, rel=1e-9, abs=1e-9)
