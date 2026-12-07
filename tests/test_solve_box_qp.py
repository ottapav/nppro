"""Box-constrained QP through the public API (ROADMAP M2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import nppro
from nppro import Options, Status, kkt_residuals, solve_qp
from nppro.testing import random_qp


def hessian(problem: nppro.Problem) -> Any:
    assert problem.H is not None
    return problem.H


def check_optimal(
    problem: nppro.Problem, result: nppro.Result, planted: Any, tol: float = 1e-6
) -> None:
    assert result.status is Status.OPTIMAL, result.message
    kkt = kkt_residuals(problem, result.x, result.lam_x, result.lam_A)
    assert kkt.max < tol * max(1.0, float(np.linalg.cond(hessian(problem)))) ** 0.5
    scale = 1.0 + float(np.max(np.abs(planted.x)))
    assert float(np.max(np.abs(result.x - planted.x))) < 1e-5 * scale
    assert float(np.max(np.abs(result.lam_x - planted.lam_x))) < 1e-4 * (
        1.0 + float(np.max(np.abs(planted.lam_x)))
    )


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(0, 2**31),
    n=st.integers(1, 60),
    log_cond=st.floats(0.0, 4.0),
    active=st.floats(0.0, 1.0),
    degenerate=st.sampled_from([0.0, 0.3, 0.6]),
    equality=st.sampled_from([0.0, 0.2]),
    start_scale=st.sampled_from([0.0, 1.0, 10.0]),
)
def test_planted_solutions_are_recovered(
    seed: int,
    n: int,
    log_cond: float,
    active: float,
    degenerate: float,
    equality: float,
    start_scale: float,
) -> None:
    problem, planted = random_qp(
        n,
        0,
        seed=seed,
        cond=10.0**log_cond,
        active_fraction=active,
        degenerate_fraction=degenerate,
        equality_fraction=equality,
    )
    x0 = np.random.default_rng(seed).standard_normal(n) * start_scale
    result = solve_qp(hessian(problem), problem.f, lb=problem.lb, ub=problem.ub, x0=x0)
    check_optimal(problem, result, planted)


@pytest.mark.parametrize("n", [100, 500])
def test_larger_problems(n: int) -> None:
    problem, planted = random_qp(n, 0, seed=n, cond=1e3)
    result = solve_qp(hessian(problem), problem.f, lb=problem.lb, ub=problem.ub)
    check_optimal(problem, result, planted)
    assert result.iterations <= 5 * n + 50


def test_float32_reaches_its_tolerance() -> None:
    problem, planted = random_qp(30, 0, seed=3, cond=50.0, dtype=np.float32)
    result = solve_qp(hessian(problem), problem.f, lb=problem.lb, ub=problem.ub, dtype=np.float32)
    assert result.status is Status.OPTIMAL
    assert result.x.dtype == np.float32
    assert float(np.max(np.abs(result.x - planted.x))) < 5e-3


def test_unconstrained_is_one_newton_step() -> None:
    h = np.array([[2.0, 0.5], [0.5, 1.0]])
    f = np.array([1.0, -1.0])
    result = solve_qp(h, f)
    np.testing.assert_allclose(result.x, np.linalg.solve(h, -f), atol=1e-10)
    assert result.updates == 0
    assert result.working_set is not None
    assert not result.working_set.any()


def test_documented_example() -> None:
    result = solve_qp(np.eye(2), [-2.0, -2.0], ub=1.0)
    assert result.ok
    assert result.x.tolist() == [1.0, 1.0]
    np.testing.assert_allclose(result.lam_x, [1.0, 1.0])  # active upper bounds: lam >= 0
    assert result.working_set is not None
    assert result.working_set.tolist() == [1, 1]


def test_start_point_does_not_change_the_answer() -> None:
    problem, _ = random_qp(40, 0, seed=11)
    ref = solve_qp(hessian(problem), problem.f, lb=problem.lb, ub=problem.ub)
    rng = np.random.default_rng(0)
    for scale in (0.0, 1.0, 100.0):
        r = solve_qp(
            hessian(problem),
            problem.f,
            lb=problem.lb,
            ub=problem.ub,
            x0=rng.standard_normal(40) * scale,
        )
        np.testing.assert_allclose(r.x, ref.x, atol=1e-6)


def test_optimal_start_needs_no_update() -> None:
    problem, planted = random_qp(30, 0, seed=5)
    r = solve_qp(hessian(problem), problem.f, lb=problem.lb, ub=problem.ub, x0=planted.x)
    assert r.ok
    assert r.updates == 0


def test_inconsistent_bounds_are_infeasible() -> None:
    r = solve_qp(np.eye(2), [0.0, 0.0], lb=[0.0, 2.0], ub=[1.0, 1.0])
    assert r.status is Status.INFEASIBLE
    assert not r.ok


def test_equality_variable_is_pinned() -> None:
    r = solve_qp(np.eye(3), [1.0, 1.0, 1.0], lb=[0.5, -9.0, -9.0], ub=[0.5, 9.0, 9.0])
    assert r.ok
    assert r.x[0] == 0.5
    assert r.working_set is not None
    assert r.working_set[0] == 2


def test_not_positive_definite_is_a_numerical_error_not_a_crash() -> None:
    r = solve_qp([[1.0, 2.0], [2.0, 1.0]], [1.0, 1.0])
    assert r.status is Status.NUMERICAL_ERROR
    assert "positive definite" in r.message


def test_iteration_limit_returns_a_feasible_iterate() -> None:
    problem, _ = random_qp(60, 0, seed=2, active_fraction=0.9)
    r = solve_qp(
        hessian(problem), problem.f, lb=problem.lb, ub=problem.ub, options=Options(max_iter=2)
    )
    assert r.status is Status.MAX_ITER
    assert np.all(r.x >= problem.lb - 1e-12)
    assert np.all(r.x <= problem.ub + 1e-12)
    assert r.iterations == 2


def test_forced_refactorization_still_converges() -> None:
    problem, planted = random_qp(80, 0, seed=8, active_fraction=0.7)
    r = solve_qp(
        hessian(problem), problem.f, lb=problem.lb, ub=problem.ub, options=Options(refactor_every=1)
    )
    check_optimal(problem, r, planted)
    assert r.refactorizations >= 3


def test_result_arrays_are_independent_copies() -> None:
    r1 = solve_qp(np.eye(2), [-2.0, -2.0], ub=1.0)
    r2 = solve_qp(np.eye(2), [2.0, 2.0], lb=-1.0)
    assert r1.x.tolist() == [1.0, 1.0]
    assert r2.x.tolist() == [-1.0, -1.0]
    r1.x[0] = 99.0
    assert r1.lam_x[0] == 1.0


def test_affine_constraints_and_lp_are_announced_as_not_yet_supported() -> None:
    with pytest.raises(NotImplementedError, match="M3"):
        solve_qp(np.eye(2), [0.0, 0.0], A=[[1.0, 1.0]], ubA=1.0)
    with pytest.raises(NotImplementedError, match="M4"):
        solve_qp(np.zeros((2, 2)), [1.0, 1.0], lb=0.0)


@pytest.mark.parametrize("x0", [[0.0], [[0.0, 0.0]], [np.nan, 0.0]])
def test_bad_start_point_is_rejected(x0: Any) -> None:
    with pytest.raises(ValueError, match="x0"):
        solve_qp(np.eye(2), [0.0, 0.0], x0=x0)
