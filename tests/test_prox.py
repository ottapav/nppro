"""Semidefinite QPs through the proximal loop (ROADMAP §6.6)."""

from __future__ import annotations

import numpy as np
import pytest

from inside import engine_run
from nppro import (
    Options,
    Problem,
    Solver,
    Status,
    certificate_residuals,
    kkt_residuals,
    solve_lp,
    solve_qp,
)
from nppro.testing import random_psd_qp, random_qp, random_unbounded_psd_qp


def kkt_ok(problem: Problem, r: object, tol: float = 1e-6) -> bool:
    k = kkt_residuals(problem, r.x, r.lam_x, r.lam_A)  # type: ignore[attr-defined]
    return k.max <= tol * max(1.0, float(np.max(np.abs(problem.f))))


def test_a_box_qp_with_a_free_linear_direction() -> None:
    # min ½x₀² − x₀ + ½x₁ with x₁ ∈ [0, 3]: x = (1, 0), and H is singular
    r = solve_qp(np.diag([1.0, 0.0]), [-1.0, 0.5], lb=[-5.0, 0.0], ub=[5.0, 3.0])
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, [1.0, 0.0], atol=1e-7)
    assert r.objective == pytest.approx(-0.5, abs=1e-9)
    assert r.outer_iterations > 1
    np.testing.assert_allclose(r.lam_x, [0.0, -0.5], atol=1e-7)  # lower bound of x₁


def test_passes_along_a_flat_direction_are_extrapolated() -> None:
    # min ½x₀² − x₁ with x₁ ∈ [0, 1000]: with ρ = 1 every pass moves x₁ by 1, so without
    # the extrapolation the loop needs a thousand passes to reach x₁ = 1000
    problem = Problem(np.diag([1.0, 0.0]), [0.0, -1.0], lb=[-5.0, 0.0], ub=[5.0, 1000.0])
    r = Solver(problem, Options(prox_rho=1.0, scaling=False)).solve()
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, [0.0, 1000.0], atol=1e-9)
    assert r.outer_iterations <= 8


def test_a_flat_direction_with_rows() -> None:
    # H has rank one; min ½(x₀+x₁)² − (x₀+x₁) − 0.2·x₂  s.t.  x₀ − x₁ = 0.5, 0 ≤ x ≤ 2
    h = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    r = solve_qp(h, [-1.0, -1.0, -0.2], A=[[1.0, -1.0, 0.0]], lbA=0.5, ubA=0.5, lb=0.0, ub=2.0)
    assert r.status is Status.OPTIMAL
    assert r.x[0] - r.x[1] == pytest.approx(0.5, abs=1e-7)
    assert r.x[0] + r.x[1] == pytest.approx(1.0, abs=1e-6)
    assert r.x[2] == pytest.approx(2.0, abs=1e-7)


@pytest.mark.parametrize("seed", range(80))
def test_semidefinite_qps_reach_the_planted_optimal_value(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 40)), int(rng.integers(0, 40))
    rank = int(rng.integers(0, n))  # 0 (an LP) … n − 1
    problem, planted = random_psd_qp(
        n,
        m,
        rank=rank,
        seed=seed,
        active_fraction=float(rng.uniform(0.05, 0.9)),
        degenerate_fraction=float(rng.choice([0.0, 0.3])),
        equality_fraction=float(rng.choice([0.0, 0.2])),
    )
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, (n, m, rank, r.message)
    assert abs(r.objective - planted.objective) <= 1e-6 * (
        1.0 + abs(planted.objective)
    )  # x is not unique
    assert kkt_ok(problem, r)


@pytest.mark.parametrize("seed", range(20))
def test_positive_definite_qps_take_one_pass(seed: int) -> None:
    problem, _ = random_qp(25, 15, seed=seed)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL
    assert r.outer_iterations == 1


def test_lps_take_one_pass_and_an_infeasible_problem_takes_none() -> None:
    assert solve_lp([-1.0, -1.0], lb=0.0, ub=1.0).outer_iterations == 1
    infeasible = solve_lp([1.0], A=[[1.0]], lbA=3.0, ub=1.0)
    assert infeasible.status is Status.INFEASIBLE
    assert infeasible.outer_iterations == 0


@pytest.mark.parametrize("seed", range(40))
def test_unbounded_semidefinite_qps_return_a_certified_ray(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 30)), int(rng.integers(0, 30))
    rank = int(rng.integers(0, n))
    problem, planted = random_unbounded_psd_qp(n, m, rank=rank, seed=seed)
    r = Solver(problem).solve()
    assert r.status is Status.UNBOUNDED, (n, m, rank, r.message)
    assert r.objective == -np.inf
    res = certificate_residuals(problem, r)
    assert res.kind == "unbounded"
    assert res.is_valid(1e-6)
    assert planted.margin > 0.0


def test_a_ray_that_misses_the_curvature_is_not_certified() -> None:
    # min ½x₀² − x₀ − x₁ over x₁ ≥ 0, x₀ free: x₁ → ∞ is a ray (H e₁ = 0) …
    r = solve_qp(np.diag([1.0, 0.0]), [-1.0, -1.0], lb=[-np.inf, 0.0])
    assert r.status is Status.UNBOUNDED
    # … but with curvature in x₁ the problem is bounded
    r = solve_qp(np.diag([1.0, 1e-3]), [-1.0, -1.0], lb=[-np.inf, 0.0])
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, [1.0, 1e3], rtol=1e-6)


def test_the_convexity_band_is_set_by_prox_rho() -> None:
    # the band is set on the matrix the engine sees: unscaled here (scaling equilibrates the
    # diagonal and would turn −1e-5 into −1)
    h = np.diag([1.0, -1e-5])  # an eigenvalue below zero but above −ρ = −1e-4
    solver = Solver(Problem(h, [0.0, 0.0], lb=-1.0, ub=1.0), Options(scaling=False))
    assert solver.solve().status is Status.OPTIMAL
    with pytest.raises(ValueError, match="not positive semidefinite"):
        Solver(Problem(h, [0.0, 0.0], lb=-1.0, ub=1.0), Options(prox_rho=1e-8, scaling=False))


def test_a_larger_proximal_weight_gives_the_same_answer() -> None:
    problem, planted = random_psd_qp(20, 10, rank=7, seed=3)
    objs = []
    for rho in (1e-5, 1e-4, 1e-3):
        r = Solver(problem, Options(prox_rho=rho)).solve()
        assert r.status is Status.OPTIMAL
        objs.append(r.objective)
    np.testing.assert_allclose(objs, planted.objective, rtol=1e-6, atol=1e-6)


def test_the_iteration_budget_is_shared_by_all_passes() -> None:
    problem, _ = random_psd_qp(30, 10, rank=10, seed=1, active_fraction=0.5)
    r = Solver(problem, Options(max_iter=3)).solve()
    assert r.status is Status.MAX_ITER
    assert r.iterations <= 3
    assert np.all(np.isfinite(r.x))


def test_a_semidefinite_solver_is_reusable_with_updates() -> None:
    problem, _ = random_psd_qp(15, 8, rank=5, seed=2)
    assert problem.H is not None
    solver = Solver(problem)
    rng = np.random.default_rng(0)
    for _ in range(4):
        f = problem.f + 0.2 * rng.standard_normal(15)
        fresh = Problem(problem.H, f, problem.A, problem.lb, problem.ub, problem.lbA, problem.ubA)
        expected = solve_qp(
            problem.H,
            f,
            problem.A,
            problem.lb,
            problem.ub,
            problem.lbA,
            problem.ubA,
        )
        r = solver.update(f=f).solve()
        assert r.status is expected.status
        if r.status is Status.OPTIMAL:
            assert r.objective == pytest.approx(expected.objective, rel=1e-6, abs=1e-6)
            assert kkt_ok(fresh, r)


@pytest.mark.parametrize("seed", range(25))
def test_float32_semidefinite_qps(seed: int) -> None:
    n, m = 12 + seed % 10, 8
    problem, planted = random_psd_qp(n, m, rank=n // 2, seed=seed, dtype=np.float32)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert abs(r.objective - planted.objective) <= 1e-2 * (1.0 + abs(planted.objective))


def test_prox_rho_must_be_positive() -> None:
    for bad in (0.0, -1e-4, float("inf")):
        with pytest.raises(ValueError, match="prox_rho"):
            Options(prox_rho=bad)


# --------------------------------------------------------------- the two-stage weight
def test_default_weights_start_small_and_retry_with_the_safe_one() -> None:
    first, retry = Options()._proximal_weights(np.float64)
    assert first < retry and retry == 1e-4
    first32, retry32 = Options()._proximal_weights(np.float32)
    assert first32 < retry32
    assert Options(prox_rho=3e-5)._proximal_weights(np.float64) == (3e-5, 3e-5)


def test_passes_along_a_weakly_curved_direction_are_extrapolated() -> None:
    # curvature 1e-7 along x2, so the proximal iteration alone contracts by ρ/(λ+ρ) per pass
    # (thousands of passes at ρ = 1e-4); the extrapolation goes to the minimum along the
    # direction of the pass instead. Unscaled: scaling would equilibrate the curvature to 1
    problem = Problem(np.diag([1.0, 1e-7]), [-1.0, -5e-7], lb=-10.0, ub=10.0)
    small = Solver(problem, Options(scaling=False)).solve().copy()
    large = Solver(problem, Options(prox_rho=1e-4, max_iter=100000, scaling=False)).solve()
    assert small.status is Status.OPTIMAL and large.status is Status.OPTIMAL
    assert small.outer_iterations < 50 and large.outer_iterations < 50
    # x2 is resolved only to the tolerance divided by its curvature 1e-7
    for r in (small, large):
        np.testing.assert_allclose(r.x[0], 1.0, atol=1e-6)
        assert r.objective == pytest.approx(-0.5 - 1.25e-6, abs=1e-9)


@pytest.mark.parametrize(
    ("seed", "n", "m", "rank", "active"),
    [(166, 55, 79, 3, 0.6642212477183713), (1246, 51, 63, 11, 0.6948513912562722)],
)
def test_a_numerical_error_at_the_small_weight_is_retried_with_the_safe_one(
    seed: int, n: int, m: int, rank: int, active: float
) -> None:
    # cases of the stress benchmark (benchmarks/prox_rho.py) that the small weight alone fails
    problem, planted = random_psd_qp(
        n, m, rank=rank, seed=seed, active_fraction=active, equality_fraction=0.2
    )
    # borderline by construction: whether the small weight fails depends on the order of the
    # sums (compiled or not, platform), so the retry is checked where it does fail
    failed = Solver(problem, Options(prox_rho=1e-6)).solve()
    if failed.status is not Status.NUMERICAL_ERROR:
        pytest.skip("the small weight succeeds here: no retry to check")
    result = Solver(problem).solve()
    assert result.status is Status.OPTIMAL
    assert result.objective == pytest.approx(planted.objective, abs=1e-6)
    # the work of the discarded attempt is reported, apart from that of the last one
    assert result.restarts >= 1 and result.restart_iterations > 0


def test_a_solve_without_restart_reports_none() -> None:
    problem, _ = random_psd_qp(20, 10, rank=20, seed=3)
    result = Solver(problem).solve()
    assert result.status is Status.OPTIMAL
    assert result.restarts == 0 and result.restart_iterations == 0


def weakly_curved_qp(seed: int) -> Problem:
    """Return a QP whose ``H`` has many curvatures far below ``1e-6`` and three zero ones."""
    rng = np.random.default_rng(seed)
    n = 20
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    lam = 10.0 ** rng.uniform(-9, -6, n)
    lam[: n // 3] = 1.0
    lam[-3:] = 0.0
    h = (q * lam) @ q.T
    h = (h + h.T) / 2
    f = -h @ rng.uniform(-1, 1, n) + 1e-7 * rng.standard_normal(n)
    return Problem(h, f, rng.standard_normal((8, n)), -2.0, 2.0, -5.0, 5.0)


@pytest.mark.parametrize("seed", range(4))
def test_slow_passes_shrink_the_proximal_weight(seed: int) -> None:
    problem = weakly_curved_qp(seed)  # unscaled: scaling would change the curvatures
    solver = Solver(problem, Options(scaling=False))
    shrunk = solver.solve().copy()
    # a given weight is never changed
    fixed = Solver(problem, Options(scaling=False, prox_rho=1e-6, max_iter=100000)).solve()
    assert shrunk.status is Status.OPTIMAL and fixed.status is Status.OPTIMAL
    assert 2 * shrunk.outer_iterations < fixed.outer_iterations
    assert shrunk.objective == pytest.approx(fixed.objective, abs=1e-8)
    assert kkt_ok(problem, shrunk)
    # the next solve starts from the first weight again (the factor is rebuilt)
    again = solver.solve()
    assert again.status is Status.OPTIMAL
    assert again.objective == pytest.approx(shrunk.objective, abs=1e-8)


def test_a_badly_conditioned_definite_hessian_is_solved_directly() -> None:
    # the smallest eigenvalue 1e-9 is far below the proximal weight 1e-6, far above rounding
    problem = Problem(np.diag([1.0, 1e-9]), [-1.0, -5e-9], lb=-10.0, ub=10.0)
    result = Solver(problem, Options(scaling=False)).solve()
    assert result.status is Status.OPTIMAL and result.outer_iterations == 1
    np.testing.assert_allclose(result.x, [1.0, 5.0], rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_weights_of_the_three_attempts(dtype: type[np.floating]) -> None:
    def weights(h: np.ndarray, **options: float) -> tuple[float, float, float]:
        problem = Problem(h, [0.0, 0.0], lb=-1.0, ub=1.0, dtype=dtype)
        solver = Solver(problem, Options(scaling=False, **options))  # type: ignore[arg-type]
        return engine_run(solver).rho, engine_run(solver).rho_retry, engine_run(solver).rho_last

    definite, semidefinite = np.diag([2.0, 1.0]), np.diag([2.0, 0.0])
    direct, small, safe = weights(definite)  # a direct solve, then two proximal restarts
    assert direct == 0.0 < small < safe
    small_, safe_, last = weights(semidefinite)
    assert (small_, safe_) == (small, safe) and safe < last
    assert weights(definite, prox_rho=1e-4) == (0.0, 0.0, 0.0)
    assert weights(semidefinite, prox_rho=1e-4) == (2e-4, 2e-4, 0.0)
