"""Linear programs through the engine (identity metric), against planted solutions and HiGHS."""

from __future__ import annotations

from pathlib import Path

import numba
import numpy as np
import pytest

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
from nppro._core import engine
from nppro.testing import random_lp
from planted import feasible_start, highs, integer_lp


def objective_close(a: float, b: float, tol: float = 1e-7) -> bool:
    return abs(a - b) <= tol * (1.0 + abs(b))


def test_box_only_lp_goes_to_the_bounds() -> None:
    r = solve_lp([1.0, -1.0, 0.0], lb=[-1.0, -2.0, 0.0], ub=[3.0, 4.0, 1.0])
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x[:2], [-1.0, 4.0])
    assert -1.0 <= r.x[2] <= 1.0
    assert r.objective == pytest.approx(-5.0)
    np.testing.assert_allclose(r.lam_x[:2], [-1.0, 1.0])  # H x + f + lam = 0


def test_small_lp_with_a_row() -> None:
    r = solve_lp([-1.0, -1.0], A=[[1.0, 2.0]], ubA=3.0, lb=0.0)
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, [3.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(r.lam_A, [1.0], atol=1e-9)


def test_zero_hessian_is_an_lp() -> None:
    f, A = [-1.0, -2.0], [[1.0, 1.0]]
    a = solve_qp(np.zeros((2, 2)), f, A=A, ubA=2.0, lb=0.0)
    b = solve_lp(f, A=A, ubA=2.0, lb=0.0)
    assert a.status is b.status is Status.OPTIMAL
    np.testing.assert_allclose(a.x, b.x)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("start", ["origin", "vertex"])
def test_planted_vertex_is_found(seed: int, start: str) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 40)), int(rng.integers(0, 40))
    problem, planted = random_lp(n, m, seed=seed)
    x0 = None if start == "origin" else feasible_start(problem, planted, rng, "vertex")
    r = Solver(problem).solve(x0)
    assert r.status is Status.OPTIMAL, r.message
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6 * (1 + np.max(np.abs(planted.x))))
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).is_optimal(1e-7)
    assert (r.phase1_iterations > 0) == (start == "origin" and m > 0 and r.phase1_iterations > 0)


@pytest.mark.parametrize("seed", [0, 51, 66, 84, 174, 177, 2881])
def test_degenerate_integer_lp_matches_highs(seed: int) -> None:
    # These cycled with a plain Dantzig rule: zero-length steps through tied rows.
    problem = integer_lp(seed)
    ref = highs(problem)
    assert ref.status == 0
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert objective_close(r.objective, ref.fun)
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).is_optimal(1e-7)


def test_many_degenerate_integer_lps_match_highs() -> None:
    bad = []
    for seed in range(300, 420):
        problem = integer_lp(seed)
        ref = highs(problem)
        r = Solver(problem).solve()
        if r.status is not Status.OPTIMAL or not objective_close(r.objective, ref.fun):
            bad.append(seed)
    assert not bad, bad


def test_random_lps_with_infinite_bounds_agree_with_highs() -> None:
    # Infeasible, unbounded and optimal alike; HiGHS reports "infeasible or unbounded" for
    # some, then either of our statuses is right if its certificate holds.
    rng = np.random.default_rng(7)
    counts = {Status.OPTIMAL: 0, Status.UNBOUNDED: 0, Status.INFEASIBLE: 0}
    for _ in range(150):
        n, m = int(rng.integers(1, 20)), int(rng.integers(1, 20))
        A = rng.standard_normal((m, n))
        lb = np.where(rng.random(n) < 0.5, -np.inf, -rng.uniform(0, 2, n))
        ub = np.where(rng.random(n) < 0.5, np.inf, rng.uniform(0, 2, n))
        lbA = np.where(rng.random(m) < 0.5, -np.inf, -rng.uniform(0, 2, m))
        ubA = np.where(rng.random(m) < 0.5, np.inf, rng.uniform(0, 2, m))
        if rng.random() < 0.3:  # more equality rows than variables: usually infeasible
            m = n + int(rng.integers(1, 4))
            A = rng.standard_normal((m, n))
            lbA = ubA = rng.uniform(-1, 1, m)
        problem = Problem(None, rng.standard_normal(n), A, lb, ub, lbA, ubA)
        ref = highs(problem)
        r = Solver(problem).solve().copy()
        counts[r.status] += 1
        ambiguous = "Status 8" in ref.message
        if ambiguous:
            assert r.status in (Status.INFEASIBLE, Status.UNBOUNDED)
        else:
            want = {0: Status.OPTIMAL, 2: Status.INFEASIBLE, 3: Status.UNBOUNDED}[ref.status]
            assert r.status is want, (r.status, ref.message)
        if r.status is Status.OPTIMAL:
            assert objective_close(r.objective, ref.fun)
        else:
            assert certificate_residuals(problem, r).is_valid(1e-6)
    assert all(counts.values()), counts  # the sample covers every outcome


def test_unbounded_lp_without_rows_reports_a_ray() -> None:
    r = solve_lp([1.0, 0.0], lb=[-np.inf, 0.0], ub=[0.0, 1.0])
    assert r.status is Status.UNBOUNDED
    assert r.certificate is not None
    assert r.objective == -np.inf
    problem = Problem(None, [1.0, 0.0], None, [-np.inf, 0.0], [0.0, 1.0])
    assert certificate_residuals(problem, r).is_valid()


def test_lp_with_equalities_and_free_variables() -> None:
    # min x0 + 2 x1 + x2 s.t. x0 + x1 + x2 = 3, x0 - x1 = 1, x2 free above 0
    r = solve_lp(
        [1.0, 2.0, 1.0],
        A=[[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]],
        lbA=[3.0, 1.0],
        ubA=[3.0, 1.0],
        lb=[0.0, 0.0, 0.0],
    )
    assert r.status is Status.OPTIMAL
    problem = Problem(
        None,
        [1.0, 2.0, 1.0],
        [[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]],
        [0.0, 0.0, 0.0],
        np.inf,
        [3.0, 1.0],
        [3.0, 1.0],
    )
    assert objective_close(r.objective, highs(problem).fun)


def test_lp_iteration_limit_is_reported() -> None:
    r = solve_lp(*_hard_lp(), options=Options(max_iter=1))
    assert r.status is Status.MAX_ITER


def _hard_lp() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    problem, _ = random_lp(30, 30, seed=3)
    assert isinstance(problem.A, np.ndarray)
    return problem.f, problem.A, problem.lb, problem.ub, problem.lbA, problem.ubA


def test_float32_lp_matches_the_float64_objective() -> None:
    problem, planted = random_lp(20, 20, seed=5)
    r = solve_lp(
        problem.f, problem.A, problem.lb, problem.ub, problem.lbA, problem.ubA, dtype=np.float32
    )
    assert r.status is Status.OPTIMAL, r.message
    assert r.x.dtype == np.float32
    assert abs(r.objective - planted.objective) < 1e-3 * (1 + abs(planted.objective))


@pytest.mark.skipif(
    not getattr(numba.config, "DISABLE_JIT", False), reason="patches a compiled constant"
)
@pytest.mark.parametrize("seed", range(60))
def test_the_virtual_perturbation_alone_solves_degenerate_lps(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # with ENGINE_N_VIRTUAL = 0 the virtual perturbation is on at every point of the run
    monkeypatch.setattr(engine, "ENGINE_N_VIRTUAL", 0)
    problem = integer_lp(seed)
    r = Solver(problem).solve()
    ref = highs(problem)
    assert r.status is Status.OPTIMAL, r.message
    assert objective_close(r.objective, ref.fun)
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-7


# Beale's LP (1955), on which the textbook simplex rule (largest reduced cost, first row among
# ties) cycles at the degenerate vertex 0 with period 6. Optimum −1/20 at (1/25, 0, 1, 0).
BEALE_F = np.array([-0.75, 150.0, -0.02, 6.0])
BEALE_A = np.array([[0.25, -60.0, -0.04, 9.0], [0.5, -90.0, -0.02, 3.0], [0.0, 0.0, 1.0, 0.0]])
BEALE_UB = np.array([0.0, 0.0, 1.0])


def test_beales_cycling_lp_is_solved_without_a_restart() -> None:
    from nppro import Problem, Solver

    p = Problem(None, BEALE_F, BEALE_A, np.zeros(4), None, None, BEALE_UB)
    r = Solver(p).solve()
    assert r.status is Status.OPTIMAL
    assert r.objective == pytest.approx(-0.05, abs=1e-12)
    np.testing.assert_allclose(r.x, [0.04, 0.0, 1.0, 0.0], atol=1e-12)
    assert r.restarts == 0


def test_beales_lp_with_a_semidefinite_quadratic_term_is_solved_without_a_restart() -> None:
    from nppro import Problem, Solver

    h = np.zeros((4, 4))
    h[2, 2] = 1e-3  # curvature on one variable only: the proximal loop, degenerate faces
    p = Problem(h, BEALE_F, BEALE_A, np.zeros(4), None, None, BEALE_UB)
    r = Solver(p).solve()
    assert r.status is Status.OPTIMAL
    assert r.restarts == 0
    from nppro import kkt_residuals

    assert kkt_residuals(p, r.x, r.lam_x, r.lam_A).max < 1e-9


@pytest.mark.parametrize("predict", [True, False])
@pytest.mark.parametrize("scaling", [True, False])
def test_an_lp_with_tiny_coefficients(predict: bool, scaling: bool) -> None:
    # coefficients from 3e-9 to 5e6: ill-conditioned faces, on which inactive rows were lost.
    # check/instances/issue-3634.mps of HiGHS (MIT licence), integrality dropped; HiGHS's objective
    d = np.load(Path(__file__).parent / "data" / "highs_issue_3634.npz")
    r = solve_lp(**d, options=Options(predict=predict, scaling=scaling))
    assert r.status is Status.OPTIMAL, r.message
    assert r.objective == pytest.approx(5469465.816362924, rel=1e-7)
