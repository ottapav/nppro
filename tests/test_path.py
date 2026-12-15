"""The projected path search of box-only passes (ROADMAP D4, §4.3; ``nppro._core.path``)."""

from __future__ import annotations

import numpy as np
import pytest

from nppro import Options, Problem, Solver, Status, kkt_residuals
from nppro.testing import random_psd_qp, random_qp

CASES = [
    (20, 0.1, 0.0, 0.0),
    (20, 0.9, 0.0, 0.0),
    (80, 0.5, 0.0, 0.0),
    (80, 0.9, 0.5, 0.1),  # degenerate: multipliers and slacks that vanish together
    (200, 0.3, 0.0, 0.0),
    (200, 0.9, 0.3, 0.05),
]


def box(
    n: int, seed: int, active: float, degenerate: float, equality: float
) -> tuple[Problem, np.ndarray]:
    problem, planted = random_qp(
        n, 0, seed=seed, active_fraction=active, degenerate_fraction=degenerate,
        equality_fraction=equality, infinite_fraction=0.1,
    )  # fmt: skip
    return problem, planted.x


@pytest.mark.parametrize(("n", "active", "degenerate", "equality"), CASES)
@pytest.mark.parametrize("seed", range(3))
def test_box_qp_reaches_the_planted_solution(
    n: int, active: float, degenerate: float, equality: float, seed: int
) -> None:
    problem, x_star = box(n, seed, active, degenerate, equality)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-6
    assert np.max(np.abs(r.x - x_star)) < 1e-6 * (1.0 + np.max(np.abs(x_star)))


@pytest.mark.parametrize(("n", "active", "degenerate", "equality"), CASES)
def test_same_optimum_as_the_ratio_test_route(
    n: int, active: float, degenerate: float, equality: float
) -> None:
    """A redundant zero row sends the run through the ratio test (one bound per iteration)."""
    problem, _ = box(n, 5, active, degenerate, equality)
    assert problem.H is not None
    with_row = Problem(
        problem.H, problem.f, np.zeros((1, n)), problem.lb, problem.ub, [-1.0], [1.0]
    )
    a = Solver(problem).solve()
    b = Solver(with_row).solve()
    assert a.status is Status.OPTIMAL
    assert b.status is Status.OPTIMAL
    scale = 1.0 + abs(b.objective)
    assert abs(a.objective - b.objective) < 1e-8 * scale
    assert np.max(np.abs(a.x - b.x)) < 1e-6 * (1.0 + np.max(np.abs(b.x)))


@pytest.mark.parametrize("seed", range(3))
def test_many_bounds_per_iteration(seed: int) -> None:
    """From the origin a box QP with many active bounds needs few iterations, not one per bound."""
    problem, _ = box(200, seed, 0.9, 0.0, 0.0)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL
    assert r.working_set is not None
    fixed = int(np.sum(r.working_set[:200] != 0))
    assert fixed > 100
    assert r.iterations <= 40  # the ratio test takes about one iteration per fixed variable


def test_semidefinite_hessian() -> None:
    """The proximal loop runs the same passes: a box QP with a singular H takes the path too."""
    problem, _ = random_psd_qp(60, 0, rank=20, seed=3)
    with_row = Problem(
        problem.H, problem.f, np.zeros((1, 60)), problem.lb, problem.ub, [-1.0], [1.0]
    )
    a = Solver(problem).solve()
    b = Solver(with_row).solve()
    assert a.status is b.status
    if a.status is Status.OPTIMAL:
        assert abs(a.objective - b.objective) < 1e-7 * (1.0 + abs(b.objective))


def test_single_precision() -> None:
    problem, x_star = random_qp(40, 0, seed=2, active_fraction=0.6, dtype=np.float32)
    r = Solver(problem).solve()
    assert r.status in (Status.OPTIMAL, Status.OPTIMAL_INACCURATE)
    assert np.max(np.abs(r.x - x_star.x)) < 1e-2 * (1.0 + np.max(np.abs(x_star.x)))


def test_warm_start_after_a_change_of_f() -> None:
    problem, _ = box(100, 1, 0.6, 0.0, 0.0)
    s = Solver(problem, Options())
    s.solve()
    rng = np.random.default_rng(0)
    for _ in range(5):
        f = problem.f + 0.05 * rng.standard_normal(100) * (1.0 + np.abs(problem.f))
        r = s.update(f=f).solve()
        fresh = Solver(Problem(problem.H, f, None, problem.lb, problem.ub, None, None)).solve()
        assert r.status is Status.OPTIMAL
        assert abs(r.objective - fresh.objective) < 1e-8 * (1.0 + abs(fresh.objective))
