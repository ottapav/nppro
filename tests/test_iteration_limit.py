"""``Options.max_iter`` limits the Newton solves of the whole solve."""

from __future__ import annotations

import numpy as np
import pytest

from nppro import Options, Problem, Result, Solver, Status, solve_ls
from nppro.testing import random_infeasible, random_lp, random_psd_qp, random_qp


def _check(problem: Problem, r: Result, limit: int) -> None:
    assert r.events["newton_solves"] <= limit
    work = r.iterations + r.phase1_iterations + r.restart_iterations  # each solve counted once
    assert r.events["newton_solves"] == work + r.events["prediction_solves"]
    assert np.all(np.isfinite(r.x))
    assert np.all(r.x >= problem.lb - 1e-9)
    assert np.all(r.x <= problem.ub + 1e-9)


@pytest.mark.parametrize("predict", [True, False])
@pytest.mark.parametrize("kind", ["qp", "psd", "lp", "infeasible"])
def test_the_limit_holds_for_every_value(kind: str, predict: bool) -> None:
    # every value up to the need of the free solve: the limit falls into each stage in turn
    problem = {
        "qp": lambda: random_qp(12, 20, seed=3)[0],
        "psd": lambda: random_psd_qp(12, 20, rank=4, seed=3)[0],
        "lp": lambda: random_lp(12, 20, seed=3)[0],
        "infeasible": lambda: random_infeasible(12, 20, seed=3)[0],
    }[kind]()
    free = Solver(problem, Options(predict=predict)).solve()
    need = free.events["newton_solves"]
    stopped = 0
    for limit in range(1, need + 1):
        r = Solver(problem, Options(max_iter=limit, predict=predict)).solve()
        _check(problem, r, limit)
        if r.status is Status.MAX_ITER:
            stopped += 1
        else:
            assert r.status is free.status
    assert need < 2 or stopped > 0
    # twice the need is enough: the prediction gets at most half
    r = Solver(problem, Options(max_iter=2 * need + 2, predict=predict)).solve()
    assert r.status is free.status


def test_the_count_starts_anew_with_each_solve() -> None:
    problem = random_qp(12, 20, seed=5)[0]
    solver = Solver(problem, Options(max_iter=200))
    first = solver.solve().events["newton_solves"]
    for _ in range(300):  # far more than 200 in total
        r = solver.solve()
        assert r.status is Status.OPTIMAL
    assert r.events["newton_solves"] <= first


def test_the_events_add_up() -> None:
    r = Solver(random_qp(12, 20, seed=7)[0]).solve()
    work = r.iterations + r.phase1_iterations + r.restart_iterations
    assert r.events["newton_solves"] == work + r.events["prediction_solves"]


def test_the_limit_covers_penalties_and_soft_rows() -> None:
    rng = np.random.default_rng(1)
    C = rng.standard_normal((40, 8))
    A = rng.standard_normal((15, 8))
    P = Problem(C.T @ C, rng.standard_normal(8) * 9, A=A, ubA=-np.ones(15), wA=3.0)
    for limit in range(1, 12):
        assert Solver(P, Options(max_iter=limit)).solve().events["newton_solves"] <= limit
        r = solve_ls(C, lbC=0.5, ubC=1.0, lb=-1.0, ub=1.0, options=Options(max_iter=limit))
        assert r.events["newton_solves"] <= limit


def _klee_minty(n: int) -> Problem:
    """The Klee–Minty cube, unscaled: a vertex path of 2^n steps and data from 1 to 5^n."""
    A = np.eye(n)
    for j in range(n):
        A[j, :j] = 2.0 ** (j - np.arange(j) + 1)
    c = -(2.0 ** np.arange(n - 1, -1, -1))
    return Problem(None, c, A, lb=0.0, ubA=5.0 ** np.arange(1, n + 1))


@pytest.mark.parametrize("limit", [140, None])
def test_a_stopped_solve_says_when_its_point_is_infeasible(limit: int | None) -> None:
    """On the unscaled cube a row taken for dependent drifts 21 % past its bound (ROADMAP M13).

    The result says so: before 2026-12-26 it was ``MAX_ITER`` with the promise of a feasible
    point.
    """
    p = _klee_minty(18)
    r = Solver(p, Options(scaling=False, tol_rel=0.0, max_iter=limit)).solve()
    assert r.status is Status.MAX_ITER
    # the violation of each row beyond the rounding of A_j x, against tol·max(1, |bound|)
    A = np.asarray(p.A)
    eps = np.finfo(np.float64).eps
    rounding = 16 * eps * np.abs(A).sum(axis=1) * np.abs(r.x).max()
    excess = np.maximum(A @ r.x - p.ubA - rounding, 0.0) / np.maximum(1.0, p.ubA)
    assert (excess.max() > 1e-9) == ("before a feasible point was found" in r.message)
    assert np.all(r.x >= 0.0)


@pytest.mark.parametrize("predict", [True, False])
def test_a_limit_in_phase_one_is_reported(predict: bool) -> None:
    problem = random_lp(30, 40, seed=0)[0]
    for limit in range(1, 40, 3):
        r = Solver(problem, Options(max_iter=limit, predict=predict)).solve()
        if r.status is not Status.MAX_ITER:
            continue
        A = np.asarray(problem.A)
        y = A @ r.x
        scale = np.maximum(1.0, np.maximum(np.abs(problem.lbA), np.abs(problem.ubA)))
        miss = np.max(np.maximum(np.maximum(y - problem.ubA, problem.lbA - y), 0.0) / scale)
        assert (miss > 1e-8) <= ("before a feasible point was found" in r.message)
        assert (miss < 1e-10) <= ("before a feasible point was found" not in r.message)
