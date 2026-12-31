"""``Options.max_iter`` limits the Newton solves of a whole solve; the point is feasible."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from nppro import Options, Problem, Result, Solver, Status, solve_ls
from nppro.core import rules
from nppro.core.workspace import Workspace
from nppro.testing import random_infeasible, random_lp, random_psd_qp, random_qp


def klee_minty(n: int) -> Problem:
    """The cube on which every vertex rule can be made to visit 2ⁿ vertices, entries 1 to 2ⁿ."""
    j = np.arange(n)
    A = np.tril(2.0 * 2.0 ** (j[:, None] - j[None, :]), -1) + np.eye(n)
    return Problem(None, -(2.0 ** (n - 1 - j)), A, lb=0.0, ubA=5.0 ** (j + 1))


def violation(p: Problem, x: np.ndarray) -> float:
    """Largest violation of a row or a bound, relative to ``max(1, |bound|)``."""
    y = np.asarray(p.A) @ x
    pairs = ((p.lbA, p.lbA - y), (p.ubA, y - p.ubA), (p.lb, p.lb - x), (p.ub, x - p.ub))
    return max(
        float(np.max(v / np.maximum(1.0, np.where(np.isfinite(b), np.abs(b), 1.0)), initial=0.0))
        for b, v in pairs
    )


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
    first = Solver(problem).solve().events["newton_solves"]
    solver = Solver(problem, Options(max_iter=2 * first + 2))
    solver.solve()
    for _ in range(4 * first):  # far more than the limit in total
        r = solver.solve()
        assert r.status is Status.OPTIMAL
    assert r.events["newton_solves"] <= first


def test_the_limit_covers_penalties_and_soft_rows() -> None:
    rng = np.random.default_rng(1)
    C = rng.standard_normal((40, 8))
    A = rng.standard_normal((15, 8))
    P = Problem(C.T @ C, rng.standard_normal(8) * 9, A=A, ubA=-np.ones(15), wA=3.0)
    for limit in range(1, 12):
        assert Solver(P, Options(max_iter=limit)).solve().events["newton_solves"] <= limit
        r = solve_ls(C, lbC=0.5, ubC=1.0, lb=-1.0, ub=1.0, options=Options(max_iter=limit))
        assert r.events["newton_solves"] <= limit


@pytest.mark.parametrize("predict", [True, False])
@pytest.mark.parametrize("n", [18, 22, 24])
def test_every_limit_returns_a_feasible_point_on_the_cube(n: int, predict: bool) -> None:
    # x reaches 5ⁿ next to a bound of 5: steps of 1e13 turn rounding into real violations
    # (a row taken for dependent drifted 21 % past its bound once, ROADMAP §8)
    p = klee_minty(n)
    options = Options(scaling=False, tol_rel=0.0, predict=predict)
    free = Solver(p, options).solve()
    assert free.status is Status.OPTIMAL
    assert free.objective == pytest.approx(-(5.0**n), rel=1e-12)
    stopped = 0
    for limit in range(1, free.events["newton_solves"]):
        r = Solver(p, replace(options, max_iter=limit)).solve()
        stopped += r.status is Status.MAX_ITER
        assert r.events["newton_solves"] <= limit
        assert violation(p, r.x) <= 1e-9
        assert "feasible" not in r.message
    assert stopped > 0


@pytest.mark.parametrize("n", range(4, 18))
def test_proportioning_crosses_the_cube(n: int) -> None:
    """Single releases visit all 2ⁿ vertices, in ``2ⁿ⁺¹ − 1`` iterations; block releases do not."""
    r = Solver(klee_minty(n), Options(scaling=False, tol_rel=0.0, predict=False)).solve()
    assert r.status is Status.OPTIMAL
    assert r.objective == pytest.approx(-(5.0**n), rel=1e-12)
    assert r.iterations <= 3 * n


@pytest.mark.parametrize("limit", [1, 3, 8, 20])
@pytest.mark.parametrize("seed", range(4))
def test_a_point_is_feasible_or_the_message_says_it_is_not(seed: int, limit: int) -> None:
    for make in (
        random_qp,
        random_lp,
        lambda n, m, seed: random_psd_qp(n, m, rank=n // 2, seed=seed),
    ):
        p = make(30, 25, seed=seed)[0]
        for predict in (True, False):
            r = Solver(p, Options(max_iter=limit, predict=predict)).solve()
            assert r.events["newton_solves"] <= limit
            if r.status is Status.MAX_ITER:
                assert ("feasible" in r.message) == (violation(p, r.x) > 1e-8)


def test_pull_back_stops_at_the_first_bound_of_the_segment() -> None:
    w = Workspace.allocate(2, 2)
    w.A_dense[:] = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    w.lbA[:], w.ubA[:] = [-np.inf, -1.0], [2.0, 3.0]
    w.safe[:] = [0.0, 0.0, 0.0]
    w.x[:] = [4.0, 0.0, 0.0]
    assert rules.pull_back(w, 1e-9)
    np.testing.assert_allclose(w.x, [2.0, 0.0, 0.0])
    np.testing.assert_allclose(w.y, [2.0, 2.0])
    assert not rules.pull_back(w, 1e-9)  # feasible now


def test_a_row_that_does_not_move_does_not_shorten_a_step() -> None:
    w = Workspace.allocate(2, 2)
    w.A_dense[:] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    w.lbA[:], w.ubA[:] = [-np.inf, 1.0], [2.0, np.inf]  # the second row misses by 1 all the way
    w.x[:] = [4.0, 0.0, 0.0]
    rules.row_activity(w)
    rules.shorten(w, np.zeros(3), 0.5)
    np.testing.assert_allclose(w.x, [3.0, 0.0, 0.0])  # 2 + 0.5 * 2
    np.testing.assert_allclose(w.y, [3.0, 0.0])


def test_the_rounding_allowed_to_a_row_is_that_of_its_own_terms() -> None:
    w = Workspace.allocate(2, 1)
    w.A_dense[:] = [[1.0, 0.0, 0.0]]
    w.lbA[:], w.ubA[:] = -np.inf, 5.0
    w.x[:] = [5.1, 1e14, 0.0]  # the large variable is not in the row
    rules.row_activity(w)
    assert rules.row_violation(w, w.y) == pytest.approx(0.02)
