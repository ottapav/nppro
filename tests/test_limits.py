"""``Options.max_iter`` limits the Newton solves of a whole solve; the point is feasible."""

from __future__ import annotations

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


@pytest.mark.parametrize("limit", [140, None])
def test_a_stopped_solve_says_when_its_point_is_infeasible(limit: int | None) -> None:
    """On the unscaled cube a row taken for dependent drifted 21 % past its bound (ROADMAP §8).

    Whatever the point, the message agrees with it.
    """
    p = klee_minty(18)
    r = Solver(p, Options(scaling=False, tol_rel=0.0, max_iter=limit)).solve()
    assert r.status is Status.MAX_ITER
    # the violation of each row beyond the rounding of A_j x, against tol·max(1, |bound|)
    A = np.asarray(p.A)
    rounding = 16 * np.finfo(np.float64).eps * np.abs(A).sum(axis=1) * np.abs(r.x).max()
    excess = np.maximum(A @ r.x - p.ubA - rounding, 0.0) / np.maximum(1.0, p.ubA)
    assert (excess.max() > 1e-9) == ("before a feasible point was found" in r.message)
    assert np.all(r.x >= 0.0)


@pytest.mark.parametrize("limit", [200, 400])
@pytest.mark.parametrize("n", [18, 20, 22, 24])
def test_the_limit_returns_a_feasible_point_on_the_cube(n: int, limit: int) -> None:
    # x reaches 5ⁿ next to a bound of 5: steps of 1e13 turn rounding into real violations
    p = klee_minty(n)
    r = Solver(p, Options(scaling=False, tol_rel=0.0, max_iter=limit)).solve()
    assert r.status is Status.MAX_ITER
    assert r.events["newton_solves"] <= limit
    assert violation(p, r.x) <= 1e-9
    assert r.objective <= 0.7 * -(5.0**n)  # and it keeps the progress
    assert "feasible" not in r.message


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


def test_the_rounding_allowed_to_a_row_is_that_of_its_own_terms() -> None:
    w = Workspace.allocate(2, 1)
    w.A_dense[:] = [[1.0, 0.0, 0.0]]
    w.lbA[:], w.ubA[:] = -np.inf, 5.0
    w.x[:] = [5.1, 1e14, 0.0]  # the large variable is not in the row
    rules.row_activity(w)
    assert rules.row_violation(w, w.y) == pytest.approx(0.02)
