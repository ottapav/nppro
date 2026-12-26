"""A solve that a limit ends returns a feasible point, without a Newton solve beyond the limit."""

from __future__ import annotations

import numpy as np
import pytest

from nppro import Options, Problem, Solver, Status
from nppro._core import rules
from nppro._core.workspace import Workspace
from nppro.testing import random_psd_qp, random_qp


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
    for make in (random_qp, lambda n, m, seed: random_psd_qp(n, m, rank=n // 2, seed=seed)):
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
