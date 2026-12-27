"""Reference branch and bound (``nppro.discrete.tree``): oracle, rules and bookkeeping."""

from __future__ import annotations

import functools

import numpy as np
import pytest

from nppro import Problem
from nppro.discrete import TreeRules, branch_and_bound
from nppro.discrete import tree as tr
from nppro.discrete.miqp import bruteforce, hybrid_mpc, portfolio, random_miqp

RULES = {
    "default": TreeRules(),
    "child_bound": TreeRules(child_bound=True),
    "pool": TreeRules(child_bound=True, pool=3),
    "integers_last": TreeRules(child_bound=True, pool=64, integers_last=True),
    "rc_fixing": TreeRules(child_bound=True, pool=64, reduced_cost_fixing=True),
    "most_fractional": TreeRules(branching="most_fractional", child_bound=True),
    "regularized": TreeRules(regularize=0.05, child_bound=True),
}
FAMILIES = {
    "random": lambda s: random_miqp(8, 3, 4, s),
    "mpc": lambda s: hybrid_mpc(5, s),
    "portfolio": lambda s: portfolio(7, 3, s),
}


@functools.cache  # the same for every rule
def optimum(family: str, seed: int) -> float:
    return bruteforce(*FAMILIES[family](seed))[0]


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", range(2))
def test_the_optimum_equals_the_brute_force_one(rule: str, family: str, seed: int) -> None:
    problem, integer = FAMILIES[family](seed)
    result = branch_and_bound(problem, integer, RULES[rule])
    best = optimum(family, seed)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(best, rel=1e-6, abs=1e-8)
    assert result.x is not None
    x = result.x[integer]
    assert np.all(np.abs(x - np.round(x)) == 0.0)  # reported exactly integral
    assert problem.objective(result.x) == pytest.approx(result.objective)
    ax = problem.A @ result.x
    tol = 1e-6
    assert np.all(ax >= problem.lbA - tol) and np.all(ax <= problem.ubA + tol)
    assert np.all(result.x >= problem.lb - tol) and np.all(result.x <= problem.ub + tol)


@pytest.mark.parametrize("seed", range(4))
def test_start_strategy_changes_no_node(seed: int) -> None:
    # a checkpoint and a restore reach the same node problem: the tree must be the same
    problem, integer = random_miqp(10, 3, 5, seed)
    base = branch_and_bound(problem, integer, TreeRules(child_bound=True))
    pooled = branch_and_bound(problem, integer, TreeRules(child_bound=True, pool=64))
    assert base.log.array("depth").tolist() == pooled.log.array("depth").tolist()
    assert base.log.array("outcome").tolist() == pooled.log.array("outcome").tolist()
    assert pooled.start_counts()["restore"] == 0 and base.start_counts()["checkpoint"] == 0


def test_the_child_bound_only_removes_solves() -> None:
    problem, integer = random_miqp(12, 4, 6, 1)
    plain = branch_and_bound(problem, integer)
    bound = branch_and_bound(problem, integer, TreeRules(child_bound=True))
    assert plain.objective == pytest.approx(bound.objective)
    assert bound.solved <= plain.solved
    assert bound.nodes - bound.solved == int(
        (bound.log.array("outcome") == tr.OUT_PRUNED_CHILD).sum()
    )
    assert plain.nodes == plain.solved


def test_a_small_pool_falls_back_to_restore() -> None:
    problem, integer = random_miqp(10, 3, 5, 2)
    result = branch_and_bound(problem, integer, TreeRules(child_bound=True, pool=2))
    counts = result.start_counts()
    assert counts["checkpoint"] > 0 and counts["restore"] > 0


def test_an_infeasible_problem_is_reported() -> None:
    # x0 + x1 = 1.5 has no solution in binaries
    problem = Problem(np.eye(2), np.zeros(2), np.ones((1, 2)), 0.0, 1.0, 1.5, 1.5)
    result = branch_and_bound(problem, [0, 1])
    assert result.status == "infeasible" and result.x is None and result.objective == np.inf


def test_the_node_limit_stops_the_search() -> None:
    problem, integer = random_miqp(12, 4, 6, 1)
    result = branch_and_bound(problem, integer, TreeRules(node_limit=5))
    assert result.status == "node_limit" and result.nodes == 5


def test_general_integers_are_branched_on_floor_and_ceil() -> None:
    # min (x - 2.4)² + (y - 0.6)²  with x in {0..5}, y in {0, 1}: optimum x = 2, y = 1
    problem = Problem(2.0 * np.eye(2), np.array([-4.8, -1.2]), None, 0.0, [5.0, 1.0])
    result = branch_and_bound(problem, [0, 1], TreeRules(child_bound=True))
    assert result.status == "optimal" and result.x is not None
    assert result.x.tolist() == [2.0, 1.0]


def test_integers_need_finite_bounds() -> None:
    problem = Problem(np.eye(2), np.zeros(2), None, [0.0, -np.inf], [1.0, 1.0])
    with pytest.raises(ValueError, match="finite bounds"):
        branch_and_bound(problem, [0, 1])


def test_the_log_counts_what_the_solver_counted() -> None:
    problem, integer = random_miqp(8, 3, 4, 0)
    result = branch_and_bound(problem, integer)
    log = result.log
    assert len(log) == result.nodes == result.solved
    assert np.all(log.array("iterations") >= log.array("phase1"))
    assert log.array("start")[0] == tr.START_ROOT
    assert result.per_solve("iterations") == pytest.approx(
        result.total("iterations") / result.nodes
    )
