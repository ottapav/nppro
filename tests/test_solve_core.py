"""Weights and refinement of one solve (``_core/solve.py``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inside import engine_run
from nppro import Options, Problem, Solver, Status
from nppro._core import data, metric, setup, solve
from nppro._core.workspace import Params
from nppro.testing import random_qp


def _python(fn: Any) -> Any:
    return getattr(fn, "py_func", fn)


def test_tighter_changes_the_two_dual_tolerances_only() -> None:
    p = Params(*range(1, len(Params._fields) + 1))
    q = _python(solve._tighter)(p, 0.5)
    assert q == p._replace(tol_dual=0.5 * p.tol_dual, tol_rel=0.5 * p.tol_rel)


def test_the_kind_of_a_hessian() -> None:
    rule = Options()._weight_rule(np.float64)
    given = Options(prox_rho=1e-4)._weight_rule(np.float64)

    def choose(H: Any, rule: solve.WeightRule, old: float = 0.0) -> tuple[Any, ...]:
        perm, W = np.empty(3, np.int32), np.empty((3, 3))
        out: tuple[Any, ...] = solve.choose_weights(H, perm, W, rule, old, False)
        return out

    big = 4.0
    direct = choose(np.diag([big, 1.0]), rule)
    assert direct == (solve.DEFINITE, big, 0.0, rule.first * big, rule.retry * big)
    prox = choose(np.diag([big, 0.0]), rule)
    assert prox == (
        solve.SEMIDEFINITE, big, rule.first * big, rule.retry * big, rule.last * big
    )  # fmt: skip
    assert choose(np.diag([big, 1.0]), given) == (solve.DEFINITE, big, 0.0, 0.0, 0.0)
    assert choose(np.diag([big, -1.0]), rule)[0] == solve.NONCONVEX
    C = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    fit = choose(setup.factor_metric(C, np.ones(3), np.ones(2), 1.0, np.float64), rule)
    assert fit[0] == solve.DEFINITE and fit[1] == pytest.approx(5.0)
    assert fit[2] == fit[4] == 0.0 < fit[3]
    empty = choose(np.zeros((2, 2)), rule, 7.0)  # H = 0 keeps the size it had
    assert empty[:2] == (solve.SEMIDEFINITE, 7.0)


def test_the_largest_entry_in_every_storage() -> None:
    H = np.array([[2.0, -3.0], [-3.0, 5.0]])
    sparse = data.csr(H)
    assert metric.largest(H) == metric.largest(sparse) == 5.0
    assert metric.largest(np.zeros((0, 0))) == 0.0


def test_the_counters_add_up_over_the_refinement() -> None:
    """An unreachable tolerance: every attempt counts, and the last point is judged."""
    problem = random_qp(12, 6, seed=3)[0]
    once = Solver(problem).solve()
    s = Solver(problem, Options(tol_dual=1e-300, tol_rel=0.0))
    r = s.solve()
    assert r.status is Status.SUBOPTIMAL
    assert r.message.startswith("optimal for the working precision, but the ")
    assert r.iterations + r.outer_iterations > once.iterations + once.outer_iterations
    assert r.outer_iterations >= 2  # one pass for each attempt
    assert engine_run(s).counts[0] == r.iterations


def test_a_nonconvex_update_leaves_the_solver_as_it_was() -> None:
    s = Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0))
    weights = engine_run(s).rho, engine_run(s).rho_retry, engine_run(s).rho_last
    with pytest.raises(ValueError, match="eigenvalue below -"):
        s.update(H=np.diag([1.0, -1.0]))
    assert (engine_run(s).rho, engine_run(s).rho_retry, engine_run(s).rho_last) == weights
    assert s.solve().x.tolist() == [1.0, 1.0]
