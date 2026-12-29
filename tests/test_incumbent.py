"""From a feasible start, ``x`` stays feasible and the objective never rises (``core/driver.py``).

The prediction and a restart from elsewhere only propose a point. It replaces ``x`` if it is
feasible and better.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inside import engine_run, python_only
from nppro import Options, Problem, Solver, Status
from nppro.core import predict, rules

KINDS = ["qp", "lp", "semidefinite"]


def _problem(kind: str, seed: int, n: int = 20, m: int = 30) -> Problem:
    """``|x| ≤ 2``, ``|Ax| ≤ 1``: the origin is feasible, and many rows are active in the end."""
    rng = np.random.default_rng(seed)
    root = rng.normal(size=(n, n))
    h = {"qp": root @ root.T / n + 0.05 * np.eye(n), "lp": None,
         "semidefinite": root[:, :4] @ root[:, :4].T}[kind]  # fmt: skip
    f, A = 5.0 * rng.normal(size=n), rng.normal(size=(m, n))
    return Problem(h, f, A, -2.0, 2.0, -np.ones(m), np.ones(m))


def _objective(p: Problem, x: np.ndarray) -> float:
    quadratic = 0.0 if p.H is None else 0.5 * float(x @ (p.H @ x))
    return quadratic + float(p.f @ x)


def _violation(p: Problem, x: np.ndarray) -> float:
    assert p.A is not None
    return float(max(np.abs(p.A @ x).max() - 1.0, np.abs(x).max() - 2.0, 0.0))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("kind", KINDS)
def test_a_solve_stopped_anywhere_is_feasible_and_no_worse(kind: str, seed: int) -> None:
    p = _problem(kind, seed)
    solution = Solver(p).solve()
    for start in (np.zeros(20), 0.97 * solution.x):
        worst = _objective(p, start)
        for limit in range(1, solution.events["newton_solves"] + 1, 3):
            r = Solver(p, Options(max_iter=limit)).solve(start)
            assert _violation(p, r.x) <= 1e-9
            assert _objective(p, r.x) <= worst + 1e-9 * (1.0 + abs(worst))


@pytest.mark.parametrize("seed", range(4))
def test_penalized_rows_keep_the_promise_for_the_hard_ones(seed: int) -> None:
    p = _problem("qp", seed)
    assert p.A is not None
    weights = np.where(np.arange(30) % 2 == 0, 0.5, np.inf)
    soft = Problem(p.H, p.f, p.A, -2.0, 2.0, p.lbA, p.ubA, wA=weights)

    def cost(x: np.ndarray) -> float:
        over = np.maximum(np.abs(p.A @ x) - 1.0, 0.0)
        return _objective(p, x) + 0.5 * float(over[::2].sum())

    full = Solver(soft).solve()
    assert full.status is Status.OPTIMAL
    for limit in range(1, full.events["newton_solves"] + 1, 3):
        r = Solver(soft, Options(max_iter=limit)).solve(np.zeros(20))
        assert np.abs(p.A @ r.x)[1::2].max() <= 1.0 + 1e-9
        assert cost(r.x) <= 1e-9


@python_only  # replaces the prediction, which every compiled solve has inside
@pytest.mark.parametrize("proposal", ["worse", "infeasible", "better"])
def test_only_a_feasible_and_better_proposal_replaces_x(
    proposal: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _problem("qp", 0)
    best = Solver(p).solve().x
    start = 0.9 * best
    point = {"worse": -0.2 * best, "infeasible": 5.0 * best, "better": 0.99 * best}[proposal]
    options = Options(max_iter=1, scaling=False)  # nothing is left for the engine
    solver = Solver(p, options)
    seen: list[np.ndarray] = []

    def propose(H: Any, w: Any, rho: float, params: Any, max_iter: int) -> bool:
        w.x[:20] = np.clip(point, -2.0, 2.0)
        return True

    def watch(H: Any, w: Any, x0: Any, compare: Any = rules.lowers) -> bool:
        seen.append(w.x[:20].copy())
        return bool(compare(H, w, x0))

    monkeypatch.setattr(predict, "working_set", propose)
    monkeypatch.setattr(rules, "lowers", watch)
    r = solver.solve(start)
    assert _violation(p, r.x) <= 1e-9
    assert _objective(p, r.x) <= _objective(p, start) + 1e-12
    if proposal == "better":
        assert _objective(p, r.x) <= _objective(p, point) + 1e-9
    if proposal != "infeasible":  # (Phase I may be stopped by the limit: nothing to compare then)
        np.testing.assert_allclose(seen[0], point, atol=1e-9)


@python_only
@pytest.mark.parametrize("kind", KINDS)
def test_the_comparison_of_two_points(kind: str) -> None:
    """It resolves differences that the objectives themselves lose to rounding."""
    p = _problem(kind, 1)
    e = engine_run(Solver(p, Options(scaling=False)))
    w = e.w
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.uniform(-1, 1, 20), rng.uniform(-1, 1, 20)
        w.x[:20] = a
        assert rules.lowers(e.H, w, np.r_[b, 0.0]) == (_objective(p, a) < _objective(p, b))
    w.x[:20] = a
    assert not rules.lowers(e.H, w, np.r_[a, 0.0])  # equal is not better
    gradient = (0.0 if p.H is None else p.H @ a) + p.f
    w.x[:20] = a - 1e-13 * gradient
    assert rules.lowers(e.H, w, np.r_[a, 0.0])
