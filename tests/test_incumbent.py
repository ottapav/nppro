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
from nppro.convex._reference import ReferenceSolver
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


@pytest.mark.parametrize("seed", [296, 5687])  # of the random test that found them
def test_a_repeated_solve_goes_on_from_its_point(seed: int) -> None:
    """The first run ends with a row that misses the tolerance by a hair, so the solve goes on.

    A new prediction there left the feasible set, and a limit ended the solve far outside.
    """
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 25)), int(rng.integers(5, 40))
    root, x, A = rng.standard_normal((n, n)), rng.standard_normal(n), rng.standard_normal((m, n))
    rng.random(2 * m)
    equal = (rng.random(m) < 0.3) & (rng.random(m) < n / (2 * m))
    y, f = A @ x, 5.0 * rng.standard_normal(n)
    lbA, ubA = y - np.where(equal, 0.0, rng.random(m)), y + np.where(equal, 0.0, rng.random(m))
    p = Problem(root.T @ root + 0.1 * np.eye(n), f, A, lbA=lbA, ubA=ubA)
    full = Solver(p).solve(x)
    assert full.status is Status.OPTIMAL
    for limit in range(1, full.events["newton_solves"] + 10):
        r = Solver(p, Options(max_iter=limit)).solve(x)
        assert r.primal_residual <= 1.1e-9
        assert _objective(p, r.x) <= _objective(p, x) + 1e-9


@pytest.mark.parametrize("size", [1.0, 1e6])
@pytest.mark.parametrize("seed", range(6))
def test_penalized_rows_keep_the_promise_for_the_hard_ones(seed: int, size: float) -> None:
    """In other units of ``x`` too: whether a row holds is measured relative to its bound."""
    rng = np.random.default_rng(seed)
    n, m = 12, 24
    root, start, A = rng.normal(size=(n, n)), size * rng.normal(size=n), rng.normal(size=(m, n))
    width = np.where(rng.random(m) < 0.3, 0.0, rng.random(m) * size)  # 0: an equality
    hard = rng.random(m) < 0.4
    price = np.where(hard, np.inf, 3.0 * size * rng.random(m))
    middle = A @ start
    p = Problem(root.T @ root + 0.1 * np.eye(n), 5.0 * size * rng.normal(size=n), A,
                lbA=middle - width, ubA=middle + width, wA=price)  # fmt: skip

    def far(x: np.ndarray) -> Any:
        return np.maximum(np.abs(A @ x - middle) - width, 0.0)

    def cost(x: np.ndarray) -> float:
        return _objective(p, x) + float(price[~hard] @ far(x)[~hard])

    full = Solver(p).solve(start)
    assert full.status is Status.OPTIMAL
    for limit in range(1, full.events["newton_solves"] + 1):
        r = Solver(p, Options(max_iter=limit)).solve(start)
        assert far(r.x)[hard].max() <= 1e-8 * size
        assert cost(r.x) <= cost(start) + 1e-9 * size**2


@pytest.mark.parametrize("rows", [0, 6])
@pytest.mark.parametrize("limits", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_a_fit_with_ranges_keeps_the_promise(rows: int, limits: bool, bounded: bool) -> None:
    """Each run fits some of the rows: its solution can cost more than the start."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n, mc = 8, 24
        start, C, A = rng.normal(size=n), rng.normal(size=(mc, n)), rng.normal(size=(rows, n))
        middle = C @ start + 2.0 * rng.normal(size=mc)
        width, force = rng.random(mc), np.where(rng.random(mc) < 0.7, rng.random(mc), np.inf)
        side = 1.5 if bounded else np.inf
        p = Problem(None, rng.normal(size=n), A if rows else None, start - side, start + side,
                    A @ start - 0.2 if rows else None, A @ start + 0.2 if rows else None,
                    C=C, lbC=middle - width, ubC=middle + width,
                    wC=force if limits else None)  # fmt: skip

        def cost(x: np.ndarray) -> float:
            far = np.maximum(np.abs(C @ x - middle) - width, 0.0)  # noqa: B023
            cap = force if limits else np.full(mc, np.inf)  # noqa: B023
            beyond = far > cap
            total = 0.5 * float(far[~beyond] @ far[~beyond])
            total += float(cap[beyond] @ (far[beyond] - 0.5 * cap[beyond]))
            return total + float(p.f @ x)  # noqa: B023

        full = Solver(p).solve(start)
        assert full.status is Status.OPTIMAL
        for limit in range(1, full.events["newton_solves"] + 1):
            r = Solver(p, Options(max_iter=limit)).solve(start)
            assert r.primal_residual <= 1e-9
            assert r.objective == pytest.approx(cost(r.x), abs=1e-9)
            assert cost(r.x) <= cost(start) + 1e-9
            assert "feasible" not in r.message


@pytest.mark.parametrize("seed", [131, 177, 234, 312])
def test_a_fit_with_dependent_columns_keeps_the_promise(seed: int) -> None:
    """The last stage works with a tiny weight and can leave the point far off for a while."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 25))
    mc, m = int(rng.integers(2, n + 4)), int(rng.integers(1, n + 4))
    C, x = rng.standard_normal((mc, n)), rng.standard_normal(n)
    if seed % 3 == 0:
        C[:, rng.integers(n)] = C[:, 0]
    A = rng.standard_normal((m, n))
    y, w = A @ x, 10 ** rng.uniform(-1.5, 0.7)
    lbA, ubA = y - rng.random(m) * w, y + rng.random(m) * w
    f = rng.standard_normal(n) * rng.choice([0.3, 3])
    d = C @ x + rng.standard_normal(mc) * 2
    lb, ub = x - 3 * rng.random(n), x + 3 * rng.random(n)
    p = Problem(None, f, A, lb, ub, lbA, ubA, C=C, d=d)

    def cost(z: np.ndarray) -> float:
        return 0.5 * float(np.sum((C @ z - d) ** 2)) + float(f @ z)

    solution = Solver(p).solve().x.copy()
    for start in (x, solution, 0.5 * (x + solution)):
        full = Solver(p).solve(start)
        assert full.status is Status.OPTIMAL
        for limit in range(1, full.events["newton_solves"] + 1):
            r = Solver(p, Options(max_iter=limit)).solve(start)
            assert r.primal_residual <= 1e-9
            assert cost(r.x) <= cost(start) + 1e-8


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
    e = engine_run(ReferenceSolver(p, Options(scaling=False)))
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
