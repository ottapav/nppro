"""Tight rows that are nearly dependent (ROADMAP §8, ``experiments/near_dependent``).

A tight row ``r = c₁A_i + c₂A_k + β·e_v + δ·noise`` (two active rows, one active variable)
with ``δ = 1e-7`` is independent, but its Schur pivot is below ``eps`` times its size, where
the factor cannot hold it. ``face.prove`` sees the row move with the direction; the factor
rejects it again. Before ``DEP_UNRESOLVED`` the row was proven and rejected at every
iteration with no change of the iterate, until the cycle detector ended the run.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inside import python_only
from nppro import Options, Problem, Solver, Status
from nppro.core import driver, engine
from nppro.testing import random_psd_qp


def near_dependent_qp(seed: int, delta: float) -> tuple[Problem, float]:
    """The family of ``experiments/near_dependent/family.py``, sizes drawn from ``seed``."""
    sizes = np.random.default_rng(seed)
    n = int(sizes.integers(15, 40))
    m = int(sizes.integers(10, 40))
    rank = int(sizes.integers(0, max(1, n // 5)))
    rows = int(sizes.integers(1, 6))
    rng = np.random.default_rng(seed + 10_000)
    problem, planted = random_psd_qp(
        n, m, rank=rank, seed=seed, active_fraction=0.6, degenerate_fraction=0.3
    )
    A = np.array(problem.A, dtype=float)
    lbA = np.array(problem.lbA, dtype=float)
    ubA = np.array(problem.ubA, dtype=float)
    lb = np.asarray(problem.lb, dtype=float)
    ub = np.asarray(problem.ub, dtype=float)
    x = np.asarray(planted.x, dtype=float)
    y = A @ x
    tight = [j for j in range(m) if abs(y[j] - lbA[j]) < 1e-12 or abs(y[j] - ubA[j]) < 1e-12]
    at_bound = [i for i in range(n) if abs(x[i] - lb[i]) < 1e-12 or abs(x[i] - ub[i]) < 1e-12]
    loose = [j for j in range(m) if j not in tight]
    rng.shuffle(loose)
    for j in loose[:rows]:
        i, k = rng.choice(tight, size=2, replace=False)
        v = int(rng.choice(at_bound))
        a = rng.uniform(0.5, 1.5) * A[i] - rng.uniform(0.5, 1.5) * A[k]
        a[v] += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5)
        a += delta * np.linalg.norm(a) * rng.standard_normal(n) / np.sqrt(n)
        A[j] = a
        value = float(a @ x)
        if rng.random() < 0.5:
            lbA[j], ubA[j] = value, value + rng.uniform(0.1, 1.0)
        else:
            lbA[j], ubA[j] = value - rng.uniform(0.1, 1.0), value
    out = Problem(problem.H, problem.f, A=A, lbA=lbA, ubA=ubA, lb=lb, ub=ub)
    return out, float(planted.objective)


# Seeds that end NUMERICAL_ERROR without DEP_UNRESOLVED (locally) and solve on every CI
# platform. The family is chaotic near its failures: the problem data differ in the last bits
# between numpy builds, and other seeds (16, 57) change their path between platforms.
@pytest.mark.parametrize("seed", [23, 49])
def test_a_row_the_factor_cannot_hold_does_not_stall_the_run(seed: int) -> None:
    problem, optimum = near_dependent_qp(seed, 1e-7)
    # the mechanism is the engine's: without the prediction, which leads around the row or not
    options = Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0, predict=False)
    r = Solver(problem, options).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert r.objective == pytest.approx(optimum, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("predict", [True, False])
def test_phase_1_accepts_a_violation_that_nothing_proves_necessary(predict: bool) -> None:
    """At ``δ = 1e-8`` Phase I stops at ``κ`` of about 1e-8: 53 of 300 seeds failed without it."""
    options = Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0, predict=predict)
    for seed in (8, 9, 12, 15, 18, 21, 52, 62, 63, 68, 75, 84):
        problem, optimum = near_dependent_qp(seed, 1e-8)
        r = Solver(problem, options).solve()
        assert r.status is Status.OPTIMAL, (seed, r.message)
        assert r.objective == pytest.approx(optimum, rel=1e-6, abs=1e-6)


def _lp_with_copied_rows(seed: int, delta: float, margin: float = 0.0) -> Problem:
    """An LP in a box, some rows of which are scaled copies of others up to ``delta``.

    With a ``margin`` one more row contradicts a combination of the others by it.
    """
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 60)), int(rng.integers(8, 80))
    A = rng.normal(size=(m, n))
    x = rng.uniform(size=n)
    C = rng.normal(size=(n, n))
    of = rng.integers(0, m, m // 4)
    copies = A[of] * rng.uniform(0.5, 2.0, (of.size, 1)) + delta * rng.normal(size=(of.size, n))
    equal = rng.random(m) < 0.15
    slack = np.where(equal | (rng.random(m) < 0.5), 0.0, rng.random(m))
    ubA = np.r_[A @ x + slack, copies @ x]
    lbA = np.r_[np.where(equal, A @ x, -np.inf), np.full(of.size, -np.inf)]
    A = np.vstack([A, copies])
    if margin > 0.0:
        y = rng.random(ubA.size) * (rng.random(ubA.size) < 0.4)
        A, lbA, ubA = np.vstack([A, y @ A]), np.r_[lbA, y @ ubA + margin], np.r_[ubA, np.inf]
    f = 0.5 * rng.normal(size=n) - C.T @ (C @ x)
    return Problem(None, f, A, 0.0, x + rng.integers(0, 3, n), lbA, ubA)


@pytest.mark.parametrize("predict", [True, False])
def test_the_multipliers_of_nearly_dependent_rows_are_refined(predict: bool) -> None:
    """The factor squares their conditioning: ``λ`` lost the digits that ``x`` kept."""
    for seed in range(60):
        r = Solver(_lp_with_copied_rows(seed, 1e-5), Options(predict=predict)).solve()
        assert r.status is Status.OPTIMAL, (seed, r.message)


def _lp_with_noisy_copies(seed: int) -> Problem:
    """An LP in a box around a feasible point, half of its rows ``±`` the others and noise."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 30)), int(rng.integers(5, 40))
    A, x = rng.normal(size=(m, n)), rng.normal(size=n)
    noise = 10.0 ** rng.uniform(-10, -5, m)
    for j in range(m // 2, m):
        A[j] = A[j - m // 2] * rng.choice([1.0, -1.0]) + noise[j] * rng.normal(size=n)
    lower, upper = rng.random(m), rng.random(m) * (rng.random(m) < 0.7)
    lb, ub = x - rng.random(n), x + rng.random(n)
    return Problem(None, rng.normal(size=n), A, lb, ub, A @ x - lower, A @ x + upper)


@pytest.mark.parametrize("predict", [True, False])
def test_the_last_correction_stays_in_the_feasible_set(predict: bool) -> None:
    """Putting the active rows back onto their bounds moved ``x`` across others, by up to 0.6."""
    for seed in (76, 428, 488, 542, 553, 675, 973, 975, 1088, 1164, 1180, 1190, 1247, 1305):
        r = Solver(_lp_with_noisy_copies(seed), Options(predict=predict)).solve()
        assert r.primal_residual < 1e-6, (seed, r.message)


def test_a_small_contradiction_is_still_infeasible() -> None:
    for seed in range(40):
        r = Solver(_lp_with_copied_rows(seed, 1e-8, margin=1e-6)).solve()
        assert r.status is Status.INFEASIBLE, (seed, r.message)


def semidefinite_qp_with_near_copies(seed: int) -> Problem:
    """A feasible QP with ``H`` of a third of the rank, and copies of a third of its rows."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 40))
    m = int(rng.integers(10, n))
    k = max(1, m // 3)
    a = rng.normal(size=(m, n)) * (rng.random((m, n)) < 0.3)
    a = np.vstack([a, a[:k] + 1e-6 * rng.normal(size=(k, n))])
    x = rng.normal(size=n)
    y = a @ x
    g = rng.normal(size=(n // 3, n))
    slack = rng.random(m + k) * (rng.random(m + k) < 0.5)
    return Problem(g.T @ g, rng.normal(size=n), a, x - 3.0, x + 3.0, y - slack, y + slack)


@pytest.mark.parametrize("tol", [1e-9, 1e-6])
def test_a_larger_proximal_weight_holds_the_rows(tol: float) -> None:
    """The first weight alone solves 41 to 43 % of the family (400 seeds), the larger ones 94 %."""
    options = Options(tol_primal=tol, tol_dual=tol)
    solved = 0
    for seed in range(40):
        problem = semidefinite_qp_with_near_copies(seed)
        r = Solver(problem, options).solve()
        solved += r.status is Status.OPTIMAL
        if r.status is Status.OPTIMAL:
            y = np.asarray(problem.A) @ r.x
            scale = np.maximum(1.0, np.abs(y)) * tol * 1.01
            assert np.all(y >= problem.lbA - scale) and np.all(y <= problem.ubA + scale)
    assert solved >= 30  # 35 and 39; chaotic: any change moves 40 seeds by up to 6, 2 000 by 1 %


@python_only
@pytest.mark.parametrize("spoiled", ["point", "status"])
def test_a_larger_weight_that_ends_worse_is_undone(
    spoiled: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The solve returns to the point of the smaller weight, which misses the rows by 1e-6."""
    weights: list[float] = []
    solve = driver.minimize_with_restart

    def observed(H: Any, H0: Any, w: Any, use: Any, *rest: Any) -> int:
        weights.append(use.first)
        status = int(solve(H, H0, w, use, *rest))
        if use.first > weights[0]:
            w.x[:-1] += 0.01
            return engine.NUMERICAL_ERROR if spoiled == "status" else status
        return status

    monkeypatch.setattr(driver, "minimize_with_restart", observed)
    r = Solver(semidefinite_qp_with_near_copies(23)).solve()
    assert max(weights) > weights[0] == weights[-1]
    assert r.status is Status.SUBOPTIMAL
    assert r.primal_residual < 1e-4
    assert r.dual_residual < 1e-9
