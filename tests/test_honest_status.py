"""``OPTIMAL`` means that every tolerance is met on the problem as it was given.

What misses one is ``SUBOPTIMAL``, and the message says which and by how much. Near the limit of the
precision (rows that nearly depend on each other, solutions of 1e7 and more, bounds of 1e8) both
happen. The violation is computed here again, with sums that have no rounding error of their own.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from nppro import Options, Problem, Result, Solver, Status, kkt_residuals, presolve

INF = np.inf


def violation(p: Problem, x: Any) -> float:
    """The largest violation of a bound, relative to ``max(1, |bound|)``."""
    values = np.r_[x, [math.sumprod(row.tolist(), x.tolist()) for row in np.asarray(p.A)]]
    worst = 0.0
    for lo, hi, v in zip(np.r_[p.lb, p.lbA], np.r_[p.ub, p.ubA], values, strict=True):
        for bound, beyond in ((lo, lo - v), (hi, v - hi)):
            if beyond > 0.0:
                worst = max(worst, beyond / max(1.0, abs(bound)))
    return worst


def copied_rows(seed: int, *, lp: bool) -> Problem:
    """Some rows are scaled copies of others up to 1e-8."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 40)), int(rng.integers(8, 60))
    A, x, C = rng.normal(size=(m, n)), rng.uniform(size=n), rng.normal(size=(n, n))
    of = rng.integers(0, m, m // 4)
    copies = A[of] * rng.uniform(0.5, 2.0, (of.size, 1)) + 1e-8 * rng.normal(size=(of.size, n))
    slack = np.where(rng.random(m) < 0.6, 0.0, rng.random(m))
    ubA = np.r_[A @ x + slack, copies @ x]
    f = 0.5 * rng.normal(size=n) - C.T @ (C @ x)
    H = None if lp else C.T @ C
    return Problem(H, f, np.vstack([A, copies]), 0.0, x + rng.integers(0, 3, n), -INF, ubA)


def far_solution(seed: int, *, lp: bool) -> Problem:
    """A solution of 1e7, on rows whose bounds are small: sums cancel."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 30)), int(rng.integers(8, 40))
    A, C, x = rng.normal(size=(m, n)), rng.normal(size=(n, n)), 1e7 * rng.uniform(-1, 1, n)
    A -= np.outer(A @ x / (x @ x), x)
    y = A @ x
    tight = np.arange(m) < n  # (more could contradict each other by their rounding errors)
    ubA = np.where(tight, y, y + rng.random(m))
    if lp:
        return Problem(None, -A.T @ (rng.random(m) * tight), A, -2e7, 2e7, -INF, ubA)
    H = C.T @ C
    return Problem(H, rng.normal(size=n) - H @ x, A, -INF, INF, -INF, ubA)


def far_bounds(seed: int, *, lp: bool) -> Problem:
    """Bounds of 1e8 on the variables, rows with small ones."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 30)), int(rng.integers(8, 40))
    A, C = rng.normal(size=(m, n)), rng.normal(size=(n, n))
    H = None if lp else 1e-6 * C.T @ C
    return Problem(H, rng.normal(size=n), A, -1e8, 1e8, -1.0, rng.random(m))


FAMILIES = [copied_rows, far_solution, far_bounds]


def check(p: Problem, r: Result, tol: float, seen: Counter[str]) -> None:
    """Whether the status is what the residuals of the point say."""
    seen[r.status.name] += 1
    if r.status is Status.NUMERICAL_ERROR:
        return
    assert r.status in (Status.OPTIMAL, Status.SUBOPTIMAL), r
    beyond = violation(p, r.x)
    q = kkt_residuals(p, r.x, r.lam_x, r.lam_A)
    if r.status is Status.OPTIMAL:
        assert beyond <= tol * (1.0 + 1e-6)
        scale = max(np.abs(p.f).max(), np.abs(p.f if p.H is None else p.H @ r.x + p.f).max())
        assert q.stationarity <= (tol + tol * scale) * (1.0 + 1e-6)
    elif "a bound is violated" in r.message:
        assert beyond > tol * (1.0 - 1e-6)
        said = re.search(r"violated by (\S+)", r.message)
        assert said is not None
        assert float(said[1]) == pytest.approx(beyond, rel=0.02)
    else:
        assert "dual residual" in r.message or "duality gap" in r.message


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("lp", [False, True])
def test_optimal_is_within_every_tolerance(family: Callable[..., Problem], lp: bool) -> None:
    seen: Counter[str] = Counter()
    for seed in range(60):
        p = family(seed, lp=lp)
        for tol in (1e-9, 1e-6):
            options = Options(tol_primal=tol, tol_dual=tol, predict=seed % 4 > 0)
            check(p, Solver(p, options).solve(), tol, seen)
    assert seen["OPTIMAL"] >= 60
    assert seen["NUMERICAL_ERROR"] == 0


def test_both_happen() -> None:
    """Up to 2.1.0 the violated ones were ``OPTIMAL`` too, or ``NUMERICAL_ERROR``."""
    seen: Counter[str] = Counter()
    for seed in range(60):
        p = far_solution(seed, lp=False)
        check(p, Solver(p).solve(), 1e-9, seen)
    assert min(seen["OPTIMAL"], seen["SUBOPTIMAL"]) >= 5


def test_a_looser_tolerance_is_enough() -> None:
    """The tolerance of the caller decides, not the smaller one the solver works with."""
    for seed in range(30):
        p = far_solution(seed, lp=False)
        r = Solver(p, Options(tol_primal=1e-6, tol_dual=1e-6)).solve()
        assert r.status is Status.OPTIMAL, r.message


@pytest.mark.parametrize("lp", [False, True])
def test_a_presolved_problem_is_judged_by_its_own_rows(lp: bool) -> None:
    """A row that is 1e6 times another shares its row: what is small there is not small here."""
    seen: Counter[str] = Counter()
    for seed in range(150):
        rng = np.random.default_rng(seed)
        n, m = int(rng.integers(3, 20)), int(rng.integers(3, 25))
        A, C = rng.normal(size=(m, n)), rng.normal(size=(n, n))
        ubA = A @ rng.uniform(size=n) + rng.random(m) * (rng.random(m) < 0.5)
        k, large = rng.integers(0, m, m // 2), 10.0 ** rng.integers(3, 8, m // 2)
        p = Problem(
            None if lp else C.T @ C, rng.normal(size=n), np.vstack([A, A[k] * large[:, None]]),
            0.0, 3.0, -INF, np.r_[ubA, ubA[k] * large],
        )  # fmt: skip
        r = Solver(presolve(p)).solve()
        check(p, r, 1e-9, seen)
        rounding = 1e-15 * (np.abs(np.asarray(p.A)) @ np.abs(r.x) + np.abs(p.ubA)).max()
        assert r.primal_residual == pytest.approx(
            kkt_residuals(p, r.x, r.lam_x, r.lam_A).primal, abs=8.0 * rounding
        )
    assert seen["OPTIMAL"] >= 100


def test_penalties_and_fits_say_the_same() -> None:
    seen: Counter[str] = Counter()
    for seed in range(60):
        rng = np.random.default_rng(seed)
        p = copied_rows(seed, lp=False)
        C = rng.normal(size=(2 * p.n, p.n))
        fit = Problem(None, np.zeros(p.n), p.A, p.lb, p.ub, p.lbA, p.ubA,
                      C=C, d=rng.normal(size=2 * p.n))  # fmt: skip
        r = Solver(fit).solve()
        seen[r.status.name] += 1
        if r.ok:
            assert violation(fit, r.x) <= 1e-9 * (1.0 + 1e-6)
        wA = np.where(rng.random(p.m) < 0.3, 0.1, INF)
        soft = Problem(p.H, p.f, p.A, p.lb, p.ub, p.lbA, p.ubA, wA=wA)
        r = Solver(soft).solve()
        seen[r.status.name] += 1
        if r.ok:
            hard = Problem(p.H, p.f, np.asarray(p.A)[wA == INF], p.lb, p.ub, -INF, p.ubA[wA == INF])
            assert violation(hard, r.x) <= 1e-9 * (1.0 + 1e-6)
    assert seen["OPTIMAL"] >= 60
