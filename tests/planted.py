"""Test helpers: feasible starting points and redundant rows for planted problems."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog

from nppro import Problem
from nppro.testing import PlantedSolution


def feasible_start(
    problem: Problem, planted: PlantedSolution, rng: np.random.Generator, mode: str
) -> Any:
    """A feasible point of ``problem``.

    ``planted``: the known solution. ``vertex``: a vertex of the feasible set
    (random LP objective, trust region of radius 5 around the solution).
    ``blend``: a random point on the segment between the two.
    """
    xs = np.asarray(planted.x, dtype=float)
    if mode == "planted":
        return xs
    n, m = problem.n, problem.m
    lo = np.maximum(problem.lb, xs - 5.0)
    hi = np.minimum(problem.ub, xs + 5.0)
    kw: dict[str, Any] = {}
    if m:
        assert problem.A is not None
        a = np.asarray(problem.A, dtype=float)
        eq = problem.lbA == problem.ubA
        rows, rhs = [], []
        for j in np.flatnonzero(~eq):
            if np.isfinite(problem.ubA[j]):
                rows.append(a[j])
                rhs.append(problem.ubA[j])
            if np.isfinite(problem.lbA[j]):
                rows.append(-a[j])
                rhs.append(-problem.lbA[j])
        if rows:
            kw["A_ub"], kw["b_ub"] = np.array(rows), np.array(rhs)
        if eq.any():
            kw["A_eq"], kw["b_eq"] = a[eq], problem.lbA[eq]
    res = linprog(
        rng.standard_normal(n), bounds=list(zip(lo, hi, strict=True)), method="highs-ds", **kw
    )
    if res.status != 0:
        return xs
    theta = 1.0 if mode == "vertex" else rng.uniform(0.2, 0.9)
    return xs + theta * (res.x - xs)


def add_redundant_rows(
    problem: Problem, planted: PlantedSolution, rng: np.random.Generator, count: int
) -> Problem:
    """Append scaled copies and sums of active rows (same solution, dependent active set)."""
    assert problem.A is not None
    a = np.asarray(problem.A, dtype=float)
    lo, hi = problem.lbA.copy(), problem.ubA.copy()
    xs = np.asarray(planted.x, dtype=float)
    y = a @ xs
    active = [j for j in range(a.shape[0]) if abs(y[j] - lo[j]) < 1e-9 or abs(y[j] - hi[j]) < 1e-9]
    pool = active or list(range(a.shape[0]))
    blocks, lows, highs = [a], [lo], [hi]
    for _ in range(count):
        j = int(rng.choice(pool))
        c = float(rng.choice([0.5, 2.0, -1.0, 1.0]))
        blocks.append((c * a[j])[None, :])
        lows.append(np.array([c * (lo[j] if c > 0 else hi[j])]))
        highs.append(np.array([c * (hi[j] if c > 0 else lo[j])]))
    for _ in range(count // 2 if len(active) >= 2 else 0):
        i, j = rng.choice(active, 2, replace=False)
        s = y[i] + y[j]
        blocks.append((a[i] + a[j])[None, :])
        lows.append(np.array([s - rng.choice([0.0, 1.0])]))
        highs.append(np.array([s + rng.choice([0.0, 1.0])]))
    return Problem(
        problem.H, problem.f, np.vstack(blocks), problem.lb, problem.ub,
        np.concatenate(lows), np.concatenate(highs),
    )  # fmt: skip


def integer_lp(seed: int) -> Problem:
    """Degenerate LP with small integer data: many tied vertices, a cycling trap.

    Feasible by construction (the rows are built around an integer point), bounded by the box.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 25))
    m = int(rng.integers(0, 30))
    A = rng.integers(-3, 4, (m, n)).astype(float)
    lb = rng.integers(-3, 1, n).astype(float)
    ub = lb + rng.integers(0, 5, n)
    x0 = np.clip(rng.integers(-2, 3, n), lb, ub).astype(float)
    act = A @ x0
    lbA = act - rng.integers(0, 3, m)
    ubA = act + rng.integers(0, 3, m)
    f = rng.integers(-3, 4, n).astype(float)
    return Problem(None, f, A, lb, ub, lbA, ubA)


def highs(problem: Problem) -> Any:
    """Solve the LP of ``problem`` with HiGHS (the reference for the tests)."""
    m = problem.m
    ineq: list[Any] = []
    rhs: list[float] = []
    eq: list[Any] = []
    eq_rhs: list[float] = []
    if m:
        assert problem.A is not None
        a = np.asarray(problem.A, dtype=float)
        for j in range(m):
            if problem.lbA[j] == problem.ubA[j]:
                eq.append(a[j])
                eq_rhs.append(float(problem.lbA[j]))
                continue
            if np.isfinite(problem.ubA[j]):
                ineq.append(a[j])
                rhs.append(float(problem.ubA[j]))
            if np.isfinite(problem.lbA[j]):
                ineq.append(-a[j])
                rhs.append(float(-problem.lbA[j]))
    bounds = [
        (None if np.isinf(lo) else float(lo), None if np.isinf(hi) else float(hi))
        for lo, hi in zip(problem.lb, problem.ub, strict=True)
    ]
    return linprog(
        np.asarray(problem.f, dtype=float),
        A_ub=np.array(ineq) if ineq else None,
        b_ub=rhs if ineq else None,
        A_eq=np.array(eq) if eq else None,
        b_eq=eq_rhs if eq else None,
        bounds=bounds,
        method="highs",
    )
