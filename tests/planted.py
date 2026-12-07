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
