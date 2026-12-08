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


def add_reducible_rows(
    problem: Problem,
    planted: PlantedSolution,
    rng: np.random.Generator,
    *,
    empty: int = 2,
    singleton: int = 3,
    parallel: int = 3,
) -> tuple[Problem, PlantedSolution]:
    """Insert rows that presolve reduces; the planted solution stays optimal.

    ``empty`` zero rows, ``singleton`` rows ``a·x_k`` and ``parallel`` multiples (of either
    sign) of rows already present, all satisfied at the planted solution with zero multiplier
    (a copy of an active row is active too). The rows end up in random order.
    """
    n = problem.n
    xs = np.asarray(planted.x, dtype=float)
    blocks = [np.asarray(problem.A, dtype=float)]
    lows, highs = [np.asarray(problem.lbA, float)], [np.asarray(problem.ubA, float)]

    def push(row: Any, lo: float, hi: float) -> None:
        blocks.append(np.asarray(row, dtype=float)[None, :])
        lows.append(np.array([lo]))
        highs.append(np.array([hi]))

    for _ in range(empty):
        push(
            np.zeros(n),
            -float(rng.choice([0.0, 1.0, np.inf])),
            float(rng.choice([0.0, 1.0, np.inf])),
        )
    for _ in range(singleton):
        k = int(rng.integers(n))
        a = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 3.0))
        row = np.zeros(n)
        row[k] = a
        act = a * xs[k]
        push(row, act - (rng.uniform(0.1, 1.0) if rng.random() < 0.6 else np.inf),
             act + (rng.uniform(0.1, 1.0) if rng.random() < 0.6 else np.inf))  # fmt: skip
    for _ in range(parallel):
        pool = np.vstack(blocks)
        lo_all, hi_all = np.concatenate(lows), np.concatenate(highs)
        j = int(rng.integers(pool.shape[0]))
        c = float(rng.choice([-1.0, 1.0]) * rng.choice([0.3, 1.0, 2.5, 40.0]))
        lo, hi = (c * lo_all[j], c * hi_all[j]) if c > 0 else (c * hi_all[j], c * lo_all[j])
        if rng.random() < 0.5:  # a looser copy
            lo, hi = lo - 0.3 * abs(c), hi + 0.3 * abs(c)
        push(c * pool[j], lo, hi)

    A, lo, hi = np.vstack(blocks), np.concatenate(lows), np.concatenate(highs)
    lam_A = np.concatenate([planted.lam_A, np.zeros(A.shape[0] - problem.m)])
    order = rng.permutation(A.shape[0])
    out = Problem(
        problem.H, problem.f, A[order], problem.lb, problem.ub, lo[order], hi[order],
        dtype=problem.dtype,
    )  # fmt: skip
    return out, PlantedSolution(
        x=planted.x,
        lam_x=planted.lam_x,
        lam_A=lam_A[order].astype(problem.dtype),
        objective=planted.objective,
    )


def move_bounds_to_rows(
    problem: Problem, planted: PlantedSolution, rng: np.random.Generator, fraction: float
) -> tuple[Problem, PlantedSolution]:
    """Turn finite box bounds into singleton rows ``a·x_k ≤ a·ub_k`` (the same constraint).

    Each finite bound moves with probability ``fraction``, with a random scale ``a`` of either
    sign. A multiplier on a moved bound moves with it (divided by ``a``), so the planted
    point is still a KKT point and the rows are the *binding* constraints.
    """
    n = problem.n
    lb, ub = np.asarray(problem.lb, float).copy(), np.asarray(problem.ub, float).copy()
    lam_x = np.asarray(planted.lam_x, float).copy()
    rows, lows, highs, lams = [], [], [], []
    for k in range(n):
        for upper in (True, False):
            bound = ub[k] if upper else lb[k]
            if not np.isfinite(bound) or rng.random() >= fraction:
                continue
            a = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 3.0))
            row = np.zeros(n)
            row[k] = a
            at_most = (a > 0) == upper  # the row bounds a·x from above
            rows.append(row)
            lows.append(-np.inf if at_most else a * bound)
            highs.append(a * bound if at_most else np.inf)
            moves = lam_x[k] > 0 if upper else lam_x[k] < 0
            lams.append(lam_x[k] / a if moves else 0.0)
            if moves:
                lam_x[k] = 0.0
            if upper:
                ub[k] = np.inf
            else:
                lb[k] = -np.inf
    A = np.vstack([np.asarray(problem.A, float), *rows]) if rows else np.asarray(problem.A, float)
    lo = np.concatenate([problem.lbA, lows])
    hi = np.concatenate([problem.ubA, highs])
    lam_A = np.concatenate([planted.lam_A, lams])
    order = rng.permutation(A.shape[0])
    out = Problem(
        problem.H, problem.f, A[order], lb, ub, lo[order], hi[order], dtype=problem.dtype
    )  # fmt: skip
    return out, PlantedSolution(
        x=planted.x,
        lam_x=lam_x.astype(problem.dtype),
        lam_A=lam_A[order].astype(problem.dtype),
        objective=planted.objective,
    )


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
