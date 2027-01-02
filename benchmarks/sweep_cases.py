"""The cases on which benchmarks/sweep.py tries the settings.

Small problems of the kinds that the guards of the solver are for: nearly dependent and integer
rows, bad scaling, a semidefinite and a zero Hessian, no feasible point, no bound, single
precision, penalties, least squares, sparse data, presolve, changes of the data and derivatives.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import nppro

FAMILIES = (
    "dense", "semidefinite", "scaled", "integer", "dependent", "infeasible", "open", "lp",
    "degenerate", "single", "sparse", "presolve", "penalty", "fit", "fit_ill", "fit_soft",
    "tall", "rows", "derivative", "limit",
)  # fmt: skip


def _qp(family: str, rng: np.random.Generator) -> tuple[Any, ...]:
    n = int(rng.integers(2, 40))
    m = int(rng.integers(1, 60))
    root = rng.standard_normal((n, n))
    H = root @ root.T + 1e-3 * np.eye(n)
    if family in ("semidefinite", "open"):
        root = rng.standard_normal((n, max(1, n // 2)))
        H = root @ root.T
    if family == "scaled":
        s = 10.0 ** rng.uniform(-5, 5, n)
        H = H * s[:, None] * s[None, :]
    A = rng.standard_normal((m, n))
    if family in ("integer", "degenerate"):
        A = rng.integers(-2, 3, (m, n)).astype(float)
    if family == "dependent" and m > 2:
        k = m - m // 2
        A[k:] = A[: m - k] + 10.0 ** rng.uniform(-11, -6) * rng.standard_normal((m - k, n))
    if family == "sparse":
        A *= rng.random((m, n)) < 0.15
    y = A @ rng.uniform(-1, 1, n)
    width = rng.uniform(0, 1, m) * (rng.random(m) < 0.6)
    if family == "degenerate":  # many bounds through one point
        y = A @ np.sign(rng.standard_normal(n))
        width[:] = 0.0
        lbA, ubA = y - rng.integers(0, 2, m), y
    else:
        lbA, ubA = y - width, y + width
    if family == "infeasible":
        k = int(rng.integers(m))
        lbA[k] += 20.0
        ubA[k] += 30.0
    f = rng.standard_normal(n) * 10.0 ** rng.uniform(-1, 2)
    bound = 1.0 if family == "degenerate" else 1.5
    lb, ub = np.full(n, -bound), np.full(n, bound)
    if family == "open":
        lb = np.where(rng.random(n) < 0.7, -np.inf, lb)
        ub = np.where(rng.random(n) < 0.7, np.inf, ub)
    return H, f, A, lb, ub, lbA, ubA


def _answer(r: nppro.Result) -> list[Any]:
    objective = r.objective if r.status is nppro.Status.OPTIMAL else 0.0
    return [r.status.name, float(objective), int(r.events.get("newton_solves", 0))]


def _fit(family: str, seed: int) -> list[Any]:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 30))
    rows = int(rng.integers(n, 6 * n)) if family != "tall" else int(rng.integers(20 * n, 60 * n))
    C = rng.standard_normal((rows, n))
    if family == "fit_ill":
        u, _, vt = np.linalg.svd(C, full_matrices=False)
        C = (u * np.logspace(0, -rng.uniform(4, 15), n)) @ vt
    d = C @ rng.uniform(-2, 2, n) + 0.1 * rng.standard_normal(rows)
    A = rng.standard_normal((n // 2, n))
    y = A @ rng.uniform(-1, 1, n)
    kwargs: dict[str, Any] = {"lb": -np.ones(n), "ub": np.ones(n), "lbA": y - 0.2, "ubA": y + 0.2}
    if family == "fit_soft":
        return _answer(nppro.solve_ls(C, lbC=d - 0.1, ubC=d + 0.1, **{"A": A, **kwargs}))
    if family == "tall":
        solver = nppro.Solver(nppro.Problem(None, np.zeros(n), A, C=C, d=d, **kwargs))
        solver.solve()
        solver.update(d=d + 0.01 * rng.standard_normal(rows))
        return _answer(solver.solve())
    return _answer(nppro.solve_ls(C, d, A, **kwargs))


def solve(family: str, seed: int) -> list[Any]:
    """Solve one case: ``[status, objective, Newton solves]``."""
    if family in ("fit", "fit_ill", "fit_soft", "tall"):
        return _fit(family, seed)
    rng = np.random.default_rng(seed)
    kind = family if family != "limit" else "dependent"
    H, f, A, lb, ub, lbA, ubA = _qp(kind, rng)
    n = f.size
    data: tuple[Any, ...] = (f, A, lb, ub, lbA, ubA)
    dtype = np.float32 if family == "single" else np.float64
    if family == "single":
        H, data = H.astype(dtype), tuple(a.astype(dtype) for a in data)
    problem: Any = nppro.Problem(None if family == "lp" else H, *data)
    if family == "penalty":
        wA = np.full(A.shape[0], 10.0 ** rng.uniform(-1, 3))
        problem = nppro.Problem(H, f, A, lb, ub, lbA + 2.0, ubA + 2.0, wA=wA)
    if family == "sparse":
        problem = nppro.Problem(H, f, nppro.CsrMatrix.from_dense(A), lb, ub, lbA, ubA)
    if family == "presolve":
        A = np.vstack([A, 2.0 * A[:1]])
        problem = nppro.Problem(H, f, A, lb, ub, np.r_[lbA, 2 * lbA[0]], np.r_[ubA, 2 * ubA[0]])
        problem = nppro.presolve(problem)
    options = nppro.Options(max_iter=int(rng.integers(5, 60)) if family == "limit" else None)
    solver = nppro.Solver(problem, options)
    first = _answer(solver.solve())
    if family == "derivative" and first[0] == "OPTIMAL":
        try:
            g = solver.gradient(np.ones(n))
            first[1] += float(np.sum(g.f))
        except ValueError:
            pass  # no derivative at this point: the answers alone are compared
    if family == "rows":  # warm: a large change of f, then of the bounds
        solver.update(f=-3.0 * f)
        second = _answer(solver.solve())
        solver.update(lbA=lbA - 0.5, ubA=ubA + 0.5)
        third = _answer(solver.solve())
        return [third[0], third[1] + second[1], first[2] + second[2] + third[2]]
    return first
