# ruff: noqa: T201
"""DAQP and quadprog on the family (through qpsolvers): ``python daqp_check.py SEEDS DELTA``."""

from __future__ import annotations

import sys
import warnings

import numpy as np
import qpsolvers

from family import near_dependent_qp

warnings.filterwarnings("ignore")
seeds, delta = int(sys.argv[1]), float(sys.argv[2])
ok = {"daqp": 0, "highs": 0}
for seed in range(seeds):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(15, 40))
    m = int(rng.integers(10, 40))
    rank = int(rng.integers(0, max(1, n // 5)))
    k = int(rng.integers(1, 6))
    p, opt = near_dependent_qp(n, m, rank=rank, rows=k, delta=delta, seed=seed)
    H = np.zeros((n, n)) if p.H is None else np.asarray(p.H, dtype=float)
    A = np.array(p.A, dtype=float)
    G = np.vstack([A, -A])
    h = np.concatenate([np.asarray(p.ubA), -np.asarray(p.lbA)])
    fin = np.isfinite(h)
    qp = qpsolvers.Problem(H.copy(), np.array(p.f, dtype=float), G[fin].copy(), h[fin].copy(), lb=np.array(p.lb, dtype=float), ub=np.array(p.ub, dtype=float))
    for s in ("daqp", "highs") if p.H is None else ("daqp",):
        try:
            sol = qpsolvers.solve_problem(qp, solver=s)
            if sol.found and abs(sol.obj - opt if hasattr(sol, "obj") else 0) >= 0:
                obj = 0.5 * sol.x @ H @ sol.x + np.asarray(p.f) @ sol.x
                good = abs(obj - opt) / max(1.0, abs(opt)) < 1e-5 and sol.primal_residual() < 1e-6
                ok[s] += int(good)
        except Exception:
            pass
print(delta, ok, "of", seeds)
