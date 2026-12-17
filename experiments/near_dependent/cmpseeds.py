# ruff: noqa: T201
"""Print, per seed, whether the solve is clean (no restart, planted objective)."""

from __future__ import annotations

import sys

import numpy as np

from family import near_dependent_qp

import nppro

delta = float(sys.argv[2])
for seed in range(int(sys.argv[1])):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(15, 40))
    m = int(rng.integers(10, 40))
    rank = int(rng.integers(0, max(1, n // 5)))
    k = int(rng.integers(1, 6))
    p, opt = near_dependent_qp(n, m, rank=rank, rows=k, delta=delta, seed=seed)
    r = nppro.Solver(p, nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0)).solve()
    err = abs(r.objective - opt) / max(1.0, abs(opt))
    clean = r.restarts == 0 and r.status.name in ("OPTIMAL", "SUBOPTIMAL") and err < 1e-6
    print(seed, n, m, int(clean), r.status.name, r.restarts, f"{err:.1e}")
