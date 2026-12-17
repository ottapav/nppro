# ruff: noqa: T201
"""Search the family for slow or failed solves: ``python search.py SEEDS [DELTA ...]``."""

from __future__ import annotations

import sys

import numpy as np

from family import near_dependent_qp

import nppro

seeds = int(sys.argv[1])
deltas = [float(d) for d in sys.argv[2:]] or [1e-7, 1e-9, 1e-11]
rows = []
for delta in deltas:
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(15, 40))
        m = int(rng.integers(10, 40))
        rank = int(rng.integers(0, max(1, n // 5)))
        k = int(rng.integers(1, 6))
        p, opt = near_dependent_qp(n, m, rank=rank, rows=k, delta=delta, seed=seed)
        r = nppro.Solver(p, nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0)).solve()
        work = r.iterations + r.phase1_iterations + r.restart_iterations
        err = abs(r.objective - opt) / max(1.0, abs(opt))
        bad = r.status.name not in ("OPTIMAL", "SUBOPTIMAL") or r.restarts > 0 or err > 1e-5
        rows.append((delta, seed, n, m, rank, k, r.status.name, work, r.restarts, err, r.events))
        if bad or work > 10 * (n + m):
            print(f"delta {delta:.0e} seed {seed:4d} n {n} m {m} rank {rank} rows {k}: "
                  f"{r.status.name} work {work} restarts {r.restarts} err {err:.1e} {r.events}",
                  flush=True)
for delta in deltas:
    w = np.array([r[7] / (r[2] + r[3]) for r in rows if r[0] == delta])
    ok = sum(1 for r in rows if r[0] == delta and r[6] in ("OPTIMAL", "SUBOPTIMAL") and r[9] < 1e-5)
    print(f"delta {delta:.0e}: {ok}/{len(w)} ok, work/(n+m) median {np.median(w):.2f} max {w.max():.1f}")
