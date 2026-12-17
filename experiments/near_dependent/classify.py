# ruff: noqa: T201
"""Why the first attempt fails, for the failing seeds of search.py (run with NPPRO_TRACE=1)."""

from __future__ import annotations

import collections
import contextlib
import io
import sys

import numpy as np

from family import near_dependent_qp

import nppro

seeds, delta = int(sys.argv[1]), float(sys.argv[2])
causes = collections.Counter()
for seed in range(seeds):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(15, 40))
    m = int(rng.integers(10, 40))
    rank = int(rng.integers(0, max(1, n // 5)))
    k = int(rng.integers(1, 6))
    p, opt = near_dependent_qp(n, m, rank=rank, rows=k, delta=delta, seed=seed)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = nppro.Solver(p, nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0)).solve()
    err = abs(r.objective - opt) / max(1.0, abs(opt))
    if r.restarts == 0 and r.status.name in ("OPTIMAL", "SUBOPTIMAL") and err < 1e-5:
        continue
    text = buf.getvalue()
    first = text.split("first attempt")[0]
    if "phase I: 0 feasible False" in first:
        cause = "phase I stops with kappa > 0"
    elif "cycling" in first:
        cause = "cycle"
    elif "stagnation" in first:
        cause = "stagnation"
    elif "row violation" in first:
        cause = "row violation at exit"
    elif "transition failed" in first or "reset failed" in first:
        cause = "factor"
    else:
        cause = "other: " + r.status.name
    causes[cause] += 1
    print(seed, cause, r.status.name, f"err {err:.1e}", flush=True)
print(dict(causes))
