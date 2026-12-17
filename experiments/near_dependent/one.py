# ruff: noqa: T201
"""Solve one problem of the family: ``python one.py SEED DELTA`` (sizes drawn as in search.py)."""

from __future__ import annotations

import sys

import numpy as np

from family import near_dependent_qp

import nppro

seed, delta = int(sys.argv[1]), float(sys.argv[2])
rng = np.random.default_rng(seed)
n = int(rng.integers(15, 40))
m = int(rng.integers(10, 40))
rank = int(rng.integers(0, max(1, n // 5)))
k = int(rng.integers(1, 6))
p, opt = near_dependent_qp(n, m, rank=rank, rows=k, delta=delta, seed=seed)
r = nppro.Solver(p, nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0)).solve()
print("RESULT", r.status.name, r.iterations, r.restart_iterations, r.objective, opt, r.message)
