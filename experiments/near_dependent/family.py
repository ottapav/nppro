# ruff: noqa: T201
"""Small semidefinite near-LPs with tight rows that are *nearly* dependent (ROADMAP M13 item 1).

QCAPRI and QFORPLAN loop where a tight row ``r`` is a combination of active rows and of an
active variable ``v`` up to a relative residual ``δ`` between the noise floor of the ratio
test (``1024·eps``) and the tolerance of the rank test (``τ_dep = 1e-6``). This family plants
such rows: ``A_r = c₁A_i + c₂A_k + β·e_v + δ·noise``, tight at the planted solution with
multiplier zero, so the planted point stays optimal.
"""

from __future__ import annotations

import numpy as np

from nppro import Problem
from nppro.testing import random_psd_qp


def near_dependent_qp(
    n: int, m: int, *, rank: int, rows: int, delta: float, seed: int, active: float = 0.6
) -> tuple[Problem, float]:
    """A problem of the family and its planted optimal value."""
    rng = np.random.default_rng(seed + 10_000)
    problem, planted = random_psd_qp(
        n, m, rank=rank, seed=seed, active_fraction=active, degenerate_fraction=0.3
    )
    A = np.array(problem.A, dtype=float)
    lbA = np.array(problem.lbA, dtype=float)
    ubA = np.array(problem.ubA, dtype=float)
    lb = np.asarray(problem.lb, dtype=float)
    ub = np.asarray(problem.ub, dtype=float)
    x = np.asarray(planted.x, dtype=float)
    y = A @ x
    tight_rows = [j for j in range(m) if abs(y[j] - lbA[j]) < 1e-12 or abs(y[j] - ubA[j]) < 1e-12]
    tight_vars = [i for i in range(n) if abs(x[i] - lb[i]) < 1e-12 or abs(x[i] - ub[i]) < 1e-12]
    loose = [j for j in range(m) if j not in tight_rows]
    rng.shuffle(loose)
    if len(tight_rows) < 2 or not tight_vars:
        return problem, float(planted.objective)
    for j in loose[:rows]:
        i, k = rng.choice(tight_rows, size=2, replace=False)
        v = int(rng.choice(tight_vars))
        a = rng.uniform(0.5, 1.5) * A[i] - rng.uniform(0.5, 1.5) * A[k]
        a[v] += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5)
        a += delta * np.linalg.norm(a) * rng.standard_normal(n) / np.sqrt(n)
        A[j] = a
        val = float(a @ x)
        if rng.random() < 0.5:
            lbA[j], ubA[j] = val, val + rng.uniform(0.1, 1.0)
        else:
            lbA[j], ubA[j] = val - rng.uniform(0.1, 1.0), val
    out = Problem(problem.H, problem.f, A=A, lbA=lbA, ubA=ubA, lb=lb, ub=ub)
    return out, float(planted.objective)
