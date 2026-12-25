"""Tight rows that are nearly dependent (ROADMAP M13 item 1, ``experiments/near_dependent``).

A tight row ``r = c₁A_i + c₂A_k + β·e_v + δ·noise`` (two active rows, one active variable)
with ``δ = 1e-7`` is independent, but its Schur pivot is below ``eps`` times its size, where
the factor cannot hold it. ``face.prove`` sees the row move with the direction; the factor
rejects it again. Before ``DEP_UNRESOLVED`` the row was proven and rejected at every
iteration with no change of the iterate, until the cycle detector ended the run.
"""

from __future__ import annotations

import numpy as np
import pytest

from nppro import Options, Problem, Solver, Status
from nppro.testing import random_psd_qp


def near_dependent_qp(seed: int, delta: float) -> tuple[Problem, float]:
    """The family of ``experiments/near_dependent/family.py``, sizes drawn from ``seed``."""
    sizes = np.random.default_rng(seed)
    n = int(sizes.integers(15, 40))
    m = int(sizes.integers(10, 40))
    rank = int(sizes.integers(0, max(1, n // 5)))
    rows = int(sizes.integers(1, 6))
    rng = np.random.default_rng(seed + 10_000)
    problem, planted = random_psd_qp(
        n, m, rank=rank, seed=seed, active_fraction=0.6, degenerate_fraction=0.3
    )
    A = np.array(problem.A, dtype=float)
    lbA = np.array(problem.lbA, dtype=float)
    ubA = np.array(problem.ubA, dtype=float)
    lb = np.asarray(problem.lb, dtype=float)
    ub = np.asarray(problem.ub, dtype=float)
    x = np.asarray(planted.x, dtype=float)
    y = A @ x
    tight = [j for j in range(m) if abs(y[j] - lbA[j]) < 1e-12 or abs(y[j] - ubA[j]) < 1e-12]
    at_bound = [i for i in range(n) if abs(x[i] - lb[i]) < 1e-12 or abs(x[i] - ub[i]) < 1e-12]
    loose = [j for j in range(m) if j not in tight]
    rng.shuffle(loose)
    for j in loose[:rows]:
        i, k = rng.choice(tight, size=2, replace=False)
        v = int(rng.choice(at_bound))
        a = rng.uniform(0.5, 1.5) * A[i] - rng.uniform(0.5, 1.5) * A[k]
        a[v] += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5)
        a += delta * np.linalg.norm(a) * rng.standard_normal(n) / np.sqrt(n)
        A[j] = a
        value = float(a @ x)
        if rng.random() < 0.5:
            lbA[j], ubA[j] = value, value + rng.uniform(0.1, 1.0)
        else:
            lbA[j], ubA[j] = value - rng.uniform(0.1, 1.0), value
    out = Problem(problem.H, problem.f, A=A, lbA=lbA, ubA=ubA, lb=lb, ub=ub)
    return out, float(planted.objective)


# Seeds that end NUMERICAL_ERROR without DEP_UNRESOLVED (locally) and solve on every CI
# platform. The family is chaotic near its failures: the problem data differ in the last bits
# between numpy builds, and other seeds (16, 57) change their path between platforms.
@pytest.mark.parametrize("seed", [23, 49])
def test_a_row_the_factor_cannot_hold_does_not_stall_the_run(seed: int) -> None:
    problem, optimum = near_dependent_qp(seed, 1e-7)
    # the mechanism is the engine's: without the prediction, which leads around the row or not
    options = Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0, predict=False)
    r = Solver(problem, options).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert r.objective == pytest.approx(optimum, rel=1e-6, abs=1e-6)
