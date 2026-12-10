"""Small random problems built from the ingredients of the two failure mechanisms (README).

Every problem has a planted KKT point (``nppro.testing``): a semidefinite ``H`` of rank
``rank`` (eigenvalues in ``[1, 10]``; ``rank = 0`` is an LP), ``n`` variables, ``m`` rows,
and on top of the planted active set

* ``dependent`` rows that are combinations of two active rows, active with multiplier zero
  (primal degeneracy: more active constraints than independent ones);
* ``parallel`` rows ``a_i + δ·u`` next to an active row ``a_i``, active with multiplier zero:
  independent, at Euclidean angle about ``δ``. ``u`` is a random unit vector
  (``along="any"``) or one in the range of ``H`` (``along="range"``): there the face metric
  ``(H + ρI)⁻¹`` shrinks the angle by a further ``√(ρ/λ)``.

The numbers are the mechanism's own quantities (rank, δ, number of degenerate rows), not
constants of a test set. ``family`` returns the problems of one setting for a range of seeds.
"""

from __future__ import annotations

import numpy as np

from nppro import testing
from nppro.problem import Problem


def problem(
    n: int, m: int, *, rank: int, seed: int, dependent: int = 0, parallel: int = 0,
    delta: float = 1e-4, along: str = "any", active_fraction: float = 0.5,
    equality_fraction: float = 0.3,
) -> tuple[Problem, testing.PlantedSolution]:  # fmt: skip
    """One problem of the family (see the module docstring)."""
    rng = np.random.default_rng(seed)
    H = testing._psd_matrix(rng, n, rank, 1.0) if rank > 0 else None
    n_active = min(n, round(active_fraction * (n + m)))
    prob, sol = testing._assemble(
        rng, n, m, H, n_active, 0.0, equality_fraction, 0.3, 0.0, np.float64, dependent, 0
    )
    if parallel == 0:
        return prob, sol
    A = np.array(prob.A)
    lbA = np.array(prob.lbA)
    ubA = np.array(prob.ubA)
    x = sol.x
    y = A @ x
    on = np.flatnonzero((np.abs(y - lbA) < 1e-12) | (np.abs(y - ubA) < 1e-12))
    off = [j for j in range(m) if j not in set(on.tolist()) and sol.lam_A[j] == 0.0]
    rng.shuffle(off)
    if len(on) == 0:
        return prob, sol
    basis = None
    if along == "range" and H is not None:
        w, V = np.linalg.eigh(np.asarray(prob.H))
        basis = V[:, w > 0.5]  # the range of H (eigenvalues in [1, 10])
    for j in off[:parallel]:
        i = int(rng.choice(on))
        if basis is not None:
            u = basis @ rng.standard_normal(basis.shape[1])
        else:
            u = rng.standard_normal(n)
        u *= np.linalg.norm(A[i]) / np.linalg.norm(u)
        A[j] = A[i] + delta * u
        lbA[j] = float(A[j] @ x)  # active at x*, multiplier zero: f is unchanged
        ubA[j] = lbA[j] + rng.uniform(0.1, 1.0)
    prob = Problem(prob.H, prob.f, A, prob.lb, prob.ub, lbA, ubA)
    return prob, testing.PlantedSolution(sol.x, sol.lam_x, sol.lam_A, prob.objective(sol.x))
