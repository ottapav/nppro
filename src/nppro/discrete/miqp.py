"""Mixed-integer test families and a brute-force oracle (MASTER_PLAN §8.1; used by E1 and E2).

Every generator returns ``(problem, integer)``: a convex :class:`~nppro.Problem` whose
relaxation is the continuous problem, and the indices of the integer variables (binaries
here, with box ``[0, 1]``). The families are small and seeded; ``bruteforce`` solves all
``2^k`` fixings with the continuous solver and is the oracle for ``k ≤ 16``.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

from nppro.convex import Problem, Solver, Status

__all__ = ["bruteforce", "hybrid_mpc", "portfolio", "random_miqp"]


def _spd(rng: np.random.Generator, n: int, cond: float) -> NDArray[np.float64]:
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h = (q * np.exp(rng.uniform(0.0, np.log(cond), n))) @ q.T
    return np.asarray(0.5 * (h + h.T))


def random_miqp(
    nb: int, nc: int, m: int, seed: int, cond: float = 20.0
) -> tuple[Problem, NDArray[np.intp]]:
    """Random MIQP: ``nb`` binaries, ``nc`` continuous variables in ``[-5, 5]``, ``m`` rows.

    ``H`` is positive definite with condition number ``cond``. The linear term pulls the
    relaxation to fractional values, and the rows are inequalities feasible at a random
    point of the box (the family of the DAQP paper's random experiments, not its data).
    """
    rng = np.random.default_rng(seed)
    n = nb + nc
    H = _spd(rng, n, cond)
    x0 = np.concatenate([rng.integers(0, 2, nb), rng.uniform(-3, 3, nc)]).astype(np.float64)
    f = -H @ (np.concatenate([rng.uniform(0.2, 0.8, nb), rng.uniform(-3, 3, nc)])) + 0.0
    A = rng.standard_normal((m, n))
    slack = rng.uniform(0.0, 1.0, m)
    lb = np.concatenate([np.zeros(nb), np.full(nc, -5.0)])
    ub = np.concatenate([np.ones(nb), np.full(nc, 5.0)])
    return Problem(H, f, A, lb, ub, None, A @ x0 + slack), np.arange(nb, dtype=np.intp)


def hybrid_mpc(horizon: int, seed: int) -> tuple[Problem, NDArray[np.intp]]:
    """Hybrid MPC of a double integrator with a binary force: ``u = a z``, ``z ∈ {0, 1}``.

    Variables per step: ``z_t`` (binary), ``u_t`` (continuous, ``|u_t| ≤ 2``), and the stacked
    state ``x_{t+1}`` (2). The dynamics are equalities; the binary switches the actuator
    (``u_t ≤ 2 z_t`` and ``u_t ≥ -2 z_t``). ``H`` is positive definite (state, input and a
    small weight on the binaries). The integer variables are the first ``horizon``.
    """
    rng = np.random.default_rng(seed)
    N = horizon
    dt = 0.2
    Ad = np.array([[1.0, dt], [0.0, 1.0]])
    Bd = np.array([[0.5 * dt * dt], [dt]])
    x_init = rng.uniform(-2.0, 2.0, 2)
    n = N + N + 2 * N  # z, u, x_1..x_N
    iz, iu = np.arange(N), N + np.arange(N)

    def ix(t: int) -> NDArray[np.intp]:
        return 2 * N + 2 * t + np.arange(2)

    H = np.zeros((n, n))
    H[iz, iz] = 1e-2
    H[iu, iu] = 0.1
    for t in range(N):
        H[np.ix_(ix(t), ix(t))] = np.diag([1.0, 0.1])
    f = np.zeros(n)
    rows, lo, hi = [], [], []
    for t in range(N):  # x_{t+1} = Ad x_t + Bd u_t
        r = np.zeros((2, n))
        r[:, ix(t)] = np.eye(2)
        r[:, iu[t]] = -Bd[:, 0]
        if t > 0:
            r[:, ix(t - 1)] = -Ad
        rhs = Ad @ x_init if t == 0 else np.zeros(2)
        rows.append(r)
        lo.append(rhs)
        hi.append(rhs)
    for t in range(N):  # |u_t| ≤ 2 z_t
        for sign in (1.0, -1.0):
            r = np.zeros((1, n))
            r[0, iu[t]] = sign
            r[0, iz[t]] = -2.0
            rows.append(r)
            lo.append(np.array([-np.inf]))
            hi.append(np.array([0.0]))
    lb = np.concatenate([np.zeros(N), np.full(N, -2.0), np.full(2 * N, -10.0)])
    ub = np.concatenate([np.ones(N), np.full(N, 2.0), np.full(2 * N, 10.0)])
    return (
        Problem(H, f, np.vstack(rows), lb, ub, np.concatenate(lo), np.concatenate(hi)),
        np.arange(N, dtype=np.intp),
    )


def portfolio(assets: int, cardinality: int, seed: int) -> tuple[Problem, NDArray[np.intp]]:
    """Cardinality-constrained portfolio: weights ``w`` and binaries ``z`` (``w_i ≤ z_i``).

    Variables ``[z, w]``; ``min wᵀΣw - μᵀw·λ`` with ``Σ w = 1``, ``Σ z ≤ cardinality`` and
    ``0.02 z_i ≤ w_i ≤ z_i``. ``H`` is **semidefinite** (zero on ``z``): the family where the
    treatment of singular ``H`` at nodes (study S2) matters.
    """
    rng = np.random.default_rng(seed)
    k = assets
    F = rng.standard_normal((k, 3))
    Sigma = F @ F.T / 3.0 + np.diag(rng.uniform(0.05, 0.2, k))
    mu = rng.uniform(0.0, 0.3, k)
    H = np.zeros((2 * k, 2 * k))
    H[k:, k:] = 2.0 * Sigma
    f = np.concatenate([np.zeros(k), -0.5 * mu])
    rows, lo, hi = [], [], []
    r = np.zeros((1, 2 * k))
    r[0, k:] = 1.0
    rows.append(r)
    lo.append([1.0])
    hi.append([1.0])
    r = np.zeros((1, 2 * k))
    r[0, :k] = 1.0
    rows.append(r)
    lo.append([-np.inf])
    hi.append([float(cardinality)])
    for i in range(k):
        up = np.zeros((1, 2 * k))
        up[0, k + i], up[0, i] = 1.0, -1.0  # w_i - z_i ≤ 0
        rows.append(up)
        lo.append([-np.inf])
        hi.append([0.0])
        low = np.zeros((1, 2 * k))
        low[0, k + i], low[0, i] = 1.0, -0.02  # w_i - 0.02 z_i ≥ 0
        rows.append(low)
        lo.append([0.0])
        hi.append([np.inf])
    lb = np.zeros(2 * k)
    ub = np.ones(2 * k)
    A = np.vstack(rows)
    return (
        Problem(H, f, A, lb, ub, np.concatenate(lo), np.concatenate(hi)),
        np.arange(k, dtype=np.intp),
    )


def bruteforce(problem: Problem, integer: NDArray[np.intp]) -> tuple[float, NDArray[np.float64]]:
    """Return ``(objective, x)`` of the best of all ``2^k`` fixings of the binaries (inf: none)."""
    k = len(integer)
    if k > 16:
        raise ValueError("bruteforce is for at most 16 integer variables")
    solver = Solver(problem)
    best, best_x = np.inf, np.zeros(problem.n)
    for bits in itertools.product((0.0, 1.0), repeat=k):
        solver.set_bounds(integer, np.array(bits), np.array(bits))
        res = solver.solve()
        if res.status is Status.OPTIMAL and res.objective < best:
            best, best_x = float(res.objective), np.array(res.x)
    return best, best_x
