"""Random test problems with known ("planted") solutions.

Each generator first draws the solution ``x*``, decides which constraints are
active and with what multipliers, and only then derives ``f`` and the bounds so
that ``(x*, lam_x, lam_A)`` satisfies the KKT conditions exactly (up to
rounding). This gives a ground truth that does not depend on any solver.

* QPs are strictly convex, so ``x*`` is the unique minimizer.
* LPs have exactly ``n`` linearly independent active constraints with
  non-zero multipliers (a non-degenerate vertex), so ``x*`` is unique.

The generators are used by the test-suite and the benchmarks.
"""

from dataclasses import dataclass

import numpy as np

from nppro._typing import DType, FloatArray
from nppro.problem import Problem

__all__ = ["PlantedSolution", "random_lp", "random_qp"]

type Seed = int | np.random.Generator | None


@dataclass(frozen=True, slots=True)
class PlantedSolution:
    """Known optimal primal–dual point of a generated problem."""

    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    obj: float


def random_qp(
    n: int,
    m: int,
    *,
    seed: Seed = None,
    cond: float = 1e2,
    active_fraction: float = 0.3,
    degenerate_fraction: float = 0.0,
    equality_fraction: float = 0.0,
    infinite_fraction: float = 0.3,
    dtype: DType = np.float64,
) -> tuple[Problem, PlantedSolution]:
    """Strictly convex QP with a planted solution.

    Parameters
    ----------
    n, m : int
        Number of variables and of affine constraints.
    seed : int, numpy.random.Generator or None
        Randomness source.
    cond : float
        Condition number of ``H`` (eigenvalues log-spaced in ``[1, cond]``).
    active_fraction : float
        Fraction of the ``n + m`` constraints active at the solution
        (capped at ``n`` so the active constraints stay independent).
    degenerate_fraction : float
        Fraction of active constraints that get a zero multiplier.
    equality_fraction : float
        Fraction of active constraints turned into equalities (``lb == ub``).
    infinite_fraction : float
        Probability that an unused bound side is infinite.
    dtype : numpy.float64 or numpy.float32
        Precision of the returned problem.
    """
    _check_sizes(n, m)
    rng = np.random.default_rng(seed)

    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eig = np.logspace(0.0, np.log10(cond), n) if n > 1 else np.ones(1)
    H = (Q * rng.permutation(eig)) @ Q.T
    H = 0.5 * (H + H.T)

    n_active = min(n, round(active_fraction * (n + m)))
    return _assemble(
        rng, n, m, H, n_active, degenerate_fraction, equality_fraction, infinite_fraction, dtype
    )


def random_lp(
    n: int,
    m: int,
    *,
    seed: Seed = None,
    infinite_fraction: float = 0.3,
    dtype: DType = np.float64,
) -> tuple[Problem, PlantedSolution]:
    """LP with a unique, non-degenerate optimal vertex.

    Exactly ``n`` of the ``n + m`` constraints are active at the solution,
    all with non-zero multipliers.

    Parameters
    ----------
    n, m : int
        Number of variables and of affine constraints.
    seed : int, numpy.random.Generator or None
        Randomness source.
    infinite_fraction : float
        Probability that an unused bound side is infinite.
    dtype : numpy.float64 or numpy.float32
        Precision of the returned problem.
    """
    _check_sizes(n, m)
    rng = np.random.default_rng(seed)
    return _assemble(rng, n, m, None, n, 0.0, 0.0, infinite_fraction, dtype)


# ---------------------------------------------------------------------- internals
def _check_sizes(n: int, m: int) -> None:
    if n < 1 or m < 0:
        raise ValueError(f"need n >= 1 and m >= 0, got n={n}, m={m}")


def _assemble(
    rng: np.random.Generator,
    n: int,
    m: int,
    H: FloatArray | None,
    n_active: int,
    degenerate_fraction: float,
    equality_fraction: float,
    infinite_fraction: float,
    dtype: DType,
) -> tuple[Problem, PlantedSolution]:
    x = rng.standard_normal(n)
    A = rng.standard_normal((m, n)) / np.sqrt(n)
    y = A @ x

    # Bounds for all n + m constraints, stacked: values v = [x; A x].
    v = np.concatenate([x, y])
    lo = v - rng.uniform(0.1, 1.0, n + m)
    hi = v + rng.uniform(0.1, 1.0, n + m)
    lo[rng.random(n + m) < infinite_fraction] = -np.inf
    hi[rng.random(n + m) < infinite_fraction] = np.inf
    lam = np.zeros(n + m)

    active = rng.choice(n + m, size=n_active, replace=False)
    upper = rng.random(n_active) < 0.5
    magnitude = rng.uniform(0.1, 1.0, n_active)
    magnitude[rng.random(n_active) < degenerate_fraction] = 0.0
    equality = rng.random(n_active) < equality_fraction

    for idx, up, mag, eq in zip(active, upper, magnitude, equality, strict=True):
        if eq:
            lo[idx] = hi[idx] = v[idx]
            lam[idx] = mag if up else -mag
        elif up:
            hi[idx] = v[idx]
            lam[idx] = mag
        else:
            lo[idx] = v[idx]
            lam[idx] = -mag

    lam_x, lam_A = lam[:n], lam[n:]
    f = -(lam_x + A.T @ lam_A)
    if H is not None:
        f -= H @ x

    problem = Problem(H, f, A, lo[:n], hi[:n], lo[n:], hi[n:], dtype=dtype)
    solution = PlantedSolution(
        x=x.astype(dtype),
        lam_x=lam_x.astype(dtype),
        lam_A=lam_A.astype(dtype),
        obj=problem.objective(x),
    )
    return problem, solution
