"""Random test problems with known ("planted") solutions; golden artifacts and references below.

Each generator first draws the solution ``x*``, decides which constraints are
active and with what multipliers, and only then derives ``f`` and the bounds so
that ``(x*, lam_x, lam_A)`` satisfies the KKT conditions exactly (up to
rounding). This gives a ground truth that does not depend on any solver.

* QPs are strictly convex, so ``x*`` is the unique minimizer. Semidefinite QPs
  (:func:`random_psd_qp`) have a planted optimal *value*; ``x*`` is one minimizer
  among many.
* LPs have exactly ``n`` linearly independent active constraints with
  non-zero multipliers (a non-degenerate vertex), so ``x*`` is unique.
* Infeasible problems carry a planted Farkas vector and unbounded LPs a
  planted ray (:class:`PlantedCertificate`).

The generators are used by the test-suite and the benchmarks.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nppro._typing import DType, FloatArray
from nppro.problem import Problem, to_dense
from nppro.sparse import CsrMatrix

__all__ = [
    "PlantedCertificate",
    "PlantedSolution",
    "add_implicit_equalities",
    "random_infeasible",
    "random_lp",
    "random_psd_qp",
    "random_qp",
    "random_unbounded_lp",
    "random_unbounded_psd_qp",
]

type Seed = int | np.random.Generator | None


@dataclass(frozen=True, slots=True)
class PlantedSolution:
    """Known optimal primal–dual point of a generated problem."""

    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    objective: float


@dataclass(frozen=True, slots=True)
class PlantedCertificate:
    """Known certificate of a generated infeasible or unbounded problem.

    ``vector`` is the Farkas vector ``(z, y)`` over the ``n`` variables and
    the ``m`` rows (infeasible problems) or the ray ``d`` (unbounded LPs, then
    of length ``n``). ``margin`` is ``−σ`` resp. ``−fᵀd`` (positive).
    """

    vector: FloatArray
    margin: float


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
    implicit_fraction: float = 0.0,
    dependent_rows: int = 0,
    near_rows: int = 0,
    coupling: str = "random",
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
    implicit_fraction : float
        Fraction of the rows made *forcing*: a sparse row whose bound equals
        the extreme of its activity over the box, so that its variables are
        forced onto their bounds (implicit equalities). The planted solution
        sits there and the row has multiplier zero.
    dependent_rows : int
        Inactive rows replaced by combinations of two active rows: active at the solution as
        well, with multiplier zero (more active constraints than independent ones: primal
        degeneracy).
    near_rows : int
        Inactive rows given a slack between 1e-9 and 1e-5 at the solution, at or below the
        tolerances.
    coupling : {"random", "mmatrix", "mixed"}
        ``H`` with random eigenvectors (every variable coupled), or ``s·I − B`` with ``B``
        dense: ``B ≥ 0`` (an M-matrix, all couplings of one sign) or ``B`` of mixed signs.
    dtype : numpy.float64 or numpy.float32
        Precision of the returned problem.
    """
    _check_sizes(n, m)
    rng = np.random.default_rng(seed)
    if coupling not in ("random", "mmatrix", "mixed"):
        raise ValueError(f"coupling must be 'random', 'mmatrix' or 'mixed', got {coupling!r}")
    if coupling != "random":
        H = _coupled_matrix(rng, n, cond, coupling == "mixed")
    else:
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        eig = np.logspace(0.0, np.log10(cond), n) if n > 1 else np.ones(1)
        H = (Q * rng.permutation(eig)) @ Q.T
        H = 0.5 * (H + H.T)

    n_active = min(n, round(active_fraction * (n + m)))
    return _assemble(
        rng,
        n,
        m,
        H,
        n_active,
        degenerate_fraction,
        equality_fraction,
        infinite_fraction,
        implicit_fraction,
        dtype,
        dependent_rows,
        near_rows,
    )


def random_psd_qp(
    n: int,
    m: int,
    *,
    rank: int,
    seed: Seed = None,
    active_fraction: float = 0.3,
    degenerate_fraction: float = 0.0,
    equality_fraction: float = 0.0,
    infinite_fraction: float = 0.3,
    scale: float = 1.0,
    dtype: DType = np.float64,
) -> tuple[Problem, PlantedSolution]:
    """Semidefinite QP with a planted optimal point.

    ``H = B Bᵀ`` has the given rank (``rank = 0`` is an LP, ``rank = n`` a
    positive definite QP) and eigenvalues between ``scale`` and ``10·scale``.
    The planted point satisfies the KKT conditions, so it is *a* global
    minimizer, and its objective value is the optimal value; the minimizer is
    in general not unique, and neither are the multipliers. Compare
    objectives and check KKT residuals, not ``x``.

    Parameters
    ----------
    n, m : int
        Number of variables and of affine constraints.
    rank : int
        Rank of ``H``, in ``0 … n``.
    seed : int, numpy.random.Generator or None
        Randomness source.
    active_fraction, degenerate_fraction, equality_fraction, infinite_fraction : float
        As in :func:`random_qp`.
    scale : float
        Smallest non-zero eigenvalue of ``H``.
    dtype : numpy.float64 or numpy.float32
        Precision of the returned problem.
    """
    _check_sizes(n, m)
    if not 0 <= rank <= n:
        raise ValueError(f"rank must be in [0, {n}], got {rank}")
    rng = np.random.default_rng(seed)
    H = _psd_matrix(rng, n, rank, scale)
    n_active = min(n, round(active_fraction * (n + m)))
    return _assemble(
        rng,
        n,
        m,
        H,
        n_active,
        degenerate_fraction,
        equality_fraction,
        infinite_fraction,
        0.0,
        dtype,
    )


def random_lp(
    n: int,
    m: int,
    *,
    seed: Seed = None,
    infinite_fraction: float = 0.3,
    implicit_fraction: float = 0.0,
    dtype: DType = np.float64,
) -> tuple[Problem, PlantedSolution]:
    """LP with a unique optimal vertex.

    Exactly ``n`` of the ``n + m`` constraints are active at the solution,
    all with non-zero multipliers, plus the forcing rows (``implicit_fraction``)
    that have multiplier zero.

    Parameters
    ----------
    n, m : int
        Number of variables and of affine constraints.
    seed : int, numpy.random.Generator or None
        Randomness source.
    infinite_fraction : float
        Probability that an unused bound side is infinite.
    implicit_fraction : float
        Fraction of the rows made forcing, as in :func:`random_qp`.
    dtype : numpy.float64 or numpy.float32
        Precision of the returned problem.
    """
    _check_sizes(n, m)
    rng = np.random.default_rng(seed)
    return _assemble(rng, n, m, None, n, 0.0, 0.0, infinite_fraction, implicit_fraction, dtype)


# ---------------------------------------------------------------------- internals
def _force_rows(
    rng: np.random.Generator,
    A: FloatArray,
    x: FloatArray,
    lo: FloatArray,
    hi: FloatArray,
    active: NDArray[np.int_],
    upper: NDArray[np.bool_],
    fraction: float,
) -> None:
    """Turn inactive rows into forcing rows through variables that are active at ``x`` (in place).

    A row over variables sitting on a bound, with each coefficient signed toward that bound and
    its own bound set to the maximum of its activity, can only hold with all of them on it.
    The row's multiplier is zero, so the planted ``f`` is untouched.
    """
    n = x.shape[0]
    m = A.shape[0]
    on_bound = [
        (int(i), bool(up)) for i, up in zip(active, upper, strict=True) if i < n and lo[i] != hi[i]
    ]
    used = {int(i) - n for i in active if i >= n}
    rows = [j for j in range(m) if j not in used]
    count = min(round(fraction * m), len(rows)) if on_bound else 0
    if count == 0:
        return
    for j in rng.choice(rows, size=count, replace=False):
        size = int(rng.integers(1, min(3, len(on_bound)) + 1))
        A[j, :] = 0.0
        for q in rng.choice(len(on_bound), size=size, replace=False):
            i, up = on_bound[q]
            A[j, i] = (1.0 if up else -1.0) * rng.uniform(0.3, 1.0)
        lo[n + j] = float(A[j] @ x)  # the maximum of the activity over the box
        hi[n + j] = np.inf


def _coupled_matrix(rng: np.random.Generator, n: int, cond: float, mixed: bool) -> FloatArray:
    """``s·I − B``, ``B`` dense symmetric (``B ≥ 0`` unless ``mixed``), of condition ``cond``."""
    B = np.abs(rng.standard_normal((n, n)))
    B = 0.5 * (B + B.T)
    np.fill_diagonal(B, 0.0)
    if mixed:
        S = np.triu(rng.choice([-1.0, 1.0], (n, n)), 1)
        B *= S + S.T
    ev = np.linalg.eigvalsh(B)
    s = (cond * ev[-1] - ev[0]) / (cond - 1.0) if n > 1 else 1.0  # (s − ev₀)/(s − ev₋₁) = cond
    return np.asarray(s * np.eye(n) - B)


def _degenerate_rows(
    rng: np.random.Generator,
    A: FloatArray,
    x: FloatArray,
    lo: FloatArray,
    hi: FloatArray,
    active: NDArray[np.int_],
    dependent: int,
    near: int,
) -> None:
    """Make inactive rows dependent active ones or nearly active ones (in place).

    A dependent row is a combination of two active rows, active at ``x`` with multiplier
    zero; a near row keeps its coefficients and gets a slack in ``[1e-9, 1e-5]`` at ``x``.
    Neither changes the planted ``f``: their multipliers are zero.
    """
    if dependent == 0 and near == 0:
        return  # draw nothing: the problems of a seed stay those of earlier versions
    n = x.shape[0]
    rows_on = [int(k) - n for k in active if k >= n]
    free = [j for j in range(A.shape[0]) if j not in rows_on and np.isfinite(lo[n + j])]
    rng.shuffle(free)
    if len(rows_on) >= 2:
        for j in free[:dependent]:
            i, k = rng.choice(rows_on, size=2, replace=False)
            A[j] = rng.uniform(0.5, 1.5) * A[i] - rng.uniform(0.5, 1.5) * A[k]
            lo[n + j] = float(A[j] @ x)
            hi[n + j] = lo[n + j] + rng.uniform(0.1, 1.0)
        free = free[dependent:]
    for j in free[:near]:
        lo[n + j] = float(A[j] @ x) - 10.0 ** rng.uniform(-9.0, -5.0)


def _psd_matrix(rng: np.random.Generator, n: int, rank: int, scale: float) -> FloatArray:
    """Random symmetric ``H`` of the given rank, non-zero eigenvalues in ``[scale, 10·scale]``."""
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eig = np.zeros(n)
    eig[:rank] = rng.uniform(scale, 10.0 * scale, rank)
    H = (Q * eig) @ Q.T
    return np.asarray(0.5 * (H + H.T))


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
    implicit_fraction: float,
    dtype: DType,
    dependent_rows: int = 0,
    near_rows: int = 0,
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

    _force_rows(rng, A, x, lo, hi, active, upper, implicit_fraction)
    _degenerate_rows(rng, A, x, lo, hi, active, dependent_rows, near_rows)

    problem = Problem(H, f, A, lo[:n], hi[:n], lo[n:], hi[n:], dtype=dtype)
    solution = PlantedSolution(
        x=x.astype(dtype),
        lam_x=lam_x.astype(dtype),
        lam_A=lam_A.astype(dtype),
        objective=problem.objective(x),
    )
    return problem, solution


def random_infeasible(
    n: int,
    m: int,
    *,
    seed: Seed = None,
    support: int | None = None,
    margin: float = 0.2,
    qp: bool = False,
    dtype: DType = np.float64,
) -> tuple[Problem, PlantedCertificate]:
    """Problem whose infeasibility is proven by a planted Farkas vector.

    A point ``x`` is drawn and ``k`` rows
    get random multipliers ``y``, the variables get ``z = −Aᵀy``, and the
    bounds the certificate rests on are moved until ``σ(z, y) = −margin``: no
    ``x`` satisfies the support constraints together.

    Parameters
    ----------
    n, m : int
        Number of variables and of rows (``m >= 1``).
    seed : int, numpy.random.Generator or None
        Randomness source.
    support : int, optional
        Number of rows in the certificate (default ``min(m, 1 + n // 2)``).
    margin : float
        ``−σ`` of the planted certificate, in ``(0, 0.3]``.
    qp : bool
        Give the problem a random positive definite ``H``.
    dtype : numpy.float64 or numpy.float32
        Precision of the returned problem.
    """
    _check_sizes(n, m)
    if m < 1:
        raise ValueError("an infeasible problem needs at least one row")
    if not 0.0 < margin <= 0.3:
        raise ValueError(f"margin must lie in (0, 0.3], got {margin}")
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    A = rng.standard_normal((m, n)) / np.sqrt(n)
    v = np.concatenate([x, A @ x])
    k = support if support is not None else min(m, 1 + n // 2)
    rows = rng.choice(m, size=k, replace=False)
    y = np.zeros(m)
    y[rows] = rng.choice([-1.0, 1.0], size=k) * rng.uniform(0.5, 1.5, size=k)
    z = -A.T @ y
    c = np.concatenate([z, y])
    # The bound each weight of the certificate rests on is close to v, the other one far:
    # moving the close ones by their mean distance plus margin/Σ|c| (< 0.6) gives σ = −margin
    # and leaves every interval non-empty.
    near = rng.uniform(0.1, 0.5, n + m)
    far = rng.uniform(1.0, 2.0, n + m)
    lo = v - np.where(c < 0, near, far)
    hi = v + np.where(c > 0, near, far)
    weight = float(np.sum(np.abs(c)))
    shift = float(np.sum(np.abs(c) * near)) / weight + margin / weight
    hi = np.where(c > 0, hi - shift, hi)
    lo = np.where(c < 0, lo + shift, lo)
    H = None
    if qp:
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        H = (Q * rng.uniform(1.0, 10.0, n)) @ Q.T
        H = 0.5 * (H + H.T)
    problem = Problem(H, rng.standard_normal(n), A, lo[:n], hi[:n], lo[n:], hi[n:], dtype=dtype)
    return problem, PlantedCertificate(vector=c.astype(dtype), margin=margin)


def random_unbounded_lp(
    n: int,
    m: int,
    *,
    seed: Seed = None,
    dtype: DType = np.float64,
) -> tuple[Problem, PlantedCertificate]:
    """Feasible LP that is unbounded along a planted ray.

    A feasible point ``x₀`` and a direction ``d`` are drawn. Every bound that
    ``d`` moves toward is made infinite, the others stay finite and ``f`` gets
    ``fᵀd < 0``, so ``x₀ + t d`` is feasible for every ``t ≥ 0`` and the
    objective falls without limit.

    Parameters
    ----------
    n, m : int
        Number of variables and of rows.
    seed : int, numpy.random.Generator or None
        Randomness source.
    dtype : numpy.float64 or numpy.float32
        Precision of the returned problem.
    """
    _check_sizes(n, m)
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(n)
    d = rng.standard_normal(n)
    d[rng.random(n) < 0.3] = 0.0
    if not np.any(d):
        d[0] = 1.0
    A = rng.standard_normal((m, n)) / np.sqrt(n)
    Ad = A @ d
    lb = x0 - rng.uniform(0.1, 1.0, n)
    ub = x0 + rng.uniform(0.1, 1.0, n)
    lb[d < 0] = -np.inf
    ub[d > 0] = np.inf
    y0 = A @ x0
    lbA = y0 - rng.uniform(0.1, 1.0, m)
    ubA = y0 + rng.uniform(0.1, 1.0, m)
    lbA[Ad < 0] = -np.inf
    ubA[Ad > 0] = np.inf
    f = rng.standard_normal(n)
    f -= d * (f @ d + rng.uniform(0.5, 1.5) * (d @ d)) / (d @ d)  # fᵀd = −(0.5..1.5)·|d|²
    problem = Problem(None, f, A, lb, ub, lbA, ubA, dtype=dtype)
    return problem, PlantedCertificate(vector=d.astype(dtype), margin=float(-(f @ d)))


def random_unbounded_psd_qp(
    n: int,
    m: int,
    *,
    rank: int,
    seed: Seed = None,
    scale: float = 1.0,
    dtype: DType = np.float64,
) -> tuple[Problem, PlantedCertificate]:
    """Feasible semidefinite QP that is unbounded along a planted ray.

    As :func:`random_unbounded_lp`, with a direction ``d`` in the null space of
    ``H`` (so ``rank ≤ n − 1``): ``½(x₀+td)ᵀH(x₀+td) + fᵀ(x₀+td)`` falls
    linearly because ``fᵀd < 0``.
    """
    _check_sizes(n, m)
    if not 0 <= rank < n:
        raise ValueError(f"rank must be in [0, {n - 1}], got {rank}")
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(n)
    d = rng.standard_normal(n)
    d[rng.random(n) < 0.3] = 0.0
    if not np.any(d):
        d[0] = 1.0
    # H on the orthogonal complement of d: Hd = 0
    B = rng.standard_normal((n, rank))
    B -= np.outer(d, d @ B) / (d @ d)
    H = None
    if rank > 0:
        Qb, _ = np.linalg.qr(B)
        H = (Qb * rng.uniform(scale, 10.0 * scale, rank)) @ Qb.T
        H = 0.5 * (H + H.T)
    A = rng.standard_normal((m, n)) / np.sqrt(n)
    Ad = A @ d
    lb = x0 - rng.uniform(0.1, 1.0, n)
    ub = x0 + rng.uniform(0.1, 1.0, n)
    lb[d < 0] = -np.inf
    ub[d > 0] = np.inf
    y0 = A @ x0
    lbA = y0 - rng.uniform(0.1, 1.0, m)
    ubA = y0 + rng.uniform(0.1, 1.0, m)
    lbA[Ad < 0] = -np.inf
    ubA[Ad > 0] = np.inf
    f = rng.standard_normal(n)
    f -= d * (f @ d + rng.uniform(0.5, 1.5) * (d @ d)) / (d @ d)
    problem = Problem(H, f, A, lb, ub, lbA, ubA, dtype=dtype)
    return problem, PlantedCertificate(vector=d.astype(dtype), margin=float(-(f @ d)))


def add_implicit_equalities(
    problem: Problem,
    solution: PlantedSolution,
    pairs: int,
    *,
    seed: Seed = None,
) -> tuple[Problem, PlantedSolution]:
    """Append ``pairs`` of opposing rows that together force ``aᵀx = aᵀx*``.

    Each pair ``aᵀx ≤ v`` and ``−aᵀx ≤ −v`` (``v = aᵀx*``) is an implicit
    equality that no single row shows. Both rows are active at ``x*`` with
    multiplier zero, so the planted solution stays optimal.
    """
    rng = np.random.default_rng(seed)
    n = problem.n
    a = rng.standard_normal((pairs, n)) / np.sqrt(n)
    v = a @ solution.x.astype(float)
    old_A = to_dense(problem.A, "A").astype(float)
    A = np.vstack([old_A, a, -a])
    lbA = np.concatenate([problem.lbA, np.full(2 * pairs, -np.inf)])
    ubA = np.concatenate([problem.ubA, v, -v])
    out = Problem(problem.H, problem.f, A, problem.lb, problem.ub, lbA, ubA, dtype=problem.dtype)
    lam_A: FloatArray = np.concatenate([solution.lam_A, np.zeros(2 * pairs)]).astype(problem.dtype)
    return out, PlantedSolution(
        x=solution.x, lam_x=solution.lam_x, lam_A=lam_A, objective=solution.objective
    )


def sparse_copy(problem: Problem) -> Problem:
    """Return ``problem`` with ``H``, ``A`` and ``C`` given sparse (:class:`~nppro.CsrMatrix`).

    The solver then stores them by compressed rows; its results are those of ``problem``.
    """

    def sp(M: Any) -> Any:
        return None if M is None else CsrMatrix.from_dense(to_dense(M, "M"), problem.dtype)

    ls = problem.C is not None
    return Problem(
        None if ls else sp(problem.H), problem.f, sp(problem.A), problem.lb, problem.ub,
        problem.lbA, problem.ubA, C=sp(problem.C) if ls else None, d=problem.d,
        lbC=problem.lbC, ubC=problem.ubC, wx=problem.wx, wA=problem.wA, dtype=problem.dtype,
    )  # fmt: skip
