"""KKT residuals – the independent optimality oracle.

For the problem of :class:`nppro.Problem` and the multiplier convention of
:class:`nppro.Result`, a point ``(x, lam_x, lam_A)`` is optimal iff:

* primal feasibility: ``lb ≤ x ≤ ub`` and ``lbA ≤ A x ≤ ubA``;
* stationarity: ``H x + f + lam_x + Aᵀ lam_A = 0`` (least squares: ``Cᵀr`` for ``H x``, with
  ``r = Cx − d``, or ``Cx`` minus its nearest point in ``[lbC, ubC]``, at most ``wC`` in size);
* dual sign: positive multipliers only on finite upper bounds, negative
  multipliers only on finite lower bounds;
* complementarity: a non-zero multiplier only on an active bound.

A penalized bound (weight ``w``, ``Problem.wx`` and ``wA``) may be violated. Its multiplier is at
most ``w`` in size, and equal to ``w`` where the bound is violated.

The duality gap ``|xᵀHx + fᵀx + Σ (lam⁺·upper bound + lam⁻·lower bound)|`` (over the finite
bounds of ``x`` and ``A x``) is reported as well: it is the measure of qpbenchmark and
vanishes at a KKT point, but it is an absolute number in the units of the objective, so
it is not part of :attr:`KKTResiduals.max`.

The sums behind the primal residual, the stationarity and the gap run in extended precision
(:func:`math.sumprod`), so that the values are those of the point and not of the rounding of
their evaluation. The oracle is deliberately written without sharing any code with the solver,
which carries the rounding errors of its own sums (``nppro.core.pairs``): the two check each
other.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from math import sumprod

import numpy as np
from numpy.typing import ArrayLike

from nppro.convex import _checks
from nppro.convex.problem import Matrix, Problem
from nppro.convex.sparse import CsrMatrix
from nppro.core.arrays import FloatArray

__all__ = ["KKTResiduals", "kkt_residuals"]


@dataclass(frozen=True, slots=True)
class KKTResiduals:
    """Infinity-norm KKT residuals.

    Attributes
    ----------
    primal : float
        Largest bound violation of ``x`` and ``A x``.
    stationarity : float
        ``‖H x + f + lam_x + Aᵀ lam_A‖∞``.
    dual_sign : float
        Largest multiplier with a wrong sign, or on an infinite bound.
    complementarity : float
        Largest ``|multiplier| · distance-to-its-bound``.
    gap : float
        Duality gap ``|xᵀHx + fᵀx + Σ bound · multiplier|`` (see the module docstring); not
        part of :attr:`max`.
    """

    primal: float
    stationarity: float
    dual_sign: float
    complementarity: float
    gap: float = 0.0

    @property
    def max(self) -> float:
        """Largest of the four residuals."""
        return max(self.primal, self.stationarity, self.dual_sign, self.complementarity)

    def is_optimal(self, tol: float) -> bool:
        """Return ``True`` if every residual is at most ``tol``."""
        return self.max <= tol


def kkt_residuals(
    problem: Problem, x: ArrayLike, lam_x: ArrayLike, lam_A: ArrayLike | None = None
) -> KKTResiduals:
    """Compute the KKT residuals of a candidate primal–dual point.

    Parameters
    ----------
    problem : Problem
        The problem.
    x : array_like of shape (n,)
        Primal point.
    lam_x : array_like of shape (n,)
        Box multipliers.
    lam_A : array_like of shape (m,), optional
        Affine multipliers. May be omitted when ``m == 0``.

    Returns
    -------
    KKTResiduals
        The residuals in float64, regardless of ``problem.dtype``. ``primal``, ``stationarity``
        and ``gap`` are accurate to about the last digit. Plain float64 sums are off by ``eps``
        times the size of their terms: more than ``1e-9`` for the gap once the objective is
        above about ``1e7``.

    Examples
    --------
    >>> import numpy as np
    >>> p = Problem([[1.0]], [-1.0], ub=0.5)   # min ½x² − x  s.t. x ≤ 0.5
    >>> kkt_residuals(p, [0.5], [0.5]).max
    0.0
    """
    n, m = problem.n, problem.m
    x_ = _checks.vector(x, "x", n)
    lx = _checks.vector(lam_x, "lam_x", n)
    la = _checks.vector(np.zeros(0) if lam_A is None else lam_A, "lam_A", m)

    A = problem.A
    y = _sums([(A, x_)], [], m)
    groups = [
        (x_, lx, problem.lb.astype(np.float64), problem.ub.astype(np.float64), problem.wx),
        (y, la, problem.lbA.astype(np.float64), problem.ubA.astype(np.float64), problem.wA),
    ]
    # value − bound, for both bounds
    off = [
        (x_ - _finite(groups[0][2]), x_ - _finite(groups[0][3])),
        (
            _sums([(A, x_)], [-_finite(groups[1][2])], m),
            _sums([(A, x_)], [-_finite(groups[1][3])], m),
        ),
    ]
    # a penalized bound may be violated, and its multiplier lies in [−w, w]
    hard = [np.ones(v.size, bool) if w is None else np.isinf(w) for v, _, _, _, w in groups]
    primal = max(
        _violation(below[h], above[h], lo[h], hi[h])
        for (_, _, lo, hi, _), (below, above), h in zip(groups, off, hard, strict=True)
    )

    terms: list[tuple[Matrix, FloatArray]] = [(A.T, la)]
    C = getattr(problem, "C", None)  # least squares: H x + f as Cᵀ(Cx − d) + f
    if C is not None:
        mc = C.shape[0]
        if problem.d is not None:
            target = problem.d.astype(np.float64)
        else:  # soft rows: the derivative of ½·dist², zero inside the range
            assert problem.lbC is not None
            assert problem.ubC is not None
            y_C = _sums([(C, x_)], [], mc)
            target = np.clip(y_C, problem.lbC, problem.ubC)
        res = _sums([(C, x_)], [-target], mc)
        rest = _sums([(C, x_)], [-target, -res], mc)  # what rounding res left out
        if problem.d is None:
            inside = target == y_C
            res[inside] = rest[inside] = 0.0
            if problem.wC is not None:  # beyond its limit the force is constant
                over = np.abs(res) > problem.wC
                res[over] = np.copysign(problem.wC, res)[over]
                rest[over] = 0.0
        terms += [(C.T, res), (C.T, rest)]
    elif problem.H is not None:
        terms.append((problem.H, x_))
    grad = _sums(terms, [problem.f.astype(np.float64), lx], n)
    stationarity = _norm_inf(grad)

    dual_sign = max(
        max(_sign_violation(lam, lo, hi), 0.0 if w is None else float(np.max(np.abs(lam) - w)))
        for _, lam, lo, hi, w in groups
    )
    complementarity = max(
        max(
            _complementarity(v[h], lam[h], lo[h], hi[h]),
            0.0 if w is None else _price(v[~h], lam[~h], lo[~h], hi[~h], w[~h]),
        )
        for (v, lam, lo, hi, w), h in zip(groups, hard, strict=True)
    )

    # xᵀ(Hx + f) + Σ b·λ is xᵀ(stationarity residual) − Σ λ·(value − b): the same number, in
    # terms that are small at a solution (b = 0 for a multiplier on an infinite bound)
    gap = sumprod(x_.tolist(), grad.tolist())
    for (_, lam, *_), (below, above) in zip(groups, off, strict=True):
        gap -= sumprod(lam.tolist(), np.where(lam > 0.0, above, below).tolist())

    if problem.is_penalized:
        gap += problem.penalty(x_)

    return KKTResiduals(primal, stationarity, dual_sign, complementarity, abs(gap))


# ---------------------------------------------------------------------- internals
def _norm_inf(v: FloatArray) -> float:
    return float(np.max(np.abs(v))) if v.size else 0.0


def _finite(bound: FloatArray) -> FloatArray:
    return np.where(np.isfinite(bound), bound, 0.0)


def _rows(M: Matrix, v: FloatArray) -> Iterator[tuple[list[float], list[float]]]:
    """Yield, for each row of ``M``, its entries and the entries of ``v`` they multiply."""
    if isinstance(M, CsrMatrix):
        for a, b in zip(M.indptr[:-1], M.indptr[1:], strict=True):
            yield M.data[a:b].tolist(), v[M.indices[a:b]].tolist()
    else:
        values = v.tolist()
        for row in M.tolist():
            yield row, values


def _sums(
    products: list[tuple[Matrix, FloatArray]], vectors: list[FloatArray], size: int
) -> FloatArray:
    """``Σ M v + Σ vector``, each entry one sum in extended precision, rounded at the end."""
    left: list[list[float]] = [[1.0] * len(vectors) for _ in range(size)]
    right: list[list[float]] = [[float(v[i]) for v in vectors] for i in range(size)]
    for M, v in products:
        for a, b, (row, values) in zip(left, right, _rows(M, v), strict=True):
            a.extend(row)
            b.extend(values)
    return np.array([sumprod(a, b) for a, b in zip(left, right, strict=True)], dtype=np.float64)


def _violation(below: FloatArray, above: FloatArray, lo: FloatArray, hi: FloatArray) -> float:
    if below.size == 0:
        return 0.0
    under = np.where(np.isfinite(lo), -below, -np.inf)
    over = np.where(np.isfinite(hi), above, -np.inf)
    return float(max(np.max(under), np.max(over), 0.0))


def _sign_violation(lam: FloatArray, lo: FloatArray, hi: FloatArray) -> float:
    # Positive multipliers need a finite upper bound, negative ones a finite lower bound.
    if lam.size == 0:
        return 0.0
    bad_pos = np.where(np.isfinite(hi), 0.0, np.maximum(lam, 0.0))
    bad_neg = np.where(np.isfinite(lo), 0.0, np.maximum(-lam, 0.0))
    return float(max(np.max(bad_pos), np.max(bad_neg)))


def _complementarity(v: FloatArray, lam: FloatArray, lo: FloatArray, hi: FloatArray) -> float:
    if lam.size == 0:
        return 0.0
    with np.errstate(invalid="ignore"):
        upper = np.where(np.isfinite(hi), np.maximum(lam, 0.0) * np.abs(hi - v), 0.0)
        lower = np.where(np.isfinite(lo), np.maximum(-lam, 0.0) * np.abs(v - lo), 0.0)
    return float(max(np.max(upper), np.max(lower)))


def _price(v: FloatArray, lam: FloatArray, lo: FloatArray, hi: FloatArray, w: FloatArray) -> float:
    """Complementarity of penalized bounds: inside, as for hard ones; outside, ``|lam| = w``."""
    if lam.size == 0:
        return 0.0
    above, below = np.maximum(v - hi, 0.0), np.maximum(lo - v, 0.0)
    with np.errstate(invalid="ignore"):
        up = np.where(np.isfinite(hi), np.maximum(lam, 0.0) * np.maximum(hi - v, 0.0), 0.0)
        low = np.where(np.isfinite(lo), np.maximum(-lam, 0.0) * np.maximum(v - lo, 0.0), 0.0)
    outside = np.abs(w - lam) * above + np.abs(w + lam) * below
    return float(max(np.max(up), np.max(low), np.max(outside)))
