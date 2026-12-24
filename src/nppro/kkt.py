"""KKT residuals – the independent optimality oracle.

For the problem of :class:`nppro.Problem` and the multiplier convention of
:class:`nppro.Result`, a point ``(x, lam_x, lam_A)`` is optimal iff:

* primal feasibility: ``lb ≤ x ≤ ub`` and ``lbA ≤ A x ≤ ubA``;
* stationarity: ``H x + f + lam_x + Aᵀ lam_A = 0`` (least squares: ``Cᵀr`` for ``H x``, with
  ``r = Cx − d``, or ``Cx`` minus its nearest point in ``[lbC, ubC]``);
* dual sign: positive multipliers only on finite upper bounds, negative
  multipliers only on finite lower bounds;
* complementarity: a non-zero multiplier only on an active bound.

A penalized bound (weight ``w``, ``Problem.wx`` and ``wA``) may be violated. Its multiplier is at
most ``w`` in size, and equal to ``w`` where the bound is violated.

The duality gap ``|xᵀHx + fᵀx + Σ (lam⁺·upper bound + lam⁻·lower bound)|`` (over the finite
bounds of ``x`` and ``A x``) is reported as well: it is the measure of qpbenchmark and
vanishes at a KKT point, but it is an absolute number in the units of the objective, so
it is not part of :attr:`KKTResiduals.max`.

The oracle is deliberately written without sharing any code with the solver.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from nppro._typing import FloatArray
from nppro.problem import Problem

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
        The residuals, computed in float64 regardless of ``problem.dtype``.

    Examples
    --------
    >>> import numpy as np
    >>> p = Problem([[1.0]], [-1.0], ub=0.5)   # min ½x² − x  s.t. x ≤ 0.5
    >>> kkt_residuals(p, [0.5], [0.5]).max
    0.0
    """
    n, m = problem.n, problem.m
    x_ = _vec(x, n, "x")
    lx = _vec(lam_x, n, "lam_x")
    la = np.zeros(m) if lam_A is None and m == 0 else _vec(lam_A, m, "lam_A")

    A = problem.A.astype(np.float64)
    y = A @ x_

    groups = [
        (x_, lx, problem.lb.astype(np.float64), problem.ub.astype(np.float64), problem.wx),
        (y, la, problem.lbA.astype(np.float64), problem.ubA.astype(np.float64), problem.wA),
    ]
    # a penalized bound may be violated, and its multiplier lies in [−w, w]
    hard = [np.ones(v.size, bool) if w is None else np.isinf(w) for v, _, _, _, w in groups]
    primal = max(
        _violation(v[h], lo[h], hi[h]) for (v, _, lo, hi, _), h in zip(groups, hard, strict=True)
    )

    grad = problem.f.astype(np.float64) + lx + A.T @ la
    C = getattr(problem, "C", None)  # least squares: H x + f as Cᵀ(Cx − d) + f
    res = None
    if C is not None:
        C64 = C.astype(np.float64)
        y_C = C64 @ x_
        if problem.d is not None:
            res = y_C - problem.d.astype(np.float64)
        else:  # soft rows: the derivative of ½·dist², zero inside the range
            assert problem.lbC is not None
            assert problem.ubC is not None
            res = np.minimum(y_C - problem.lbC, 0.0) + np.maximum(y_C - problem.ubC, 0.0)
        grad += C64.T @ res
    elif problem.H is not None:
        grad += problem.H.astype(np.float64) @ x_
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

    gap = float(x_ @ problem.f.astype(np.float64))
    if res is not None:
        gap += float(y_C @ res)  # xᵀ(Hx + f) − fᵀx = (Cx)ᵀ(Cx − d)
    elif problem.H is not None:
        gap += float(x_ @ (problem.H.astype(np.float64) @ x_))
    gap += _finite_support(lx, problem.lb, problem.ub) + _finite_support(
        la, problem.lbA, problem.ubA
    )

    if problem.is_penalized:
        gap += problem.penalty(x_)

    return KKTResiduals(primal, stationarity, dual_sign, complementarity, abs(gap))


# ---------------------------------------------------------------------- internals
def _vec(value: ArrayLike | None, size: int, name: str) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
    return arr


def _norm_inf(v: FloatArray) -> float:
    return float(np.max(np.abs(v))) if v.size else 0.0


def _violation(v: FloatArray, lo: FloatArray, hi: FloatArray) -> float:
    if v.size == 0:
        return 0.0
    return float(max(np.max(lo - v), np.max(v - hi), 0.0))


def _sign_violation(lam: FloatArray, lo: FloatArray, hi: FloatArray) -> float:
    # Positive multipliers need a finite upper bound, negative ones a finite lower bound.
    if lam.size == 0:
        return 0.0
    bad_pos = np.where(np.isfinite(hi), 0.0, np.maximum(lam, 0.0))
    bad_neg = np.where(np.isfinite(lo), 0.0, np.maximum(-lam, 0.0))
    return float(max(np.max(bad_pos), np.max(bad_neg)))


def _finite_support(lam: FloatArray, lo: FloatArray, hi: FloatArray) -> float:
    # Σ lam⁺·hi + lam⁻·lo over the finite bounds: a multiplier on an infinite bound is
    # measured by the dual sign residual, not here (certificates._support returns inf for it).
    up = np.where(np.isfinite(hi), np.maximum(lam, 0.0) * np.where(np.isfinite(hi), hi, 0.0), 0.0)
    low = np.where(np.isfinite(lo), np.minimum(lam, 0.0) * np.where(np.isfinite(lo), lo, 0.0), 0.0)
    return float(np.sum(up) + np.sum(low))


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
