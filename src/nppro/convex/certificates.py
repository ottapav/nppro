"""Independent check of the certificates a :class:`~nppro.Result` carries (ROADMAP §6.7).

``INFEASIBLE`` and ``UNBOUNDED`` are only reported with a certificate that the
solver verified itself. :func:`certificate_residuals` repeats the verification
in float64, outside the solver, so users and tests do not have to trust it.
"""

from dataclasses import dataclass

import numpy as np

from nppro.convex.problem import Matrix, Problem
from nppro.convex.result import Result, Status
from nppro.convex.sparse import CsrMatrix
from nppro.core.arrays import FloatArray

__all__ = ["CertificateResiduals", "certificate_residuals"]


@dataclass(frozen=True, slots=True)
class CertificateResiduals:
    """Residuals of a certificate, all relative (comparable to a tolerance).

    Attributes
    ----------
    kind : str
        ``"infeasible"`` (Farkas vector), ``"unbounded"`` (ray),
        ``"implicit_equalities"`` (reducing certificate of an optimal result),
        ``"inverted_bounds"`` (some ``lb > ub`` or ``lbA > ubA``) or ``"none"``.
    stationarity : float
        ``‖z + Aᵀy‖∞`` for multiplier-type vectors, ``‖H d‖∞`` for a ray.
    margin : float
        ``−σ`` (must be positive) for ``infeasible``, ``|σ|`` (must be ≈ 0)
        for ``implicit_equalities``, ``−fᵀd`` (must be positive) for
        ``unbounded``, the size of the inversion for ``inverted_bounds``.
    cone : float
        Largest move of a ray toward a finite bound (must be ≈ 0); 0 otherwise.
    """

    kind: str
    stationarity: float
    margin: float
    cone: float

    def is_valid(self, tol: float = 1e-6) -> bool:
        """Return True if the certificate proves what its kind claims, within ``tol``."""
        if self.kind == "none":
            return True
        if self.kind == "inverted_bounds":
            return self.margin > 0.0
        if self.kind == "implicit_equalities":
            return self.stationarity <= tol and abs(self.margin) <= tol
        if self.kind == "infeasible":
            return self.stationarity <= tol and self.margin > tol
        return self.stationarity <= tol and self.margin > tol and self.cone <= tol


def certificate_residuals(problem: Problem, result: Result) -> CertificateResiduals:
    """Recompute the residuals of ``result.certificate`` against ``problem`` in float64.

    Parameters
    ----------
    problem : Problem
        The problem that was solved.
    result : Result
        Its result. ``INFEASIBLE`` and ``UNBOUNDED`` results carry a
        certificate; an ``OPTIMAL`` one may carry implicit equalities.

    Returns
    -------
    CertificateResiduals
        Use :meth:`CertificateResiduals.is_valid` for a verdict.
    """
    n, m = problem.n, problem.m
    c = None if result.certificate is None else np.asarray(result.certificate, dtype=float)
    if c is None or (result.status is Status.INFEASIBLE and not np.any(c)):
        if result.status is Status.INFEASIBLE:  # no proof but the bounds themselves
            gap = max(
                float(np.max(problem.lb - problem.ub, initial=-np.inf)),
                float(np.max(problem.lbA - problem.ubA)) if m else -np.inf,
            )
            return CertificateResiduals("inverted_bounds", 0.0, gap, 0.0)
        return CertificateResiduals("none", 0.0, 0.0, 0.0)
    A = problem.A.astype(np.float64)
    lb, ub = np.array(problem.lb, float), np.array(problem.ub, float)
    lbA, ubA = np.array(problem.lbA, float), np.array(problem.ubA, float)
    z, y = c[:n], c[n:]
    if result.status is Status.UNBOUNDED:
        return _ray(problem, A, z, lb, ub, lbA, ubA)
    if not np.any(c):
        return CertificateResiduals("none", 0.0, 0.0, 0.0)
    terms = _abs(A).T @ np.abs(y) if m else np.zeros(n)  # |A|ᵀ|y|
    stationarity = float(np.max(np.abs(z + (A.T @ y if m else 0.0)), initial=0.0)) / max(
        1.0, float(np.max(np.abs(z) + terms, initial=0.0))
    )
    sz, tz = _support(z, lb, ub)
    sy, ty = _support(y, lbA, ubA)
    sigma, tsum = sz + sy, tz + ty
    scale = max(1.0, tsum)
    if result.status is Status.INFEASIBLE:
        return CertificateResiduals("infeasible", stationarity, -sigma / scale, 0.0)
    return CertificateResiduals("implicit_equalities", stationarity, sigma / scale, 0.0)


def _abs(A: Matrix) -> Matrix:
    """Return ``|A|``, entry by entry, in the storage of ``A``."""
    return abs(A) if isinstance(A, CsrMatrix) else np.abs(A)


def _support(v: FloatArray, lo: FloatArray, hi: FloatArray) -> tuple[float, float]:
    """``(Σ_{v>0} hi·v + Σ_{v<0} lo·v, the sum of the absolute terms)``.

    ``(+inf, 0)`` if weight sits on an infinite bound.
    """
    pos, neg = v > 0, v < 0
    if np.any(np.isinf(hi[pos])) or np.any(np.isinf(lo[neg])):
        return float("inf"), 0.0
    terms = np.concatenate([hi[pos] * v[pos], lo[neg] * v[neg]])
    return float(np.sum(terms)), float(np.sum(np.abs(terms)))


def _ray(
    problem: Problem,
    A: Matrix,
    d: FloatArray,
    lb: FloatArray,
    ub: FloatArray,
    lbA: FloatArray,
    ubA: FloatArray,
) -> CertificateResiduals:
    s = max(1.0, float(np.max(np.abs(problem.f), initial=0.0)))
    dmax = float(np.max(np.abs(d), initial=0.0))
    if dmax > 0.0:
        d = d / dmax
    priced = 0.0  # what the ray costs per unit of its length
    if problem.C is not None and problem.lbC is not None and problem.ubC is not None:
        # soft rows: Cd may only move a row towards an infinite side of its range, or at the cost
        # of the largest force of the row
        cd = problem.C.astype(np.float64) @ d
        lo, hi = np.isfinite(problem.lbC), np.isfinite(problem.ubC)
        out = np.maximum(np.where(hi, cd, 0.0), np.where(lo, -cd, 0.0))
        if problem.wC is not None:
            capped = np.isfinite(problem.wC)
            priced = float(problem.wC[capped].astype(np.float64) @ out[capped])
            out[capped] = 0.0
        hd = float(np.max(out, initial=0.0))
    elif problem.H is None:
        hd = 0.0
    else:
        hd = float(np.max(np.abs(problem.H.astype(np.float64) @ d), initial=0.0))
    fd = float(np.asarray(problem.f, float) @ d) + priced
    dy = A @ d if A.shape[0] else np.zeros(0)
    size = _abs(A) @ np.abs(d) if A.shape[0] else np.zeros(0)  # |A||d|
    for w, v, lo, hi in ((problem.wx, d, lb, ub), (problem.wA, dy, lbA, ubA)):
        if w is None:
            continue
        soft = np.isfinite(w)  # a penalized bound does not stop the ray, it costs
        out = np.where(np.isfinite(hi), np.maximum(v, 0.0), 0.0)
        out += np.where(np.isfinite(lo), np.maximum(-v, 0.0), 0.0)
        fd += float(w[soft].astype(np.float64) @ out[soft])
        lo[soft], hi[soft] = -np.inf, np.inf
    cone = max(
        0.0,
        float(np.max(np.where(np.isfinite(ub), d, 0.0), initial=0.0)),
        float(np.max(np.where(np.isfinite(lb), -d, 0.0), initial=0.0)),
        float(np.max((np.where(np.isfinite(ubA), dy, 0.0) / np.maximum(1.0, size)), initial=0.0)),
        float(np.max((np.where(np.isfinite(lbA), -dy, 0.0) / np.maximum(1.0, size)), initial=0.0)),
    )
    return CertificateResiduals("unbounded", hd / s, -fd / s, cone)
