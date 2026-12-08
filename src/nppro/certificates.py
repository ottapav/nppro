"""Independent check of the certificates a :class:`~nppro.Result` carries (ROADMAP §6.7).

``INFEASIBLE`` and ``UNBOUNDED`` are only reported with a certificate that the
solver verified itself. :func:`certificate_residuals` repeats the verification
in float64, outside the solver, so users and tests do not have to trust it.
"""

from dataclasses import dataclass

import numpy as np

from nppro._typing import FloatArray
from nppro.problem import Problem
from nppro.result import Result, Status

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
    A = np.zeros((0, n)) if problem.A is None else np.asarray(problem.A, dtype=float)
    lb, ub = np.asarray(problem.lb, float), np.asarray(problem.ub, float)
    lbA, ubA = np.asarray(problem.lbA, float), np.asarray(problem.ubA, float)
    z, y = c[:n], c[n:]
    if result.status is Status.UNBOUNDED:
        return _ray(problem, A, z, lb, ub, lbA, ubA)
    if not np.any(c):
        return CertificateResiduals("none", 0.0, 0.0, 0.0)
    terms = np.abs(A.T * y).sum(axis=1) if m else np.zeros(n)
    stationarity = float(np.max(np.abs(z + (A.T @ y if m else 0.0)), initial=0.0)) / max(
        1.0, float(np.max(np.abs(z) + terms, initial=0.0))
    )
    sigma, tsum = _support(z, lb, ub), 0.0
    sigma += _support(y, lbA, ubA)
    tsum = _support_size(z, lb, ub) + _support_size(y, lbA, ubA)
    scale = max(1.0, tsum)
    if result.status is Status.INFEASIBLE:
        return CertificateResiduals("infeasible", stationarity, -sigma / scale, 0.0)
    return CertificateResiduals("implicit_equalities", stationarity, sigma / scale, 0.0)


def _support(v: FloatArray, lo: FloatArray, hi: FloatArray) -> float:
    """``Σ_{v>0} hi·v + Σ_{v<0} lo·v``, ``+inf`` if weight sits on an infinite bound."""
    pos, neg = v > 0, v < 0
    if np.any(np.isinf(hi[pos])) or np.any(np.isinf(lo[neg])):
        return float("inf")
    return float(np.sum(hi[pos] * v[pos]) + np.sum(lo[neg] * v[neg]))


def _support_size(v: FloatArray, lo: FloatArray, hi: FloatArray) -> float:
    pos, neg = v > 0, v < 0
    if np.any(np.isinf(hi[pos])) or np.any(np.isinf(lo[neg])):
        return 0.0
    return float(np.sum(np.abs(hi[pos] * v[pos])) + np.sum(np.abs(lo[neg] * v[neg])))


def _ray(
    problem: Problem,
    A: FloatArray,
    d: FloatArray,
    lb: FloatArray,
    ub: FloatArray,
    lbA: FloatArray,
    ubA: FloatArray,
) -> CertificateResiduals:
    s = max(1.0, float(np.max(np.abs(problem.f), initial=0.0)))
    d = d / max(float(np.max(np.abs(d), initial=0.0)), 1e-300)
    hd = (
        0.0
        if problem.H is None
        else float(np.max(np.abs(np.asarray(problem.H, float) @ d), initial=0.0))
    )
    fd = float(np.asarray(problem.f, float) @ d)
    dy = A @ d if A.shape[0] else np.zeros(0)
    size = np.abs(A * d).sum(axis=1) if A.shape[0] else np.zeros(0)
    cone = max(
        0.0,
        float(np.max(np.where(np.isfinite(ub), d, 0.0), initial=0.0)),
        float(np.max(np.where(np.isfinite(lb), -d, 0.0), initial=0.0)),
        float(np.max((np.where(np.isfinite(ubA), dy, 0.0) / np.maximum(1.0, size)), initial=0.0)),
        float(np.max((np.where(np.isfinite(lbA), -dy, 0.0) / np.maximum(1.0, size)), initial=0.0)),
    )
    return CertificateResiduals("unbounded", hd / s, -fd / s, cone)
