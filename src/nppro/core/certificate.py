"""Certificates of infeasibility, implicit equalities and unboundedness (ROADMAP §6.7).

A certificate is one vector ``w.cert`` in the unified index: entries ``0…n−1``
belong to the variables (the κ slot ``n`` stays zero) and entries ``n'…n'+m−1``
to the affine rows. Two kinds are stored:

* a multiplier-type vector ``c = (z, y)`` with the sign convention of the
  multipliers (``≥ 0`` at an upper bound, ``≤ 0`` at a lower one). For every
  feasible ``x``,  ``(z + Aᵀy)ᵀx ≤ σ(c)``  with
  ``σ(c) = Σ_{z>0} ub·z + Σ_{z<0} lb·z + Σ_{y>0} ubA·y + Σ_{y<0} lbA·y``.
  If ``z + Aᵀy = 0`` then ``σ < 0`` proves the problem infeasible (*Farkas*),
  and ``σ = 0`` with ``c ≠ 0`` proves that every constraint in the support is
  tight at every feasible point (*reducing*: an implicit equality).
* a *ray* ``(d, A d)``, normalized to ``‖d‖∞ = 1``.

Every function is a check of a given vector against the problem data held in
the workspace; none of them searches. All tolerances are relative.
"""

from __future__ import annotations

from nppro.core import data, metric, wset
from nppro.core.arrays import FloatArray
from nppro.core.jit import jit
from nppro.core.metric import Metric
from nppro.core.settings import INF
from nppro.core.workspace import (
    NF,
    Workspace,
    n_vars,
)


@jit
def clear(w: Workspace) -> None:
    """Set the certificate to zero."""
    for i in range(w.cert.shape[0]):
        w.cert[i] = 0.0


@jit
def is_zero(w: Workspace) -> bool:
    """Return True if no certificate entry is non-zero."""
    for i in range(w.cert.shape[0]):  # noqa: SIM110 (explicit loop: compiled code)
        if w.cert[i] != 0.0:
            return False
    return True


@jit
def _unbounded(c: float, lo: float, hi: float) -> bool:
    """Whether the weight ``c`` sits on an infinite bound (``hi`` if positive, ``lo`` if not)."""
    return bool((c > 0.0 and hi == INF) or (c < 0.0 and lo == -INF))


@jit
def evaluate(w: Workspace) -> tuple[float, float, float, float]:
    """Evaluate the multiplier-type certificate ``c = w.cert``.

    Returns ``(res, rscale, sigma, tsum)``: the stationarity residual
    ``‖z + Aᵀy‖∞``, the size of the terms that make it up, ``σ(c)`` (``inf`` if
    some weight sits on an infinite bound) and the sum of the magnitudes of
    the terms of ``σ``. What is left of the stationarity, ``s = z + Aᵀy``, is worth its bound too
    where that is finite: ``σ`` includes the multiplier ``−s`` that would close it, so a point of
    the box cannot be left out by a residual alone. The κ column of ``A`` is not part of the
    original problem and is ignored.
    """
    n = n_vars(w) - 1
    n1 = n + 1
    res = 0.0
    rscale = 0.0
    sigma = 0.0
    for i in range(n):
        s = w.cert[i]
        sa = abs(s)
        for p in range(data.col_begin(w.A, i), data.col_end(w.A, i)):
            yj = w.cert[n1 + data.col_row(w.A, i, p)]
            if yj != 0.0:
                t = data.col_val(w.A, i, p) * yj
                s += t
                sa += abs(t)
        if s != 0.0 and not _unbounded(-s, w.lo[i], w.hi[i]):
            sigma += (w.hi[i] if s < 0.0 else w.lo[i]) * -s
        if abs(s) > res:
            res = abs(s)
        if sa > rscale:
            rscale = sa
    tsum = 0.0
    for k in range(w.cert.shape[0]):  # (the κ slot is 0)
        c = w.cert[k]
        if c == 0.0:
            continue
        if _unbounded(c, w.lo[k], w.hi[k]):
            sigma = INF
        else:
            term = (w.hi[k] if c > 0.0 else w.lo[k]) * c
            sigma += term
            tsum += abs(term)
    return res, rscale, sigma, tsum


@jit
def farkas_ok(w: Workspace, tol: float) -> bool:
    """Return True if ``w.cert`` proves infeasibility: stationary and ``σ < 0``."""
    res, rscale, sigma, tsum = evaluate(w)
    return res <= tol * max(1.0, rscale) and sigma < -tol * max(1.0, tsum)


@jit
def fill_multipliers(w: Workspace, tol: float) -> None:
    """Copy the multipliers ``(lam_x, lam_A)`` of the last run into ``w.cert``.

    An entry whose sign points at an infinite bound and whose size is below
    ``tol`` times the largest entry is rounding noise and is stored as zero:
    a single ``1e-17`` there would make ``σ`` infinite. :func:`farkas_ok` still
    checks stationarity of what is stored.
    """
    n = n_vars(w) - 1
    n1 = n + 1
    for i in range(n):
        w.cert[i] = w.lam_x[i]
    w.cert[n] = 0.0
    for j in range(w.A.shape[0]):
        w.cert[n1 + j] = w.lam_A[j]
    size = 0.0
    for i in range(w.cert.shape[0]):
        size = max(size, abs(w.cert[i]))
    noise = tol * size
    for k in range(w.cert.shape[0]):
        c = w.cert[k]
        if abs(c) <= noise and _unbounded(c, w.lo[k], w.hi[k]):
            w.cert[k] = 0.0


@jit
def fill_ray(w: Workspace) -> bool:
    """Store the current direction ``d`` as a normalized ray ``(d, A d)``.

    Returns False if the direction is zero.
    """
    n1 = n_vars(w)
    nF = w.cnt[NF]
    dmax = 0.0
    for r in range(nF):
        if abs(w.d[r]) > dmax:
            dmax = abs(w.d[r])
    if dmax == 0.0:
        return False
    for i in range(n1):
        w.cert[i] = 0.0
    for r in range(nF):
        w.cert[w.perm[r]] = w.d[r] / dmax
    for j in range(w.A.shape[0]):
        s = 0.0
        data.load_row(w.A, j)
        for r in range(nF):
            s += data.loaded(w.A, j, w.perm[r]) * w.cert[w.perm[r]]
        data.unload_row(w.A, j)
        w.cert[n1 + j] = s
    return True


@jit
def set_ray(w: Workspace, v: FloatArray) -> None:
    """Store the ray ``v[:n]`` (by variable) and its row activity ``A v`` as the certificate."""
    n1 = n_vars(w)
    for i in range(n1):
        w.cert[i] = v[i]
    data.mul(w.A, v, n1 - 1, w.cert[n1:])


@jit
def ray_ok(H: Metric, w: Workspace, c: FloatArray, tol_primal: float, tol_dual: float) -> bool:
    """Return True if the ray ``c[:n]`` (max-norm 1) proves that the objective is unbounded below.

    The ray must be a direction of zero curvature (``H d ≈ 0``) along which the
    objective falls (``fᵀd < 0``), and must not leave the feasible set: no
    variable or row may move toward a finite bound.
    """
    n = n_vars(w) - 1
    nh = metric.rows(H)
    s = 1.0
    for i in range(n):
        if abs(w.fk[i]) > s:
            s = abs(w.fk[i])
    # the O(n) tests first: descent and the box
    fd = 0.0
    for i in range(n):
        fd += w.fk[i] * c[i]
        d = c[i]
        if d > tol_primal and w.ub[i] < INF:
            return False
        if d < -tol_primal and w.lb[i] > -INF:
            return False
    if not fd < -tol_dual * s:
        return False
    metric.prepare_dot(H, c)
    for i in range(nh):
        hd = metric.row_dot(H, i, c, 0.0)
        if abs(hd) > tol_dual * s:
            return False
    for j in range(w.A.shape[0]):
        dy, size = data.row_dot_abs0(w.A, j, c, n)
        eps = tol_primal * max(1.0, size)
        if dy > eps and w.ubA[j] < INF:
            return False
        if dy < -eps and w.lbA[j] > -INF:
            return False
    return True


@jit
def _lift(
    lam: FloatArray, c: FloatArray, lo: FloatArray, hi: FloatArray, t: float
) -> float:  # fmt: skip
    """Return the smallest step ``≥ t`` that gives ``lam + step·c`` the signs of ``c``."""
    for i in range(lam.shape[0]):
        if c[i] != 0.0 and lo[i] != hi[i]:
            need = -lam[i] / c[i]
            if need > t:
                t = need
    return t


@jit
def repair(w: Workspace) -> None:
    """Make the output multipliers satisfy the signs of the original problem.

    A forced (implicit equality) constraint is held ``FIXED`` by the solver, so
    its multiplier may come out with the sign of the wrong bound. Adding
    ``t·c`` with the accumulated reducing certificate ``c`` changes neither
    stationarity (``z + Aᵀy = 0``) nor complementarity (the support is tight),
    and ``c`` has the right sign on its support. The smallest ``t ≥ 0`` that
    gives every multiplier in the support the sign of ``c`` is used.
    Constraints with ``lb = ub`` accept any sign and are skipped.
    """
    n1 = n_vars(w)
    cx = w.cert[: n1 - 1]
    cA = w.cert[n1:]
    t = _lift(w.lam_A, cA, w.lbA, w.ubA, _lift(w.lam_x, cx, w.lb, w.ub, 0.0))
    if t > 0.0:
        for i in range(n1 - 1):
            w.lam_x[i] += t * cx[i]
        for j in range(w.lam_A.shape[0]):
            w.lam_A[j] += t * cA[j]


@jit
def force_row(w: Workspace, j: int, upper: bool) -> None:
    """Add the forcing-row certificate of row ``j`` and fix what it forces.

    Row ``j`` is an implicit equality: its activity range ``[L, U]`` touches
    the bound at ``U = lbA`` (``upper = False``) or at ``L = ubA``
    (``upper = True``). The certificate is ``y_j = ±1`` with ``z = ∓a_j``
    (``σ = U − lbA`` or ``ubA − L``). Every variable with ``a_ji ≠ 0`` is
    forced to the bound that attains the extreme activity, and the row itself
    becomes ``FIXED``. The caller has decided, within tolerance, that the
    range touches the bound.
    """
    n = n_vars(w) - 1
    n1 = n + 1
    sign = 1.0 if upper else -1.0
    w.cert[n1 + j] += sign
    wset.set_code(w, n1 + j, wset.TO_FIXED)  # pinned at the bound the range touches
    for p in range(data.row_begin(w.A, j), data.row_end(w.A, j, n)):
        i = data.row_col(w.A, j, p)
        a = data.row_val(w.A, j, p)
        if a == 0.0:
            continue
        w.cert[i] -= sign * a
        # upper: L = Σ min(a·lb, a·ub) → the minimizing bound; lower: U → the maximizing bound
        at_ub = (a > 0.0) != upper
        if w.lb[i] != w.ub[i]:
            w.x[i] = w.ub[i] if at_ub else w.lb[i]
            wset.set_code(w, i, wset.TO_FIXED)
