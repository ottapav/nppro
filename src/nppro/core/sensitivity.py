"""Linear solves with the KKT matrix of the final face, for derivatives of the solution.

At a solution the free variables ``F`` and the active rows ``W`` satisfy the linear system of the
face, and near it (while the working set stays) the solution is a smooth function of the data.
Every derivative is a solve with one symmetric matrix::

    [ H_F  Ā_Fᵀ ] [ z ]   [ b ]
    [ Ā_F   0   ] [ μ ] = [ r ]

which the face factor of the last solve already holds: two passes over it, ``O(n_F²)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from nppro.core import data, face, kernels, metric
from nppro.core.arrays import FloatArray
from nppro.core.jit import jit, jit_entry
from nppro.core.metric import Metric
from nppro.core.settings import (
    INF,
    SENSITIVITY_REFINEMENTS,
)
from nppro.core.workspace import (
    FIXED,
    FREE,
    LOWER,
    NF,
    UPPER,
    K,
    Params,
    Workspace,
    eps_of,
    n_vars,
)


@jit_entry
def _add_products(
    H: Metric, A: data.Matrix, x: FloatArray, mu: FloatArray, out: FloatArray, y: FloatArray
) -> None:
    """``out += H x + Aᵀμ`` and ``y = A x``."""
    if metric.rows(H) > 0:
        metric.mul_add(H, x, out)
    data.mul_t_add(A, mu, x.shape[0], out)
    data.mul(A, x, x.shape[0], y)


@jit
def _correct(w: Workspace, hm: bool, b: FloatArray, r: FloatArray) -> None:
    """Solve with the factor: ``z`` into ``w.d`` (by position), ``μ`` into ``w.lam`` (by column).

    ``b`` is indexed by variable, ``r`` by row. As :func:`face.newton_direction`, with a right
    side for the rows; the second pass corrects ``Āz = r``.
    """
    nF, kk = w.cnt[NF], w.cnt[K]
    t = w.dy
    for q in range(nF):
        w.w[q] = b[w.perm[q]]
    face._forward(w.W, w.w, w.lam, nF, kk, hm)
    for q in range(kk):
        w.lam[q] -= r[w.rows[q]]
    kernels.ldl_solve(w.RS, kk, w.lam)
    face._project(w.W, w.w, w.lam, w.d, t, nF, kk, hm)
    for q in range(kk):
        t[q] -= r[w.rows[q]]
    kernels.ldl_solve(w.RS, kk, t)
    for q in range(kk):
        w.lam[q] += t[q]
    face._backward(w.W, w.d, t, nF, kk, hm)


@jit_entry
def solve_face(
    H: Metric, w: Workspace, rho: float, p: Params, b: FloatArray, r: FloatArray, z: FloatArray,
    mu: FloatArray, rb: FloatArray, rr: FloatArray, best: FloatArray,
) -> float:  # fmt: skip
    """Solve the system above for ``b`` (by variable) and ``r`` (by row); zero off the face.

    Iterative refinement with the residual of ``H`` itself removes the proximal weight in the
    factor (``H + ρI``; the identity for an LP) and the rounding of the solve. ``rb``, ``rr`` and
    ``best`` (``n' + m``) are scratch. Returns the residual relative to the right side: far above
    rounding, the system is singular (the solution is not unique, or there is no derivative).
    ``-1`` if the factor cannot be built.
    """
    n1 = n_vars(w)
    m = r.shape[0]
    if face.transition(H, w.A, w, rho, p.tau_dep) != face.OK:
        return -1.0
    hm = metric.rows(H) > 0
    nF, kk = w.cnt[NF], w.cnt[K]
    size = 0.0
    for q in range(nF):
        size = max(size, abs(b[w.perm[q]]))
    for q in range(kk):
        size = max(size, abs(r[w.rows[q]]))
    for i in range(n1):
        z[i] = 0.0
        rb[i] = b[i]
    for j in range(m):
        mu[j] = 0.0
        rr[j] = r[j]
    last = INF
    if size == 0.0:
        return 0.0
    enough = 4.0 * eps_of(w)
    for _ in range(SENSITIVITY_REFINEMENTS):
        _correct(w, hm, rb, rr)
        for i in range(n1):
            best[i] = z[i]
        for j in range(m):
            best[n1 + j] = mu[j]
        for q in range(nF):
            z[w.perm[q]] += w.d[q]
        for q in range(kk):
            mu[w.rows[q]] += w.lam[q]
        # the residual of the system
        for i in range(n1):
            rb[i] = 0.0
        _add_products(H, w.A, z, mu, rb, rr)
        worst = 0.0
        for q in range(nF):
            i = w.perm[q]
            rb[i] = b[i] - rb[i]
            worst = max(worst, abs(rb[i]))
        for q in range(kk):
            j = w.rows[q]
            rr[j] = r[j] - rr[j]
            worst = max(worst, abs(rr[j]))
        worst /= size
        if not worst < last:  # no better than the last iterate: keep that one
            for i in range(n1):
                z[i] = best[i]
            for j in range(m):
                mu[j] = best[n1 + j]
            return last
        last = worst
        if worst <= enough:
            break
    return last


class FaceSystem:
    """The system of the final face in the units of the problem (``H = H̃/(cDD)``, ``A = Ã/(ED)``).

    Made for one derivative: a view of the solver's state, with its own scratch.
    """

    def __init__(
        self, H: Metric, w: Workspace, rho: float, p: Params, D: FloatArray, E: FloatArray,
        c: float,
    ) -> None:  # fmt: skip
        self._args = (H, w, rho, p)
        self._D, self._E, self._c = D.astype(np.float64), E.astype(np.float64), c
        n, m = D.size, E.size
        code = w.ws[np.r_[:n, n + 1 : n + 1 + m]]
        lo, hi = w.lo[np.r_[:n, n + 1 : n + 1 + m]], w.hi[np.r_[:n, n + 1 : n + 1 + m]]
        value = w.val[np.r_[:n, n + 1 : n + 1 + m]]
        with np.errstate(invalid="ignore"):
            low = np.abs(value - lo) <= np.abs(hi - value)  # a forced one is FIXED at one bound
        # the part of the motion of an active bound that its lower and its upper bound give
        fixed = code == FIXED
        equal = fixed & (lo == hi)
        self.lower = np.where(equal, 0.5, (code == LOWER) | (fixed & low)).astype(np.float64)
        self.upper = np.where(equal, 0.5, (code == UPPER) | (fixed & ~low)).astype(np.float64)
        self.held = code[:n] != FREE  # variables at a bound

    def solve(self, b: ArrayLike, r: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Solve ``H_F z + Āᵀμ = b``, ``Ā z = r``; ``z`` and ``μ`` are zero off the face."""
        H, w, rho, p = self._args
        n, m, dt = self._D.size, self._E.size, w.x.dtype
        rb, rr, z, mu, sb, sr, best = (
            np.zeros(size, dtype=dt) for size in (n + 1, m, n + 1, m, n + 1, m, n + 1 + m)
        )
        rb[:n] = np.asarray(b) * self._D * self._c
        rr[:] = np.asarray(r) * self._E
        residual = solve_face(H, w, rho, p, rb, rr, z, mu, sb, sr, best)
        if not 0.0 <= residual <= np.sqrt(np.finfo(dt).eps):
            raise ValueError(
                "the solution has no derivative here: it is not unique, or the active "
                "constraints are nearly dependent"
            )
        return z[:n] * self._D, mu * self._E / self._c

    def apply(self, z: FloatArray, mu: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``H z + Aᵀμ`` and ``A z``."""
        H, w, _, _ = self._args
        n, m, dt = self._D.size, self._E.size, w.x.dtype
        x, out, y = np.zeros(n + 1, dtype=dt), np.zeros(n + 1, dtype=dt), np.zeros(m, dtype=dt)
        x[:n] = z / self._D
        _add_products(H, w.A, x, (mu * self._c / self._E).astype(dt), out, y)
        return out[:n] / (self._D * self._c), y / self._E
