"""Soft least squares: rows ``lo ≤ Cx ≤ hi`` that cost ``½·dist²`` when they are violated.

``min ½ Σ_i dist(C_i x, [lo_i, hi_i])² + fᵀx`` over the hard constraints. A row with
``lo = hi`` is an ordinary least-squares row, so least squares and the squared-hinge support
vector machine (``lo = 1``, ``hi = ∞``) are special cases.

The objective is convex, once differentiable and piecewise quadratic: a row *outside* its range
fits its nearest bound, a row inside costs nothing. The method is Newton's on that function
(finite Newton, Mangasarian 2002): solve the least-squares problem of the rows outside now,
under all hard constraints, and move to its solution or, if rows changed sides on the way, to
the exact minimizer of the objective on the segment. Both ends are feasible, so the segment is.
It ends when the rows outside at the solution are the rows that were fitted.

Each step changes few rows, which enter and leave the row factor
(:class:`~nppro._core.rows.RowFactor`) one by one; the factor is the metric of the solver's
engine, which is used as it is (``_solve_loops.solve_soft``). Without hard constraints a step is two
triangular solves (:meth:`SoftRows.newton`) and the engine only confirms the solution.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from nppro._core import kernels
from nppro._core._jit import jit
from nppro._core.rows import RowFactor, readonly_rows
from nppro._core.settings import FACTOR_DIRECT_MARGIN, ROUNDING
from nppro._typing import FloatArray

INF = float("inf")
BoolArray = NDArray[np.bool_]


@jit
def _slope(
    y: FloatArray, v: FloatArray, lo: FloatArray, hi: FloatArray, a0: float, t: float
) -> float:
    """Return the derivative of the objective at ``y + t v`` along ``v`` (``a0``: of ``fᵀx``)."""
    s = a0
    for i in range(y.shape[0]):
        z = y[i] + t * v[i]
        if z < lo[i]:
            s += v[i] * (z - lo[i])
        elif z > hi[i]:
            s += v[i] * (z - hi[i])
    return s


@jit
def _root(
    y: FloatArray, v: FloatArray, lo: FloatArray, hi: FloatArray, a0: float, bp: FloatArray,
    tmax: float,
) -> float:  # fmt: skip
    """Return the zero of :func:`_slope` in ``(0, tmax)``, given the sorted breakpoints there.

    ``inf`` if ``tmax`` is and the derivative stays negative.
    """
    k = bp.shape[0]
    left, right = -1, k  # slope < 0 at bp[left] (at 0 for −1), ≥ 0 at bp[right] (at tmax for k)
    while right - left > 1:
        mid = (left + right) // 2
        if _slope(y, v, lo, hi, a0, bp[mid]) < 0.0:
            left = mid
        else:
            right = mid
    a = float(bp[left]) if left >= 0 else 0.0
    if right < k:
        b = float(bp[right])
    elif tmax < INF:
        b = tmax
    else:
        b = 2.0 * a + 1.0  # no breakpoint beyond a: any second point gives the last line
    sa, sb = _slope(y, v, lo, hi, a0, a), _slope(y, v, lo, hi, a0, b)
    if not sb > sa:
        return INF if right == k and tmax == INF else b
    return float(a - sa * ((b - a) / (sb - sa)))


def line_search(
    y: FloatArray, v: FloatArray, lo: FloatArray, hi: FloatArray, a0: float, tmax: float
) -> float:
    """Return the exact minimizer ``t`` in ``[0, tmax]`` of the objective along ``y + t v``.

    The derivative is continuous, nondecreasing and linear between the breakpoints (where a
    row reaches a bound): a bisection over the sorted breakpoints finds its zero. ``tmax`` may
    be ``inf``, and so is the result if the objective falls forever.
    """
    if _slope(y, v, lo, hi, a0, 0.0) >= 0.0:
        return 0.0
    if tmax < INF and _slope(y, v, lo, hi, a0, tmax) <= 0.0:
        return tmax
    moving = v != 0.0
    bp = np.concatenate([(b[moving] - y[moving]) / v[moving] for b in (lo, hi)])
    return float(_root(y, v, lo, hi, a0, np.sort(bp[(bp > 0.0) & (bp < tmax)]), tmax))


class SoftRows:
    """The rows ``lo ≤ Cx ≤ hi``, the ones fitted now (``active``) and their factor."""

    __slots__ = ("C", "active", "factor", "fresh", "hi", "lo", "target")

    def __init__(
        self, C: FloatArray, lo: FloatArray, hi: FloatArray, scale: FloatArray, s: float
    ) -> None:
        self.C = readonly_rows(C)
        self.lo: FloatArray = lo.astype(np.float64)
        self.hi: FloatArray = hi.astype(np.float64)
        self.factor = RowFactor(scale, s)
        self.active: BoolArray = np.zeros(lo.size, dtype=bool)
        self.target: FloatArray = np.zeros(lo.size)
        self.fresh = True  # the factor was built from the rows, not updated

    def copy(self) -> SoftRows:
        """Return an independent copy (``C`` is shared, it never changes)."""
        new = object.__new__(SoftRows)
        new.C, new.lo, new.hi, new.fresh = self.C, self.lo.copy(), self.hi.copy(), self.fresh
        new.factor = self.factor.copy()
        new.active, new.target = self.active.copy(), self.target.copy()
        return new

    @property
    def nbytes(self) -> int:
        """Bytes held (``C`` included)."""
        own = (self.C, self.lo, self.hi, self.active, self.target)
        return int(sum(a.nbytes for a in own) + self.factor.nbytes)

    def rounding(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """Return the rounding error to expect in ``Cᵀ(y − clip(y))`` with ``y = Cx``.

        ``ROUNDING·ε`` times the size of its terms (:data:`settings.ROUNDING`); ``x`` counts
        with its own precision (the solver may work in float32).
        """
        size = np.abs(self.C)
        eps, eps_x = np.finfo(np.float64).eps, np.finfo(x.dtype).eps
        target = np.abs(y - self.residual(y))
        out: FloatArray = size.T @ (eps_x * (size @ np.abs(x)) + eps * target)
        out *= ROUNDING
        return out

    # ------------------------------------------------------------------ which rows to fit
    def residual(self, y: FloatArray) -> FloatArray:
        """Return ``y − clip(y, lo, hi)`` for ``y = Cx``: the derivative of the cost of each row."""
        r: FloatArray = y - np.clip(y, self.lo, self.hi)
        return r

    def outside(self, y: FloatArray) -> tuple[BoolArray, FloatArray]:
        """Return the rows to fit at ``y = Cx`` (outside, or ``lo = hi``) and their targets."""
        active = (y < self.lo) | (y > self.hi) | (self.lo == self.hi)
        return active, np.where(active, np.clip(y, self.lo, self.hi), 0.0)

    def nearest(self, y: FloatArray) -> tuple[BoolArray, FloatArray]:
        """Return every row with a finite bound and its bound nearest to ``y``: a cold start."""
        lower = np.abs(y - self.lo) <= np.abs(y - self.hi)
        target = np.where(lower, self.lo, self.hi)
        active = np.isfinite(target)
        return active, np.where(active, target, 0.0)

    def is_active(self, active: BoolArray, target: FloatArray) -> bool:
        """Whether these are the rows and targets in the factor."""
        return np.array_equal(active, self.active) and np.array_equal(target, self.target)

    def activate(self, active: BoolArray, target: FloatArray, *, rebuild: bool = False) -> None:
        """Make the factor that of these rows: by row updates if they are fewer, else anew."""
        changed = (active != self.active) | (active & self.active & (target != self.target))
        leave, enter = np.flatnonzero(changed & self.active), np.flatnonzero(changed & active)
        if rebuild or leave.size + enter.size >= np.count_nonzero(active):
            ok = False
        else:
            self.factor.add(self.C, target, enter)  # first: the factor stays far from singular
            ok = self.factor.remove(self.C, self.target, leave)
            self.fresh = self.fresh and not (enter.size or leave.size)
        self.active, self.target = active, target
        if not ok:
            self.factor.clear()
            self.factor.add(self.C, target, np.flatnonzero(active))
            self.fresh = True

    # ------------------------------------------------------------------ steps
    def search(self, y: FloatArray, p: FloatArray, f: FloatArray, tmax: float) -> float:
        """Return the exact step along ``p`` from the point with ``Cx = y``."""
        v = self.C @ p
        if tmax == INF:  # a ray: what is zero up to rounding does not end it
            v[np.abs(v) <= np.sqrt(np.finfo(float).eps) * (np.abs(self.C) @ np.abs(p))] = 0.0
        return line_search(y, v, self.lo, self.hi, float(f @ p), float(tmax))

    def newton(
        self, x: FloatArray, f: FloatArray, max_iter: int, stop: Callable[[], bool]
    ) -> FloatArray:
        """Minimize without hard constraints from ``x``, fitting the active rows first.

        Returns the last point: the minimizer, unless the fit of some set of rows was singular
        or ``stop()`` was true. The caller checks it.
        """
        n, scale, s = f.size, self.factor.scale, self.factor.s
        y = self.C @ x
        started = False  # the first fit is taken whole: it need not be of the rows outside at x
        for _ in range(max_iter):
            W = self.factor.W
            g = np.diagonal(W)[:n]
            U = np.triu(W[:n, :n], 1)
            size = np.einsum("q,qi,qi->i", g, U, U) + g  # ‖C̃[:, i]‖²
            if stop() or np.any(g <= FACTOR_DIRECT_MARGIN * np.finfo(float).eps * size):
                return x
            z = f * scale * s * s  # x̃ = U⁻¹(e − D⁻¹U⁻ᵀf̃)
            kernels.trsv_unit_t(W, n, z)
            z = W[:n, n] - z / g
            kernels.trsv_unit(W, n, z)
            x_new = z * scale
            y_new = self.C @ x_new
            if self.is_active(*self.outside(y_new)):
                return x_new
            t = self.search(y, x_new - x, f, 1.0) if started else 1.0
            if t == 0.0:
                return x_new
            x = x + t * (x_new - x)
            y = y_new if t == 1.0 else self.C @ x
            started = True
            self.activate(*self.outside(y))
        return x
