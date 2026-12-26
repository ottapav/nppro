"""Exact (L1) penalties: a bound that may be crossed at a price.

A constraint ``k`` of finite weight ``w_k`` costs ``w_k·dist(value_k, [lo_k, hi_k])`` instead of
being enforced. The multiplier of such a constraint lies in ``[−w_k, w_k]``: strictly inside
while the constraint holds, at the end of that interval once it is violated.

The cost is linear on each side of a bound. On the *side* ``s_k`` (−1 below, 0 inside, 1 above)
the constraint is an ordinary one with another range, and the cost joins the linear term::

    s = 0:   lo ≤ a·x ≤ hi
    s = 1:   hi ≤ a·x           f + w·a
    s = −1:        a·x ≤ lo     f − w·a

For given sides the problem is an ordinary QP or LP, which the engine solves as it is. At its
solution a constraint with a multiplier outside ``[−w, w]`` sits at a kink that the objective
descends through: its side changes, all of them at once, and the next solve starts from the same
point. The point is feasible for the new sides and the objective falls, so no choice of sides
repeats; at a degenerate point, where it may stay, the sides change one at a time.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from nppro._core import data
from nppro._core.settings import PENALTY_ROUNDING
from nppro._core.workspace import FIXED, FREE, LOWER, UPPER, Workspace, eps_of, n_vars
from nppro._typing import FloatArray

INF = float("inf")


class Penalties:
    """The weights, the sides, and the data of the problem while the sides are applied."""

    __slots__ = ("_f", "_hi", "_lo", "_w", "sides", "soft", "weights")

    def __init__(self, w: Workspace, weights: FloatArray) -> None:
        """``weights``: by constraint of the workspace, scaled; ``inf`` for a hard one."""
        self._w = w
        self.weights = weights
        self.soft: NDArray[np.intp] = np.flatnonzero(np.isfinite(weights))
        self.sides = np.zeros(self.soft.size, dtype=np.int8)
        self._lo, self._hi, self._f = w.lo, w.hi, w.f  # copies in enter()

    def enter(self, w: Workspace) -> None:
        """Keep the data of the problem in ``w``; :meth:`leave` puts it back."""
        self._w = w
        self._lo, self._hi, self._f = w.lo[self.soft], w.hi[self.soft], w.f.copy()

    def leave(self) -> None:
        """Put the data back, and the working set in its terms."""
        w, k = self._w, self.soft
        w.lo[k], w.hi[k], w.f[:] = self._lo, self._hi, self._f
        code = w.ws[k]
        code = np.where((self.sides > 0) & (code == LOWER), UPPER, code)
        code = np.where((self.sides < 0) & (w.ws[k] == UPPER), LOWER, code)
        w.ws[k] = np.where((code != FREE) & (self._lo == self._hi), FIXED, code)

    def relax(self) -> None:
        """Drop the penalized constraints (to find a point that satisfies the hard ones)."""
        w = self._w
        w.lo[self.soft], w.hi[self.soft], w.f[:] = -INF, INF, self._f

    def choose(self, tol: float) -> None:
        """Take the sides on which ``w.x`` lies (at a bound: inside) and apply them."""
        w, n1 = self._w, n_vars(self._w)
        data.mul(w.A, w.x, n1, w.y)
        value = w.val[self.soft]
        with np.errstate(invalid="ignore"):
            above = value > self._hi + tol * np.maximum(1.0, np.abs(self._hi))
            below = value < self._lo - tol * np.maximum(1.0, np.abs(self._lo))
        self.sides = above.astype(np.int8) - below.astype(np.int8)
        self.apply()

    def apply(self) -> None:
        """Write the ranges and the linear term of the sides into the workspace."""
        w, k, s, n1 = self._w, self.soft, self.sides, n_vars(self._w)
        w.lo[k] = np.where(s > 0, self._hi, np.where(s < 0, -INF, self._lo))
        w.hi[k] = np.where(s > 0, INF, np.where(s < 0, self._lo, self._hi))
        w.f[:] = self._f
        force = np.zeros(w.val.size, dtype=w.f.dtype)
        force[k] = s * self.weights[k]
        w.f[:] += force[:n1]
        data.mul_t_add(w.A, force[n1:], n1, w.f)

    @property
    def force(self) -> FloatArray:
        """The part ``s·w`` of the multipliers that is in the linear term."""
        out: FloatArray = self.sides * self.weights[self.soft]
        return out

    def constant(self) -> float:
        """Cost of the penalties minus their linear term: ``−Σ s·w·bound``."""
        s = self.sides
        bound = np.where(s > 0, self._hi, np.where(s < 0, self._lo, 0.0))
        return -float(self.force.astype(np.float64) @ bound)

    def cross(self, tol: float, *, single: bool) -> int:
        """Change the sides whose multiplier left ``[−w, w]`` by more than ``tol``; their number.

        ``single``: only the one that is farthest out.
        """
        w, k, s, n1 = self._w, self.soft, self.sides, n_vars(self._w)
        lam = np.concatenate([w.lam_x, [0.0], w.lam_A])[k] if n1 else w.lam_A[k]
        total = lam + self.force
        limit = self.weights[k]
        top = np.where(s < 0, 0.0, limit)  # the interval of the multipliers of this side
        bottom = np.where(s > 0, 0.0, -limit)
        out = np.maximum(np.maximum(total - top, bottom - total), 0.0)
        out[w.ws[k] == FREE] = 0.0
        wrong = out > np.maximum(tol, PENALTY_ROUNDING * eps_of(w) * limit)
        if not wrong.any():
            return 0
        if single:
            wrong = np.arange(out.size) == int(np.argmax(out))
        up = total > top
        point = self._lo == self._hi  # its inside is one point: cross it at once if so far out
        new = np.where(s == 0, np.where(up, 1, -1), 0)
        new = np.where((s < 0) & point & (total > limit), 1, new)
        new = np.where((s > 0) & point & (total < -limit), -1, new)
        self.sides = np.where(wrong, new, s).astype(np.int8)
        return int(np.count_nonzero(wrong))
