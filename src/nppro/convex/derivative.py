"""Derivatives of the solution with respect to the data (``Solver.derivative``, ``.gradient``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from nppro.convex._checks import change
from nppro.convex._engine_run import EngineRun
from nppro.core import sensitivity
from nppro.core.arrays import FloatArray
from nppro.core.soft import FITTED, PUSHED, SoftRows

__all__ = ["Derivative", "Gradient"]


@dataclass(frozen=True, slots=True)
class Derivative:
    """Change of the solution for a change of the data, to first order."""

    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray


@dataclass(frozen=True, slots=True)
class Gradient:
    """Gradient of a scalar ``L(x)`` with respect to the data of the problem.

    The vectors are attributes. The matrices ``H``, ``A`` and ``C`` have rank two or less and
    are formed when read.

    Attributes
    ----------
    f, lb, ub, lbA, ubA : ndarray
        ``∂L/∂f`` and so on. The bounds of inactive constraints get 0. Where a pair of bounds
        is equal, each gets half: the derivative of moving both is their sum.
    d : ndarray or None
        Least squares: ``∂L/∂d``, for the target ``d``.
    lbC, ubC : ndarray or None
        Soft least squares: ``∂L/∂lbC`` and ``∂L/∂ubC``. The rows inside their range get 0, and
        so do those whose force is at its limit.
    wC : ndarray or None
        Soft least squares: ``∂L/∂wC``, 0 for the rows whose force is below its limit.
    """

    f: FloatArray
    lb: FloatArray
    ub: FloatArray
    lbA: FloatArray
    ubA: FloatArray
    d: FloatArray | None = None
    lbC: FloatArray | None = None
    ubC: FloatArray | None = None
    wC: FloatArray | None = None
    _x: FloatArray = field(repr=False, default_factory=lambda: np.zeros(0))
    _lam_A: FloatArray = field(repr=False, default_factory=lambda: np.zeros(0))
    _row_force: FloatArray = field(repr=False, default_factory=lambda: np.zeros(0))
    _residual: FloatArray | None = field(repr=False, default=None)

    @property
    def H(self) -> FloatArray:  # noqa: N802 (the name of the data)
        """``∂L/∂H``, symmetric (``n × n``)."""
        out: FloatArray = 0.5 * (np.outer(self.f, self._x) + np.outer(self._x, self.f))
        return out

    @property
    def A(self) -> FloatArray:  # noqa: N802
        """``∂L/∂A`` (``m × n``)."""
        out: FloatArray = np.outer(self._lam_A, self.f) - np.outer(self._row_force, self._x)
        return out

    @property
    def C(self) -> FloatArray:  # noqa: N802
        """Least squares: ``∂L/∂C``."""
        if self._residual is None:
            raise AttributeError("C: not a least-squares problem")
        target = self.d if self.lbC is None or self.ubC is None else self.lbC + self.ubC
        assert target is not None
        out: FloatArray = np.outer(self._residual, self.f) - np.outer(target, self._x)
        return out


def _face_system(eng: EngineRun) -> sensitivity.FaceSystem:
    """Return the linear system of the final face of an optimal solve."""
    return sensitivity.FaceSystem(eng.H, eng.w, eng.weights.first, eng.params, eng.D, eng.E, eng.c)


def _fitted(S: SoftRows, x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the forces of the soft rows at ``x`` and how their targets follow the range.

    A fitted row has the bound it violates as its target: the second array is 1 where that is
    ``lbC``, the third where it is ``ubC``. A row that is met exactly and has equal bounds follows
    both by half. A row inside its range costs nothing: 0 everywhere. A row pushed with its largest
    force follows neither.
    """
    fitted = S.active == FITTED
    force = np.where(fitted, S.C @ x - S.target, S.target)  # (the target is 0 inside the range)
    met = fitted & (S.lo == S.hi) & (force == 0.0)
    below = fitted & (S.target == S.lo) & ((S.lo != S.hi) | (force < 0.0))
    lower = np.where(met, 0.5, below).astype(np.float64)
    return force, lower, np.where(fitted, 1.0 - lower, 0.0)


def _push(S: SoftRows) -> FloatArray:
    """Return how the forces of the rows follow their limits: ±1 where a force is at its limit."""
    out: FloatArray = np.where(S.active == PUSHED, np.sign(S.target), 0.0)
    return out


def solution_change(
    eng: EngineRun, soft: SoftRows | None, *, f: ArrayLike | None,
    lb: ArrayLike | None, ub: ArrayLike | None,
    lbA: ArrayLike | None, ubA: ArrayLike | None, H: ArrayLike | None, A: ArrayLike | None,
    d: ArrayLike | None, lbC: ArrayLike | None, ubC: ArrayLike | None, wC: ArrayLike | None,
) -> Derivative:  # fmt: skip
    """Change of the solution in ``eng`` for a change of the data (``Solver.derivative``)."""
    face_system = _face_system(eng)
    n, m = eng.n, eng.lam_A_out.size
    x, lam_A = eng.x_out.astype(np.float64), eng.lam_A_out.astype(np.float64)
    slope = np.array(change(f, "f", (n,)))
    moved_rows = np.zeros(m)
    if H is not None:
        if eng.ls is not None or soft is not None:
            raise ValueError("H is not data of a least-squares problem")
        slope += change(H, "H", (n, n)) @ x
    if d is not None:
        if eng.ls is None:
            raise ValueError("d is only data of a least-squares problem with targets")
        slope -= eng.ls[0].T @ change(d, "d", eng.ls[1].shape)
    if lbC is not None or ubC is not None or wC is not None:
        if soft is None:
            raise ValueError("lbC, ubC and wC are only data of soft least squares")
        _, lower, upper = _fitted(soft, x)
        forces = _push(soft) * change(wC, "wC", soft.cap.shape)
        forces -= lower * change(lbC, "lbC", soft.lo.shape)
        slope += soft.C.T @ (forces - upper * change(ubC, "ubC", soft.hi.shape))
    if A is not None:
        dA = change(A, "A", (m, n))
        slope += dA.T @ lam_A
        moved_rows -= dA @ x
    low, up = face_system.lower, face_system.upper
    dx = low[:n] * change(lb, "lb", (n,)) + up[:n] * change(ub, "ub", (n,))
    moved_rows += low[n:] * change(lbA, "lbA", (m,))
    moved_rows += up[n:] * change(ubA, "ubA", (m,))
    curved, carried = face_system.apply(dx, np.zeros(m))
    z, mu = face_system.solve(-slope - curved, moved_rows - carried)
    dx += z
    dlam_x = np.where(face_system.held, -slope - face_system.apply(dx, mu)[0], 0.0)
    return Derivative(dx, dlam_x, mu)


def loss_gradient(eng: EngineRun, soft: SoftRows | None, v: ArrayLike) -> Gradient:
    """Gradient of ``L(x*)`` for the solution in ``eng``; ``v = ∂L/∂x*`` (``Solver.gradient``)."""
    face_system = _face_system(eng)
    n = eng.n
    weight = change(v, "v", (n,))
    z, mu = face_system.solve(weight, np.zeros(eng.lam_A_out.size))
    moved = np.where(face_system.held, weight - face_system.apply(z, mu)[0], 0.0)
    low, up = face_system.lower, face_system.upper
    x = eng.x_out.astype(np.float64)
    d = lbC = ubC = wC = residual = None
    if eng.ls is not None:
        C, target = eng.ls
        d, residual = C @ z, C @ x - target
    elif soft is not None:
        residual, lower, upper = _fitted(soft, x)
        pull = soft.C @ z
        lbC, ubC, wC = lower * pull, upper * pull, -_push(soft) * pull
    return Gradient(
        f=0.0 - z, lb=moved * low[:n], ub=moved * up[:n], lbA=mu * low[n:], ubA=mu * up[n:],
        d=d, lbC=lbC, ubC=ubC, wC=wC, _x=x, _lam_A=eng.lam_A_out.astype(np.float64),
        _row_force=mu, _residual=residual,
    )  # fmt: skip
