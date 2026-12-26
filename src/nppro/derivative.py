"""Derivatives of the solution with respect to the data (``Solver.derivative``, ``.gradient``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from nppro._engine_run import EngineRun
from nppro._typing import FloatArray
from nppro.core import sensitivity
from nppro.sparse import finite_array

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
    """

    f: FloatArray
    lb: FloatArray
    ub: FloatArray
    lbA: FloatArray
    ubA: FloatArray
    d: FloatArray | None = None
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
        if self.d is None or self._residual is None:
            raise AttributeError("C: not a least-squares problem")
        out: FloatArray = np.outer(self._residual, self.f) - np.outer(self.d, self._x)
        return out


def _face_system(eng: EngineRun) -> sensitivity.FaceSystem:
    """Return the linear system of the final face of an optimal solve."""
    return sensitivity.FaceSystem(eng.H, eng.w, eng.weights.first, eng.params, eng.D, eng.E, eng.c)


def solution_change(
    eng: EngineRun, *, f: ArrayLike | None, lb: ArrayLike | None, ub: ArrayLike | None,
    lbA: ArrayLike | None, ubA: ArrayLike | None, H: ArrayLike | None, A: ArrayLike | None,
    d: ArrayLike | None,
) -> Derivative:  # fmt: skip
    """Change of the solution in ``eng`` for a change of the data (``Solver.derivative``)."""
    face_system = _face_system(eng)
    n, m = eng.n, eng.lam_A_out.size
    x, lam_A = eng.x_out.astype(np.float64), eng.lam_A_out.astype(np.float64)
    slope = np.array(finite_array("f", f, (n,)))
    moved_rows = np.zeros(m)
    if H is not None:
        if eng.ls is not None:
            raise ValueError("H is not data of a least-squares problem")
        slope += finite_array("H", H, (n, n)) @ x
    if d is not None:
        if eng.ls is None:
            raise ValueError("d is only data of a least-squares problem")
        slope -= eng.ls[0].T @ finite_array("d", d, eng.ls[1].shape)
    if A is not None:
        dA = finite_array("A", A, (m, n))
        slope += dA.T @ lam_A
        moved_rows -= dA @ x
    low, up = face_system.lower, face_system.upper
    dx = low[:n] * finite_array("lb", lb, (n,)) + up[:n] * finite_array("ub", ub, (n,))
    moved_rows += low[n:] * finite_array("lbA", lbA, (m,))
    moved_rows += up[n:] * finite_array("ubA", ubA, (m,))
    curved, carried = face_system.apply(dx, np.zeros(m))
    z, mu = face_system.solve(-slope - curved, moved_rows - carried)
    dx += z
    dlam_x = np.where(face_system.held, -slope - face_system.apply(dx, mu)[0], 0.0)
    return Derivative(dx, dlam_x, mu)


def loss_gradient(eng: EngineRun, v: ArrayLike) -> Gradient:
    """Gradient of ``L(x*)`` for the solution in ``eng``; ``v = ∂L/∂x*`` (``Solver.gradient``)."""
    face_system = _face_system(eng)
    n = eng.n
    weight = finite_array("v", v, (n,))
    z, mu = face_system.solve(weight, np.zeros(eng.lam_A_out.size))
    moved = np.where(face_system.held, weight - face_system.apply(z, mu)[0], 0.0)
    low, up = face_system.lower, face_system.upper
    x = eng.x_out.astype(np.float64)
    d = residual = None
    if eng.ls is not None:
        C, target = eng.ls
        d, residual = C @ z, C @ x - target
    return Gradient(
        f=0.0 - z, lb=moved * low[:n], ub=moved * up[:n], lbA=mu * low[n:], ubA=mu * up[n:],
        d=d, _x=x, _lam_A=eng.lam_A_out.astype(np.float64), _row_force=mu,
        _residual=residual,
    )  # fmt: skip
