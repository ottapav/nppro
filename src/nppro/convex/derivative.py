"""Derivatives of the solution with respect to the data (``Solver.derivative``, ``.gradient``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nppro.core.arrays import FloatArray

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
