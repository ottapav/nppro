"""The row factor of least squares: ``[C | d]`` as ``UᵀDU``, rows rotated in and out.

``W`` holds ``n + 1`` rows of the dyadic QR of the rows ``[C̃ | d̃]`` (``n`` variables, one
target): ``D`` on the diagonal, the unit upper triangle ``U`` above it and the rotated target
``e`` in the last column, so ``½‖C̃x − d̃‖² = ½‖D^½(Ux − e)‖² + ½ rss`` with the residual sum of
squares ``rss`` as the last pivot. The rows themselves are not kept: a row costs ``O(n²)`` to
enter (:func:`kernels.dyadic_add_row`) or to leave (:func:`kernels.dyadic_remove_row`), and
forgetting scales ``D``.

Every least-squares fit of the package goes through it: the QR of a tall ``C`` at setup
(:mod:`nppro._core.setup`), recursive least squares (``Solver.add_rows``) and the rows of soft
least squares that enter and leave the fit (:mod:`nppro._core.soft`). It is held in float64;
:meth:`RowFactor.arrays` are the ``U, D, e`` that the solver's metric reads.

``C̃ = s·C·diag(D)`` and ``d̃ = s·d``: the rows are given in the units of the problem and
scaled as they are read, without a copy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nppro._core import kernels
from nppro._core._jit import jit
from nppro._typing import FloatArray

# A row may leave the factor if α² > √ε: the rounding of the update is amplified by 1/α², so at
# least half of the digits are kept. Otherwise the caller builds the factor again.
MIN_ALPHA2 = math.sqrt(np.finfo(np.float64).eps)

IndexArray = NDArray[np.int64]


@jit
def rotate_in(
    W: FloatArray, C: FloatArray, d: FloatArray, rows: IndexArray, scale: FloatArray, s: float,
    v: FloatArray,
) -> None:  # fmt: skip
    """Rotate the rows ``s·[C[i]·scale | d[i]]`` into ``W``."""
    n = C.shape[1]
    for i in rows:
        for j in range(n):
            v[j] = s * C[i, j] * scale[j]
        v[n] = s * d[i]
        kernels.dyadic_add_row(W, n + 1, v, 1.0)


@jit
def rotate_out(
    W: FloatArray, C: FloatArray, d: FloatArray, rows: IndexArray, scale: FloatArray, s: float,
    v: FloatArray, q: FloatArray, sig: FloatArray, tau2: float,
) -> bool:  # fmt: skip
    """Take the rows out of ``W``; ``False`` if one of them would leave it singular."""
    n = C.shape[1]
    for i in rows:
        for j in range(n):
            v[j] = s * C[i, j] * scale[j]
        v[n] = s * d[i]
        alpha2 = kernels.dyadic_remove_row(W, n, v, 1.0, q, sig, tau2)
        if not alpha2 > 0.0:
            return False
        W[n, n] = max(0.0, float(W[n, n] - q[n] * q[n] / alpha2))
    return True


def readonly_rows(C: Any) -> FloatArray:
    """``C`` as the read-only, C-contiguous float64 array the kernels are compiled for."""
    out: FloatArray = np.ascontiguousarray(C, dtype=np.float64).view()
    out.flags.writeable = False
    return out


class RowFactor:
    """The factor ``W`` of the rows ``s·[C·diag(scale) | d]`` that are in it."""

    __slots__ = ("W", "_q", "_sig", "_v", "s", "scale")

    def __init__(self, scale: FloatArray, s: float) -> None:
        n = scale.size
        self.W: FloatArray = np.zeros((n + 1, n + 1))
        self.scale: FloatArray = np.array(scale, dtype=np.float64)
        self.s = float(s)
        self._v, self._q, self._sig = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n)

    def copy(self) -> RowFactor:
        """Return an independent copy."""
        new = RowFactor(self.scale, self.s)
        new.W[:] = self.W
        return new

    @property
    def nbytes(self) -> int:
        """Bytes held."""
        return int(self.W.nbytes + self.scale.nbytes + 2 * self._v.nbytes + self._sig.nbytes)

    def clear(self) -> None:
        """Forget all rows."""
        self.W[:] = 0.0

    def forget(self, factor: float) -> None:
        """Multiply the weight of every row by ``factor``."""
        n = self.W.shape[0]
        self.W[np.arange(n), np.arange(n)] *= factor

    def add(self, C: FloatArray, d: FloatArray, rows: IndexArray | None = None) -> None:
        """Rotate rows of ``[C | d]`` in (``C`` from :func:`readonly_rows`; default: all)."""
        rows = np.arange(C.shape[0]) if rows is None else rows
        rotate_in(self.W, C, d, rows, self.scale, self.s, self._v)

    def remove(self, C: FloatArray, d: FloatArray, rows: IndexArray | None = None) -> bool:
        """Take rows out. ``False``: the factor broke down on the way and must be rebuilt."""
        rows = np.arange(C.shape[0]) if rows is None else rows
        return bool(
            rotate_out(
                self.W, C, d, rows, self.scale, self.s, self._v, self._q, self._sig, MIN_ALPHA2
            )
        )

    def arrays(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return copies of ``U``, the weights ``D`` and the rotated target ``e``."""
        n = self.scale.size
        U: FloatArray = np.triu(self.W[:n, :n], 1)
        np.fill_diagonal(U, 1.0)
        return U, np.diagonal(self.W)[:n].copy(), self.W[:n, n].copy()

    def cost(self, x: FloatArray) -> float:
        """Return ``½‖Cx − d‖²`` over the rows in the factor, in the units of the problem."""
        U, g, e = self.arrays()
        r = U @ (x / self.scale) - e
        return 0.5 * float(g @ (r * r) + self.W[-1, -1]) / self.s**2
