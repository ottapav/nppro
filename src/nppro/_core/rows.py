"""The row factor of least squares: ``[C | d]`` as ``UᵀDU``, rows rotated in and out.

``W`` holds ``n + 1`` rows of the dyadic QR of the rows ``[C̃ | d̃]`` (``n`` variables, one
target): ``D`` on the diagonal, the unit upper triangle ``U`` above it and the rotated target
``e`` in the last column, so ``½‖C̃x − d̃‖² = ½‖D^½(Ux − e)‖² + ½ rss`` with the residual sum of
squares ``rss`` as the last pivot. The rows themselves are not kept: a row costs ``O(n²)`` to
enter (:func:`kernels.dyadic_add_row`) or to leave (:func:`kernels.dyadic_remove_row`), and
forgetting scales ``D``. Many rows at once are reduced as a tree
(:func:`rotate_in_tree`), so that the rounding error does not grow with their number.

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
from nppro._core.settings import FIT_LEAF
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
def merge(W: FloatArray, S: FloatArray, v: FloatArray) -> None:
    """Rotate the rows of the triangle ``S``, with their weights, into ``W``."""
    n1 = W.shape[0]
    for i in range(n1):
        g = S[i, i]
        if g == 0.0:
            continue
        for j in range(n1):
            v[j] = S[i, j] if j > i else 0.0
        v[i] = 1.0
        kernels.dyadic_add_row(W, n1, v, g)


@jit
def rotate_in_tree(
    W: FloatArray, C: FloatArray, d: FloatArray, rows: IndexArray, scale: FloatArray, s: float,
    v: FloatArray, leaf: int, stack: FloatArray, level: IndexArray,
) -> None:  # fmt: skip
    """:func:`rotate_in` as a binary tree: triangles of ``leaf`` rows, merged in pairs.

    A row at a time, every entry of ``W`` is the end of a chain of as many rotations as there
    are rows, and its error grows with the length of the chain (about ``0.3·√rows`` eps). Here
    the chain is one leaf and one merge per level: the pairwise summation of triangles, with the
    same rotation. ``stack`` holds the triangles that wait for a partner, ``level`` how many
    leaves (``2^level``) each stands for, falling along the stack as the digits of a binary counter.
    """
    top = 0
    for begin in range(0, rows.shape[0], leaf):
        T = stack[top]
        for i in range(T.shape[0]):
            for j in range(T.shape[1]):
                T[i, j] = 0.0
        rotate_in(T, C, d, rows[begin : begin + leaf], scale, s, v)
        level[top] = 0
        top += 1
        while top > 1 and level[top - 2] == level[top - 1]:
            merge(stack[top - 2], stack[top - 1], v)
            level[top - 2] += 1
            top -= 1
    while top > 1:  # the odd ones out, the smallest first
        merge(stack[top - 2], stack[top - 1], v)
        top -= 1
    merge(W, stack[0], v)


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
        rest = W[n, n] - q[n] * q[n] / alpha2
        W[n, n] = rest if rest > 0.0 else 0.0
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
        """Rotate rows of ``[C | d]`` in (default: all).

        More than ``FIT_LEAF·(n + 1)`` rows go in as a tree (:func:`rotate_in_tree`).
        """
        C, rows = readonly_rows(C), np.arange(C.shape[0]) if rows is None else rows
        n1 = self.W.shape[0]
        leaf = FIT_LEAF * n1
        if rows.size <= leaf:
            rotate_in(self.W, C, d, rows, self.scale, self.s, self._v)
            return
        depth = (-(-rows.size // leaf)).bit_length() + 1  # triangles that can wait at once
        rotate_in_tree(
            self.W, C, d, rows, self.scale, self.s, self._v, leaf,
            np.empty((depth, n1, n1)), np.empty(depth, dtype=np.int64),
        )  # fmt: skip

    def remove(self, C: FloatArray, d: FloatArray, rows: IndexArray | None = None) -> bool:
        """Take rows out. ``False``: the factor broke down on the way and must be rebuilt."""
        C, rows = readonly_rows(C), np.arange(C.shape[0]) if rows is None else rows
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
