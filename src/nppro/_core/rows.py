"""The row factor of least squares: ``[C | d]`` as ``UᵀDU``, rows rotated in and out.

``W`` holds ``n + 1`` rows of the dyadic QR of the rows ``[C̃ | d̃]`` (``n`` variables, one
target): ``D`` on the diagonal, the unit upper triangle ``U`` above it and the rotated target
``e`` in the last column, so ``½‖C̃x − d̃‖² = ½‖D^½(Ux − e)‖² + ½ rss`` with the residual sum of
squares ``rss`` as the last pivot. The rows themselves are not kept: a row costs ``O(n²)`` to
enter (:func:`kernels.dyadic_add_rows`) or to leave (:func:`kernels.dyadic_remove_row`), and
forgetting scales ``D``. Many rows at once are reduced as a tree
(:func:`rotate_in_tree`), so that the rounding error does not grow with their number.

Every least-squares fit of the package goes through it: the QR of a tall ``C`` at setup
(:mod:`nppro._core.setup`), recursive least squares (``Solver.add_rows``) and the rows of soft
least squares that enter and leave the fit (:mod:`nppro._core.soft`). It is held in float64;
:func:`metric.load_triangle` makes it the metric of the solver.

``C̃ = s·C·diag(D)`` and ``d̃ = s·d``: the rows are given in the units of the problem and
scaled as they are read, without a copy.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from nppro._core import kernels
from nppro._core._jit import jit
from nppro._core.settings import FIT_BLOCK, FIT_LEAF
from nppro._typing import FloatArray

# A row may leave the factor if α² > √ε: the rounding of the update is amplified by 1/α², so at
# least half of the digits are kept. Otherwise the caller builds the factor again.
MIN_ALPHA2 = math.sqrt(np.finfo(np.float64).eps)

IndexArray = NDArray[np.int64]


class RowFactor(NamedTuple):
    """The factor ``W`` of the rows ``s·[C·diag(scale) | d]`` that are in it (:meth:`allocate`)."""

    W: FloatArray  # (n+1, n+1), float64 whatever the solver works in
    scale: FloatArray  # (n,)
    s: float
    block: FloatArray  # (FIT_BLOCK, n+1) scratch: rows on their way in or out
    weights: FloatArray  # (FIT_BLOCK,) scratch: their weights
    q: FloatArray  # (n+1,) scratch
    sig: FloatArray  # (n,) scratch

    @classmethod
    def allocate(cls, scale: FloatArray, s: float) -> Self:
        """Return the factor of no row."""
        n1 = scale.size + 1
        return cls(
            np.zeros((n1, n1)), np.array(scale, dtype=np.float64), float(s),
            np.zeros((FIT_BLOCK, n1)), np.zeros(FIT_BLOCK), np.zeros(n1), np.zeros(n1 - 1),
        )  # fmt: skip

    def copy(self) -> RowFactor:
        """Return an independent copy."""
        return RowFactor.allocate(self.scale, self.s)._replace(W=self.W.copy())

    @property
    def nbytes(self) -> int:
        """Bytes held."""
        return sum(int(a.nbytes) for a in self if isinstance(a, np.ndarray))


class Tree(NamedTuple):
    """Scratch of :func:`rotate_in_tree` for a known number of rows (:meth:`allocate`)."""

    stack: FloatArray  # triangles that wait for a partner
    level: IndexArray  # how many leaves (2^level) each stands for

    @classmethod
    def allocate(cls, rows: int, n: int) -> Self:
        """Return what ``rows`` rows of ``n`` variables need: nothing, if they are few."""
        leaves = -(-rows // (FIT_LEAF * (n + 1)))
        depth = leaves.bit_length() + 1 if leaves > 1 else 0  # triangles that can wait at once
        return cls(np.empty((depth, n + 1, n + 1)), np.empty(depth, dtype=np.int64))


@jit
def rotate_in(
    W: FloatArray, C: FloatArray, d: FloatArray, rows: IndexArray, scale: FloatArray, s: float,
    V: FloatArray, g: FloatArray,
) -> None:  # fmt: skip
    """Rotate the rows ``s·[C[i]·scale | d[i]]`` into ``W``; ``V`` and ``g`` are a scratch block."""
    n = C.shape[1]
    for begin in range(0, rows.shape[0], V.shape[0]):
        count = min(V.shape[0], rows.shape[0] - begin)
        for q in range(count):
            i = rows[begin + q]
            v = V[q]
            for j in range(n):
                v[j] = s * C[i, j] * scale[j]
            v[n] = s * d[i]
            g[q] = 1.0
        kernels.dyadic_add_rows(W, n + 1, V, g, count, n + 1, kernels.FULL_ROWS)


@jit
def merge(W: FloatArray, S: FloatArray, V: FloatArray, g: FloatArray) -> None:
    """Rotate the rows of the triangle ``S``, with their weights, into ``W``."""
    n1 = W.shape[0]
    for begin in range(0, n1, V.shape[0]):
        count = min(V.shape[0], n1 - begin)
        for q in range(count):
            i = begin + q
            v = V[q]
            for j in range(n1):
                v[j] = S[i, j] if j > i else 0.0
            v[i] = 1.0
            g[q] = S[i, i]
        kernels.dyadic_add_rows(W, n1, V, g, count, n1, begin)


@jit
def rotate_in_tree(
    W: FloatArray, C: FloatArray, d: FloatArray, rows: IndexArray, scale: FloatArray, s: float,
    V: FloatArray, g: FloatArray, leaf: int, stack: FloatArray, level: IndexArray,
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
        rotate_in(T, C, d, rows[begin : begin + leaf], scale, s, V, g)
        level[top] = 0
        top += 1
        while top > 1 and level[top - 2] == level[top - 1]:
            merge(stack[top - 2], stack[top - 1], V, g)
            level[top - 2] += 1
            top -= 1
    while top > 1:  # the odd ones out, the smallest first
        merge(stack[top - 2], stack[top - 1], V, g)
        top -= 1
    merge(W, stack[0], V, g)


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


@jit
def clear(R: RowFactor) -> None:
    """Forget all rows."""
    for i in range(R.W.shape[0]):
        for j in range(R.W.shape[1]):
            R.W[i, j] = 0.0


@jit
def forget(R: RowFactor, factor: float) -> None:
    """Multiply the weight of every row by ``factor``."""
    for i in range(R.W.shape[0]):
        R.W[i, i] *= factor


@jit
def add(R: RowFactor, C: FloatArray, d: FloatArray, rows: IndexArray, tree: Tree) -> None:
    """Rotate the ``rows`` of ``[C | d]`` in.

    More than ``FIT_LEAF·(n + 1)`` rows go in as a tree (:func:`rotate_in_tree`), for which
    ``tree`` must have been allocated.
    """
    leaf = FIT_LEAF * R.W.shape[0]
    if rows.shape[0] <= leaf:
        rotate_in(R.W, C, d, rows, R.scale, R.s, R.block, R.weights)
    else:
        rotate_in_tree(
            R.W, C, d, rows, R.scale, R.s, R.block, R.weights, leaf, tree.stack, tree.level
        )


@jit
def remove(R: RowFactor, C: FloatArray, d: FloatArray, rows: IndexArray) -> bool:
    """Take ``rows`` out. ``False``: the factor broke down on the way and must be rebuilt."""
    return rotate_out(R.W, C, d, rows, R.scale, R.s, R.block[0], R.q, R.sig, MIN_ALPHA2)


def readonly_rows(C: FloatArray) -> FloatArray:
    """``C`` as the read-only, C-contiguous float64 array the kernels are compiled for."""
    out: FloatArray = np.ascontiguousarray(C, dtype=np.float64).view()
    out.flags.writeable = False
    return out
