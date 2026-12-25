"""Products and sums carried in pairs of numbers: the residuals of a solution.

A residual of a good solution is a small difference of large terms. In working precision its
computed value has an error of ``eps`` times the size of the terms, which for a large objective
is above the tolerance: the value, and a status that rests on it, would be rounding noise. Here
every sum is a pair ``(hi, lo)`` of a rounded sum and the sum of its rounding errors, which
:func:`two_sum` and :func:`two_product` give exactly (Dekker 1971; Knuth). ``hi + lo`` is as
accurate as a sum in twice the working precision, rounded once (Ogita, Rump and Oishi 2005):

``|computed − exact| ≤ eps·|exact| + γ_k²·Σ|terms|``.

Only additions and multiplications in the precision of the data: no extended type and no fused
operation, so every platform and a C++ port give the same bits (it must not be compiled with
reassociation or contraction, ``-ffast-math``). The products are exact unless they over- or
underflow (entries above about ``1e300``; float32: ``1e34``).

**The duality gap.** With the stationarity residual ``r = Hx + f + λ_x + Aᵀλ_A``,

``xᵀ(Hx + f) + Σ b·λ = xᵀr − Σ λ_x·(x − b) − Σ λ_A·(Ax − b)``.

The left side, the definition, cancels terms of the size of the objective. On the right every
term is small at a solution, so with accurate ``r`` and ``Ax − b`` a plain sum is enough.
"""

from __future__ import annotations

from nppro._core import data
from nppro._core._jit import jit, jit_inline
from nppro._core.data import Index, Matrix
from nppro._typing import FloatArray

LANES: int = 16  # partial sums of a dot product, for the vector units
SPLIT64 = 2**27 + 1  # Veltkamp's constant 2^⌈p/2⌉ + 1 for p = 53 bits
SPLIT32 = 2**12 + 1  # and for p = 24


@jit_inline
def splitter(a: FloatArray) -> float:
    """Return the constant of :func:`two_product` in the dtype of ``a``."""
    return a.dtype.type(SPLIT32 if a.itemsize == 4 else SPLIT64)  # type: ignore[return-value]


@jit_inline
def two_sum(a: float, b: float) -> tuple[float, float]:
    """``(s, e)`` with ``s = fl(a + b)`` and ``s + e = a + b`` exactly."""
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


@jit_inline
def two_product(a: float, b: float, split: float) -> tuple[float, float]:
    """``(p, e)`` with ``p = fl(a·b)`` and ``p + e = a·b`` exactly (``split``: the splitter)."""
    p = a * b
    t = split * a
    ah = t - (t - a)
    al = a - ah
    t = split * b
    bh = t - (t - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@jit
def add(v: FloatArray, count: int, hi: FloatArray, lo: FloatArray) -> None:
    """``hi + lo += v`` for the first ``count`` entries."""
    for i in range(count):
        s, e = two_sum(hi[i], v[i])
        hi[i] = s
        lo[i] += e


@jit
def add_scaled(v: FloatArray, b: float, count: int, hi: FloatArray, lo: FloatArray) -> None:
    """``hi + lo += b·v`` for the first ``count`` entries."""
    split = splitter(hi)
    for i in range(count):
        p, e = two_product(v[i], b, split)
        s, c = two_sum(hi[i], p)
        hi[i] = s
        lo[i] += c + e


@jit
def mul_t_add(M: Matrix, y: FloatArray, ncols: int, hi: FloatArray, lo: FloatArray) -> None:
    """``hi[i] + lo[i] += Σ_j M[j, i] y[j]`` for ``i < ncols``, rows with ``y[j] = 0`` skipped."""
    split = splitter(hi)
    for j in range(M.shape[0]):
        b = y[j]
        if b == 0.0:
            continue
        for p in range(data.row_begin(M, j), data.row_end(M, j, ncols)):
            i = data.row_col(M, j, p)
            v, e = two_product(data.row_val(M, j, p), b, split)
            s, c = two_sum(hi[i], v)
            hi[i] = s
            lo[i] += c + e


@jit
def row_dot(
    M: Matrix, j: Index, x: FloatArray, ncols: int, hi: FloatArray, lo: FloatArray
) -> tuple[float, float]:
    """``Σ_{i<ncols} M[j, i] x[i]`` as a pair with ``|lo| ≤ eps·|hi|``.

    ``(hi − b) + lo`` is then the accurate difference to a number ``b``: near ``b`` the
    subtraction is exact (Sterbenz). ``hi``, ``lo`` are scratch (``LANES`` entries each).
    """
    split = splitter(x)
    for t in range(LANES):
        hi[t] = 0.0
        lo[t] = 0.0
    begin = data.row_begin(M, j)
    end = data.row_end(M, j, ncols)
    whole = (end - begin) // LANES
    for block in range(whole):
        at = begin + block * LANES
        for t in range(LANES):
            v, e = two_product(data.row_val(M, j, at + t), x[data.row_col(M, j, at + t)], split)
            s, c = two_sum(hi[t], v)
            hi[t] = s
            lo[t] += c + e
    at = begin + whole * LANES
    for t in range(end - at):
        v, e = two_product(data.row_val(M, j, at + t), x[data.row_col(M, j, at + t)], split)
        s, c = two_sum(hi[t], v)
        hi[t] = s
        lo[t] += c + e
    total = hi[0]
    rest = lo[0]
    for t in range(1, LANES):
        s, c = two_sum(total, hi[t])
        total = s
        rest += c + lo[t]
    return two_sum(total, rest)


@jit
def mul(
    M: Matrix, x: FloatArray, ncols: int, out: FloatArray, low: FloatArray,
    hi: FloatArray, lo: FloatArray,
) -> None:  # fmt: skip
    """``out + low = M x`` by :func:`row_dot` (``hi``, ``lo``: its scratch)."""
    for j in range(M.shape[0]):
        out[j], low[j] = row_dot(M, j, x, ncols, hi, lo)
