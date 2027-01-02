"""Ruiz equilibration of the problem data (docs/history.md M7 item 5).

The solver works on ``x = D x̃`` with the affine rows scaled by ``E`` and the
objective by ``c``:

    H̃ = c·D H D,   f̃ = c·D f,   Ã = E A D,
    lb̃ = lb / D,   ub̃ = ub / D,   lbÃ = E lbA,   ubÃ = E ubA.

``D`` and ``E`` equilibrate the KKT matrix ``[H Aᵀ; A 0]`` (the infinity norm of
every row and column close to one, after Ruiz), ``c`` brings the cost to unit
size. All factors are powers of two, so scaling and unscaling are exact in
floating point: the scaled problem is the original one up to the choice of units,
and nothing is lost in the round trip.

At the solution, with the multipliers ``λ̃`` of the scaled problem,

    x = D x̃,   lam_x = λ̃_x / (c D),   lam_A = E λ̃_A / c.

Scaling happens once, at setup; :func:`apply_bounds` and the unscaling are used by every solve.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from nppro.core import data
from nppro.core.arrays import DType, FloatArray
from nppro.core.jit import jit, jit_entry
from nppro.core.settings import (
    RUIZ_ITERATIONS,
    RUIZ_TOL,
    SCALE_LIMIT,
)


class Scaling(NamedTuple):
    """The scaling ``H̃ = c·DHD``, ``f̃ = c·Df``, ``Ã = EAD`` (``D``, ``E`` diagonals; powers of two).

    ``x = D x̃``; the multipliers of the variables are ``λ̃_x/(cD)``, those of the rows ``E λ̃_A/c``.
    """

    D: FloatArray
    E: FloatArray
    c: float


def _readonly(a: FloatArray) -> FloatArray:
    """Return a read-only C-contiguous view of ``a`` (a copy only if ``a`` is not C-contiguous)."""
    v = np.ascontiguousarray(a).view()
    v.flags.writeable = False
    return v


@jit
def _pow2(v: float, lo: float, hi: float) -> float:
    """Nearest power of two to the positive ``v``, clipped to ``[lo, hi]`` (exact scaling)."""
    p = np.float64(2.0 ** np.round(np.log2(v)))
    return lo if p < lo else (hi if p > hi else p)


@jit_entry
def _compute(
    H: data.Matrix, A: data.Matrix, f: FloatArray, D: FloatArray, E: FloatArray, col: FloatArray,
    row: FloatArray,
) -> float:  # fmt: skip
    """Ruiz iterations on ``[H Aᵀ; A 0]`` (``H`` empty for an LP) into ``D``, ``E``; return ``c``.

    The scaled matrix is never formed: its entries are ``|H_ik| D_i D_k`` and
    ``|A_jk| E_j D_k``, recomputed in every iteration. ``H`` and ``A`` are read by rows
    (``data``: dense or compressed); ``H`` is symmetric, so its column maxima are row maxima.
    ``col`` (``n``) and ``row`` (``m``) are scratch.
    """
    n = D.shape[0]
    m = E.shape[0]
    nh = H.shape[0]
    for i in range(n):
        D[i] = 1.0
    for j in range(m):
        E[j] = 1.0
    for _ in range(RUIZ_ITERATIONS):
        for k in range(n):
            col[k] = 0.0
        # maxima as comparisons: numba's max() costs 1.7× more here
        for i in range(nh):
            di = D[i]
            for p in range(data.row_begin(H, i), data.row_end(H, i, nh)):
                k = data.row_col(H, i, p)
                a = abs(data.row_val(H, i, p)) * di * D[k]
                col[k] = a if a > col[k] else col[k]
        for j in range(m):
            ej = E[j]
            largest = 0.0
            for p in range(data.row_begin(A, j), data.row_end(A, j, n)):
                k = data.row_col(A, j, p)
                a = abs(data.row_val(A, j, p)) * ej * D[k]
                col[k] = a if a > col[k] else col[k]
                largest = a if a > largest else largest
            row[j] = largest
        done = True
        for k in range(n):
            if col[k] > 0.0 and abs(col[k] - 1.0) > RUIZ_TOL:
                done = False
        for j in range(m):
            if row[j] > 0.0 and abs(row[j] - 1.0) > RUIZ_TOL:
                done = False
        if done:
            break
        for k in range(n):
            if col[k] > 0.0:
                D[k] /= np.sqrt(col[k])
        for j in range(m):
            if row[j] > 0.0:
                E[j] /= np.sqrt(row[j])
    lo, hi = 1.0 / SCALE_LIMIT, SCALE_LIMIT
    for k in range(n):
        D[k] = _pow2(D[k], lo, hi)
    for j in range(m):
        E[j] = _pow2(E[j], lo, hi)
    # cost: the larger of the mean column norm of D H D and ‖D f‖∞ becomes about one
    size = 0.0
    for k in range(n):
        size = max(size, abs(f[k]) * D[k])
    if nh > 0:
        mean = 0.0
        for k in range(nh):
            c = 0.0
            for p in range(data.row_begin(H, k), data.row_end(H, k, nh)):  # column k = row k
                i = data.row_col(H, k, p)
                c = max(c, abs(data.row_val(H, k, p)) * D[i] * D[k])
            mean += c
        size = max(size, mean / nh)
    if size == 0.0:
        return 1.0
    root = np.sqrt(SCALE_LIMIT)  # c stays within the square root of the range of D and E
    return _pow2(1.0 / size, 1.0 / root, root)


def compute(H: data.Matrix | None, A: data.Matrix, f: FloatArray) -> Scaling:
    """Return the scaling (float64) for the data ``H`` (``None`` for an LP), ``A`` and ``f``.

    Ruiz iterations on ``[H Aᵀ; A 0]``: each one divides every row and column by
    the square root of its infinity norm. Empty rows and columns keep the factor 1.
    ``H`` and ``A`` are arrays or ``data.Csr`` (the solver's storage).
    """
    D = np.ones(f.shape[0])
    E = np.ones(A.shape[0])
    # one array type for every call (the data of a Problem are read-only views), so that
    # numba compiles _compute once per dtype and storage
    dt = f.dtype
    h = np.zeros((0, 0), dtype=dt) if H is None else H
    h, A = (_readonly(a) if isinstance(a, np.ndarray) else a for a in (h, A))
    c = _compute(h, A, _readonly(f), D, E, np.zeros(D.size), np.zeros(E.size))
    return Scaling(D, E, float(c))


def identity(n: int, m: int) -> Scaling:
    """Return the scaling that changes nothing."""
    return Scaling(np.ones(n), np.ones(m), 1.0)


def astype(s: Scaling, dtype: DType) -> Scaling:
    """Return ``s`` with ``D`` and ``E`` in the precision of the solver (exact: powers of two)."""
    return Scaling(s.D.astype(dtype), s.E.astype(dtype), s.c)


@jit_entry
def apply_bounds(
    D: FloatArray,
    E: FloatArray,
    lb: FloatArray,
    ub: FloatArray,
    lbA: FloatArray,
    ubA: FloatArray,
) -> None:
    """Scale bounds in place: ``lb /= D``, ``ub /= D``, ``lbA *= E``, ``ubA *= E``."""
    for i in range(D.shape[0]):
        lb[i] /= D[i]
        ub[i] /= D[i]
    for j in range(E.shape[0]):
        lbA[j] *= E[j]
        ubA[j] *= E[j]


@jit
def unscale(
    D: FloatArray,
    E: FloatArray,
    c: float,
    x: FloatArray,
    lam_x: FloatArray,
    lam_A: FloatArray,
    out_x: FloatArray,
    out_lam_x: FloatArray,
    out_lam_A: FloatArray,
) -> None:
    """Primal and dual solution of the original problem from those of the scaled one."""
    for i in range(D.shape[0]):
        out_x[i] = D[i] * x[i]
        out_lam_x[i] = lam_x[i] / (c * D[i])
    for j in range(E.shape[0]):
        out_lam_A[j] = E[j] * lam_A[j] / c


@jit
def unscale_certificate(
    D: FloatArray, E: FloatArray, c: float, ray: bool, cert: FloatArray, out: FloatArray
) -> None:
    """Certificate in the unified index ``[n' | m]`` of the scaled problem → ``[n | m]``.

    A ray ``(d̃, Ã d̃)`` becomes ``(D d̃, Ã d̃ / E)``; a dual vector (Farkas, the
    implicit-equality certificate) scales like the multipliers.
    """
    n = D.shape[0]
    for i in range(n):
        out[i] = D[i] * cert[i] if ray else cert[i] / (c * D[i])
    for j in range(E.shape[0]):
        v = cert[n + 1 + j]
        out[n + j] = v / E[j] if ray else E[j] * v / c
