"""Reference of the projected path search for a QP with affine rows (NumPy, ROADMAP D4 and §4.3).

The search of the thesis (Alg. 3/4) along the Euclidean-projected path ``P(x + αd)`` for a face with
free variables ``F`` and active rows ``T``:

* The path starts with the Newton direction ``d0`` of the face (``Ā d0 = 0``). The first segment
  has length 1; later segments end at the interior minimizer ``-slope/curvature``.
* A **variable** that reaches a bound is frozen; an **inactive row** that reaches a bound joins
  ``T``. The direction is then the Euclidean projection of ``d0`` onto ``null([Ā; E_frozen])``.
* The search stops at the first local minimizer: an interior minimizer, a non-negative slope
  after an event, or a vanished direction.

Everything is computed anew at every segment. ``core/path.py`` updates it instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]

INF = float("inf")


@dataclass(frozen=True)
class PathData:
    """One path search.

    Attributes
    ----------
    Ht
        Metric ``H + ρI`` of the face (n×n).
    g0, x0
        Gradient and point at the start of the path.
    lb, ub, A, la, ua
        Bounds of the variables and the rows ``la ≤ A x ≤ ua`` (m rows).
    free, rows
        Indices of the free variables ``F`` and of the active rows ``T`` of the face.
    d0
        Newton direction of the face: supported on ``free`` with ``A[rows] d0 = 0``.
    """

    Ht: FloatArray
    g0: FloatArray
    x0: FloatArray
    lb: FloatArray
    ub: FloatArray
    A: FloatArray
    la: FloatArray
    ua: FloatArray
    free: IntArray
    rows: IntArray
    d0: FloatArray


@dataclass(frozen=True)
class PathResult:
    """Where a path ends, and the bounds it met: ``(index, -1 lower / +1 upper)``."""

    x: FloatArray
    fixed: list[tuple[int, int]]  # variables
    hit_rows: list[tuple[int, int]]


def _step_to_bound(
    at: FloatArray, rate: FloatArray, lo: FloatArray, hi: FloatArray, least: float
) -> FloatArray:
    """Step at which each entry moving at ``rate`` meets a bound; ``inf`` if it does not move."""
    step = np.full(at.size, INF)
    down, up = rate < -least, rate > least
    step[down] = (lo[down] - at[down]) / rate[down]
    step[up] = (hi[up] - at[up]) / rate[up]
    out: FloatArray = np.maximum(step, 0.0)
    return out


def dense_path(data: PathData) -> PathResult:
    """Follow the path to its first minimizer."""
    S, T = data.free.copy(), data.rows.copy()  # the variables that move, the active rows
    x = data.x0.copy()
    fixed: list[tuple[int, int]] = []
    hit_rows: list[tuple[int, int]] = []
    least = 1e-13 * (1.0 + float(np.abs(data.d0).max(initial=0.0)))
    # a projected direction of the size of rounding has vanished: core/path.py cannot tell its
    # updated norm from rounding, and both must stop at the same place
    vanished = 16.0 * np.finfo(np.float64).eps * float(data.d0 @ data.d0)
    first = True
    while S.size:
        C = data.A[np.ix_(T, S)]
        d = data.d0[S].copy()
        if T.size:
            d -= C.T @ np.linalg.lstsq(C @ C.T, C @ d, rcond=None)[0]
        gradient = data.g0 + data.Ht @ (x - data.x0)
        slope, curvature = float(gradient[S] @ d), float(d @ data.Ht[np.ix_(S, S)] @ d)
        if d @ d <= vanished or slope >= 0.0:
            break
        minimizer = 1.0 if first else (-slope / curvature if curvature > 0.0 else INF)
        first = False
        y, rate = data.A @ x, data.A[:, S] @ d
        inactive = np.setdiff1d(np.arange(y.size), T)
        to_var = _step_to_bound(x[S], d, data.lb[S], data.ub[S], least)
        to_row = _step_to_bound(
            y[inactive], rate[inactive], data.la[inactive], data.ua[inactive], least
        )
        step = min(minimizer, to_var.min(initial=INF), to_row.min(initial=INF))
        assert np.isfinite(step), "no breakpoint and no curvature"
        x[S] += step * d
        if minimizer <= step:
            break
        if to_var.min(initial=INF) <= to_row.min(initial=INF):
            k = int(np.argmin(to_var))
            i, up = int(S[k]), d[k] > 0
            x[i] = data.ub[i] if up else data.lb[i]
            fixed.append((i, 1 if up else -1))
            S = np.delete(S, k)
        else:
            j = int(inactive[np.argmin(to_row)])
            hit_rows.append((j, 1 if rate[j] > 0 else -1))
            T = np.append(T, j)
    return PathResult(x, fixed, hit_rows)
