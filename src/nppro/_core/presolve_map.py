"""The data map and the postsolve of a presolved problem (ROADMAP §8, M6).

A presolved problem drops or merges rows of ``A`` once (structure, in
:mod:`nppro.presolve`). Everything that depends on the *data* is done here, per
solve, in compiled loops over fixed-size arrays (``O(n + m)``, no allocation):

* :func:`apply` turns the bounds of the original problem into the bounds of the
  reduced one and remembers which original constraint supplies each reduced bound
  (the *source*);
* :func:`farkas` builds the certificate when the bounds alone are infeasible;
* :func:`postsolve_dual` maps a multiplier-type vector of the reduced problem
  (multipliers, Farkas vector, implicit-equality certificate) back to the
  original constraints through the sources, :func:`postsolve_ray` a ray, and
  :func:`postsolve_ws` the working set.

Row ``j`` of the original ``A`` is one of

* ``EMPTY``: no non-zero entry; it only needs ``lbA ≤ 0 ≤ ubA``;
* ``SINGLE``: one non-zero ``a`` in column ``k = target[j]``; it is a bound on
  ``x_k`` and is merged into the box bounds;
* ``KEPT``: ``A_j = scale_j · R_r`` with ``r = target[j]`` a row of the reduced
  matrix. Parallel rows share ``r``; their scaled bounds are intersected.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from nppro._core._jit import jit
from nppro._core.workspace import DEPENDENT, FIXED, FREE, LOWER, UPPER
from nppro._typing import DType, FloatArray

INF = float("inf")

EMPTY: int = 0
KEPT: int = 1
SINGLE: int = 2

# Outcome of :func:`apply`.
OK: int = 0
INVERTED: int = 1  # lb > ub or lbA > ubA: no certificate, the data are inconsistent
BAD_EMPTY: int = 2  # an empty row whose bounds exclude zero (index: the row)
BAD_COLUMN: int = 3  # singleton rows and the box leave nothing for x_k (index: the column)
BAD_GROUP: int = 4  # parallel rows with disjoint bounds (index: the reduced row)


class PresolveMap(NamedTuple):
    """Structure of a presolved problem: what happened to each original row."""

    kind: NDArray[np.int8]  # (m,) EMPTY, KEPT or SINGLE
    target: NDArray[np.int32]  # (m,) reduced row (KEPT) or column (SINGLE)
    scale: FloatArray  # (m,) KEPT: A_j = scale·R_r; SINGLE: the coefficient a


class MapState(NamedTuple):
    """The constraint that supplies each reduced bound (set by :func:`apply`)."""

    src_lo_x: NDArray[np.int32]  # (n,) original row of the lower bound of x_k, −1: the box
    src_hi_x: NDArray[np.int32]  # (n,)
    src_lo_r: NDArray[np.int32]  # (m_red,) original row of the lower bound of reduced row r
    src_hi_r: NDArray[np.int32]  # (m_red,)

    @classmethod
    def allocate(cls, n: int, m_red: int) -> MapState:
        """Allocate the source arrays for ``n`` columns and ``m_red`` reduced rows."""
        i32 = np.int32
        return cls(
            np.full(n, -1, i32),
            np.full(n, -1, i32),
            np.full(m_red, -1, i32),
            np.full(m_red, -1, i32),
        )


def state_nbytes(n: int, m: int, m_red: int, dtype: DType) -> int:
    """Bytes a solver holds for the data map (not the shared :class:`PresolveMap`).

    The sources (:class:`MapState`), the original bounds (``2n + 2m`` floats) and the
    multipliers returned for the original problem (``n + m`` floats).
    """
    return 4 * (2 * n + 2 * m_red) + int(np.dtype(dtype).itemsize) * (3 * n + 3 * m)


def map_nbytes(m: int, dtype: DType) -> int:
    """Bytes of a :class:`PresolveMap` for ``m`` original rows."""
    return m + 4 * m + int(np.dtype(dtype).itemsize) * m


# ------------------------------------------------------------------------ data map
@jit
def apply(
    pm: PresolveMap,
    ms: MapState,
    lb: FloatArray,
    ub: FloatArray,
    lbA: FloatArray,
    ubA: FloatArray,
    out_lb: FloatArray,
    out_ub: FloatArray,
    out_lbA: FloatArray,
    out_ubA: FloatArray,
    tol: float,
) -> tuple[int, int]:
    """Map original bounds to reduced ones. Returns ``(outcome, index)``.

    ``out_lb/out_ub`` receive the box bounds merged with the singleton rows, and
    ``out_lbA/out_ubA`` the bounds of the reduced rows (intersection of the scaled
    bounds of their members). A bound pair that crosses by no more than
    ``tol·max(1, |bound|)`` becomes an equality at its midpoint.
    """
    n = lb.shape[0]
    m = lbA.shape[0]
    mr = out_lbA.shape[0]
    for k in range(n):
        if lb[k] > ub[k]:
            return INVERTED, k
        out_lb[k] = lb[k]
        out_ub[k] = ub[k]
        ms.src_lo_x[k] = -1
        ms.src_hi_x[k] = -1
    for r in range(mr):
        out_lbA[r] = -INF
        out_ubA[r] = INF
        ms.src_lo_r[r] = -1
        ms.src_hi_r[r] = -1
    for j in range(m):
        if lbA[j] > ubA[j]:
            return INVERTED, j
        kind = pm.kind[j]
        if kind == EMPTY:
            if lbA[j] > tol * max(1.0, abs(lbA[j])) or ubA[j] < -tol * max(1.0, abs(ubA[j])):
                return BAD_EMPTY, j
            continue
        s = pm.scale[j]
        if s > 0.0:
            lo = lbA[j] / s
            hi = ubA[j] / s
        else:
            lo = ubA[j] / s
            hi = lbA[j] / s
        t = pm.target[j]
        if kind == SINGLE:
            if lo > out_lb[t]:
                out_lb[t] = lo
                ms.src_lo_x[t] = j
            if hi < out_ub[t]:
                out_ub[t] = hi
                ms.src_hi_x[t] = j
        else:
            if lo > out_lbA[t]:
                out_lbA[t] = lo
                ms.src_lo_r[t] = j
            if hi < out_ubA[t]:
                out_ubA[t] = hi
                ms.src_hi_r[t] = j
    for k in range(n):
        if out_lb[k] > out_ub[k]:
            if out_lb[k] - out_ub[k] > tol * max(1.0, abs(out_lb[k]), abs(out_ub[k])):
                return BAD_COLUMN, k
            mid = 0.5 * (out_lb[k] + out_ub[k])
            out_lb[k] = mid
            out_ub[k] = mid
    for r in range(mr):
        if out_lbA[r] > out_ubA[r]:
            if out_lbA[r] - out_ubA[r] > tol * max(1.0, abs(out_lbA[r]), abs(out_ubA[r])):
                return BAD_GROUP, r
            mid = 0.5 * (out_lbA[r] + out_ubA[r])
            out_lbA[r] = mid
            out_ubA[r] = mid
    return OK, 0


@jit
def farkas(
    pm: PresolveMap,
    ms: MapState,
    lbA: FloatArray,
    outcome: int,
    index: int,
    n: int,
    cert: FloatArray,
) -> bool:
    """Write the Farkas vector of an infeasible data map into ``cert`` (length ``n + m``).

    ``σ = U − L < 0`` where ``U`` and ``L`` are the conflicting upper and lower bounds, each
    carried by one constraint; the vector has at most two non-zeros. Returns False
    (and a zero vector) for ``INVERTED``, which needs none.
    """
    for i in range(cert.shape[0]):
        cert[i] = 0.0
    if outcome == BAD_EMPTY:
        cert[n + index] = -1.0 if lbA[index] > 0.0 else 1.0
        return True
    if outcome == BAD_COLUMN:
        lo = ms.src_lo_x[index]
        hi = ms.src_hi_x[index]
        if lo < 0:
            cert[index] += -1.0
        else:
            cert[n + lo] += -1.0 / pm.scale[lo]
        if hi < 0:
            cert[index] += 1.0
        else:
            cert[n + hi] += 1.0 / pm.scale[hi]
        return True
    if outcome == BAD_GROUP:
        lo = ms.src_lo_r[index]
        hi = ms.src_hi_r[index]
        cert[n + lo] += -1.0 / pm.scale[lo]
        cert[n + hi] += 1.0 / pm.scale[hi]
        return True
    return False


# ----------------------------------------------------------------------- postsolve
@jit
def postsolve_dual(
    pm: PresolveMap,
    ms: MapState,
    vx: FloatArray,
    vy: FloatArray,
    out_x: FloatArray,
    out_y: FloatArray,
) -> None:
    """Map a multiplier-type vector ``(vx, vy)`` of the reduced problem to the original one.

    A multiplier on a reduced bound goes to the constraint that supplies the bound, divided by
    the scale. Stationarity, the signs and complementarity of the multipliers, and the support
    function of a Farkas or reducing certificate are preserved.
    ``vx`` has length ``n``, ``vy`` the number of reduced rows.
    """
    n = out_x.shape[0]
    m = out_y.shape[0]
    for j in range(m):
        out_y[j] = 0.0
    for k in range(n):
        v = vx[k]
        out_x[k] = v
        if v == 0.0:
            continue
        s = ms.src_hi_x[k] if v > 0.0 else ms.src_lo_x[k]
        if s >= 0:
            out_x[k] = 0.0
            out_y[s] += v / pm.scale[s]
    for j in range(m):
        if pm.kind[j] != KEPT:
            continue
        r = pm.target[j]
        v = vy[r]
        if (v > 0.0 and ms.src_hi_r[r] == j) or (v < 0.0 and ms.src_lo_r[r] == j):
            out_y[j] = v / pm.scale[j]


@jit
def postsolve_ray(
    pm: PresolveMap, d: FloatArray, vy: FloatArray, out_x: FloatArray, out_y: FloatArray
) -> None:
    """Map a ray ``(d, A_red d)`` of the reduced problem to ``(d, A d)`` of the original."""
    n = out_x.shape[0]
    for k in range(n):
        out_x[k] = d[k]
    for j in range(out_y.shape[0]):
        kind = pm.kind[j]
        if kind == KEPT:
            out_y[j] = pm.scale[j] * vy[pm.target[j]]
        elif kind == SINGLE:
            out_y[j] = pm.scale[j] * d[pm.target[j]]
        else:
            out_y[j] = 0.0


@jit
def _lower_code(flip: bool) -> int:
    """Working-set code of an original row whose scaled lower bound is active.

    One function per bound rather than one taking the bound code: a constant argument would
    compile a separate literal-typed specialization for each value.
    """
    return UPPER if flip else LOWER


@jit
def _upper_code(flip: bool) -> int:
    """Working-set code of an original row whose scaled upper bound is active."""
    return LOWER if flip else UPPER


@jit
def postsolve_ws(
    pm: PresolveMap,
    ms: MapState,
    lb: FloatArray,
    ub: FloatArray,
    lbA: FloatArray,
    ubA: FloatArray,
    ws_red: NDArray[np.int8],
    rpos_red: NDArray[np.int32],
    n1: int,
    out: NDArray[np.int8],
) -> None:
    """Working set of the original problem (variables first, then rows).

    ``rpos_red`` tells which active reduced rows are in the factor; the others are reported
    ``DEPENDENT`` (the public code; inside the solver they keep their bound).

    A reduced bound that is active is reported on the original constraint that supplies it;
    the box of a variable whose bound came from a row is reported free.
    """
    n = lb.shape[0]
    m = lbA.shape[0]
    for k in range(n):
        c = ws_red[k]
        if c == LOWER:
            out[k] = LOWER if ms.src_lo_x[k] < 0 else FREE
        elif c == UPPER:
            out[k] = UPPER if ms.src_hi_x[k] < 0 else FREE
        elif c == FIXED:
            out[k] = FIXED if lb[k] == ub[k] else FREE
        else:
            out[k] = FREE
    for j in range(m):
        out[n + j] = FREE
        kind = pm.kind[j]
        if kind == EMPTY:
            continue
        flip = pm.scale[j] < 0.0
        t = pm.target[j]
        if kind == SINGLE:
            c = ws_red[t]
            lo_src = ms.src_lo_x[t] == j
            hi_src = ms.src_hi_x[t] == j
        else:
            c = ws_red[n1 + t]
            lo_src = ms.src_lo_r[t] == j
            hi_src = ms.src_hi_r[t] == j
        if kind == KEPT and c != FREE and rpos_red[t] < 0 and (lo_src or hi_src):
            out[n + j] = DEPENDENT
        elif c == LOWER and lo_src:
            out[n + j] = _lower_code(flip)
        elif c == UPPER and hi_src:
            out[n + j] = _upper_code(flip)
        elif c == FIXED and (lo_src or hi_src):
            if lbA[j] == ubA[j]:
                out[n + j] = FIXED
            elif lo_src:
                out[n + j] = _lower_code(flip)
            else:
                out[n + j] = _upper_code(flip)
