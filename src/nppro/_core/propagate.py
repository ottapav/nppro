"""Bound propagation from row activities (MASTER_PLAN §4.2, E0; used by ``nppro.discrete``).

For ``lbA ≤ A x ≤ ubA`` and ``lb ≤ x ≤ ub`` the *activity* of row ``j`` lies in
``[Σ min(a_ji lb_i, a_ji ub_i), Σ max(a_ji lb_i, a_ji ub_i)]``. Removing the term of
variable ``i`` from that range bounds ``a_ji x_i`` and therefore ``x_i``; integer variables
(``is_int[i] != 0``) are then rounded inwards. Infinite bounds are counted, not summed, so a
variable is tightened by a row only when every *other* term of the row is finite on the
relevant side.

``propagate`` works in place on ``lb`` and ``ub``, makes no allocation and uses only loops
(MASTER_PLAN R9). It is **sound**: a point of the feasible set stays between the returned
bounds. Continuous bounds are relaxed by ``slack · (1 + |bound|)`` so that the rounding error
of the activities cannot cut a feasible point off; a change smaller than ``min_gain`` (relative)
is not taken, which also ends the sequence of ever smaller steps of a cycle of rows. The
activity of a row is computed once per sweep and not updated while its variables are
tightened: the stale range is wider, so it is still valid, and the next sweep sees the gain.
"""

from __future__ import annotations

import numpy as np

from nppro._core import data
from nppro._core._jit import jit
from nppro._core.data import Matrix
from nppro._core.kernels import IntArray
from nppro._typing import FloatArray

UNCHANGED = 0
TIGHTENED = 1
INFEASIBLE = 2

INF = float("inf")
BIG_INT = 4.5e15  # above this every float is an integer (2**52)


@jit
def _term(a: float, lb: float, ub: float) -> tuple[float, float, bool, bool]:
    """Return the range of ``a·x`` on ``[lb, ub]`` (``a ≠ 0``) and which of its ends is infinite."""
    if a > 0.0:
        return a * lb, a * ub, lb == -INF, ub == INF
    return a * ub, a * lb, ub == INF, lb == -INF


@jit
def _activity(A: Matrix, j: int, lb: FloatArray, ub: FloatArray) -> tuple[float, float, int, int]:
    """Return the activity range of row ``j``: finite parts and infinite terms of each side."""
    amin = 0.0
    amax = 0.0
    nmin = 0
    nmax = 0
    for p in range(data.row_begin(A, j), data.row_end(A, j, A.shape[1])):
        i = data.row_col(A, j, p)
        a = data.row_val(A, j, p)
        if a == 0.0:
            continue
        lo, hi, lo_inf, hi_inf = _term(a, lb[i], ub[i])
        if lo_inf:
            nmin += 1
        else:
            amin += lo
        if hi_inf:
            nmax += 1
        else:
            amax += hi
    return amin, amax, nmin, nmax


@jit
def _implied(
    a: float, lo: float, hi: float, lo_inf: bool, hi_inf: bool, amin: float, amax: float,
    nmin: int, nmax: int, lbAj: float, ubAj: float,
) -> tuple[float, float]:  # fmt: skip
    """Return the bounds on ``x_i`` implied by a row and the activity range of its other terms.

    ``a x_i ≤ ubA − (activity minimum of the rest)`` and ``a x_i ≥ lbA − (maximum of the
    rest)``, where the rest has no infinite term on that side; ``±inf`` where nothing follows.
    """
    new_lb = -INF
    new_ub = INF
    if nmin - (1 if lo_inf else 0) == 0 and ubAj < INF:
        rest_min = amin - (0.0 if lo_inf else lo)
        bound = (ubAj - rest_min) / a  # a x_i ≤ ubA - rest_min
        if a > 0.0:
            new_ub = bound
        else:
            new_lb = bound
    if nmax - (1 if hi_inf else 0) == 0 and lbAj > -INF:
        rest_max = amax - (0.0 if hi_inf else hi)
        bound = (lbAj - rest_max) / a  # a x_i ≥ lbA - rest_max
        if a > 0.0:
            new_lb = max(new_lb, bound)
        else:
            new_ub = min(new_ub, bound)
    return new_lb, new_ub


@jit
def _widen(new_lb: float, new_ub: float, integer: bool, slack: float) -> tuple[float, float]:
    """Widen implied bounds by the slack; for an integer variable, round inward after it."""
    if integer:
        if new_lb > -INF:
            new_lb = _ceil(new_lb - slack * (1.0 + abs(new_lb)))
        if new_ub < INF:
            new_ub = _floor(new_ub + slack * (1.0 + abs(new_ub)))
    else:
        if new_lb > -INF:
            new_lb -= slack * (1.0 + abs(new_lb))
        if new_ub < INF:
            new_ub += slack * (1.0 + abs(new_ub))
    return new_lb, new_ub


@jit
def _gains(new: float, old: float, inf: float, min_gain: float, integer: bool, upper: bool) -> bool:
    """Whether a bound improves: an infinite one by any deduction, a finite one by a real gain.

    A real gain is more than ``min_gain·(1 + |old|)``, or any for an integer variable (whose
    bounds are integers). ``upper`` selects the direction (a lower ``ub`` is better).
    """
    if upper:
        return new < INF and (
            old == inf or new < old - min_gain * (1.0 + abs(old)) or (integer and new < old)
        )
    return new > -INF and (
        old == inf or new > old + min_gain * (1.0 + abs(old)) or (integer and new > old)
    )


@jit
def _done(changed: IntArray, ntight: int, sweeps: int, status: int) -> int:
    """Report the bounds tightened and the sweeps made in ``changed``; return ``status``."""
    changed[0] = ntight
    changed[1] = sweeps
    return status


@jit
def propagate(
    A: Matrix,
    lbA: FloatArray,
    ubA: FloatArray,
    lb: FloatArray,
    ub: FloatArray,
    is_int: IntArray,
    passes: int,
    slack: float,
    min_gain: float,
    changed: IntArray,
) -> int:
    """Tighten ``lb`` and ``ub`` in place; return ``UNCHANGED``, ``TIGHTENED`` or ``INFEASIBLE``.

    ``passes`` bounds the number of sweeps over the rows (a sweep that changes nothing ends
    it). ``changed`` (length 2) receives the number of bounds tightened and the number of
    sweeps made. On ``INFEASIBLE`` the bounds are those at the moment the contradiction was
    found.
    """
    m = A.shape[0]
    n = A.shape[1]
    ntight = 0
    sweeps = 0
    status = UNCHANGED
    for _ in range(passes):
        sweeps += 1
        moved = False
        for j in range(m):
            amin, amax, nmin, nmax = _activity(A, j, lb, ub)
            scale = 1.0 + abs(amin) + abs(amax)
            if nmin == 0 and amin > ubA[j] + slack * (1.0 + abs(ubA[j]) + scale):
                return _done(changed, int(ntight), int(sweeps), INFEASIBLE)
            if nmax == 0 and amax < lbA[j] - slack * (1.0 + abs(lbA[j]) + scale):
                return _done(changed, int(ntight), int(sweeps), INFEASIBLE)
            for p in range(data.row_begin(A, j), data.row_end(A, j, n)):
                i = data.row_col(A, j, p)
                a = data.row_val(A, j, p)
                if a == 0.0:
                    continue
                lo, hi, lo_inf, hi_inf = _term(a, lb[i], ub[i])
                new_lb, new_ub = _implied(
                    a, lo, hi, lo_inf, hi_inf, amin, amax, nmin, nmax, lbA[j], ubA[j]
                )
                integer = is_int[i] != 0
                new_lb, new_ub = _widen(new_lb, new_ub, integer, slack)
                if _gains(new_lb, lb[i], -INF, min_gain, integer, False):
                    lb[i] = new_lb
                    ntight += 1
                    moved = True
                if _gains(new_ub, ub[i], INF, min_gain, integer, True):
                    ub[i] = new_ub
                    ntight += 1
                    moved = True
                if lb[i] > ub[i] + slack * (1.0 + abs(lb[i]) + abs(ub[i])):
                    return _done(changed, int(ntight), int(sweeps), INFEASIBLE)
        if not moved:
            break
        status = TIGHTENED
    return _done(changed, int(ntight), int(sweeps), status)


@jit
def _floor(x: float) -> float:
    if abs(x) > BIG_INT:
        return x  # beyond the exact integers: nothing to round
    r = np.float64(np.int64(x))  # truncated
    return r - 1.0 if r > x else r


@jit
def _ceil(x: float) -> float:
    if abs(x) > BIG_INT:
        return x
    r = np.float64(np.int64(x))  # truncated
    return r + 1.0 if r < x else r
