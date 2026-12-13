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

from nppro._core._jit import jit
from nppro._core.kernels import IntArray
from nppro._typing import FloatArray

UNCHANGED = 0
TIGHTENED = 1
INFEASIBLE = 2

INF = float("inf")
BIG_INT = 4.5e15  # above this every float is an integer (2**52)


@jit
def propagate(
    A: FloatArray,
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
            # finite part of the activity range and the number of infinite terms of each side
            amin = 0.0
            amax = 0.0
            nmin = 0
            nmax = 0
            for i in range(n):
                a = A[j, i]
                if a == 0.0:
                    continue
                if a > 0.0:
                    lo, hi = a * lb[i], a * ub[i]
                    lo_inf, hi_inf = lb[i] == -INF, ub[i] == INF
                else:
                    lo, hi = a * ub[i], a * lb[i]
                    lo_inf, hi_inf = ub[i] == INF, lb[i] == -INF
                if lo_inf:
                    nmin += 1
                else:
                    amin += lo
                if hi_inf:
                    nmax += 1
                else:
                    amax += hi
            scale = 1.0 + abs(amin) + abs(amax)
            if nmin == 0 and amin > ubA[j] + slack * (1.0 + abs(ubA[j]) + scale):
                changed[0] = ntight
                changed[1] = sweeps
                return INFEASIBLE
            if nmax == 0 and amax < lbA[j] - slack * (1.0 + abs(lbA[j]) + scale):
                changed[0] = ntight
                changed[1] = sweeps
                return INFEASIBLE
            for i in range(n):
                a = A[j, i]
                if a == 0.0:
                    continue
                if a > 0.0:
                    lo, hi = a * lb[i], a * ub[i]
                    lo_inf, hi_inf = lb[i] == -INF, ub[i] == INF
                else:
                    lo, hi = a * ub[i], a * lb[i]
                    lo_inf, hi_inf = ub[i] == INF, lb[i] == -INF
                # activity range of the other terms
                rest_min_inf = nmin - (1 if lo_inf else 0)
                rest_max_inf = nmax - (1 if hi_inf else 0)
                new_lb = -INF
                new_ub = INF
                if rest_min_inf == 0 and ubA[j] < INF:
                    rest_min = amin - (0.0 if lo_inf else lo)
                    bound = (ubA[j] - rest_min) / a  # a x_i ≤ ubA - rest_min
                    if a > 0.0:
                        new_ub = bound
                    else:
                        new_lb = bound
                if rest_max_inf == 0 and lbA[j] > -INF:
                    rest_max = amax - (0.0 if hi_inf else hi)
                    bound = (lbA[j] - rest_max) / a  # a x_i ≥ lbA - rest_max
                    if a > 0.0:
                        new_lb = max(new_lb, bound)
                    else:
                        new_ub = min(new_ub, bound)
                if is_int[i] != 0:
                    if new_lb > -INF:
                        new_lb = _ceil(new_lb - slack * (1.0 + abs(new_lb)))
                    if new_ub < INF:
                        new_ub = _floor(new_ub + slack * (1.0 + abs(new_ub)))
                else:
                    if new_lb > -INF:
                        new_lb -= slack * (1.0 + abs(new_lb))
                    if new_ub < INF:
                        new_ub += slack * (1.0 + abs(new_ub))
                # an infinite bound becomes finite by any deduction; a finite one needs a real gain
                if new_lb > -INF and (
                    lb[i] == -INF
                    or new_lb > lb[i] + min_gain * (1.0 + abs(lb[i]))
                    or (is_int[i] != 0 and new_lb > lb[i])
                ):
                    lb[i] = new_lb
                    ntight += 1
                    moved = True
                if new_ub < INF and (
                    ub[i] == INF
                    or new_ub < ub[i] - min_gain * (1.0 + abs(ub[i]))
                    or (is_int[i] != 0 and new_ub < ub[i])
                ):
                    ub[i] = new_ub
                    ntight += 1
                    moved = True
                if lb[i] > ub[i] + slack * (1.0 + abs(lb[i]) + abs(ub[i])):
                    changed[0] = ntight
                    changed[1] = sweeps
                    return INFEASIBLE
        if not moved:
            break
        status = TIGHTENED
    changed[0] = ntight
    changed[1] = sweeps
    return status


@jit
def _floor(x: float) -> float:
    if abs(x) > BIG_INT:
        return x  # beyond the exact integers: nothing to round
    r = float(int(x))
    return r - 1.0 if r > x else r


@jit
def _ceil(x: float) -> float:
    if abs(x) > BIG_INT:
        return x
    r = float(int(x))
    return r + 1.0 if r < x else r
