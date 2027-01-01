"""The exact search along the projected path of a direction, for rows of both kinds.

Along ``P(x + a·d)``, ``P`` the projection on the box, the objective is piecewise quadratic, and the
search walks from breakpoint to breakpoint to its first minimizer. A variable that meets its bound
stops. What a row does depends on its kind:

* a **held** row (:class:`Held`, the engine: :mod:`nppro.core.path`) that is met ends the walk,
  because the direction has to change: the projection takes over;
* a **spring** (:class:`Springs`, a pass of :mod:`nppro.core.predict`) costs ``½σ`` times its
  squared distance from its range, beyond its limit linearly. It is passed: it only starts or stops
  to count, so the slope is continuous there and the curvature changes.

While only variables stop, neither ``x`` nor the gradient has to follow. Breakpoints stay
parameters of the path, and a variable ``i`` that stops takes its terms ``(H̃d)_i`` and ``g_i`` out
of the slope and the curvature. They are sums over the variables stopped before it, so a stop
costs ``O(#stopped + n_F + m)`` and no product with ``H``. A spring that is passed changes the next
event of no other, and the values ``y`` follow only when they are needed: it costs ``O(n_F)`` and a
step in a heap. The heap holds the events up to the minimizer of the present piece or the next
stop, where most walks end. If the end moves beyond, because springs stopped to count, it takes all.

:func:`follow` is given one kind of rows, the other is ``None``: numba leaves out the branches of
the kind that is not there.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from nppro.core import data, metric
from nppro.core.arrays import FloatArray, Int32Array
from nppro.core.jit import jit, plain_int
from nppro.core.metric import Metric
from nppro.core.rules import breakpoint_of
from nppro.core.settings import INF
from nppro.core.workspace import FREE, LOWER, UPPER, K, Workspace, n_vars

EMPTY = plain_int(0)  # a count, not a literal (jit)

# State of a position: still moving (else LOWER or UPPER, the bound it stopped at).
MOVING: int = FREE


class Line(NamedTuple):
    """The direction by position ``r``, that is variable ``w.perm[r]``, and what the walk keeps."""

    d: FloatArray  # (n1,) the direction
    hd: FloatArray  # (n1,) H̃d; of a position that stopped, the parameter at which it did
    stop: FloatArray  # (n1,) the parameter at which a position meets its bound
    st: Int32Array  # (n1,) MOVING, or the bound a position stopped at
    log: Int32Array  # (n1,) the positions that stopped, in order


class Held(NamedTuple):
    """Rows that end the walk when they are met."""

    thr: FloatArray  # (m,) noise threshold of the rate of an inactive row; < 0: the row is held
    col: FloatArray  # (m,) scratch: a column of A


class Springs(NamedTuple):
    """Rows that are passed: value ``y + shift``, stiffness ``sig``, largest force ``w.cap``."""

    sig: FloatArray  # (m,)
    shift: FloatArray  # (m,)
    side: FloatArray  # (m,) 0 in its range, ±1 outside (quadratic), ±2 beyond its limit (linear)
    ty: FloatArray  # (m,) the parameter of its next event
    order: Int32Array  # (m,) a heap of the rows by ``ty``, as far as the walk may go
    col: FloatArray  # (m,) scratch: a column of A


# --------------------------------------------------------------------------- held rows
@jit
def row_breakpoint(
    dy: FloatArray, thr: FloatArray, y: FloatArray, lo: FloatArray, hi: FloatArray, t_best: float,
    ev: int, n1: int,
) -> tuple[float, int]:  # fmt: skip
    """Find the nearest bound of a moving inactive row from its value, if before ``t_best``.

    Returns ``(t, ev)``: ``ev = n1 + j`` for row ``j``, or the ``ev`` passed in if no row comes
    first (the variables' event; events of both families share one index).
    """
    for j in range(dy.shape[0]):
        s = dy[j]
        if thr[j] < 0.0 or abs(s) <= thr[j]:
            continue
        a = breakpoint_of(y[j], lo[j], hi[j], s, 0.0)
        if a < t_best:
            t_best = a
            ev = n1 + j
    return t_best, ev


@jit
def advance_rows(dy: FloatArray, thr: FloatArray, y: FloatArray, t: float) -> None:
    """Advance the values of the moving inactive rows by a step ``t`` along the current segment."""
    if t == 0.0:
        return
    for j in range(dy.shape[0]):
        if thr[j] >= 0.0 and abs(dy[j]) > thr[j]:
            y[j] += t * dy[j]


# --------------------------------------------------------------------------- springs
@jit
def miss(y: float, lo: float, hi: float) -> float:
    """Signed distance of ``y`` to the range ``[lo, hi]``."""
    if y < lo:
        return y - lo
    if y > hi:
        return y - hi
    return 0.0


@jit
def push(z: float, lo: float, hi: float, sig: float, cap: float) -> float:
    """Multiplier of a row of value ``z``: ``σ·distance``, at most the weight ``cap`` in size."""
    return min(max(sig * miss(z, lo, hi), -cap), cap)


@jit
def reach(cap: float, sig: float) -> float:
    """Distance at which the multiplier ``σ·distance`` of a row reaches its weight."""
    return INF if cap == INF or sig == 0.0 else cap / sig


@jit
def next_bound(w: Workspace, j: int, z: float, side: float, sig: float) -> float:
    """Step to the next point where the cost of spring ``j``, of value ``z``, changes its formula.

    ``side``: 0 inside the range (no cost), ±1 outside (quadratic), ±2 farther out than
    :func:`reach` (linear: a penalized row whose multiplier is at its weight).
    """
    rate, lo, hi, far = w.dy[j], w.lbA[j], w.ubA[j], reach(w.cap[j], sig)
    if rate == 0.0:
        return INF
    if rate > 0.0:
        b = lo - far if side == -2.0 else (lo if side == -1.0 else hi)
        if side == 1.0:
            b = hi + far
        if side == 2.0:
            return INF
    else:
        b = hi + far if side == 2.0 else (hi if side == 1.0 else lo)
        if side == -1.0:
            b = lo - far
        if side == -2.0:
            return INF
    return INF if abs(b) == INF else max((b - z) / rate, 0.0)


@jit
def _before(at: FloatArray, k: int, other: int) -> bool:
    """Whether event ``k`` comes before ``other``: the smaller index of two at the same place."""
    return bool(at[k] < at[other] or (at[k] == at[other] and k < other))


@jit
def _sink(at: FloatArray, heap: Int32Array, size: int, p: int) -> None:
    """Move the event at place ``p`` of the heap down to where it belongs."""
    k = heap[p]
    while 2 * p + 1 < size:
        c = 2 * p + 1
        if c + 1 < size and _before(at, heap[c + 1], heap[c]):
            c += 1
        if not _before(at, heap[c], k):
            break
        heap[p] = heap[c]
        p = c
    heap[p] = k


@jit
def _collect(at: FloatArray, heap: Int32Array, end: float) -> int:
    """Make a heap of the events that come up to ``end``. Returns their number."""
    size = EMPTY
    for k in range(at.shape[0]):
        if at[k] <= end and at[k] < INF:
            heap[size] = k
            size += 1
    for p in range(size // 2 - 1, -1, -1):
        _sink(at, heap, size, p)
    return size


@jit
def _settle(y: FloatArray, dy: FloatArray, t: float) -> None:
    """Bring the values of the springs forward by ``t``."""
    if t == 0.0:
        return
    for j in range(y.shape[0]):
        y[j] += t * dy[j]


@jit
def start_springs(w: Workspace, s: Springs, slope: float, curv: float) -> tuple[float, float, bool]:
    """Set the side and the next event of every spring at the start of a walk.

    ``side != 0`` on entry: the row is in the Newton matrix. Returns the slope and the curvature
    with the terms of the springs, and whether other rows count than those of the matrix.
    """
    y, dy, lo, hi, cap = w.y, w.dy, w.lbA, w.ubA, w.cap
    sig, shift, side = s.sig, s.shift, s.side
    crossed = False
    for j in range(y.shape[0]):
        z = y[j] + shift[j]
        r = dy[j]
        counted = side[j] != 0.0
        side[j] = 0.0
        if z < lo[j] or (z == lo[j] and r < 0.0):
            side[j] = -1.0
        elif z > hi[j] or (z == hi[j] and r > 0.0):
            side[j] = 1.0
        if side[j] != 0.0:
            force = push(z, lo[j], hi[j], sig[j], cap[j])
            free = sig[j] * abs(miss(z, lo[j], hi[j]))  # without the limit
            if free > cap[j] or (free == cap[j] and not force * r < 0.0):
                side[j] *= 2.0
            slope += force * r
            if abs(side[j]) == 1.0:
                curv += sig[j] * r * r
        if counted != (abs(side[j]) == 1.0):
            crossed = True
        s.ty[j] = next_bound(w, j, np.float64(z), side[j], sig[j])
    return slope, curv, crossed


@jit
def _cross(w: Workspace, s: Springs, j: int, a_cur: float, curv: float) -> float:
    """Spring ``j`` starts or stops to count, or reaches its limit. Returns the curvature."""
    dy, cap, sig, side = w.dy, w.cap, s.sig, s.side
    c: float = sig[j] * dy[j] * dy[j]
    old = side[j]
    side[j] = old + 1.0 if dy[j] > 0.0 else old - 1.0
    curv += c if abs(side[j]) == 1.0 else -c
    # where the cost turns linear, or a bound
    far = reach(cap[j], sig[j]) if max(abs(old), abs(side[j])) == 2.0 else 0.0
    b = w.lbA[j] - far if old + side[j] < 0.0 else w.ubA[j] + far
    s.ty[j] = a_cur + next_bound(w, j, np.float64(b), side[j], sig[j])
    return curv


@jit
def _lose(
    w: Workspace, s: Springs, i: int, di: float, a_cur: float, slope: float, curv: float
) -> tuple[float, float]:
    """Variable ``i`` stopped: so do its terms in the springs. Returns the slope and curvature."""
    y, dy, lo, hi, cap = w.y, w.dy, w.lbA, w.ubA, w.cap
    sig, shift, side, col = s.sig, s.shift, s.side, s.col
    ge = 0.0
    he = 0.0
    hee = 0.0
    data.column(w.A, np.int64(i), col)
    for j in range(y.shape[0]):
        a = col[j]
        if a == 0.0:
            continue
        if side[j] != 0.0:
            ge += a * push(y[j] + shift[j], lo[j], hi[j], sig[j], cap[j])
        if abs(side[j]) == 1.0:
            he += sig[j] * a * dy[j]
            hee += sig[j] * a * a
        dy[j] -= di * a
        s.ty[j] = a_cur + next_bound(w, j, np.float64(y[j] + shift[j]), side[j], sig[j])
    return slope - di * ge, curv + di * (di * hee - 2.0 * he)


# --------------------------------------------------------------------------- the walk
@jit
def start(w: Workspace, g: FloatArray, line: Line, nF: int) -> tuple[float, float]:
    """All positions start to move: sets their bounds, returns the slope and the curvature."""
    slope = 0.0
    curv = 0.0
    x, lb, ub, perm, d = w.x, w.lb, w.ub, w.perm, line.d
    for r in range(nF):
        i = perm[r]
        di = d[r]
        line.st[r] = MOVING
        slope += g[i] * di
        curv += di * line.hd[r]
        line.stop[r] = breakpoint_of(x[i], lb[i], ub[i], di, 0.0) if di != 0.0 else INF
    return slope, curv


@jit
def segment(
    t_next: float, ev: int, newton: bool | np.bool_, slope: float, curv: float
) -> tuple[float, int, float]:
    """Take the step along the current segment: to its interior minimizer, or to the next event.

    The minimizer is ``−slope/curv`` (``1`` for the Newton step). Returns ``(t, ev, Δobjective)``:
    the step, the event (``-1`` if the minimizer comes first, which ends the path) and the change of
    the objective ``t·slope + ½t²·curv``.
    """
    if newton:
        a_star = 1.0
    elif curv > 0.0:
        a_star = -slope / curv
    else:
        a_star = INF
    if ev < 0 or a_star <= t_next:
        t_next = a_star if a_star < INF else 0.0
        ev = -1
    return t_next, ev, t_next * slope + 0.5 * t_next * t_next * curv


@jit
def follow(
    H: Metric, w: Workspace, rho: float, g: FloatArray, line: Line, nF: int, moving: int,
    newton: bool, slope: float, curv: float, held: Held | None, springs: Springs | None,
) -> tuple[int, float, int, int, int, float]:  # fmt: skip
    """Walk along the path to its minimizer, or to the event that ends the walk.

    ``g`` is the gradient at ``w.x`` without that of springs, ``newton`` says that the first segment
    has its minimizer at 1 (an unblocked Newton step), ``moving`` counts the positions with
    ``d ≠ 0``. ``y`` of the moving rows follows, ``x`` and ``g`` do not.

    Returns ``(ev, a_cur, stopped, moving, events, decrease)``: the pending event (a position,
    ``n1`` + a row; ``-1`` at a minimizer, ``-2`` if the objective falls without end), the path
    parameter reached, the positions stopped and those still moving, the events so far (the pending
    one included) and the decrease of the objective. With held rows in the projection
    (``w.cnt[K] > 0``) any event is one for the caller.
    """
    d, hd, stop, st, log = line
    size = EMPTY  # of the heap of the springs, which reaches up to `end`
    end = -INF
    a_y = 0.0  # the parameter of y, with springs
    perm, y, dy = w.perm, w.y, w.dy
    n1 = n_vars(w)
    m = y.shape[0]
    qp = metric.rows(H) > 0
    projected = w.cnt[K] > 0
    a_cur = 0.0
    stopped = 0
    events = 0
    decrease = 0.0
    while True:
        t_next = INF
        ev = -1
        for r in range(nF):
            if stop[r] < t_next:
                t_next = stop[r]
                ev = r
        if ev >= 0:
            t_next -= a_cur
        if m > 0:  # (a call with arrays costs a reference count each: none on a box QP)
            if held is not None:
                t_next, ev = row_breakpoint(dy, held.thr, y, w.lbA, w.ubA, t_next, int(ev), n1)
            if springs is not None:
                ty, order = springs.ty, springs.order
                until = a_cur + min(t_next, -slope / curv if curv > 0.0 else INF)
                if until > end:
                    end = until if end == -INF else INF  # the second time all of them
                    size = _collect(ty, order, end)
                if size > 0 and ty[order[0]] - a_cur < t_next:
                    t_next = ty[order[0]] - a_cur
                    ev = n1 + order[0]
        if springs is not None and t_next == INF and not newton and not curv > 0.0:
            _settle(y, dy, a_cur - a_y)
            return -2, a_cur, stopped, moving, events, decrease
        t_next, ev, change = segment(t_next, int(ev), newton, slope, curv)  # (not the constant -1)
        decrease -= change
        a_cur += t_next
        if m > 0 and held is not None:
            advance_rows(dy, held.thr, y, t_next)
        if ev < 0:
            if springs is not None:
                _settle(y, dy, a_cur - a_y)
            return -1, a_cur, stopped, moving, events, decrease
        newton = False
        events += 1
        if held is not None and (projected or ev >= n1):
            return ev, a_cur, stopped, moving, events, decrease
        slope += t_next * curv  # at the breakpoint
        if springs is not None and ev >= n1:
            curv = _cross(w, springs, ev - n1, a_cur, curv)
            ty, order = springs.ty, springs.order
            if not (ty[order[0]] <= end and ty[order[0]] < INF):
                size -= 1
                order[0] = order[size]
            if size > 0:
                _sink(ty, order, size, EMPTY)
            continue
        # position r stops: the slope and the curvature lose the terms of its variable
        r = ev
        i = perm[r]
        di = d[r]
        st[r] = UPPER if di > 0.0 else LOWER
        moving -= 1
        su = 0.0  # Σ d_k H[k, i] and Σ d_k (a_cur − a_k) H[k, i] over the stopped k
        sg = 0.0
        for t in range(stopped if qp else 0):
            rk = log[t]  # (np.int64: with int32 like i, numba would inline metric.entry twice)
            h = metric.entry(H, i, np.int64(perm[rk])) * d[rk]
            su += h
            sg += h * (a_cur - hd[rk])
        u0 = hd[r]
        slope -= di * (g[i] + a_cur * u0 - sg)
        hii = metric.entry(H, i, i) if qp else 0.0
        curv += di * (di * (hii + rho) - 2.0 * (u0 - su))
        hd[r] = a_cur
        log[stopped] = r
        stopped += 1
        stop[r] = INF
        if m > 0:
            if held is not None:  # the rates of the rows lose d_i
                thr, col = held
                data.column(w.A, np.int64(i), col)
                for j in range(m):
                    if thr[j] >= 0.0:
                        dy[j] -= di * col[j]
            if springs is not None:
                _settle(y, dy, a_cur - a_y)
                a_y = a_cur
                slope, curv = _lose(w, springs, i, di, a_cur, slope, curv)
                end = -INF  # all events changed
        if slope >= 0.0 or moving == 0:
            return -1, a_cur, stopped, moving, events, decrease
