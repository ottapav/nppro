"""Projected path search: many constraints per Newton direction (ROADMAP §4.3, D4).

The paper's projected line search (Alg. 1, (25)–(27)) follows the piecewise linear path of the
Newton direction ``d₀`` of the face and stops at its first local minimizer, so one Newton solve
can activate many constraints. At every constraint it meets, the direction is projected in the
**Euclidean** metric onto the null space of everything met so far:

* a free **variable** that reaches a bound is frozen (``d_i := 0``);
* an inactive **row** that reaches a bound joins the projection, and the direction keeps
  ``a_j·d = 0``.

With ``S`` the variables still moving and ``Ā`` the rows of the projection on ``S`` (the active
rows of the face first, then the rows met), the direction is always
``d = d₀|_S + Āᵀμ``, ``(ĀĀᵀ)μ = −Ā d₀|_S``: the smallest correction in the row space of ``Ā``
that restores ``Ā d = 0``.

**Two states of one search.** While the projection holds no row, the direction only loses the
components of frozen variables. The search is then *lazy*, as on a box QP: breakpoints are kept
as path parameters, ``x`` and ``g`` are not touched, and freezing variable ``i`` needs only its
own terms ``(H̃d)_i`` and ``g_i``, sums over the variables frozen before it (``O(#frozen)``, plus
``O(m)`` for the rates of the rows). The first row in the projection (an active row of the face
at the first event, or a row met) makes the state *explicit* (:func:`_materialize`): the
displacement, ``H̃d`` and the gradient on ``S``, and

* ``N = H̃Āᵀ`` on ``S`` (``zb``), so that ``H̃d`` follows a change of ``μ`` (``ΔH̃d = NΔμ``);
* ``Z = AĀᵀ`` on the inactive rows (``pz``), so that their rates ``A d`` follow it too;
* the dyadic factor of the Gram matrix ``ĀĀᵀ`` (``sb``), downdated when a variable is frozen
  and bordered when a row joins.

An event then costs ``O((n_F + m)K + K²)``, a row that joins ``O(n_F² + m n_F)`` (its column of
``N`` and ``Z``), and building ``N`` for the ``K`` rows of the face ``O(n_F² K)``. That is why
the engine takes this route only while the rows of the projection are few: at most
:func:`row_cap`. A row met when the projection is full ends the path there; so does any event
that the Gram factor rejects as dependent. The constraint is then active, and the engine's face
update decides about it, as after a step of the ratio test.

**An LP** has ``H̃ = 0`` here (``w.hd`` is set to 0): no segment has a minimizer, so the path runs
from event to event until the slope is no longer negative. An LP path that meets nothing at all
does not move and reports no activation; one whose later segment meets nothing stops there, and the
next iteration of the engine finds the ray.

The search stops at an interior minimizer of a segment, at a non-negative slope after an event, and
when the rows leave no direction: as many rows as moving variables, or a direction so much shorter
than the first one that it is mostly rounding (:func:`kernels.half_digits`). Every segment is an
exact line search on the quadratic ``φ + s·gᵀd + ½s²·dᵀH̃d``; the first one is the Newton step,
whose minimizer is ``s = 1`` exactly. The objective falls strictly whenever ``d₀`` was a descent
direction.

After every event in the explicit state the correction ``Δμ`` comes from the **exact** residual
``Ā d`` of the direction, not from the model, so rounding does not accumulate in ``Ā d = 0``
along the path. At the end ``x`` snaps the frozen variables to their bounds and ``g`` is updated
by one product with the displacement; ``y`` of the inactive rows has followed every segment.

Every read of ``A`` goes through the data-access layer (``data``), as everywhere in ``core``.
The helpers called inside the loop take the arrays they use, not the workspace: a call that
numba does not inline passes and reference-counts every array of its arguments, about 0.6 µs
for the whole workspace, which on a row event (one test per row) cost more than the event.
"""

from __future__ import annotations

import numpy as np

from nppro.core import data, kernels, metric
from nppro.core.arrays import FloatArray, Int32Array
from nppro.core.data import Matrix
from nppro.core.jit import jit
from nppro.core.metric import Metric
from nppro.core.rules import breakpoint_of, made_progress, objective
from nppro.core.settings import (
    INF,
    PATH_ROW_SHARE,
    ROUNDING,
)
from nppro.core.workspace import (
    FREE,
    LOWER,
    NF,
    ROW_BLOCK,
    UPPER,
    K,
    Workspace,
    eps_of,
    n_vars,
)
from nppro.core.wset import set_code, toward

# State of a position: still moving (else LOWER or UPPER, the bound it froze at).
MOVING: int = FREE


@jit
def row_cap(nF: int, capacity: int) -> int:
    """Rows the projection of a path may hold on a face with ``nF`` free variables."""
    c = nF // PATH_ROW_SHARE
    if c < 1:
        c = 1
    return capacity if c > capacity else c


@jit
def applies(w: Workspace, capacity: int) -> bool:
    """Whether the path may run on the current face.

    Every active row must be in the factor (a dependent active row has no place in the
    projection; the ratio test handles those faces), and the face may hold at most
    :func:`row_cap` rows.
    """
    n1 = n_vars(w)
    if w.cnt[K] > row_cap(w.cnt[NF], capacity):
        return False
    for j in range(w.dy.shape[0]):  # noqa: SIM110 (explicit loop: compiled code)
        if w.ws[n1 + j] != FREE and w.rpos[j] < 0:
            return False
    return True


# --------------------------------------------------------------------------- buffers
@jit
def row_capacity(w: Workspace) -> int:
    """Rows a path may hold in this workspace: ``min(ROW_BLOCK, p)`` (``workspace.path_rows``)."""
    p = min(w.dy.shape[0], n_vars(w))
    return ROW_BLOCK if p > ROW_BLOCK else int(p)


@jit
def _offset(w: Workspace) -> int:
    """Start of the path's floats in ``fbuf`` (its tail of ``workspace.path_floats`` entries)."""
    m = w.dy.shape[0]
    n1 = n_vars(w)
    c = row_capacity(w)
    return int(w.fbuf.shape[0] - (m * c + 2 * m + 2 * n1 + 4 * c))


@jit
def views(w: Workspace) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Carve the vectors of the path from the tail of ``fbuf``: ``thr``, ``col``, ``pa``, ``pb``.

    ``thr[j]`` is the noise threshold of the rate of inactive row ``j`` (``< 0``: active, or in
    the projection); ``col`` a column of ``A``; ``pa`` a row of ``A`` by factor position, or a
    vector by variable; ``pb`` a product with ``H``. Plain slices: the lazy state needs no more
    (see :func:`explicit_views`). The prediction uses them as scratch.
    """
    m = w.dy.shape[0]
    n1 = n_vars(w)
    o = _offset(w) + m * row_capacity(w)
    f = w.fbuf
    return (
        f[o : o + m],
        f[o + m : o + 2 * m],
        f[o + 2 * m : o + 2 * m + n1],
        f[o + 2 * m + n1 : o + 2 * m + 2 * n1],
    )


@jit
def state_views(w: Workspace) -> tuple[Int32Array, Int32Array]:
    """Carve ``st`` and ``log`` from the tail of ``ibuf`` (``workspace.path_ints``).

    ``st`` is the state of each position: ``MOVING``, or the bound it froze at; ``log`` the
    variables frozen in the lazy state, in order.
    """
    n1 = n_vars(w)
    o = w.ibuf.shape[0] - row_capacity(w) - 2 * n1
    return w.ibuf[o : o + n1], w.ibuf[o + n1 : o + 2 * n1]


@jit
def explicit_views(w: Workspace) -> tuple[FloatArray, FloatArray, Int32Array]:
    """Carve the arrays of the explicit state: ``Z`` (m×c), ``pv`` (4×c) and ``prow`` (c).

    ``Z = AĀᵀ`` on the inactive rows; ``pv`` holds ``Δμ``, a column of ``Ā`` and the two
    vectors of a downdate; ``prow`` the rows of the projection (the tail of ``ibuf``). Carved
    only when a path reaches the explicit state (a reshape costs about 0.3 µs).
    """
    m = w.dy.shape[0]
    n1 = n_vars(w)
    c = row_capacity(w)
    o = _offset(w)
    f = w.fbuf
    Z = f[o : o + m * c].reshape((m, c))
    o += m * c + 2 * m + 2 * n1
    pv = f[o : o + 4 * c].reshape((4, c))
    prow = w.ibuf[w.ibuf.shape[0] - c :]
    return Z, pv, prow


# --------------------------------------------------------------------------- explicit state
@jit
def _materialize(
    H: Metric, rho: float, a_cur: float, frozen: int | np.integer, nF: int,
    perm: Int32Array, st: Int32Array, d: FloatArray, hd: FloatArray, gs: FloatArray,
    g: FloatArray, dv: FloatArray, pa: FloatArray, pb: FloatArray,
) -> None:  # fmt: skip
    """Switch from the lazy to the explicit state at path parameter ``a_cur``.

    Explicit state on the positions: the displacement ``Δx`` (``dv``, by variable), and on the
    moving ones ``H̃d`` (``hd``) and the gradient at the current point (``gs``); ``d`` is zero
    on the frozen positions. Without frozen variables ``H̃d`` is unchanged and the gradient is
    ``g + a_cur·H̃d`` (``O(n_F)``); otherwise both come from one product with ``H`` each, over
    the non-zero entries (``O(n·n_F)``).
    """
    for r in range(nF):  # a moving variable has moved a_cur·d_r, a frozen one a_r·d_r
        dv[perm[r]] = (a_cur if st[r] == MOVING else hd[r]) * d[r]
    if frozen == 0:
        for r in range(nF):
            gs[r] = g[perm[r]] + a_cur * hd[r]
        return
    for i in range(pa.shape[0]):
        pa[i] = 0.0
        pb[i] = 0.0
    for r in range(nF):
        if st[r] == MOVING:
            pa[perm[r]] = d[r]
        else:
            d[r] = 0.0
    metric.mul_add(H, pa, pb)  # H d over the moving variables
    for r in range(nF):
        if st[r] == MOVING:
            hd[r] = pb[perm[r]] + rho * d[r]
    for i in range(pb.shape[0]):
        pb[i] = 0.0
    metric.mul_add(H, dv, pb)  # H Δx
    for r in range(nF):
        if st[r] == MOVING:
            i = perm[r]
            gs[r] = g[i] + pb[i] + rho * dv[i]


@jit
def _border(
    A: Matrix, tau: float, j: int | np.integer, q: int | np.integer, nF: int,
    perm: Int32Array, st: Int32Array, pa: FloatArray, z: FloatArray, G: FloatArray,
    prow: Int32Array,
) -> bool:  # fmt: skip
    """Make row ``j`` column ``q`` of the Gram factor ``UᵀDU = ĀĀᵀ`` (on the moving positions).

    With ``pa = A[j, S]`` (zero off ``S``), the factor is bordered by ``b = Ā pa``, ``γ = pa·pa``:
    ``Uᵀz = b``, new column ``D⁻¹z``, pivot ``δ = γ − zᵀD⁻¹z``. Returns ``False`` if the row is
    dependent on the rows before it (``δ`` below the rank threshold of the face factor,
    relative to ``γ``); the factor is then unchanged. Its ``N`` and ``Z`` columns follow in
    :func:`_columns`, once the path goes on.
    """
    q = int(q)
    data.row_gather(A, j, perm, nF, pa)
    gamma = 0.0
    for r in range(nF):
        if st[r] != MOVING:
            pa[r] = 0.0
        gamma += pa[r] * pa[r]
    if gamma == 0.0:
        return False
    for qq in range(q):
        z[qq] = data.row_dot_gather(A, np.int64(prow[qq]), perm, pa, nF)
    kernels.trsv_unit_t(G, q, z)
    delta = gamma
    for qq in range(q):
        delta -= z[qq] * z[qq] / G[qq, qq]
    if not (delta > kernels.dependent_tol2(G, q, tau, kernels.machine_eps(G)) * gamma):
        return False
    for qq in range(q):
        G[qq, q] = z[qq] / G[qq, qq]
    G[q, q] = delta
    prow[q] = j
    return True


@jit
def _columns(
    H: Metric, A: Matrix, rho: float, q: int | np.integer, nF: int,
    perm: Int32Array, st: Int32Array, pa: FloatArray, N: FloatArray, Z: FloatArray,
    thr: FloatArray, prow: Int32Array,
) -> None:  # fmt: skip
    """Build column ``q`` of ``N`` and ``Z`` for row ``prow[q]`` on the current ``S``.

    ``N = H̃Āᵀ`` on the moving positions (``O(n_F²)``), ``Z = AĀᵀ`` on the inactive rows
    (``O(m n_F)``).
    """
    nh = metric.rows(H)
    data.row_gather(A, np.int64(prow[q]), perm, nF, pa)
    for r in range(nF):
        if st[r] != MOVING:
            pa[r] = 0.0
    metric.prepare_gather(H, perm, pa, nF)
    for r in range(nF):
        if st[r] != MOVING:
            continue
        i = perm[r]
        s = rho * pa[r]
        if i < nh:
            s = metric.row_gather_dot(H, i, perm, pa, nF, s)
        N[r, q] = s
    for jj in range(Z.shape[0]):
        if thr[jj] >= 0.0:
            Z[jj, q] = data.row_dot_gather(A, jj, perm, pa, nF)


@jit
def _freeze(
    H: Metric, A: Matrix, tau: float, r: int | np.integer, kk: int | np.integer,
    nz: int | np.integer, nF: int, perm: Int32Array, st: Int32Array, d: FloatArray,
    hd: FloatArray, dy: FloatArray, thr: FloatArray, col: FloatArray, pv: FloatArray,
    G: FloatArray, N: FloatArray, Z: FloatArray, prow: Int32Array,
) -> bool:  # fmt: skip
    """Explicit state: position ``r`` (marked frozen) leaves ``S``.

    With ``ā = Ā[:, r]``: the Gram factor is downdated by ``āāᵀ`` (``False`` if the rows of the
    projection become dependent on ``S``), and the ``nz`` columns of ``N`` and ``Z`` built so
    far lose its term: ``N −= H̃[S, i] āᵀ``, ``Z −= A[:, i] āᵀ``. The direction loses ``d_r``:
    ``H̃d`` loses ``d_r H̃[S, i]`` and the rates ``d_r A[:, i]``.
    """
    kk = int(kk)
    nz = int(nz)
    nh = metric.rows(H)
    i = np.int64(perm[r])
    di = d[r]
    abar = pv[1]
    data.column(A, i, col)
    if kk > 0:
        for q in range(kk):
            abar[q] = col[prow[q]]
        tau2 = kernels.dependent_tol2(G, kk, tau, kernels.machine_eps(G))
        if kernels.dyadic_remove_row(G, kk, abar[:kk], 1.0, pv[2], pv[3], tau2) == 0.0:
            return False
    for t in range(nF):
        if st[t] != MOVING:
            continue
        hti = metric.entry(H, i, perm[t]) if i < nh else 0.0
        hd[t] -= di * hti
        nrow = N[t, :nz]
        for q in range(nz):
            nrow[q] -= hti * abar[q]
    for jj in range(col.shape[0]):
        aji = col[jj]
        if thr[jj] < 0.0 or aji == 0.0:
            continue
        dy[jj] -= di * aji
        zrow = Z[jj, :nz]
        for q in range(nz):
            zrow[q] -= aji * abar[q]
    d[r] = 0.0
    return True


@jit
def _project(
    A: Matrix, kk: int | np.integer, nF: int, perm: Int32Array, st: Int32Array,
    d: FloatArray, pa: FloatArray, dmu: FloatArray, G: FloatArray, prow: Int32Array,
) -> None:  # fmt: skip
    """Restore ``Ā d = 0``: ``Δμ = −(ĀĀᵀ)⁻¹Ā d`` from the exact residual, ``d += ĀᵀΔμ``."""
    kk = int(kk)
    for q in range(kk):
        dmu[q] = -data.row_dot_gather(A, np.int64(prow[q]), perm, d, nF)  # d is 0 off S
    kernels.ldl_solve(G, kk, dmu)
    for q in range(kk):
        data.row_gather(A, np.int64(prow[q]), perm, nF, pa)
        mq = dmu[q]
        for r in range(nF):
            if st[r] == MOVING:
                d[r] += pa[r] * mq


@jit
def _follow(
    kk: int | np.integer, nF: int, st: Int32Array, hd: FloatArray, dy: FloatArray,
    thr: FloatArray, dmu: FloatArray, N: FloatArray, Z: FloatArray,
) -> None:  # fmt: skip
    """``H̃d`` and the rates follow the correction: ``hd += NΔμ``, ``dy += ZΔμ``."""
    kk = int(kk)
    for r in range(nF):
        if st[r] != MOVING:
            continue
        nrow = N[r, :kk]
        s = 0.0
        for q in range(kk):
            s += nrow[q] * dmu[q]
        hd[r] += s
    for jj in range(Z.shape[0]):
        if thr[jj] < 0.0:
            continue
        zrow = Z[jj, :kk]
        s = 0.0
        for q in range(kk):
            s += zrow[q] * dmu[q]
        dy[jj] += s


@jit
def _advance(
    t: float, nF: int, perm: Int32Array, st: Int32Array, d: FloatArray,
    hd: FloatArray, dv: FloatArray, gs: FloatArray,
) -> None:  # fmt: skip
    """Explicit state: move along the current segment by ``t`` (displacement, gradient on ``S``)."""
    if t == 0.0:
        return
    for r in range(nF):
        if st[r] == MOVING:
            dv[perm[r]] += t * d[r]
            gs[r] += t * hd[r]


# --------------------------------------------------------------------------- rows
@jit
def _row_breakpoint(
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
def _advance_rows(dy: FloatArray, thr: FloatArray, y: FloatArray, t: float) -> None:
    """Advance the values of the moving inactive rows by a step ``t`` along the current segment."""
    if t == 0.0:
        return
    for j in range(dy.shape[0]):
        if thr[j] >= 0.0 and abs(dy[j]) > thr[j]:
            y[j] += t * dy[j]


@jit
def _next_tied(
    dy: FloatArray, thr: FloatArray, y: FloatArray, lo: FloatArray, hi: FloatArray,
    start: int | np.integer, tol: float,
) -> int:  # fmt: skip
    """First inactive row from ``start`` on that moves toward a bound within ``tol·max(1, |b|)``.

    ``-1`` if there is none.
    """
    for j in range(start, dy.shape[0]):
        s = dy[j]
        if thr[j] >= 0.0 and abs(s) > thr[j] and toward(y[j], lo[j], hi[j], s, tol) != FREE:
            return j
    return -1


@jit
def _activate_row(w: Workspace, thr: FloatArray, j: int | np.integer) -> None:
    """Row ``j`` reached the bound it moves toward: active there, ``y`` snapped, rate dropped."""
    n1 = n_vars(w)
    up = w.dy[j] > 0.0
    w.y[j] = w.ubA[j] if up else w.lbA[j]
    set_code(w, np.int64(n1 + j), np.int64(UPPER if up else LOWER))  # type: ignore[arg-type]
    thr[j] = -1.0
    w.dy[j] = 0.0


@jit
def _var_breakpoint(
    nF: int, perm: Int32Array, x: FloatArray, dv: FloatArray, lb: FloatArray, ub: FloatArray,
    d: FloatArray, t_best: float,
) -> tuple[float, int]:  # fmt: skip
    """Explicit state: the nearest bound of a moving variable from ``x + Δx``, if before ``t_best``.

    Returns ``(t, position)``, the position ``-1`` if none is nearer (``d`` is 0 off ``S``).
    """
    ev = -1
    for r in range(nF):
        di = d[r]
        if di == 0.0:
            continue
        i = perm[r]
        a = breakpoint_of(x[i] + dv[i], lb[i], ub[i], di, 0.0)
        if a < t_best:
            t_best = a
            ev = r
    return t_best, ev


@jit
def _segment(
    t_next: float, ev: int, first: bool | np.bool_, slope: float, curv: float
) -> tuple[float, int, float]:
    """Take the step along the current segment: to its interior minimizer, or to the next event.

    The minimizer is ``−slope/curv`` (``1`` on the first segment: the Newton step). Returns
    ``(t, ev, Δobjective)``: the step, the event (``-1`` if the minimizer comes first, which
    ends the path) and the change of the objective ``t·slope + ½t²·curv``.
    """
    if first:
        a_star = 1.0
    elif curv > 0.0:
        a_star = -slope / curv
    else:
        a_star = INF
    if ev < 0 or a_star <= t_next:
        t_next = a_star if a_star < INF else 0.0
        ev = -1
    return t_next, ev, t_next * slope + 0.5 * t_next * t_next * curv


# --------------------------------------------------------------------------- the search
@jit
def _lazy(
    H: Metric, A: Matrix, rho: float, n1: int, nF: int, k0: int, perm: Int32Array,
    pos: Int32Array, x: FloatArray, g: FloatArray, lb: FloatArray, ub: FloatArray, d: FloatArray,
    hd: FloatArray, gs: FloatArray, st: Int32Array, log: Int32Array, dy: FloatArray,
    thr: FloatArray, y: FloatArray, lbA: FloatArray, ubA: FloatArray, col: FloatArray,
    slope: float, curv: float,
) -> tuple[int, float, int, int, int, float, float, float, float]:  # fmt: skip
    """Follow the path in the lazy state, while its projection holds no row.

    The direction only loses the components of frozen variables, so breakpoints stay path
    parameters (``gs``), ``x`` and ``g`` are not touched, and freezing variable ``i`` needs only
    its terms ``(H̃d)_i`` and ``g_i`` there, sums over the variables frozen before it
    (``O(#frozen)``; their parameters are kept in ``hd``), plus ``O(m)`` for the rates of the
    rows. Runs until the path ends, or until an event needs the projection (a row, or any event
    on a face with rows): that event is returned, at the current point, for :func:`search`.

    Returns ``(ev, a_cur, frozen, moving, events, slope, curv, decrease, length)``: the pending
    event (a position, ``n1`` + a row, or ``-1`` if the path ended), the path parameter reached,
    the variables frozen, the positions still moving, the events so far (the pending one
    included), and the slope and curvature of the segment just travelled.
    """
    m = dy.shape[0]
    a_cur = 0.0
    frozen = 0
    moving = nF
    events = 0
    decrease = 0.0
    qp = metric.rows(H) > 0
    first = qp  # the Newton step; a segment of an LP has no minimizer
    while True:
        t_next = INF
        ev = -1
        for r in range(nF):
            if gs[r] < t_next:
                t_next = gs[r]
                ev = r
        if ev >= 0:
            t_next -= a_cur
        if m > 0:  # (a call with arrays costs a reference count each: none on a box QP)
            t_next, ev = _row_breakpoint(dy, thr, y, lbA, ubA, t_next, int(ev), n1)
        t_next, ev, change = _segment(t_next, ev, first, slope, curv)
        decrease -= change
        a_cur += t_next
        if m > 0:
            _advance_rows(dy, thr, y, t_next)
        if ev < 0:
            return -1, a_cur, frozen, moving, events, slope, curv, decrease, a_cur
        first = False
        events += 1
        if k0 > 0 or ev >= n1:
            return ev, a_cur, frozen, moving, events, slope, curv, decrease, a_cur
        r = ev
        i = perm[r]
        di = d[r]
        st[r] = UPPER if di > 0.0 else LOWER
        moving -= 1
        slope += t_next * curv  # the slope at the breakpoint, then without d_i
        su = 0.0  # Σ d_k H[k, i] and Σ d_k (a_cur − a_k) H[k, i] over the frozen k
        sg = 0.0
        for t in range(frozen if qp else 0):
            v = np.int64(log[t])  # (int32 like i: numba would inline metric.entry twice)
            rv = pos[v]
            h = metric.entry(H, i, v) * d[rv]
            su += h
            sg += h * (a_cur - hd[rv])
        u0 = hd[r]
        slope -= di * (g[i] + a_cur * u0 - sg)
        if qp:
            curv += di * (di * (metric.entry(H, i, i) + rho) - 2.0 * (u0 - su))
        hd[r] = a_cur  # (its parameter, for the displacement)
        log[frozen] = i
        frozen += 1
        gs[r] = INF
        if m > 0:  # the rates of the rows lose d_i
            data.column(A, np.int64(i), col)
            for jj in range(m):
                if thr[jj] >= 0.0:
                    dy[jj] -= di * col[jj]
        if slope >= 0.0 or moving == 0:
            return -1, a_cur, frozen, moving, events, slope, curv, decrease, a_cur


@jit
def _explicit(
    H: Metric, w: Workspace, rho: float, tol_primal: float, tau: float, capacity: int,
    thr: FloatArray, col: FloatArray, pa: FloatArray, pb: FloatArray, st: Int32Array, ev: int,
    a_cur: float,
    frozen: int, moving: int, events: int, decrease: float, length: float, dd0: float,
) -> tuple[int, float, float]:  # fmt: skip
    """Follow the path in the explicit state, from the pending event ``ev`` of :func:`_lazy` on.

    Makes the state explicit at the path parameter ``a_cur`` (:func:`_materialize`), puts the
    rows of the face into the Gram factor, then handles one event per turn: the variable
    freezes (:func:`_freeze`) or the row and its ties join (:func:`_border`); the direction is
    corrected (:func:`_project`) and ends the path unless it descends; ``N`` and ``Z`` follow
    (:func:`_columns`, :func:`_follow`); the next segment runs to its minimizer or the next
    event. Returns ``(events, decrease, length)`` of the whole path.
    """
    n1 = n_vars(w)
    nF = w.cnt[NF]
    k0 = w.cnt[K]
    m = w.dy.shape[0]
    A = w.A
    perm = w.perm
    x = w.x
    g = w.g
    d = w.d
    hd = w.hd
    dv = w.dv
    dy = w.dy
    y = w.y
    lbA = w.lbA
    ubA = w.ubA
    gs = w.w
    N = w.zb
    G = w.sb
    Z, pv, prow = explicit_views(w)
    _materialize(H, rho, a_cur, np.int64(frozen), nF, perm, st, d, hd, gs, g, dv, pa, pb)
    cap = row_cap(nF, capacity)
    for q in range(k0):
        prow[q] = w.rows[q]
    kk = 0  # rows of the projection (columns of the Gram factor)
    nz = 0  # of them, those with their columns of N and Z (built once the path goes on)
    for q in range(k0):  # the rows of the face, on S before this event
        if not _border(A, tau, np.int64(prow[q]), np.int64(q), nF, perm, st, pa, pv[1], G, prow):
            break
        kk += 1
    least = kernels.half_digits(eps_of(w))  # of ‖d₀‖, the shortest direction to follow
    while True:
        # The constraint of the event is activated in every case below. If the projection
        # cannot take it (the face rows dependent on S in the Euclidean metric, the projection
        # full, a dependent row), the path ends at it and the face update decides, as after a
        # step of the ratio test.
        ok = kk >= k0
        if ev < n1:
            r = ev
            st[r] = UPPER if d[r] > 0.0 else LOWER
            moving -= 1
            frozen_ok = ok and _freeze(
                H, A, tau, np.int64(r), np.int64(kk), np.int64(nz), nF, perm, st, d, hd, dy, thr,
                col, pv, G, N, Z, prow,
            )  # fmt: skip
            if not frozen_ok:
                break
        else:
            # The row, and every row tied with it (as rules.activate does after a step): all
            # active; each joins the projection while it can.
            j = ev - n1
            while j >= 0:
                _activate_row(w, thr, j)
                if (
                    ok
                    and kk < cap
                    and _border(A, tau, j, np.int64(kk), nF, perm, st, pa, pv[1], G, prow)
                ):
                    kk += 1
                else:
                    ok = False
                j = _next_tied(dy, thr, y, lbA, ubA, np.int64(0), tol_primal)
            if not ok:
                break
        if moving <= kk:  # Ā is square: the direction is 0, and _project would leave its rounding
            break
        # The new direction and its slope need only the Gram factor; the path ends here if it
        # does not descend. Otherwise H̃d and the rates follow, which needs N and Z.
        if kk > 0:
            _project(A, np.int64(kk), nF, perm, st, d, pa, pv[0], G, prow)
        slope = 0.0
        dd = 0.0
        for r in range(nF):
            di = d[r]
            if di != 0.0:  # (0 on the frozen positions, whose gs may still hold a breakpoint)
                slope += gs[r] * di
                dd += di * di
        if slope >= 0.0 or dd <= least * least * dd0:
            break
        if kk > 0:
            while nz < kk:
                _columns(H, A, rho, np.int64(nz), nF, perm, st, pa, N, Z, thr, prow)
                nz += 1
            _follow(np.int64(kk), nF, st, hd, dy, thr, pv[0], N, Z)
        curv = 0.0
        for r in range(nF):
            curv += d[r] * hd[r]
        # the next event from the current point
        t_next, ev = _var_breakpoint(nF, perm, x, dv, w.lb, w.ub, d, INF)
        if m > 0:  # (a call with arrays costs a reference count each: none on a box QP)
            t_next, ev = _row_breakpoint(dy, thr, y, lbA, ubA, t_next, int(ev), n1)
        t_next, ev, change = _segment(t_next, ev, np.bool_(False), slope, curv)
        decrease -= change
        length += t_next
        if m > 0:
            _advance_rows(dy, thr, y, t_next)
        _advance(t_next, nF, perm, st, d, hd, dv, gs)
        if ev < 0:
            break
        events += 1
    return events, decrease, length


@jit
def search(
    H: Metric,
    w: Workspace,
    rho: float,
    tol_primal: float,
    tol_dual: float,
    tau: float,
    capacity: int,
) -> tuple[bool, int, float]:
    """Move ``x`` along the projected path of the Newton direction ``w.d``; activate what it meets.

    Needs ``w.d``, ``w.hd`` (``= H̃d`` on the free variables) of :func:`face.newton_direction` on
    a face where :func:`applies` holds. The variables and rows that reach a bound (and ties
    within ``tol_primal·max(1, |bound|)``) join the working set at it; the factor follows in
    :func:`face.transition`. An inactive row does not move if its rate is below the rounding of
    the product ``A_j d``, as in :func:`rules.directions`. ``tau`` is the rank threshold of the
    face factor.

    The path starts in the lazy state (:func:`_lazy`); the first event that needs the
    projection makes the state explicit (:func:`_materialize`), and the loop below carries it.

    Returns ``(progress, activated, length)``: whether the objective fell by more than
    ``tol_dual·max(1, |obj|)`` (the stall test of :func:`rules.step`), the number of
    constraints activated, and the length of the path (1 for an unblocked Newton step; 0 if a
    constraint was already at its bound along ``d``).

    Overwrites ``d`` and ``hd`` once an event happens (an unblocked Newton step leaves them), and
    uses as scratch ``w`` (lazy: breakpoints; explicit: the gradient on ``S``), ``dv``
    (displacement by variable, then ``A d`` of the rows) and the path buffers of the workspace.
    """
    n1 = n_vars(w)
    nF = w.cnt[NF]
    k0 = w.cnt[K]
    m = w.dy.shape[0]
    A = w.A
    perm = w.perm
    x = w.x
    g = w.g
    d = w.d
    hd = w.hd
    dv = w.dv
    dy = w.dy
    y = w.y
    lbA = w.lbA
    ubA = w.ubA
    gs = w.w  # lazy: breakpoint of each position as a path parameter; explicit: gradient on S
    thr, col, pa, pb = views(w)
    st, log = state_views(w)
    obj = objective(w)
    for i in range(n1):
        dv[i] = 0.0
    slope = 0.0
    curv = 0.0
    dd0 = 0.0
    lp = metric.rows(H) == 0
    for r in range(nF):
        i = perm[r]
        di = d[r]
        st[r] = MOVING
        if lp:  # H d = 0: the objective is linear on every segment
            hd[r] = 0.0
        slope += g[i] * di
        curv += di * hd[r]
        dd0 += di * di
        gs[r] = breakpoint_of(x[i], w.lb[i], w.ub[i], di, 0.0) if di != 0.0 else INF
    own = ROUNDING * eps_of(w)
    for j in range(m):
        dy[j] = 0.0
        thr[j] = -1.0
        if w.ws[n1 + j] != FREE:
            continue
        s, sabs = data.row_dot_gather_abs(A, np.int64(j), perm, d, nF)
        dy[j] = s
        thr[j] = own * sabs
    ev, a_cur, frozen, moving, events, slope, curv, decrease, length = _lazy(
        H, A, rho, n1, nF, k0, perm, w.pos, x, g, w.lb, w.ub, d, hd, gs, st, log, dy, thr, y,
        lbA, ubA, col, slope, curv,
    )  # fmt: skip
    if ev < 0:
        return _finish(H, w, thr, st, rho, tol_primal, tol_dual, obj, decrease, events,
                       np.bool_(True), a_cur, length)  # fmt: skip
    events, decrease, length = _explicit(
        H, w, rho, tol_primal, tau, capacity, thr, col, pa, pb, st, int(ev), a_cur, int(frozen),
        int(moving), int(events), decrease, length, dd0,
    )  # fmt: skip
    return _finish(H, w, thr, st, rho, tol_primal, tol_dual, obj, decrease, events,
                   np.bool_(False), a_cur, length)  # fmt: skip


@jit
def _finish(
    H: Metric,
    w: Workspace,
    thr: FloatArray,
    st: Int32Array,
    rho: float,
    tol_primal: float,
    tol_dual: float,
    obj: float,
    decrease: float,
    events: int,
    lazy: bool | np.bool_,
    a_cur: float,
    length: float,
) -> tuple[bool, int, float]:
    """Ties at the end, the snap of the frozen variables, then ``x`` and ``g``.

    ``y`` of the inactive rows was advanced segment by segment (``y += t·A d``, as
    :func:`rules.step` does), and is refreshed exactly where the engine refreshes it.

    A path that ended in the lazy state first gets its displacement: ``a_cur·d_r`` for a moving
    variable, ``a_r·d_r`` for a frozen one (``hd[r]`` holds its parameter ``a_r``).
    """
    nF = w.cnt[NF]
    nh = metric.rows(H)
    x = w.x
    if lazy:
        for r in range(nF):
            w.dv[w.perm[r]] = (a_cur if st[r] == MOVING else w.hd[r]) * w.d[r]
    activated = events
    for r in range(nF):  # a moving variable that ended within tolerance of its bound: a tie
        if st[r] != MOVING:
            continue
        di = w.d[r]
        if di == 0.0:
            continue
        i = w.perm[r]
        code = toward(x[i] + w.dv[i], w.lb[i], w.ub[i], di, tol_primal)
        if code != FREE:
            st[r] = code
            activated += 1
    j = _next_tied(w.dy, thr, w.y, w.lbA, w.ubA, np.int64(0), tol_primal)  # the same for the rows
    while j >= 0:
        _activate_row(w, thr, j)
        activated += 1
        j = _next_tied(w.dy, thr, w.y, w.lbA, w.ubA, j + 1, tol_primal)
    for r in range(nF):
        code = st[r]
        i = w.perm[r]
        if code == MOVING:
            x[i] += w.dv[i]
            continue
        bound = w.ub[i] if code == UPPER else w.lb[i]  # frozen: to the bound exactly
        w.dv[i] = bound - x[i]
        x[i] = bound
        set_code(w, np.int64(i), np.int64(UPPER if code == UPPER else LOWER))  # type: ignore[arg-type]
    metric.mul_add(H, w.dv, w.g)  # g += H Δx (the rows of H are the columns: H is symmetric)
    for i in range(nh):
        w.g[i] += rho * w.dv[i]
    return made_progress(decrease, obj, tol_dual), activated, length
