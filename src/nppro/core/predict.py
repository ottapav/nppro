"""Prediction of the working set: block changes of rows and bounds before the first face.

The engine changes many bounds per Newton solve, but with many active rows only about one row:
a row that joins the projection costs as much as a factor update (ROADMAP §4.3). This module
finds the working set of a QP or LP with rows in few Newton solves, and the engine starts from it.
It makes the rows penalties, so that they cost what bounds cost. A pass minimizes

    ½xᵀ(H + ρI)x + fkᵀx + Σ_j ½σ_j dist(a_jᵀx + λ_j/σ_j, [lbA_j, ubA_j])²    over the box

and then takes ``λ_j ← σ_j·(signed distance)``: the proximal method of multipliers (Rockafellar
1976; with ``ρ = 0``, the augmented Lagrangian method). The centre ``x_k`` of the proximal term,
part of ``fk``, moves with the passes.

**The weights.** A strictly convex ``H`` needs no ``ρ``. For the others, LPs (``H = 0``) and
semidefinite QPs, the method converges for any positive weights, so they are chosen for the
arithmetic. ``ρ`` starts large (``PREDICT_WEIGHT``), which makes a pass easy, falls after easy
passes (:func:`_next_weight`) and rises after one that breaks down. Every pass is solved before
the multipliers and weights change: an unfinished one says little about either. The violation is no
measure of progress, as it need not fall from pass to pass. The passes end when the proximal
term no longer moves the solution (``ρ‖x − x_k‖`` small), not at the first feasible point, which
can be far from optimal; or when ``x`` stands still and the change of
the multipliers proves that the rows are inconsistent (:func:`_inconsistent`), which leaves the
problem to Phase I. The penalties are bounded by ``ρ·ε^PREDICT_MAX_RATIO``: far beyond,
``H + ρI + Σσaaᵀ`` cannot be factored. And a pass ends at its rounding floor: ``σ_j`` multiplies
the error of ``a_jᵀx``. The weights are those of the prediction; the engine keeps its own.

A row with a finite weight ``w.cap`` (an exact penalty, :mod:`nppro.core.penalty`) has a
multiplier of at most that size: farther out its cost goes on linearly.

One pass is the method of the engine on a box problem, with the same two ideas:

* **Exact projected line search** (:func:`_search`). Along the projected Newton direction the
  objective is piecewise quadratic. A variable that meets its bound stops; a row that meets a
  bound of its range only starts or stops to count, so the slope is continuous there and the
  search goes on through it. Either event costs ``O(n + m)``; one Newton solve passes many.
* **Proportioning**. Wrongly held bounds are released together, when their gradient outweighs
  the free one.

A pass is a strictly convex, piecewise quadratic function. A full Newton step that crosses no
event stays on one quadratic piece and ends at its minimizer, so if no bound is wrongly held
there, the pass is solved, whatever rounding leaves of its gradient. The Newton matrix is that of
the piece on which the search ended. Read from ``y`` instead, a row that rounding puts back on its
bound would not count, and the same step would come again. A pass takes finitely many steps, but
they can be tiny on a badly conditioned one: a pass that is not solved after as many Newton solves
as there are variables and rows ends the prediction, and nothing is taken from it.

The Newton matrix ``H_F + ρI + Σ σ_j a_j a_jᵀ`` (free variables ``F``, rows outside their
range) is held as ``UᵀDU`` in the buffer ``W`` of the face factor: built anew for a pass, and
then updated by dyadic rotations, one per row or variable that changed. A sum of squares has no
dependent rows, so nothing here can degenerate. If ``H`` and ``A`` are sparse enough, the same step
comes from a sparse factor instead (:mod:`nppro.core.ldl`), which is computed anew each time.

The rows with a multiplier and the variables at a bound are the predicted working set. The
face factor of it moves ``x`` onto the active rows (:func:`face.restore`); if that point is
feasible, or ``x`` itself after a pass, the engine starts there, usually at the solution. The
prediction cannot give a wrong answer: the engine decides and checks as from any other start,
and if no pass leads to a feasible point, ``x`` is put back and the solve goes on as without
prediction (Phase I if ``x`` is infeasible).
"""

from __future__ import annotations

import numpy as np

from nppro.core import certificate, data, face, kernels, ldl, metric, path, rules, wset
from nppro.core.arrays import FloatArray
from nppro.core.data import Matrix
from nppro.core.jit import TRACE, clock, jit, jit_inline, plain_int
from nppro.core.metric import Metric
from nppro.core.settings import (
    INF,
    PREDICT_EASY,
    PREDICT_FAST_GROWTH,
    PREDICT_GROWTH,
    PREDICT_LOWER,
    PREDICT_MAX_FAILS,
    PREDICT_MAX_PASSES,
    PREDICT_MAX_RATIO,
    PREDICT_NEAR,
    PREDICT_NOISE,
    PREDICT_PASS_TOL,
    PREDICT_PIVOT,
    PREDICT_RAISE,
    PREDICT_SETTLED,
    PREDICT_SHARE,
    PREDICT_SHRINK,
    PREDICT_SLOW,
    PREDICT_UPDATE_COST,
    PREDICT_VERY_EASY,
    PREDICT_WEIGHT,
)
from nppro.core.workspace import (
    EV_PREDICTION,
    EV_SOLVES,
    INTERRUPT,
    NO_LIMIT,
    ROW_BLOCK,
    Params,
    Workspace,
    eps_of,
    n_vars,
)

NO_FACTOR, EMPTY = plain_int(-1), plain_int(0)  # counts, not literals (jit)

#: How a search ended: without a minimum, after an event, or with the Newton step of one piece.
UNBOUNDED, CROSSED, FULL_STEP = 0, 1, 2


# --------------------------------------------------------------------------- the Newton matrix
@jit
def _add_block(W: FloatArray, Z: FloatArray, b: int, nF: int) -> None:
    """``W[:nF,:nF] += ZᵀZ`` (upper triangle) for the ``b`` rows of ``Z``, eight at a time."""
    q = 0
    while q + 7 < b:
        z0, z1, z2, z3 = Z[q, :nF], Z[q + 1, :nF], Z[q + 2, :nF], Z[q + 3, :nF]
        z4, z5, z6, z7 = Z[q + 4, :nF], Z[q + 5, :nF], Z[q + 6, :nF], Z[q + 7, :nF]
        for r in range(nF):
            a0, a1, a2, a3 = z0[r], z1[r], z2[r], z3[r]
            a4, a5, a6, a7 = z4[r], z5[r], z6[r], z7[r]
            row = W[r, r:nF]
            t0, t1, t2, t3 = z0[r:], z1[r:], z2[r:], z3[r:]
            t4, t5, t6, t7 = z4[r:], z5[r:], z6[r:], z7[r:]
            for c in range(row.shape[0]):
                row[c] += (
                    a0 * t0[c] + a1 * t1[c] + a2 * t2[c] + a3 * t3[c]
                    + a4 * t4[c] + a5 * t5[c] + a6 * t6[c] + a7 * t7[c]
                )  # fmt: skip
        q += 8
    for q1 in range(q, b):
        z = Z[q1, :nF]
        for r in range(nF):
            a = z[r]
            if a != 0.0:
                row = W[r, r:nF]
                t = z[r:]
                for c in range(row.shape[0]):
                    row[c] += a * t[c]


@jit_inline
def _enter(
    W: FloatArray, Z: FloatArray, weights: FloatArray, b: int, nF: int, rotate: bool
) -> None:
    """Add the ``b`` rows of ``Z`` with their weights to the factor ``W``, or to the matrix."""
    if rotate:
        kernels.dyadic_add_rows(W, nF, Z, weights, b, nF, kernels.FULL_ROWS)
        return
    for q in range(b):
        s = np.sqrt(weights[q])
        z = Z[q]
        for r in range(nF):
            z[r] *= s
    _add_block(W, Z, b, nF)


@jit
def _build(
    H: Metric, A: Matrix, w: Workspace, rho: float, sig: FloatArray, active: FloatArray, nF: int
) -> bool:
    """Factor ``H_F + ρI + Σ σ_j a_j a_jᵀ`` over the rows with ``active ≠ 0`` into ``W``.

    ``F = perm[:nF]``. For least squares the rows are rotated into the factor of ``H`` (no
    product ``CᵀC``); else the matrix is formed in blocks of rows and eliminated.
    """
    W, perm = w.W, w.perm
    Z, weights = w.zb.reshape((ROW_BLOCK, W.shape[0])), w.sb[0]
    rotate = metric.refines_by_step(H)
    if rotate:
        if metric.ldl_inplace(H, perm, nF, rho, W) != 0:
            return False
    else:
        metric.gather(H, perm, nF, rho, W)
    b = EMPTY
    for j in range(active.shape[0]):
        if active[j] == 0.0:
            continue
        z = Z[b]
        data.row_gather(A, np.int64(j), perm, nF, z)
        weights[b] = sig[j]
        b += 1
        if b == ROW_BLOCK:
            _enter(W, Z, weights, b, nF, rotate)
            b = EMPTY
    _enter(W, Z, weights, b, nF, rotate)
    if rotate:
        return True
    return bool(metric.eliminate(H, perm, nF, rho, W) == 0)


@jit
def _update(
    H: Metric, A: Matrix, w: Workspace, rho: float, sig: FloatArray, active: FloatArray,
    held: FloatArray, free: FloatArray, nF: int, work: FloatArray,
) -> int:  # fmt: skip
    """Bring the factor to the rows ``active`` and the variables ``free`` (flags, 0 or not).

    ``held`` flags the rows it holds. The rows enter first and leave after the variables did,
    which keeps the matrix far from singular. Returns the number of free variables, or ``-1`` if
    a rebuild is cheaper or an update would lose too many digits.
    """
    n1 = n_vars(w)
    m = active.shape[0]
    W, perm, pos = w.W, w.perm, w.pos
    changes = 0
    count = 0
    for j in range(m):
        if active[j] != 0.0:
            count += 1
        if (active[j] != 0.0) != (held[j] != 0.0):
            changes += 1
    for i in range(n1):
        if (free[i] != 0.0) != (pos[i] >= 0):
            changes += 1
    if PREDICT_UPDATE_COST * changes > nF // 3 + count:
        return -1
    least = PREDICT_PIVOT * kernels.machine_eps(W)
    nh = metric.rows(H)
    v, z = work[:n1], work[n1 : 2 * n1]
    for j in range(m):
        if active[j] != 0.0 and held[j] == 0.0:
            data.row_gather(A, np.int64(j), perm, nF, v)
            kernels.dyadic_add_row(W, nF, v[:nF], np.float64(sig[j]))
            held[j] = 1.0
    for i in range(n1):  # variables that leave: the row left over is not needed
        p = np.int64(pos[i])
        if p >= 0 and free[i] == 0.0:
            kernels.dyadic_delete(W, p, nF, W, n1, n1)  # type: ignore[arg-type]
            for r in range(p, nF - 1):
                perm[r] = perm[r + 1]
                pos[perm[r]] = r
            pos[i] = -1
            nF -= 1
    for j in range(m):
        if active[j] == 0.0 and held[j] != 0.0:
            data.row_gather(A, np.int64(j), perm, nF, v)
            if kernels.dyadic_remove_row(W, nF, v[:nF], np.float64(sig[j]), z, w.d, least) == 0.0:
                return -1
            held[j] = 0.0
    for i in range(n1):  # variables that enter: a new last column
        if free[i] == 0.0 or pos[i] >= 0:
            continue
        for r in range(nF):
            v[r] = metric.entry(H, perm[r], i) if i < nh else 0.0
        dd = rho + (metric.entry(H, i, i) if i < nh else 0.0)
        for j in range(m):
            if held[j] != 0.0:
                a = data.entry(A, j, i)
                if a != 0.0:
                    data.row_gather_axpy(A, np.int64(j), perm, sig[j] * a, v, nF)
                    dd += sig[j] * a * a
        kernels.trsv_unit_t(W, nF, v)
        g = dd
        for r in range(nF):
            g -= v[r] * v[r] / W[r, r]
        if not g > least * dd:
            return -1
        for r in range(nF):
            W[r, nF] = v[r] / W[r, r]
            W[nF, r] = 0.0
        W[nF, nF] = g
        perm[nF] = i
        pos[i] = nF
        nF += 1
    return nF


@jit
def _dense_newton(
    H: Metric, A: Matrix, w: Workspace, rho: float, sig: FloatArray, active: FloatArray,
    held: FloatArray, g: FloatArray, d: FloatArray, nF: int, work: FloatArray, t: FloatArray,
) -> int:  # fmt: skip
    """Take the Newton step with the dense matrix in ``W``; arguments as :func:`ldl.newton`.

    ``nF``: the variables that the matrix of the last solve holds, ``-1`` if there is none.
    Returns their number now, or ``-1`` if the matrix cannot be factored. ``t`` is scratch.
    """
    n1 = n_vars(w)
    perm, pos = w.perm, w.pos
    if nF >= 0:
        nF = _update(H, A, w, rho, sig, active, held, d, nF, work)
    if nF < 0:
        nF = EMPTY
        for i in range(n1):
            pos[i] = -1
            if d[i] != 0.0:
                perm[nF] = i
                pos[i] = nF
                nF += 1
        if not _build(H, A, w, rho, sig, active, nF):
            return -1
        for j in range(active.shape[0]):
            held[j] = 1.0 if active[j] != 0.0 else 0.0
    for r in range(nF):
        t[r] = -g[perm[r]]
    kernels.ldl_solve(w.W, nF, t)
    for i in range(n1):
        d[i] = 0.0
    for r in range(nF):
        d[perm[r]] = t[r]
    return nF


# --------------------------------------------------------------------------- the line search
@jit
def _miss(y: float, lo: float, hi: float) -> float:
    """Signed distance of ``y`` to the range ``[lo, hi]``."""
    if y < lo:
        return y - lo
    if y > hi:
        return y - hi
    return 0.0


@jit
def _push(z: float, lo: float, hi: float, sig: float, cap: float) -> float:
    """Multiplier of a row of value ``z``: ``σ·distance``, at most the weight ``cap`` in size."""
    return min(max(sig * _miss(z, lo, hi), -cap), cap)


@jit
def _reach(cap: float, sig: float) -> float:
    """Distance at which the multiplier ``σ·distance`` of a row reaches its weight."""
    return INF if cap == INF or sig == 0.0 else cap / sig


@jit
def _next_bound(w: Workspace, j: int, z: float, side: float, sig: float) -> float:
    """Step to the next point where the cost of row ``j``, of value ``z``, changes its formula.

    ``side``: 0 inside the range (no cost), ±1 outside (quadratic), ±2 farther out than ``_reach``
    (linear: a penalized row whose multiplier is at its weight).
    """
    rate, lo, hi, reach = w.dy[j], w.lbA[j], w.ubA[j], _reach(w.cap[j], sig)
    if rate == 0.0:
        return INF
    if rate > 0.0:
        b = lo - reach if side == -2.0 else (lo if side == -1.0 else hi)
        if side == 1.0:
            b = hi + reach
        if side == 2.0:
            return INF
    else:
        b = hi + reach if side == 2.0 else (hi if side == 1.0 else lo)
        if side == -1.0:
            b = lo - reach
        if side == -2.0:
            return INF
    return INF if abs(b) == INF else max((b - z) / rate, 0.0)


@jit
def _search(
    H: Metric, w: Workspace, rho: float, sig: FloatArray, shift: FloatArray, side: FloatArray,
    tx: FloatArray, ty: FloatArray, col: FloatArray, q: FloatArray, d: FloatArray,
    hd: FloatArray,
) -> int:  # fmt: skip
    """Exact minimizer of the pass along the projected direction ``d`` from ``w.x``.

    ``q`` is the gradient of the quadratic, ``hd = (H + ρI)d``, ``w.y = Ax`` and ``w.dy = Ad``;
    all follow the search. ``tx`` and ``ty`` hold the path parameter of the next event of every
    variable and row, so an event only recomputes what it changes: a row its own, a variable
    that stops the rows it moved. Returns ``UNBOUNDED`` if the objective falls without bound,
    ``FULL_STEP`` if ``d`` was the Newton step of the piece that the search stayed on, else
    ``CROSSED``.
    """
    x, y, dy, lb, ub, lbA, ubA, cap = w.x, w.y, w.dy, w.lb, w.ub, w.lbA, w.ubA, w.cap
    n = n_vars(w)
    m = y.shape[0]
    nh = metric.rows(H)
    slope = 0.0
    curv = 0.0
    moving = EMPTY  # variables
    status = FULL_STEP
    for i in range(n):
        tx[i] = INF
        if d[i] != 0.0:
            moving += 1
            tx[i] = ((ub[i] if d[i] > 0.0 else lb[i]) - x[i]) / d[i]
        slope += q[i] * d[i]
        curv += hd[i] * d[i]
    for j in range(m):
        z = y[j] + shift[j]
        r = dy[j]
        counted = side[j] != 0.0  # in the Newton matrix
        side[j] = 0.0
        if z < lbA[j] or (z == lbA[j] and r < 0.0):
            side[j] = -1.0
        elif z > ubA[j] or (z == ubA[j] and r > 0.0):
            side[j] = 1.0
        if side[j] != 0.0:
            push = _push(z, lbA[j], ubA[j], sig[j], cap[j])
            force = sig[j] * abs(_miss(z, lbA[j], ubA[j]))  # without the limit
            if force > cap[j] or (force == cap[j] and not push * r < 0.0):
                side[j] *= 2.0
            slope += push * r
            if abs(side[j]) == 1.0:
                curv += sig[j] * r * r
        if counted != (abs(side[j]) == 1.0):
            status = CROSSED
        ty[j] = _next_bound(w, j, np.float64(z), side[j], sig[j])
    t = 0.0
    for _ in range(10 * (n + m) + 1):  # a row passes at most four such points
        if slope >= 0.0 or moving == 0:  # (without motion the slope is rounding)
            break
        nearest = INF
        e = -1
        for i in range(n):
            if tx[i] < nearest:
                nearest = tx[i]
                e = i
        for j in range(m):
            if ty[j] < nearest:
                nearest = ty[j]
                e = n + j
        t_min = t - slope / curv if curv > 0.0 else INF
        step = min(t_min, nearest) - t
        if step == INF:
            return UNBOUNDED
        for i in range(n):
            x[i] += step * d[i]
            q[i] += step * hd[i]
        for j in range(m):
            y[j] += step * dy[j]
        if t_min <= nearest:
            break
        status = CROSSED
        slope += step * curv
        t = nearest
        if e >= n:  # a row starts or stops to count
            j = e - n
            up = dy[j] > 0.0
            c = sig[j] * dy[j] * dy[j]
            reach = _reach(cap[j], sig[j])
            old = side[j]
            side[j] = old + 1.0 if up else old - 1.0
            curv += c if abs(side[j]) == 1.0 else -c
            outer = max(abs(old), abs(side[j])) == 2.0  # where the cost turns linear, or a bound
            if old + side[j] < 0.0:
                b = lbA[j] - reach if outer else lbA[j]
            else:
                b = ubA[j] + reach if outer else ubA[j]
            y[j] = b - shift[j]
            ty[j] = t + _next_bound(w, j, np.float64(b), side[j], sig[j])
            continue
        # variable e stops: the slope and the curvature lose its terms
        di = d[e]
        x[e] = ub[e] if di > 0.0 else lb[e]
        ge = q[e]
        he = hd[e]
        hee = rho
        if e < nh:
            hee += metric.entry(H, e, e)
            metric.column_axpy(H, e, -di, hd)
        hd[e] -= rho * di
        data.column(w.A, np.int64(e), col)
        for j in range(m):
            a = col[j]
            if a == 0.0:
                continue
            if side[j] != 0.0:
                ge += a * _push(y[j] + shift[j], lbA[j], ubA[j], sig[j], cap[j])
            if abs(side[j]) == 1.0:
                he += sig[j] * a * dy[j]
                hee += sig[j] * a * a
            dy[j] -= di * a
            ty[j] = t + _next_bound(w, j, np.float64(y[j] + shift[j]), side[j], sig[j])
        slope -= di * ge
        curv += di * (di * hee - 2.0 * he)
        d[e] = 0.0
        tx[e] = INF
        moving -= 1
    return status


# --------------------------------------------------------------------------- one pass
@jit
def _minimize_pass(
    H: Metric, w: Workspace, rho: float, p: Params, sig: FloatArray, shift: FloatArray,
    side: FloatArray, col: FloatArray, tol: float, tol_min: float, budget: int,
) -> int:  # fmt: skip
    """Minimize one pass over the box from ``w.x`` to the residual ``tol``.

    A pass is also solved after a full Newton step that leaves no bound to release. Returns the
    number of Newton solves, or ``-1`` if it stopped without a minimizer: a broken
    factor, an unbounded pass, the time limit or an interrupt. ``w.y = Ax`` on return.
    """
    n1 = n_vars(w)
    n = n1 - 1
    m = w.A.shape[0]
    A, x, lb, ub = w.A, w.x, w.lb, w.ub
    q, g, d, hd, tx = w.g, w.tmp, w.dv[:n1], w.hd, w.w
    eps = eps_of(w)
    held, ty, _, _ = path.views(w)
    work = w.rb.reshape(n1 * ROW_BLOCK)
    metric.gradient_term(H, x, q)
    for i in range(n1):
        q[i] = (q[i] if i < metric.rows(H) else 0.0) + rho * x[i] + w.fk[i]
    data.mul(A, x, n1, w.y)
    nF = NO_FACTOR
    full = False  # the last step was the full Newton step of one piece
    for solves in range(budget):
        for i in range(n1):
            g[i] = q[i]
        for j in range(m):
            col[j] = _push(w.y[j] + shift[j], w.lbA[j], w.ubA[j], sig[j], w.cap[j])
            if solves == 0:
                side[j] = 0.0 if abs(col[j]) >= w.cap[j] else col[j]  # has curvature
            else:  # as the search ended: at the bound of a row, y does not tell the side
                side[j] = 1.0 if abs(side[j]) == 1.0 else 0.0
        data.mul_t_add(A, col, n1, g)
        noise = 0.0  # the rounding error of Ax, as the penalties amplify it
        for j in range(m):
            if side[j] != 0.0:
                noise = max(noise, sig[j] * (abs(w.y[j]) + abs(shift[j])))
        phi = 0.0  # the largest gradient of a free variable, and of a wrongly held one
        beta = 0.0
        for i in range(n):
            if lb[i] < x[i] < ub[i]:
                phi = max(phi, abs(g[i]))
            elif lb[i] < ub[i] and (
                (x[i] <= lb[i] and g[i] < 0.0) or (x[i] >= ub[i] and g[i] > 0.0)
            ):
                beta = max(beta, abs(g[i]))
        if solves == 0:
            tol = max(tol_min, min(tol, PREDICT_PASS_TOL * max(phi, beta)))
        if max(phi, beta) <= max(tol, PREDICT_NOISE * eps * noise) or (full and beta <= phi):
            return solves
        if p.deadline < INF or p.interruptible:
            now = clock()  # also lets Python run a pending signal handler
            if now > p.deadline or w.cnt[INTERRUPT] != 0:
                return -1
        d[n] = 0.0
        for i in range(n):  # the variables of the Newton solve
            free = lb[i] < x[i] < ub[i]
            if not free and beta > phi and lb[i] < ub[i]:
                free = bool(g[i] < 0.0) if x[i] <= lb[i] else bool(g[i] > 0.0)
            d[i] = 1.0 if free else 0.0
        if w.plan.shape[0] > 0:
            if not ldl.newton(H, A, w.W, w.plan, rho, sig, side, g, d):
                return -1
        else:
            nF = _dense_newton(H, A, w, rho, sig, side, held, g, d, nF, work, tx)
            if nF < 0:
                return -1
        clipped = False
        for i in range(n1):  # a variable that would leave its bound the wrong way stays
            if (x[i] <= lb[i] and d[i] < 0.0) or (x[i] >= ub[i] and d[i] > 0.0):
                d[i] = 0.0
                clipped = True
        for i in range(n1):
            hd[i] = rho * d[i]
        metric.mul_add(H, d, hd)
        data.mul(A, d, n1, w.dy)
        w.cnt[EV_PREDICTION] += 1
        w.cnt[EV_SOLVES] += 1
        status = _search(H, w, rho, sig, shift, side, tx, ty, col, q, d, hd)
        if status == UNBOUNDED:
            return -1
        full = status == FULL_STEP and not clipped
    return budget


# --------------------------------------------------------------------------- the passes
@jit
def _codes(w: Workspace) -> tuple[int, int]:
    """Working set from ``x`` and the sign of ``lam_A``; return its (free variables, rows)."""
    n1 = n_vars(w)
    free = 0
    rows = 0
    for i in range(n1):
        code = wset.TO_FREE
        if w.lb[i] == w.ub[i]:
            code = wset.TO_FIXED
        elif w.x[i] <= w.lb[i]:
            code = wset.TO_LOWER
        elif w.x[i] >= w.ub[i]:
            code = wset.TO_UPPER
        else:
            free += 1
        wset.set_code(w, i, code)
    for j in range(w.lam_A.shape[0]):
        code = wset.TO_FREE
        if w.lbA[j] == w.ubA[j]:
            code = wset.TO_FIXED
        elif w.lam_A[j] != 0.0 and abs(w.lam_A[j]) < w.cap[j]:
            code = wset.TO_LOWER if w.lam_A[j] < 0.0 else wset.TO_UPPER
        if code != wset.TO_FREE:
            rows += 1
        wset.set_code(w, n1 + j, code)
    return free, rows


@jit
def _violation(w: Workspace) -> float:
    """Largest violation of a row by ``w.y``, relative to ``max(1, |bound|)``.

    A penalized row whose multiplier is at its weight is meant to be violated.
    """
    out = 0.0
    for j in range(w.y.shape[0]):
        v = _miss(w.y[j], w.lbA[j], w.ubA[j])
        if v != 0.0 and abs(w.lam_A[j]) < w.cap[j]:
            b = w.lbA[j] if v < 0.0 else w.ubA[j]
            out = max(out, abs(v) / max(1.0, abs(b)))
    return out


@jit
def _inconsistent(w: Workspace, sig: FloatArray, tol: float) -> bool:
    """Whether the violation of the rows by ``w.y`` proves that no point of the box satisfies them.

    A pass adds ``σ_j·(signed distance)`` to the multipliers. On an infeasible problem ``x``
    settles, and this sum of rows is a Farkas certificate, with its negative on the bounds. It is
    written to ``w.cert``. A penalized row (finite ``w.cap``) may be violated and proves nothing.
    """
    n1 = n_vars(w)
    m = w.y.shape[0]
    c = w.cert
    size = 0.0
    for j in range(m):
        hard = w.cap[j] == INF
        c[n1 + j] = sig[j] * _miss(w.y[j], w.lbA[j], w.ubA[j]) if hard else 0.0
        size = max(size, abs(c[n1 + j]))
    if size == 0.0:
        return False
    for j in range(m):
        c[n1 + j] /= size
    c[n1 - 1] = 0.0
    for i in range(n1 - 1):
        s = 0.0
        for q in range(data.col_begin(w.A, i), data.col_end(w.A, i)):
            s -= data.col_val(w.A, i, q) * c[n1 + data.col_row(w.A, i, q)]
        on_infinite = w.ub[i] == INF if s > 0.0 else w.lb[i] == -INF
        c[i] = 0.0 if on_infinite and abs(s) <= tol else s  # rounding, see fill_multipliers
    return certificate.farkas_ok(w, tol)


@jit
def has_multipliers(w: Workspace) -> bool:
    """Whether the workspace holds the multipliers of an earlier solve (a warm start)."""
    for j in range(w.lam_A.shape[0]):
        if w.lam_A[j] != 0.0:
            return True
    for i in range(w.lam_x.shape[0]):  # noqa: SIM110 (explicit loop: compiled code)
        if w.lam_x[i] != 0.0:
            return True
    return False


@jit
def _next_weight(rho: float, solves: int, least: float) -> float:
    """Proximal weight after a pass of ``solves`` Newton solves: smaller after an easy one."""
    if solves > PREDICT_EASY:
        return rho
    shrink = PREDICT_SHRINK if solves > PREDICT_VERY_EASY else PREDICT_SHRINK * PREDICT_SHRINK
    return max(rho * shrink, least)


@jit
def working_set(H: Metric, w: Workspace, rho: float, p: Params, max_iter: int) -> bool:
    """Predict the working set from ``w.x`` and the multipliers ``w.lam_A`` (0 at a cold start).

    ``True``: ``w.ws`` is the predicted working set and ``w.x`` feasible, or within
    ``PREDICT_NEAR`` of it (the driver moves it onto its active rows). ``False``: ``w.x`` is as
    it was, ``w.ws`` is undefined and the face factor empty. At most ``max_iter``
    Newton solves. ``rho`` is the engine's weight: 0 for a positive definite ``H`` and an LP.
    """
    n1 = n_vars(w)
    m = w.A.shape[0]
    nh = metric.rows(H)
    lam, sig, shift, side, col = w.lam_A, w.r, w.mu[n1:], w.vside[n1:], w.vslack[n1:]
    _, _, x0, x_pass = path.views(w)
    eps = eps_of(w)
    warm = has_multipliers(w)
    for i in range(n1):
        x0[i] = w.x[i]
    proximal = rho > 0.0 or nh == 0
    fnorm = rules.linear_norm(H, w.f, n1)
    size = fnorm
    if size == 0.0:
        size = 1.0
    weight = max(rho, PREDICT_WEIGHT * size) if proximal else 0.0
    least = max(rho, np.sqrt(eps) * size)
    settled_below = max(PREDICT_SETTLED * size, p.tol_dual)
    curvature = weight  # the mean of diag(H + ρI)
    for i in range(nh):
        curvature += metric.entry(H, i, i) / nh
    penalty = curvature  # σ_j‖a_j‖² of every row
    for j in range(m):
        s = 0.0
        for q in range(data.row_begin(w.A, j), data.row_end(w.A, j, n1)):
            s += data.row_val(w.A, j, q) ** 2
        sig[j] = penalty / s if s > 0.0 else 0.0
        if sig[j] == 0.0:
            lam[j] = 0.0
    tol = PREDICT_PASS_TOL * max(1.0, fnorm)
    found = False
    feasible = False  # x_pass holds a feasible point of an earlier pass
    last = INF
    fails = 0
    budget = max_iter
    if p.max_solves < NO_LIMIT:  # leave the engine a share of the limit
        budget = min(budget, int(PREDICT_SHARE * (p.max_solves - w.cnt[EV_SOLVES])))
        if budget < 1:
            face.invalidate(w)
            return False
    for number in range(PREDICT_MAX_PASSES):
        for i in range(n1):
            w.xk[i] = w.x[i]
            w.fk[i] = w.f[i] - weight * w.xk[i]
        for j in range(m):
            shift[j] = lam[j] / sig[j] if sig[j] > 0.0 else 0.0
        before = w.cnt[EV_PREDICTION]
        limit = min(budget, n1 - 1 + m)
        solves = _minimize_pass(H, w, weight, p, sig, shift, side, col, tol, p.tol_dual, limit)
        broken = solves < 0
        budget -= int(w.cnt[EV_PREDICTION] - before)  # those of a broken pass too
        if broken:
            fails += 1
        if solves == limit or budget <= 0 or fails > PREDICT_MAX_FAILS:
            break
        used = weight
        if proximal:
            weight = weight * PREDICT_RAISE if broken else _next_weight(weight, solves, least)
        if broken:  # take the pass back
            for i in range(n1):
                w.x[i] = w.xk[i]
            change = max(PREDICT_LOWER, curvature / penalty)
            penalty *= change
            for j in range(m):
                sig[j] *= change
            continue
        for j in range(m):
            lam[j] = _push(w.y[j] + shift[j], w.lbA[j], w.ubA[j], sig[j], w.cap[j])
        tol = max(PREDICT_PASS_TOL * tol, p.tol_dual)
        violation = _violation(w)
        step = 0.0
        for i in range(n1):
            step = max(step, abs(w.x[i] - w.xk[i]))
        settled = used * step <= settled_below  # always, without a proximal term
        change = (
            PREDICT_FAST_GROWTH
            if number > 0 and violation > PREDICT_SLOW * last
            else PREDICT_GROWTH
        )
        if proximal:
            change = min(change, eps**PREDICT_MAX_RATIO * weight / penalty)
        penalty *= change
        for j in range(m):
            sig[j] *= change
        free, rows = _codes(w)
        if TRACE:
            print("predict: pass", number, "solves", solves, "free", free, "rows", rows,
                  "violation", violation, "weight", used, "step", step)  # fmt: skip
        last = violation
        if solves == 0 and violation > p.tol_primal and _inconsistent(w, sig, p.tol_primal):
            break
        if violation <= p.tol_primal and (number > 0 or warm):  # feasible as it is
            if settled:
                face.invalidate(w)
                found = True
                break
            feasible = True
            for i in range(n1):
                x_pass[i] = w.x[i]
        if (
            not settled or (number == 0 and not warm) or rows > free
            or (4 * rows > free and violation > PREDICT_NEAR)
        ):  # fmt: skip
            continue
        for i in range(n1):
            w.xk[i] = w.x[i]
        face.invalidate(w)
        if face.reset(H, w.A, w, rho, p.tau_dep) == face.OK:
            face.restore(H, w.A, w)
            rules.row_activity(w)
            if _violation(w) <= p.tol_primal:
                found = True
                break
        for i in range(n1):
            w.x[i] = w.xk[i]
    for kk in range(w.vside.shape[0]):  # no constraint is tied (rules.enter_virtual)
        w.vside[kk] = 0.0
    for i in range(n1):
        w.fk[i] = w.f[i]
    if not found:
        found = feasible or last <= PREDICT_NEAR  # nearly feasible: far better than starting over
        if feasible or not found:
            start = x_pass if feasible else x0
            for i in range(n1):
                w.x[i] = start[i]
        face.invalidate(w)
    return found
