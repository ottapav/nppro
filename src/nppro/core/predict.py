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
arithmetic. ``ρ`` starts large (``PREDICT_WEIGHT``), which makes the first passes easy. After every
pass ``ρ`` falls and ``σ`` grows by a fixed factor, within bounds, and ``σ`` never falls: so no pass
moves away from a solution (``docs/convergence.md``). Every pass is solved before the multipliers
and weights change: one that is not finished, or breaks down, ends the prediction, and the engine
starts from the pass before (tried again with a larger ``ρ``, it gained nothing on 7600 problems).
The violation is no measure of progress, as it need not fall from pass to pass. The passes end
when the proximal term no longer moves the solution (``ρ‖x − x_k‖`` small), not at the first
feasible point, which can be far from optimal; or when ``x`` stands still and the change of the
multipliers proves that the rows are inconsistent (:func:`_inconsistent`), which leaves the
problem to Phase I. The penalties are bounded by ``ρ·ε^PREDICT_MAX_RATIO``: far beyond,
``H + ρI + Σσaaᵀ`` cannot be factored. And a pass ends at its rounding floor: ``σ_j`` multiplies
the error of ``a_jᵀx``. The weights are those of the prediction; the engine keeps its own.

A row with a finite weight ``w.cap`` (an exact penalty, :mod:`nppro.core.penalty`) has a
multiplier of at most that size: farther out its cost goes on linearly.

One pass is the method of the engine on a box problem, with the same two ideas:

* **Exact projected line search** (:mod:`nppro.core.line`, shared with the engine).
  Along the projected Newton direction the objective is piecewise quadratic. A variable that
  meets its bound stops; a row that meets a bound of its range only starts or stops to count, so
  the slope is continuous there and the search goes on through it. One Newton solve passes many
  of either kind.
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
face factor of it moves ``x`` onto the active rows (:func:`face.correction`); if that point is
feasible, or ``x`` itself after a pass, the engine starts there, usually at the solution. The
prediction cannot give a wrong answer: the engine decides and checks as from any other start,
and if no pass leads to a feasible point, ``x`` is put back and the solve goes on as without
prediction (Phase I if ``x`` is infeasible).
"""

from __future__ import annotations

import numpy as np

from nppro.core import certificate, data, face, kernels, ldl, line, metric, path, rules, wset
from nppro.core.arrays import FloatArray
from nppro.core.data import Matrix
from nppro.core.jit import FALSE, TRACE, TRUE, clock, jit, plain_int
from nppro.core.metric import Metric
from nppro.core.settings import (
    INF,
    PREDICT_GROWTH,
    PREDICT_MAX_PASSES,
    PREDICT_MAX_RATIO,
    PREDICT_PASS_TOL,
    PREDICT_SETTLED,
    PREDICT_SHARE,
    PREDICT_SHRINK,
    PREDICT_UPDATE_COST,
    PREDICT_WEIGHT,
    REFINE_GAIN,
    ROUNDING,
)
from nppro.core.workspace import (
    EV_FACTORIZATIONS,
    EV_PREDICTION,
    EV_SOLVES,
    INTERRUPT,
    NO_LIMIT,
    ROW_BLOCK,
    UPPER,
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
def _add_block(P: FloatArray, Z: FloatArray, b: int, first: int, last: int, join: bool) -> None:
    """``P += ZᵀZ`` for the ``b`` rows of ``Z``, or ``-=`` if they do not ``join``.

    Only the rows ``first ≤ r < last`` of the lower triangle, eight rows of ``Z`` at a time.
    """
    q = 0
    while q + 7 < b:
        z0, z1, z2, z3 = Z[q], Z[q + 1], Z[q + 2], Z[q + 3]
        z4, z5, z6, z7 = Z[q + 4], Z[q + 5], Z[q + 6], Z[q + 7]
        for r in range(first, last):
            a0, a1, a2, a3 = z0[r], z1[r], z2[r], z3[r]
            a4, a5, a6, a7 = z4[r], z5[r], z6[r], z7[r]
            if not join:
                a0, a1, a2, a3 = -a0, -a1, -a2, -a3
                a4, a5, a6, a7 = -a4, -a5, -a6, -a7
            row = P[r]
            for c in range(r + 1):
                row[c] += (
                    a0 * z0[c] + a1 * z1[c] + a2 * z2[c] + a3 * z3[c]
                    + a4 * z4[c] + a5 * z5[c] + a6 * z6[c] + a7 * z7[c]
                )  # fmt: skip
        q += 8
    for q1 in range(q, b):
        z = Z[q1]
        for r in range(first, last):
            a = z[r] if join else -z[r]
            if a != 0.0:
                row = P[r]
                for c in range(r + 1):
                    row[c] += a * z[c]


#: What a build does with a row of the products (``w.rpos``): it is absent, leaves, stays or joins.
LEAVES, ABSENT, STAYS, JOINS = plain_int(-2), plain_int(-1), plain_int(0), plain_int(1)


@jit
def _add_rows(
    A: Matrix, w: Workspace, P: FloatArray, penalty: float, sig: FloatArray, lo: int, hi: int,
    first: int, last: int, join: bool,
) -> None:  # fmt: skip
    """Add the rows with a mark from ``lo`` to ``hi`` to the rows ``first ≤ r < last`` of ``P``.

    Or subtract them, if they do not ``join``.
    """
    if first == last:
        return
    Z, weights = w.zb.reshape((ROW_BLOCK, w.W.shape[0])), w.sb[0]
    b = EMPTY
    for j in range(sig.shape[0]):
        if w.rpos[j] < lo or w.rpos[j] > hi:
            continue
        z = Z[b]
        data.row_gather(A, np.int64(j), w.perm, last, z)
        weights[b] = sig[j] / penalty
        s = np.sqrt(weights[b])
        for r in range(last):
            z[r] *= s
        b += 1
        if b == ROW_BLOCK:
            _add_block(P, Z, b, first, last, join)
            b = EMPTY
    _add_block(P, Z, b, first, last, join)


@jit
def _products(
    A: Matrix, w: Workspace, penalty: float, sig: FloatArray, active: FloatArray, nF: int
) -> FloatArray:
    """Return ``P = Σ (σ_j/penalty)·a_j a_jᵀ`` over the rows with ``active ≠ 0``.

    For the variables ``perm[:nF]``, lower triangle. Between two builds the penalty changes for all
    rows alike, and few rows and variables change. So ``P`` is kept, below the diagonal of ``W``,
    where the factor has nothing: the variables that stay come first in ``perm``, the rows that
    changed enter or leave their part, and the variables that join are new rows of ``P``. If as
    many rows changed as there are, no variable stays. That is never more work than to form ``P``
    anew. ``w.rpos`` marks the rows in ``P`` (``face.invalidate`` forgets them),
    ``path.state_views`` has the list of the variables.
    """
    perm, pos, rpos = w.perm, w.pos, w.rpos
    _, source, kept, _ = path.state_views(w)
    P = w.W[1:]
    m = active.shape[0]
    count = EMPTY
    changes = EMPTY
    for j in range(m):
        inside = rpos[j] != ABSENT
        if active[j] != 0.0:
            count += 1
            rpos[j] = STAYS if inside else JOINS
        elif inside:
            rpos[j] = LEAVES
        if (active[j] != 0.0) != inside:
            changes += 1
    before = int(kept[-1]) if changes < count else 0  # the variables of P
    stay = EMPTY
    for a in range(before):
        i = kept[a]
        if pos[i] < 0:
            continue
        pos[i] = -1
        source[stay] = a
        for c in range(stay + 1):
            P[stay, c] = P[a, source[c]]
        kept[stay] = i
        stay += 1
    k = stay
    for r in range(nF):
        if pos[perm[r]] >= 0:
            kept[k] = perm[r]
            k += 1
    for r in range(nF):
        perm[r] = kept[r]
        pos[perm[r]] = r
    kept[-1] = nF
    _add_rows(A, w, P, penalty, sig, JOINS, JOINS, EMPTY, stay, TRUE)
    _add_rows(A, w, P, penalty, sig, LEAVES, LEAVES, EMPTY, stay, FALSE)
    for r in range(stay, nF):
        P[r, : r + 1] = 0.0
    _add_rows(A, w, P, penalty, sig, STAYS, JOINS, stay, nF, TRUE)
    for j in range(m):
        rpos[j] = STAYS if active[j] != 0.0 else ABSENT
    return P


@jit
def _build(
    H: Metric, A: Matrix, w: Workspace, rho: float, penalty: float, sig: FloatArray,
    active: FloatArray, nF: int,
) -> bool:  # fmt: skip
    """Factor ``H_F + ρI + Σ σ_j a_j a_jᵀ`` over the rows with ``active ≠ 0`` into ``W``.

    ``F = perm[:nF]``, a set: the order can change. ``penalty`` is ``σ_j‖a_j‖²``, the same for
    every row. For least squares the rows are rotated into the factor of ``H`` (no product
    ``CᵀC``); else the matrix is formed with the kept products of the rows (:func:`_products`) and
    eliminated.
    """
    W, perm = w.W, w.perm
    if metric.refines_by_step(H):
        if metric.ldl_inplace(H, perm, nF, rho, W) != 0:
            return False
        Z, weights = w.zb.reshape((ROW_BLOCK, W.shape[0])), w.sb[0]
        b = EMPTY
        for j in range(active.shape[0]):
            if active[j] == 0.0:
                continue
            data.row_gather(A, np.int64(j), perm, nF, Z[b])
            weights[b] = sig[j]
            b += 1
            if b == ROW_BLOCK:
                kernels.dyadic_add_rows(W, nF, Z, weights, b, nF, kernels.FULL_ROWS)
                b = EMPTY
        kernels.dyadic_add_rows(W, nF, Z, weights, b, nF, kernels.FULL_ROWS)
        return True
    P = _products(A, w, penalty, sig, active, nF)
    metric.gather(H, perm, nF, rho, W)
    for c in range(nF):
        row = P[c]
        for r in range(c + 1):
            W[r, c] += penalty * row[r]
    return bool(metric.eliminate(H, perm, nF, rho, W) == 0)


@jit
def _update(
    H: Metric, A: Matrix, w: Workspace, rho: float, sig: FloatArray, active: FloatArray,
    held: FloatArray, free: FloatArray, nF: int, work: FloatArray,
) -> int:  # fmt: skip
    """Bring the factor to the rows ``active`` and the variables ``free`` (flags, 0 or not).

    ``held`` flags the rows it holds. The rows enter first and leave after the variables did,
    which keeps the matrix far from singular. Returns the number of free variables, or ``-1`` if
    a rebuild is cheaper or a pivot is not positive. Positive pivots make a descent direction of
    every solve. How exact it is no pivot tells, and large penalties make small ones the rule: so
    :func:`_minimize_pass` looks at what the step leaves of the gradient.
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
            if kernels.dyadic_remove_row(W, nF, v[:nF], np.float64(sig[j]), z, w.d, 0.0) == 0.0:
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
        if not g > 0.0:
            return -1
        for r in range(nF):
            W[r, nF] = v[r] / W[r, r]
        W[nF, nF] = g
        perm[nF] = i
        pos[i] = nF
        nF += 1
    return nF


@jit
def _dense_newton(
    H: Metric, A: Matrix, w: Workspace, rho: float, penalty: float, sig: FloatArray,
    active: FloatArray, held: FloatArray, g: FloatArray, d: FloatArray, nF: int, t: FloatArray,
) -> int:  # fmt: skip
    """Take the Newton step with the dense matrix in ``W``; arguments as :func:`ldl.newton`.

    ``nF``: the number of variables if the matrix holds these rows and variables (``_update``), or
    ``-1``: it is built. Returns their number, or ``-1`` if it cannot be factored. ``t``: scratch.
    """
    n1 = n_vars(w)
    perm, pos = w.perm, w.pos
    if nF < 0:
        nF = EMPTY
        for i in range(n1):
            pos[i] = -1
            if d[i] != 0.0:
                perm[nF] = i
                pos[i] = nF
                nF += 1
        w.cnt[EV_FACTORIZATIONS] += 1
        if not _build(H, A, w, rho, penalty, sig, active, nF):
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
def _search(
    H: Metric, w: Workspace, rho: float, sig: FloatArray, shift: FloatArray, side: FloatArray,
    tx: FloatArray, ty: FloatArray, col: FloatArray, q: FloatArray, d: FloatArray,
    hd: FloatArray, nF: int,
) -> int:  # fmt: skip
    """Exact minimizer of the pass along the projected direction ``d`` from ``w.x``.

    The walk of :mod:`nppro.core.line` with the rows as springs. ``q`` is the gradient of the
    quadratic, ``hd = (H + ρI)d``, ``w.y = Ax`` and ``w.dy = Ad``; ``x``, ``q`` and ``y`` are those
    of the minimizer on return. ``w.perm[:nF]`` holds the variables with ``d ≠ 0``, and maybe
    others. Returns ``UNBOUNDED`` if the objective falls without bound, ``FULL_STEP`` if ``d`` was
    the Newton step of the piece that the search stayed on, else ``CROSSED``.
    """
    x, perm = w.x, w.perm
    n1 = n_vars(w)
    dp, hp = w.d, w.vslack[:n1]  # by position
    st, log, _, order = path.state_views(w)
    walk = line.Line(dp, hp, tx, st, log)
    moving = EMPTY
    for r in range(nF):
        dp[r] = d[perm[r]]
        hp[r] = hd[perm[r]]
        if dp[r] != 0.0:
            moving += 1
    springs = line.Springs(sig, shift, side, ty, order, col)
    slope, curv = line.start(w, q, walk, nF)
    slope, curv, crossed = line.start_springs(w, springs, slope, curv)
    a_cur = 0.0
    events = 0
    if slope < 0.0 and moving > 0:  # (without motion the slope is rounding)
        ev, a_cur, _, _, events, _ = line.follow(
            H, w, rho, q, walk, nF, moving, FALSE, slope, curv, None, springs
        )
        if ev == -2:
            return UNBOUNDED
    for i in range(n1):
        q[i] += a_cur * hd[i]
    for r in range(nF):
        i = perm[r]
        if st[r] == line.MOVING:
            x[i] += a_cur * dp[r]
            continue
        x[i] = w.ub[i] if st[r] == UPPER else w.lb[i]
        back = (hp[r] - a_cur) * dp[r]  # it stopped before a_cur
        dp[r] = back
        if i < metric.rows(H):
            metric.column_axpy(H, i, dp[r], q)
        q[i] += rho * back
    return CROSSED if crossed or events > 0 else FULL_STEP


# --------------------------------------------------------------------------- one pass
@jit
def _minimize_pass(
    H: Metric, w: Workspace, rho: float, penalty: float, p: Params, sig: FloatArray,
    shift: FloatArray, side: FloatArray, col: FloatArray, tol: float, tol_min: float, budget: int,
) -> int:  # fmt: skip
    """Minimize one pass over the box from ``w.x`` to the residual ``tol``.

    ``penalty`` is ``σ_j‖a_j‖²``, the same for every row.

    A pass is also solved after a full Newton step that leaves no bound to release: what is left
    of the gradient is rounding. That holds for a matrix just built. After a step with an updated
    one the pass goes on, like every refinement, while the gradient halves; if it does not, the
    matrix is built anew. Returns the number of Newton solves, or ``-1`` if it stopped without a
    minimizer: a broken factor, an unbounded pass, the time limit or an interrupt. ``w.y = Ax``
    on return.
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
    updated = False  # and came from a matrix that was updated, not built
    before = INF  # the gradient that it started from
    for solves in range(budget):
        for i in range(n1):
            g[i] = q[i]
        for j in range(m):
            col[j] = line.push(w.y[j] + shift[j], w.lbA[j], w.ubA[j], sig[j], w.cap[j])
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
        residual = max(phi, beta)
        if residual <= max(tol, ROUNDING * eps * noise):
            return solves
        if full and beta <= phi:
            if not updated:
                return solves
            if not residual < before / REFINE_GAIN:
                nF = NO_FACTOR
        before = residual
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
            w.cnt[EV_FACTORIZATIONS] += 1
            if not ldl.newton(H, A, w.W, w.plan, rho, sig, side, g, d):
                return -1
            nF = EMPTY
            for i in range(n):
                if d[i] != 0.0:
                    w.perm[nF] = i
                    nF += 1
        else:
            if nF >= 0:
                nF = _update(H, A, w, rho, sig, side, held, d, nF, work)
            updated = nF >= 0
            nF = _dense_newton(H, A, w, rho, penalty, sig, side, held, g, d, nF, tx)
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
        status = _search(H, w, rho, sig, shift, side, tx, ty, col, q, d, hd, nF)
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
        v = line.miss(w.y[j], w.lbA[j], w.ubA[j])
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
        c[n1 + j] = sig[j] * line.miss(w.y[j], w.lbA[j], w.ubA[j]) if hard else 0.0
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
def working_set(H: Metric, w: Workspace, rho: float, p: Params, max_iter: int) -> bool:
    """Predict the working set from ``w.x`` and the multipliers ``w.lam_A`` (0 at a cold start).

    ``True``: ``w.ws`` is the predicted working set and ``w.x`` feasible, or the point of the last
    pass (the driver moves it onto its active rows). ``False``: ``w.x`` is as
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
    face.invalidate(w)  # and no row is in the products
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
    budget = max_iter
    if p.max_solves < NO_LIMIT:  # leave the engine a share of the limit
        budget = min(budget, int(PREDICT_SHARE * (p.max_solves - w.cnt[EV_SOLVES])))
        if budget < 1:
            return False
    for number in range(PREDICT_MAX_PASSES):
        for i in range(n1):
            w.xk[i] = w.x[i]
            w.fk[i] = w.f[i] - weight * w.xk[i]
        for j in range(m):
            shift[j] = lam[j] / sig[j] if sig[j] > 0.0 else 0.0
        before = w.cnt[EV_PREDICTION]
        limit = min(budget, n1 - 1 + m)
        solves = _minimize_pass(
            H, w, weight, penalty, p, sig, shift, side, col, tol, p.tol_dual, limit
        )
        budget -= int(w.cnt[EV_PREDICTION] - before)
        if solves < 0 or solves == limit or budget <= 0:  # broken down or not finished
            for i in range(n1):
                w.x[i] = w.xk[i]  # the point and the working set of the pass before
            break
        used = weight
        if proximal:
            weight = max(PREDICT_SHRINK * weight, least)
        for j in range(m):
            lam[j] = line.push(w.y[j] + shift[j], w.lbA[j], w.ubA[j], sig[j], w.cap[j])
        tol = max(PREDICT_PASS_TOL * tol, p.tol_dual)
        violation = _violation(w)
        step = 0.0
        for i in range(n1):
            step = max(step, abs(w.x[i] - w.xk[i]))
        settled = used * step <= settled_below  # always, without a proximal term
        change = PREDICT_GROWTH
        if proximal:
            change = max(1.0, min(change, eps**PREDICT_MAX_RATIO * weight / penalty))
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
        if not settled or (number == 0 and not warm) or rows > free:
            continue
        if violation > PREDICT_PASS_TOL:  # far from its rows: a face built for it is work in vain
            continue
        for i in range(n1):
            w.xk[i] = w.x[i]
        face.invalidate(w)
        if face.reset(H, w.A, w, rho) == face.OK:
            if face.correction(H, w.A, w) == face.STEP:
                face.shift(w, 1.0)
            rules.row_activity(w)
            if _violation(w) <= p.tol_primal:
                found = True
                break
        for i in range(n1):
            w.x[i] = w.xk[i]
        face.invalidate(w)  # its rows are not those of the products
    for kk in range(w.vside.shape[0]):  # no constraint is tied (rules.enter_virtual)
        w.vside[kk] = 0.0
    for i in range(n1):
        w.fk[i] = w.f[i]
    if not found:
        found = last < INF  # a pass was solved: its point is a better start than the old one
        if feasible or not found:
            start = x_pass if feasible else x0
            for i in range(n1):
                w.x[i] = start[i]
        face.invalidate(w)
    return found
