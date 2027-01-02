"""The active-set loop (ROADMAP §6.3): one routine for QP, LP and the Phase I LP.

The engine edits the working set ``ws`` and nothing else:
:func:`nppro.core.face.transition` brings the factor to the face that ``ws``
describes, :func:`face.newton_direction` returns the Newton direction on it, and the
rules of :mod:`nppro.core.rules` decide between stepping and releasing. The
objective is the linear term ``fk`` of the workspace and the metric is
``H + ρI`` of the face factor, or the identity when ``H`` has no rows (LP and
Phase I). Only the length of a step follows from the metric: a Newton step of a QP is capped
at 1, a step of an LP only by a breakpoint (none: the problem is unbounded, certified by a
ray). Constraints join and leave the working set by the same rules, many at once: the projected
path activates what it meets, proportioning releases all wrongly signed constraints, except at a
degenerate point (below).

The engine works on all ``n' = n + 1`` variables, κ included: in the Phase I
run κ is a free variable with its column in ``A``; otherwise it is ``FIXED``
at 0 with a zero column and takes no part.

Each pass of the loop does exactly one of

* an optimality exit (all residuals below tolerance, gradient verified exact),
* a release (the proportioning test of the paper), or
* a step, capped at the first breakpoint (one ratio test over variables and rows:
  the box exact, the rows Harris); if blocked, the blocking constraints join the
  working set.

The reduced gradient ``ĝ = g + Āᵀλ`` carries the free residual ``φ`` (on free
variables) and the multipliers of the fixed variables; the multipliers of the
active rows come straight from the face solve.

Degeneracy (ROADMAP §6.4): at the first step that does not lower the objective, the
constraints tied at the point get virtual slacks (:func:`rules.enter_virtual`, Wolfe's
perturbation, the lexicographic rule in effect). Until a real step of positive length leaves
the point, or the point is optimal, the tied constraints block by their virtual slacks and the
path is not taken. Wherever a constraint is tied, before a stall too, constraints are released one
at a time, at face minimizers.
Several constraints released together are another matter: no other was tied there. If the new
direction pushes some of them straight back over their bounds, one step of length zero returns
them all, and that is no stall. Every
step of this local problem lowers its objective, so no working set repeats; the cycle
detector (:mod:`nppro.core.cycle`) remains as a safety net.
"""

from __future__ import annotations

import numpy as np

from nppro.core import certificate, cycle, data, face, invariants, journal, metric, path, rules
from nppro.core.jit import CHECK, FALSE, TRACE, TRUE, clock, jit, jit_inline, plain_int
from nppro.core.metric import Metric
from nppro.core.profile import (
    P_ACTIVATE,
    P_FINALIZE,
    P_GRADIENT,
    P_PATH,
    P_RATIO,
    P_REBUILD,
    P_RELEASE,
    P_RESIDUALS,
    P_RESTORE,
    P_ROWS,
    P_SOLVE,
    P_STEP,
    P_TRANSITION,
    P_VIRTUAL,
    timer_start,
    timer_stop,
)
from nppro.core.settings import (
    CYCLE_START,
    ENGINE_N_RESTORE,
    ENGINE_N_SAME_FACE,
    ENGINE_N_VIRTUAL,
    ENGINE_TIME_CHECK,
    INF,
    REFINE_GAIN,
    ROUNDING,
)
from nppro.core.workspace import (
    EV_DEGENERATE,
    EV_RELEASES,
    EV_SOLVES,
    EV_VIRTUAL_STEPS,
    EV_ZERO_STEPS,
    FREE,
    INTERRUPT,
    ITER,
    NF,
    REFACTS,
    STALL,
    TOTAL_REFACTS,
    TOTAL_UPDATES,
    UPDATES,
    K,
    Params,
    Workspace,
    eps_of,
    n_vars,
)

# Engine status codes (mapped to ``nppro.Status`` by the API).
OPTIMAL: int = 0
MAX_ITER: int = 1
NUMERICAL_ERROR: int = 2
INFEASIBLE: int = 3
UNBOUNDED: int = 4
TIME_LIMIT: int = 5
INTERRUPTED: int = 6
SUBOPTIMAL: int = 7  # refinement.py only: optimal, but the residuals miss the tolerances


VARS = rules.VARS


@jit
def recompute_gradient(H: Metric, w: Workspace, rho: float) -> None:
    """``g ← (H + ρI) x + fk``. ``H`` has ``nh`` rows (none in the identity metric: ``g = fk``)."""
    nh = metric.rows(H)
    metric.gradient_term(H, w.x, w.g)
    for i in range(nh):
        w.g[i] = w.g[i] + rho * w.x[i] + w.fk[i]
    for i in range(nh, w.g.shape[0]):
        w.g[i] = w.fk[i]


@jit
def refresh(H: Metric, w: Workspace, rho: float) -> None:
    """Exact gradient and exact row activity ``y = A x`` from the current ``x``."""
    recompute_gradient(H, w, rho)
    rules.row_activity(w)


@jit
def output_multipliers(w: Workspace, optimal: bool) -> None:
    """Write the multipliers of the result, from the exact gradient ``w.g``.

    ``lam_A`` is the face multiplier of the active rows (only trusted when the
    solve is optimal) and ``lam_x = −(g + Aᵀlam_A)`` on fixed variables.
    """
    m = w.A.shape[0]
    for j in range(m):
        w.lam_A[j] = 0.0
    if optimal:
        for q in range(w.cnt[K]):
            w.lam_A[w.rows[q]] = w.lam[q]
    n = w.lam_x.shape[0]
    for i in range(n):
        w.lam_x[i] = w.g[i]
    data.mul_t_add(w.A, w.lam_A, n, w.lam_x)  # g + Aᵀλ, row-wise (contiguous)
    for i in range(n):
        w.lam_x[i] = 0.0 if w.ws[i] == FREE else -w.lam_x[i]


@jit
def finalize(H: Metric, w: Workspace, rho: float, optimal: bool) -> None:
    """Exact gradient and the output multipliers (:func:`output_multipliers`)."""
    recompute_gradient(H, w, rho)
    output_multipliers(w, optimal)


@jit
def dual_threshold(p: Params, scale: float) -> float:
    """``tol_dual + tol_rel·scale``: the threshold of a dual quantity of size ``scale``."""
    return p.tol_dual + p.tol_rel * scale


CONTINUE: int = -1  # _step: no exit


@jit_inline
def _step(
    H: Metric, w: Workspace, rho: float, p: Params, lp: bool, quiet: bool,
    capacity: int, refining: bool,
) -> tuple[int, bool, bool, float]:  # fmt: skip
    """One step from the face's Newton direction: the projected path, or a ratio-test step.

    On a face that the path takes (:func:`path.applies`; not at a degenerate point) the path
    activates every constraint it meets (ROADMAP §4.3). Otherwise the step stops at the first
    breakpoint (``rules.ratio_test``; capped at 1 for a QP, uncapped for an LP), and the
    blocking constraint and its ties join the working set (``rules.activate``). An LP step
    without a breakpoint ends the run: ``UNBOUNDED`` with a checked ray, else
    ``NUMERICAL_ERROR``.

    Returns ``(status, progress, blocked, length)``: ``CONTINUE`` or the exit status, whether
    the objective fell (the stall test of :func:`rules.made_progress`), whether constraints
    were activated, and the length of the step. Inlined into :func:`iterate` (structure, no
    call). ``quiet``: under the virtual perturbation the path is not taken, and tied constraints
    at a noise rate neither block nor tie (``rules.rate_floor``). ``refining``: the step
    refines a residual below its rounding floor; if a constraint would block it before the
    full Newton step, nothing moves and the length is ``-1`` (the residual is accepted: a
    step that activates a constraint is not a refinement).
    """
    m = w.A.shape[0]
    tol_primal = p.tol_primal
    if not quiet and not refining and (m == 0 or path.applies(w, capacity)):
        t0 = timer_start()
        progress, activated, length = path.search(H, w, rho, tol_primal, p.tol_dual, capacity)
        timer_stop(w, P_PATH, t0)
        if TRACE:
            print("  path", length, "activated", activated, "stall", w.cnt[STALL])
        # An LP path that met nothing did not move: the ratio test decides about the ray
        if not lp or activated > 0:
            return CONTINUE, progress, activated > 0, length
    t0 = timer_start()
    rules.directions(w)
    floor = rules.rate_floor(w, quiet)
    alpha, arg = rules.ratio_test(w, tol_primal, floor)
    timer_stop(w, P_RATIO, t0)
    if refining and alpha <= 1.0:
        if TRACE:
            print("  refinement blocked by", arg, "at", alpha, ": the residual is accepted")
        return CONTINUE, False, False, -1.0
    if lp:
        if alpha == INF:  # no breakpoint along a descent direction
            ok = certificate.fill_ray(w) and certificate.ray_ok(
                H, w, w.cert, tol_primal, p.tol_dual
            )
            return (UNBOUNDED if ok else NUMERICAL_ERROR), False, False, 0.0
        length = alpha
    else:
        length = 1.0 if alpha > 1.0 else alpha
    if TRACE:
        print("  step", length, "alpha", alpha, "blocking", arg, "stall", w.cnt[STALL])
    t0 = timer_start()
    blocked = lp or alpha <= 1.0
    # Every step that does not lower the objective counts as a stall, blocked or not
    progress = rules.step(H, w, length, p.tol_dual)
    timer_stop(w, P_STEP, t0)
    if blocked:
        t0 = timer_start()
        rules.activate(H, w, rho, arg, tol_primal, floor)
        timer_stop(w, P_ACTIVATE, t0)
    return CONTINUE, progress, blocked, length


@jit
def refine_multipliers(H: Metric, w: Workspace, thresh: float) -> bool:
    """Refine the multipliers of a minimized face; return whether they changed.

    The free residual ``g + Aᵀλ`` (``w.tmp``) is their error there: at a vertex, and after a full
    Newton step, the engine takes it for 0, because no direction is left. But the Schur complement
    squares the conditioning of the active rows, and with nearly dependent ones ``λ`` loses the
    digits that ``x`` keeps. While the error is above ``thresh`` and a correction halves it.
    """
    if w.cnt[K] == 0:
        return False
    changed = False
    error = rules.free_residual_norm(w)
    while error > thresh:
        face.correct_multipliers(H, w)
        face.reduced_gradient(w.A, w)
        now = rules.free_residual_norm(w)
        if not now <= error / REFINE_GAIN:
            for q in range(w.cnt[K]):
                w.lam[q] = w.u[q]
            face.reduced_gradient(w.A, w)
            break
        error = now
        changed = True
    if changed:
        rules.multipliers(w)
    return changed


# What correct() and restore() did: nothing (every row is on its bound), the correction, nothing (it
# leads out of the feasible set), or a part of it that ended at a constraint in the way.
UNMOVED, MOVED, OUTSIDE, BLOCKED = map(plain_int, range(4))


@jit
def correct(H: Metric, w: Workspace, rho: float, room: float) -> int:
    """Move ``x`` onto the bounds of its active rows: ``UNMOVED``, ``MOVED`` or ``OUTSIDE``.

    The correction (:func:`face.correction`) is of the size of the residual, divided by how
    independent the active rows are: between two rows that differ by 1e-8, a residual of 1e-9 moves
    ``x`` by 0.1. So the point there is a candidate like any other: ``x`` stays where it is if the
    candidate violates a row by more than ``room`` (relative, as in :func:`rules.row_violation`).
    ``w.y`` follows ``x``; the correction is left in ``w.d``. A factor that does not fit its rows is
    made from the data again; if that does not help, ``x`` stays (``MOVED`` by nothing).
    """
    found = face.correction(H, w.A, w)
    if found == face.ON_ROWS:
        return UNMOVED
    unfit = found == face.MISFIT
    if unfit:
        journal.rescue(w, journal.REBUILD, journal.NONE, 0.0)
    if unfit and (face.reset(H, w.A, w, rho) != face.OK or face.correction(H, w.A, w) != face.STEP):
        for r in range(w.cnt[NF]):
            w.d[r] = 0.0  # no step is better than a wrong one
    for i in range(n_vars(w)):
        w.dv[i] = w.x[i]
    face.shift(w, 1.0)
    rules.row_activity(w)
    if rules.row_violation(w, w.y) <= room:
        return MOVED
    for i in range(n_vars(w)):
        w.x[i] = w.dv[i]
    rules.row_activity(w)
    return OUTSIDE


@jit
def restore(H: Metric, w: Workspace, rho: float, tol: float) -> int:
    """Do :func:`correct` at the minimizer of a face, as far as the feasible set allows it.

    A correction that leads out of it is a step like any other: it ends at the first constraint in
    the way (:func:`rules.ratio_test`). If the objective fell until there, ``x`` was not the
    minimizer that its rows, met only within the tolerance, made of it: the constraint joins the
    working set and the solve goes on (``BLOCKED``). If it did not, the rows stay as well met as
    they are (``MOVED``).
    """
    room = max(tol, rules.row_violation(w, w.y))
    how = correct(H, w, rho, room)
    if how != OUTSIDE:
        return how
    slope = 0.0
    for r in range(w.cnt[NF]):
        slope += np.float64(w.g[w.perm[r]]) * np.float64(w.d[r])
    rules.directions(w)
    floor = rules.rate_floor(w, FALSE)
    alpha, arg = rules.ratio_test(w, room, floor)
    length = min(alpha, 1.0)
    for i in range(n_vars(w)):
        w.tmp[i] = w.x[i]
    face.shift(w, length)
    rules.row_activity(w)
    if rules.row_violation(w, w.y) > room:  # a dependent row, which the ratio test ignores
        rules.shorten(w, w.tmp, room)
        return MOVED
    if not (length < 1.0 and slope * length < 0.0):
        return MOVED
    rules.activate(H, w, rho, arg, tol, floor)
    return BLOCKED


@jit
def iterate(
    H: Metric,
    w: Workspace,
    rho: float,
    p: Params,
    max_iter: int,
    fresh: bool,
    final: bool,
    refine: bool,
) -> int:
    """Minimize ``½xᵀHx + fkᵀx`` (or ``fkᵀx`` if ``H`` has no rows) from the feasible ``x``, ``ws``.

    Returns one of the status codes above. On return ``w.x`` is the last
    iterate (box-feasible, rows feasible to the Harris tolerance) and
    ``lam_x``, ``lam_A`` hold the multipliers. For ``UNBOUNDED`` the ray is in
    ``w.cert``.

    The exit needs, besides the residuals of the paper below the dual threshold,
    the part of the duality gap that the free residual makes, ``|x_Fᵀφ|``, below
    the threshold of the gap, and the active rows restored onto their bounds
    (:func:`restore`) before the final check with a fresh gradient.

    ``fresh=False`` takes ``w.g = (H + ρI)x + fk`` and ``w.y = A x`` from the caller (the
    proximal loop, whose previous pass ended on exactly these at the same ``x``) instead of
    computing them. ``final=False`` skips :func:`finalize` after an optimal run (``g`` is
    then exact from the exit check, and the multipliers are not needed). ``refine`` lets
    least squares refine the optimum by Newton steps (:func:`metric.refines_by_step`): not
    in a proximal pass, whose optimum only is the next centre.
    """
    tol_primal = p.tol_primal
    n1 = n_vars(w)
    m = w.A.shape[0]
    lp = metric.rows(H) == 0
    capacity = path.row_capacity(w)  # rows a projected path may hold (workspace.path_rows)
    w.cnt[ITER] = 0
    w.cnt[UPDATES] = 0
    w.cnt[REFACTS] = 0
    w.cnt[STALL] = 0
    cycle.reset(w)
    if fresh:
        t0 = timer_start()
        recompute_gradient(H, w, rho)
        timer_stop(w, P_GRADIENT, t0)
        t0 = timer_start()
        rules.row_activity(w)
        timer_stop(w, P_ROWS, t0)
    fnorm = rules.linear_norm(H, w.fk, n1)
    g_exact = True
    at_min = False  # x is the minimizer on the current face: no solve needed
    last_zero = False  # the previous step was blocked at length zero
    freed = False  # several constraints were released, and the objective has not fallen since
    restored = False  # the active rows were put back onto their bounds since the last step
    restores = 0
    same_face = 0  # full Newton steps without a change of the working set
    early = 0  # releases since the last minimized face: at most n' + m in a row
    hnorm = rules.matrix_row_norm(H, rho)  # for the rounding floor of the residuals
    anorm = data.max_abs(w.A)
    virtual = FALSE  # the tied constraints block by virtual slacks (rules.enter_virtual)
    floor_phi = INF  # φ of the last refinement below the rounding floor
    last_refine = INF  # the last refining Newton step on this face (metric.fit_norm)
    status = MAX_ITER
    for _ in range(max_iter):
        if w.cnt[EV_SOLVES] >= p.max_solves:  # the limit of the whole solve
            break
        # the first check of a run waits for iteration ENGINE_TIME_CHECK unless a deadline is set: a
        # run that short is not worth the call into Python (about 0.3 µs, 1 % of a small solve)
        if w.cnt[ITER] % ENGINE_TIME_CHECK == 0 and (
            p.deadline < INF or (p.interruptible and w.cnt[ITER] > 0)
        ):
            now = clock()  # also lets Python run a pending signal handler (SIGINT)
            if w.cnt[INTERRUPT] != 0:
                status = INTERRUPTED
                break
            if now > p.deadline:
                status = TIME_LIMIT
                break
        if m > 0 and w.cnt[ITER] > 0 and w.cnt[ITER] % ENGINE_TIME_CHECK == 0:
            rules.keep_feasible(w, tol_primal)
        # A cycle needs many iterations: short runs (most solves of small problems) are not
        # observed, which keeps the detector off the fast path. The arguments are numpy
        # scalars: a Python constant would compile a literal-typed copy.
        if w.cnt[ITER] >= CYCLE_START and cycle.observe(
            w,
            cycle.state_key(w.cnt[STALL], np.bool_(virtual)) + 1024 * cycle.membership(w),
        ):
            if TRACE:
                print("  engine: the working set and the iterate repeat: cycling")
            status = NUMERICAL_ERROR
            break
        t0 = timer_start()
        refacts = w.cnt[REFACTS]
        code = face.transition(H, w.A, w, rho)
        timer_stop(w, P_REBUILD if w.cnt[REFACTS] != refacts else P_TRANSITION, t0)
        if code != face.OK:
            if TRACE:
                print("  engine: transition failed")
            status = NUMERICAL_ERROR
            break
        w.cnt[ITER] += 1
        w.cnt[EV_SOLVES] += 1
        if CHECK:
            invariants.check(w, tol_primal, w.cnt[ITER])

        t0 = timer_start()
        if at_min:  # the direction and λ of the last solve still hold
            face.reduced_gradient(w.A, w)
        elif not face.newton_direction(H, w.A, w):
            # the solve found that the factor does not fit its rows any more: from the data again
            journal.rescue(w, journal.REBUILD, journal.NONE, 0.0)
            if face.reset(H, w.A, w, rho) != face.OK:
                status = NUMERICAL_ERROR
                break
            if not face.newton_direction(H, w.A, w):
                status = NUMERICAL_ERROR
                break
        timer_stop(w, P_SOLVE, t0)
        t0 = timer_start()
        rules.multipliers(w)
        # No free direction (the free variables are pinned by the rows): the residual is
        # rounding noise, and a step along it, unbounded in an LP, would be garbage. At the face
        # minimizer (a full step) φ = 0 and λ of the last solve still holds.
        phi = 0.0 if at_min or w.cnt[NF] == w.cnt[K] else rules.free_residual_norm(w)
        beta_x = rules.chopped_residual(w, VARS, n1)
        beta_a = rules.chopped_residual(w, n1, n1 + m)
        thresh = dual_threshold(p, max(fnorm, rules.norm_inf(w.g, n1)))
        floor = rules.residual_floor(
            w, n1, hnorm, anorm, metric.extra_terms(H), metric.offset_norm(H)
        )
        if thresh < phi <= floor:  # the norm bound may hide a slope: the componentwise one
            floor = min(floor, rules.residual_floor_free(H, w.A, w, rho))
        phi_ok = phi <= max(thresh, floor)
        refining = FALSE
        if phi_ok and phi > thresh:
            # φ is below the rounding floor of its evaluation but above the threshold. The
            # floor is a worst-case bound (γ_n times the size of the terms) that the actual
            # error is mostly far below: refine on the face while that halves φ, and accept
            # the floor only once a refinement no longer helps. A refinement is a real step:
            # at a degenerate point it does not go through the virtual ratio test, where its
            # noise rates would activate tied constraints (QFORPLAN at 1e-9: a variable fixed
            # and released in turn, a three-iteration cycle, NUMERICAL_ERROR)
            phi_ok = phi >= 0.5 * floor_phi
            floor_phi = phi
            refining = not phi_ok
        if phi_ok and phi != 0.0:
            gap, rounding = rules.free_gap(w, floor)
            phi_ok = abs(gap) <= dual_threshold(p, rules.objective_scale(H, w, n1)) + rounding
        timer_stop(w, P_RESIDUALS, t0)

        if TRACE:
            print(w.cnt[ITER], "nF", w.cnt[NF], "K", w.cnt[K], "phi", phi, "bx", beta_x,
                  "ba", beta_a, "thr", thresh, "phi_ok", phi_ok, "kappa", w.x[n1 - 1],
                  "obj", rules.objective(w))  # fmt: skip
        if phi_ok and beta_x <= thresh and beta_a <= thresh:
            if virtual:  # a face minimizer of the local problem: the point is optimal
                rules.leave_virtual(w)
                virtual = FALSE
                w.cnt[STALL] = 0
            if not restored and restores < ENGINE_N_RESTORE:
                t0 = timer_start()
                how = restore(H, w, rho, tol_primal)  # the active rows back onto their bounds
                timer_stop(w, P_RESTORE, t0)
                restored = how != BLOCKED  # on the new face there may be more to correct
                if how == MOVED:
                    restores += 1
                if how != UNMOVED:
                    journal.rescue(w, journal.RESTORE, how, 0.0)
                    g_exact = False
            if not g_exact:
                t0 = timer_start()
                refresh(H, w, rho)  # verify with a fresh gradient before the exit
                timer_stop(w, P_GRADIENT, t0)
                g_exact = True
                at_min = False
                continue
            if refine and metric.refines_by_step(H) and w.cnt[NF] > w.cnt[K]:
                # least squares: the Newton step from the fresh Cᵀ(Cx − d) corrects what φ
                # cannot see (metric.refines_by_step); take it while it at least halves
                for i in range(n1):
                    w.tmp[i] = 0.0
                for r in range(w.cnt[NF]):
                    w.tmp[w.perm[r]] = w.d[r]
                size = metric.fit_norm(H, w.tmp)
                least = eps_of(w) * np.sqrt(hnorm) * rules.norm_inf(w.x, n1)  # no digit left
                if least < size <= last_refine / REFINE_GAIN:
                    last_refine = size
                    # a step that changes the fit by more than rounding is a real one: it may
                    # activate constraints; a correction that would is not taken
                    correction = bool(size <= ROUNDING * least)
                    _, _, blocked, step = _step(H, w, rho, p, lp, FALSE, capacity, correction)
                    if step >= 0.0:
                        g_exact = False
                        restored = False
                        at_min = not blocked
                        if blocked:
                            last_refine = INF  # another face
                        continue
            if refine_multipliers(H, w, thresh):  # a small one may have had the wrong sign
                beta = rules.chopped_residual(w, VARS, n1 + m)
                if beta > thresh:
                    at_min = True
                    continue
            # for the face: whether the rows held is measured at the end of the solve
            status = OPTIMAL
            break
        t0 = timer_start()
        released = rules.release_constraints(
            w, p, thresh, phi, phi_ok, beta_x, beta_a, virtual,
            not last_zero and early < n1 + m,
        )  # fmt: skip
        if phi_ok:
            early = 0
        elif released > 0:
            early += 1
        timer_stop(w, P_RELEASE, t0)
        if released > 0:
            w.cnt[EV_RELEASES] += 1
            freed = released > 1 and not freed  # twice without progress: a stall counts
            last_refine = INF
            same_face = 0
            at_min = False
            last_zero = False
            continue

        if virtual and not refining:
            # A tied constraint the direction moves toward its bound blocks at real length 0,
            # by its virtual slack. Otherwise the real step follows.
            t0 = timer_start()
            rules.join_virtual(w, tol_primal)
            rules.directions(w)
            varg, tau = rules.virtual_ratio(w, rules.rate_floor(w, TRUE))
            timer_stop(w, P_VIRTUAL, t0)
            if varg >= 0:
                if TRACE:
                    print("  virtual step", tau, "blocking", varg)
                rules.virtual_step(H, w, rho, varg, tau)
                w.cnt[EV_ZERO_STEPS] += 1
                w.cnt[EV_VIRTUAL_STEPS] += 1
                w.cnt[STALL] += 1
                same_face = 0
                last_zero = True
                at_min = False
                g_exact = lp
                restored = False
                continue
        code, progress, blocked, step = _step(H, w, rho, p, lp, virtual, capacity, refining)
        if step < 0.0:  # a refinement that would activate a constraint: accept the residual
            at_min = True  # as the face minimizer (φ taken as 0); the direction and λ still hold
            continue
        if virtual and step > 0.0 and not refining:  # a real step: the point is left
            rules.leave_virtual(w)
            virtual = FALSE
            w.cnt[STALL] = 0
        if code != CONTINUE:
            status = code
            break
        g_exact = lp
        restored = False
        freed = freed and blocked and not progress  # those released in vain are back: no stall
        w.cnt[STALL] = 0 if progress or freed else w.cnt[STALL] + 1
        if blocked:
            same_face = 0
            last_zero = step == 0.0
            if last_zero:
                w.cnt[EV_ZERO_STEPS] += 1
            at_min = False
        else:
            last_zero = False
            at_min = True
            same_face += 1
            if same_face > ENGINE_N_SAME_FACE:
                # Newton steps on an unchanged face that do not end the run: the face solve
                # fails to reach the rounding floor of the residuals (accepted above)
                if TRACE:
                    print("  engine: stagnation")
                status = NUMERICAL_ERROR
                break
        if w.cnt[STALL] >= ENGINE_N_VIRTUAL and not virtual:
            # a degenerate point: the constraints tied at it get virtual slacks
            rules.enter_virtual(w, tol_primal)
            virtual = TRUE
            w.cnt[EV_DEGENERATE] += 1
    t0 = timer_start()
    if virtual:
        rules.leave_virtual(w)
    if status != OPTIMAL:
        finalize(H, w, rho, FALSE)
    elif final:
        output_multipliers(w, TRUE)  # the exit was decided on an exact gradient
    timer_stop(w, P_FINALIZE, t0)
    w.cnt[TOTAL_UPDATES] += w.cnt[UPDATES]
    w.cnt[TOTAL_REFACTS] += w.cnt[REFACTS]
    return status
