"""The active-set loop (ROADMAP §6.3): one routine for QP, LP and the Phase I LP.

The engine edits the working set ``ws`` and nothing else:
:func:`nppro._core.face.transition` brings the factor to the face that ``ws``
describes, :func:`face.newton_direction` returns the Newton direction on it, and the
rules of :mod:`nppro._core.rules` decide between stepping and releasing. The
objective is the linear term ``fk`` of the workspace and the metric is
``H + ρI`` of the face factor, or the identity when ``H`` has no rows (LP and
Phase I). Both the step cap and the release size follow from the metric:

* QP: Newton step capped at 1, proportioning releases all wrongly signed
  constraints;
* LP: step capped only by the first breakpoint (none: the problem is
  unbounded, certified by a ray), a single constraint is released, and only
  at a face minimizer.

The engine works on all ``n' = n + 1`` variables, κ included: in the Phase I
run κ is a free variable with its column in ``A``; otherwise it is ``FIXED``
at 0 with a zero column and takes no part.

Each pass of the loop does exactly one of

* an optimality exit (all residuals below tolerance, gradient verified exact),
* a release (the proportioning test of the paper, or the LP rule), or
* a step, capped at the first breakpoint (one ratio test over variables and rows:
  the box exact, the rows Harris); if blocked, the blocking constraints join the
  working set.

The reduced gradient ``ĝ = g + Āᵀλ`` carries the free residual ``φ`` (on free
variables) and the multipliers of the fixed variables; the multipliers of the
active rows come straight from the face solve.
"""

from __future__ import annotations

import os

import numpy as np

from nppro._core import certificate, cycle, face, invariants, kernels, rules
from nppro._core._jit import CHECK, TRACE, clock, jit, plain_int
from nppro._core.workspace import (
    FREE,
    INTERRUPT,
    ITER,
    NF,
    REFACTS,
    SINCE_REFACT,
    STALL,
    UPDATES,
    K,
    Params,
    Workspace,
)
from nppro._typing import FloatArray

INF = float("inf")

# Engine status codes (mapped to ``nppro.Status`` by the API).
OPTIMAL: int = 0
MAX_ITER: int = 1
NUMERICAL_ERROR: int = 2
INFEASIBLE: int = 3
UNBOUNDED: int = 4
TIME_LIMIT: int = 5
INTERRUPTED: int = 6
TIME_CHECK: int = 16  # iterations between two reads of the clock (when a deadline is set)
CYCLE_START: int = 32  # iterations of a run before the cycle detector starts looking

# Experimental (branch undone-release): hold proportioning after a release that the next
# zero-length step takes back. Read at compile time; off by default.
HOLD: bool = os.environ.get("NPPRO_HOLD", "0") == "1"
# Experimental: proportioning reads the multipliers of the bounds at the face minimizer.
MINMULT: bool = os.environ.get("NPPRO_MINMULT", "0") == "1"
N_STALL: int = 20  # zero-length steps before the single-release (Bland) rule
N_SAME_FACE: int = 4  # full Newton steps on one face before the engine gives up (stagnation)
N_PERTURB: int = 3  # bound perturbations per run (a new one at each stall)
N_RESTORE: int = 2  # restorations of the active rows per run (each is followed by a verification)
ROW_VIOLATION: float = 100.0  # accepted row violation at exit, in units of tol_primal

# Rank-test thresholds τ_dep per dtype (ROADMAP §7.5).
TAU_DEP = {"float64": 1e-6, "float32": 3e-3}


# Parts timed with NPPRO_PROFILE=1 (indices into workspace.PROFILE_PARTS).
# numpy scalars, not Python ints: numba types an int constant passed as an argument as a
# literal, and timer_stop() would compile one copy per part (see test_compile.py)
P_TRANSITION, P_REBUILD, P_SOLVE, P_RESIDUALS, P_GRADIENT, P_ROWS, P_RATIO = map(
    plain_int, range(7)
)
P_STEP, P_ACTIVATE, P_RELEASE, P_RESTORE, P_PERTURB, P_FINALIZE, P_OUTER, P_START = map(
    plain_int, range(7, 15)
)
P_RETEST = plain_int(19)
VARS = plain_int(0)  # first constraint index of the variables (not a literal: see above)


timer_start = face.timer_start
timer_stop = face.timer_stop


@jit
def recompute_gradient(H: FloatArray, w: Workspace, rho: float) -> None:
    """``g ← (H + ρI) x + fk``. ``H`` has ``nh`` rows (none in the identity metric: ``g = fk``)."""
    nh = H.shape[0]
    kernels.gemv(H, w.x, nh, w.g)
    for i in range(nh):
        w.g[i] = w.g[i] + rho * w.x[i] + w.fk[i]
    for i in range(nh, w.g.shape[0]):
        w.g[i] = w.fk[i]


@jit
def refresh(H: FloatArray, w: Workspace, rho: float) -> None:
    """Exact gradient and exact row activity ``y = A x`` from the current ``x``."""
    recompute_gradient(H, w, rho)
    rules.row_activity(w)


@jit
def finalize(H: FloatArray, w: Workspace, rho: float, optimal: bool) -> None:
    """Exact gradient and the output multipliers.

    ``lam_A`` is the face multiplier of the active rows (only trusted when the
    solve is optimal) and ``lam_x = −(g + Aᵀlam_A)`` on fixed variables.
    """
    recompute_gradient(H, w, rho)
    m = w.A.shape[0]
    for j in range(m):
        w.lam_A[j] = 0.0
    if optimal:
        for q in range(w.cnt[K]):
            w.lam_A[w.rows[q]] = w.lam[q]
    n = w.lam_x.shape[0]
    for i in range(n):
        w.lam_x[i] = w.g[i]
    kernels.gemv_t_add(w.A, w.lam_A, n, w.lam_x)  # g + Aᵀλ, row-wise (contiguous)
    for i in range(n):
        w.lam_x[i] = 0.0 if w.ws[i] == FREE else -w.lam_x[i]


@jit
def dual_threshold(p: Params, scale: float) -> float:
    """``tol_dual + tol_rel·scale``: the threshold of a dual quantity of size ``scale``."""
    return p.tol_dual + p.tol_rel * scale


@jit
def iterate(
    H: FloatArray,
    w: Workspace,
    rho: float,
    p: Params,
    max_iter: int,
    fresh: bool,
    final: bool,
) -> int:
    """Minimize ``½xᵀHx + fkᵀx`` (or ``fkᵀx`` if ``H`` has no rows) from the feasible ``x``, ``ws``.

    Returns one of the status codes above. On return ``w.x`` is the last
    iterate (box-feasible, rows feasible to the Harris tolerance) and
    ``lam_x``, ``lam_A`` hold the multipliers. For ``UNBOUNDED`` the ray is in
    ``w.cert``.

    The exit needs, besides the residuals of the paper below the dual threshold,
    the part of the duality gap that the free residual makes, ``|x_Fᵀφ|``, below
    the threshold of the gap, and the active rows restored onto their bounds
    (:func:`face.restore`) before the final check with a fresh gradient.

    ``fresh=False`` takes ``w.g = (H + ρI)x + fk`` and ``w.y = A x`` from the caller (the
    proximal loop, whose previous pass ended on exactly these at the same ``x``) instead of
    computing them. ``final=False`` skips :func:`finalize` after an optimal run (``g`` is
    then exact from the exit check, and the multipliers are not needed).
    """
    tau_dep = p.tau_dep
    tol_primal = p.tol_primal
    tol_dual = p.tol_dual
    gamma_x = p.gamma_x
    gamma_y = p.gamma_y
    refactor_every = p.refactor_every
    n1 = w.W.shape[0]
    m = w.A.shape[0]
    lp = H.shape[0] == 0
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
    fnorm = rules.norm_inf(w.fk, n1)
    g_exact = True
    at_min = False  # x is the minimizer on the current face: no solve needed
    last_zero = False  # the previous step was blocked at length zero
    # Proportioning releases several constraints at once, before the face is minimized. When
    # the next step is blocked at length zero by one of them, the face direction takes the
    # release straight back: the release was premature. Proportioning then waits until the
    # face is minimized (a full step, or a release at the minimizer), which is the release
    # rule of the classical method and needs no new parameter.
    released = False  # a proportioning release, and no step of positive length since
    rel_kind = 0  # trace only: 1 proportioning, 2 minimizer release, no positive step since
    hold = False  # proportioning suspended until the face is minimized
    restored = False  # the active rows were put back onto their bounds since the last step
    restores = 0
    same_face = 0  # full Newton steps without a change of the working set
    hnorm = rules.matrix_row_norm(H, rho)  # for the rounding floor of the residuals
    anorm = rules.norm_inf(w.A.ravel(), w.A.size) if m > 0 else 0.0
    perturbed = False  # the engine works on perturbed bounds (rules.perturb_bounds)
    pending_restore = False  # x must move onto the active rows after the next transition
    perturbations = 0
    status = MAX_ITER
    for _ in range(max_iter):
        # the first check of a run waits for iteration TIME_CHECK unless a deadline is set: a
        # run that short is not worth the call into Python (about 0.3 µs, 1 % of a small solve)
        if w.cnt[ITER] % TIME_CHECK == 0 and (
            p.deadline < INF or (p.interruptible and w.cnt[ITER] > 0)
        ):
            now = clock()  # also lets Python run a pending signal handler (SIGINT)
            if w.cnt[INTERRUPT] != 0:
                status = INTERRUPTED
                break
            if now > p.deadline:
                status = TIME_LIMIT
                break
        # A cycle needs many iterations: short runs (most solves of small problems) are not
        # observed, which keeps the detector off the fast path. The arguments are numpy
        # scalars: a Python constant would compile a literal-typed copy.
        if (
            w.cnt[ITER] >= CYCLE_START
            and not released
            and cycle.observe(
                w,
                cycle.state_key(
                    w.cnt[STALL], np.int64(perturbations), np.bool_(perturbed), np.bool_(hold)
                ),
            )
        ):
            if TRACE:
                print("  engine: the working set and the iterate repeat: cycling")
            status = NUMERICAL_ERROR
            break
        if w.cnt[SINCE_REFACT] >= refactor_every:
            t0 = timer_start()
            code = face.reset(H, w.A, w, rho, tau_dep)
            timer_stop(w, P_REBUILD, t0)
            if code != face.OK:
                if TRACE:
                    print("  engine: reset failed")
                status = NUMERICAL_ERROR
                break
            t0 = timer_start()
            refresh(H, w, rho)
            timer_stop(w, P_GRADIENT, t0)
            g_exact = True
            at_min = False
        t0 = timer_start()
        refacts = w.cnt[REFACTS]
        code = face.transition(H, w.A, w, rho, tau_dep)
        timer_stop(w, P_REBUILD if w.cnt[REFACTS] != refacts else P_TRANSITION, t0)
        if code != face.OK:
            if TRACE:
                print("  engine: transition failed")
            status = NUMERICAL_ERROR
            break
        w.cnt[ITER] += 1
        if pending_restore:
            # The true bounds are back and the rows beyond them were activated there (y
            # snapped); with them in the factor, x moves onto the active rows now, so that
            # every active constraint sits at its bound (invariants.check).
            pending_restore = False
            t0 = timer_start()
            shifted = face.restore(H, w.A, w)
            timer_stop(w, P_RESTORE, t0)
            if shifted:
                t0 = timer_start()
                refresh(H, w, rho)
                timer_stop(w, P_GRADIENT, t0)
                g_exact = True
                at_min = False
        if CHECK:
            invariants.check(w, tol_primal, w.cnt[ITER])

        if at_min:
            phi = (
                0.0  # a full step lands on the face minimizer, and λ of the last solve still holds
            )
            t0 = timer_start()
            rules.reduced_gradient(w.A, w)
            timer_stop(w, P_RESIDUALS, t0)
        else:
            t0 = timer_start()
            face.newton_direction(H, w.A, w)
            timer_stop(w, P_SOLVE, t0)
            t0 = timer_start()
            rules.reduced_gradient(w.A, w)
            # No free direction (the free variables are pinned by the rows): the residual is
            # rounding noise, and a step along it, unbounded in an LP, would be garbage.
            phi = 0.0 if w.cnt[NF] == w.cnt[K] else rules.free_residual_norm(w)
            timer_stop(w, P_RESIDUALS, t0)
        t0 = timer_start()
        beta_x = rules.chopped_residual(w, VARS, n1)
        beta_a = rules.chopped_residual(w, n1, n1 + m)
        noise = face.noise_level(H, w)
        thresh = dual_threshold(p, max(fnorm, rules.norm_inf(w.g, n1)))
        # The face is minimized when φ and its part of the duality gap are small, or below
        # what the working precision resolves (rigorous rounding bounds, rules.residual_floor).
        floor = rules.residual_floor(w, n1, hnorm, anorm)
        phi_ok = phi <= max(thresh, floor)
        if phi_ok and phi != 0.0:
            gap, rounding = rules.free_gap(w, floor)
            phi_ok = abs(gap) <= dual_threshold(p, rules.objective_scale(w, n1)) + rounding
        timer_stop(w, P_RESIDUALS, t0)

        if TRACE:
            print(w.cnt[ITER], "nF", w.cnt[NF], "K", w.cnt[K], "phi", phi, "bx", beta_x,
                  "ba", beta_a, "thr", thresh, "phi_ok", phi_ok, "kappa", w.x[n1 - 1],
                  "stall", w.cnt[STALL], "hold", hold)  # fmt: skip
        if phi_ok and beta_x <= thresh and beta_a <= thresh:
            if perturbed:  # optimal on the perturbed bounds: back to the true ones, continue
                t0 = timer_start()
                rules.unperturb_bounds(H, w, rho)
                timer_stop(w, P_PERTURB, t0)
                perturbed = False
                pending_restore = True  # rows activated at the true bounds: x follows them
                restored = False
                g_exact = False
                at_min = False
                continue
            if not restored and restores < N_RESTORE:
                restored = True
                t0 = timer_start()
                shifted = face.restore(H, w.A, w)  # the active rows back onto their bounds
                timer_stop(w, P_RESTORE, t0)
                if shifted:
                    restores += 1
                    g_exact = False
            if not g_exact:
                t0 = timer_start()
                refresh(H, w, rho)  # verify with a fresh gradient before the exit
                timer_stop(w, P_GRADIENT, t0)
                g_exact = True
                at_min = False
                continue
            if m > 0:
                t0 = timer_start()
                rules.row_activity(w)
                violation = rules.row_violation(w)
                timer_stop(w, P_ROWS, t0)
                if violation > ROW_VIOLATION * tol_primal:
                    if TRACE:
                        print("  engine: row violation at exit", rules.row_violation(w))
                    status = NUMERICAL_ERROR
                    break
            status = OPTIMAL
            break
        # Release. QP: the proportioning test, one test per constraint family: release when the
        # free residual is small against the chopped one. A release right after a zero-length
        # step would only undo that step, so it waits until x has moved, unless the face is
        # already minimized. LP, and a QP stalled at a degenerate point: only at a face
        # minimizer, one constraint at a time, the lowest index (Bland). Releases by
        # proportioning while stalled would let the zero-length steps take them back, in a
        # cycle (QBRANDY: period 686 iterations).
        if MINMULT and not at_min and not lp and not phi_ok:
            rules.minimizer_multipliers(H, w)
            beta_x = rules.chopped_residual(w, VARS, n1)
        moved = not last_zero
        stalled = w.cnt[STALL] >= N_STALL
        proportion = not lp and not stalled and moved and not (HOLD and hold)
        release_x = beta_x > thresh and (phi_ok or (proportion and gamma_x * phi < beta_x))
        release_a = beta_a > thresh and (phi_ok or (proportion and gamma_y * phi < beta_a))
        if release_x or release_a:
            if TRACE:
                print("  release", release_x, release_a)
            same_face = 0
            t0 = timer_start()
            if lp or stalled:
                rules.release_one(w, thresh, stalled)
                released = False
                rel_kind = 0
            else:
                w.rel[:] = 0
                if release_x:
                    rules.release(w, VARS, n1, thresh)
                if release_a:
                    rules.release(w, n1, n1 + m, thresh)
                released = not phi_ok  # a release at the minimizer is not proportioning
                rel_kind = 1 if released else 2
                hold = False
                if TRACE:
                    print("  released", "proportioning" if released else "minimizer")
                    for k in range(n1 + m):
                        if w.rel[k] != 0:
                            print("   ", k)
            timer_stop(w, P_RELEASE, t0)
            at_min = False
            last_zero = False
            continue

        # Rows measured dependent that the direction moves are independent after all: they
        # join the factor before any step could carry them past their bounds
        if face.any_measured(w.dep) and face.prove(H, w.A, w, noise) > 0:
            at_min = False
            continue
        bland = w.cnt[STALL] >= N_STALL
        t0 = timer_start()
        rules.directions(w, noise)
        alpha, arg = rules.ratio_test(w, tol_primal, bland)
        timer_stop(w, P_RATIO, t0)
        if lp:
            if alpha == INF:  # no breakpoint along a descent direction
                ok = certificate.fill_ray(w) and certificate.ray_ok(
                    H, w, w.cert, tol_primal, tol_dual
                )
                status = UNBOUNDED if ok else NUMERICAL_ERROR
                break
            step = alpha
        else:
            step = 1.0 if alpha > 1.0 else alpha
        if TRACE:
            print("  step", step, "alpha", alpha, "blocking", arg, "stall", w.cnt[STALL])
        t0 = timer_start()
        blocked = lp or alpha <= 1.0
        # Every step that does not lower the objective counts as a stall, blocked or not
        progress = rules.step(H, w, step, tol_dual)
        timer_stop(w, P_STEP, t0)
        g_exact = lp
        restored = False
        w.cnt[STALL] = 0 if progress else w.cnt[STALL] + 1
        if step > 0.0:
            released = False
            rel_kind = 0
        elif TRACE and rel_kind != 0 and arg >= 0 and w.rel[arg] != 0:
            print("  undone", rel_kind)
        if blocked:
            same_face = 0
            t0 = timer_start()
            nact = rules.activate(H, w, rho, arg, tol_primal, bland)
            if TRACE:
                print("  activated", nact)
            timer_stop(w, P_ACTIVATE, t0)
            last_zero = step == 0.0
            if released and last_zero and arg >= 0 and w.rel[arg] != 0:
                hold = True  # the step undoes the proportioning release
                if TRACE:
                    print("  hold")
            at_min = False
        else:
            last_zero = False
            at_min = True
            hold = False  # the face is minimized
            same_face += 1
            if same_face > N_SAME_FACE:
                # Newton steps on an unchanged face that do not end the run: the face solve
                # fails to reach the rounding floor of the residuals (accepted above)
                if TRACE:
                    print("  engine: stagnation")
                status = NUMERICAL_ERROR
                break
        if w.cnt[STALL] == N_STALL and not perturbed and perturbations < N_PERTURB:
            # a degenerate point: break the ties by perturbing the inactive bounds
            t0 = timer_start()
            rules.perturb_bounds(w, tol_primal, np.int64(perturbations))  # type: ignore[arg-type]  # not a literal
            timer_stop(w, P_PERTURB, t0)
            perturbed = True
            perturbations += 1
            w.cnt[STALL] = 0
        elif lp and w.cnt[STALL] == N_STALL:
            # a degenerate vertex: pivot by Bland's rule
            rules.activate_tied(H, w, rho, tol_primal)
    t0 = timer_start()
    if perturbed:
        rules.unperturb_bounds(H, w, rho)
    if final or status != OPTIMAL:
        finalize(H, w, rho, status == OPTIMAL)
    timer_stop(w, P_FINALIZE, t0)
    return status
