"""The active-set loop (ROADMAP §6.3): one routine for QP, LP and the Phase I LP.

The engine edits the working set ``ws`` and nothing else:
:func:`nppro._core.face.transition` brings the factor to the face that ``ws``
describes, :func:`face.solve` returns the Newton direction on it, and the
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
* a step, capped at the first breakpoint (box: exact, affine rows: Harris);
  if blocked, the blocking constraints join the working set.

The reduced gradient ``ĝ = g + Āᵀλ`` carries the free residual ``φ`` (on free
variables) and the multipliers of the fixed variables; the multipliers of the
active rows come straight from the face solve.
"""

from __future__ import annotations

from nppro._core import certificate, face, rules
from nppro._core._jit import TRACE, clock, jit
from nppro._core.workspace import (
    FREE,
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
TIME_CHECK: int = 16  # iterations between two reads of the clock (when a deadline is set)

N_STALL: int = 20  # zero-length steps before the single-release (Bland) rule
N_SAME_FACE: int = 4  # full Newton steps on one face before the engine gives up (stagnation)
N_PERTURB: int = 3  # bound perturbations per run (a new one at each stall)
N_RESTORE: int = 2  # restorations of the active rows per run (each is followed by a verification)
ROW_VIOLATION: float = 100.0  # accepted row violation at exit, in units of tol_primal

# Rank-test thresholds τ_dep per dtype (ROADMAP §7.5).
TAU_DEP = {"float64": 1e-6, "float32": 3e-3}


# Parts timed with NPPRO_PROFILE=1 (indices into workspace.PROFILE_PARTS).
P_TRANSITION, P_REBUILD, P_SOLVE, P_RESIDUALS, P_GRADIENT, P_ROWS, P_RATIO = 0, 1, 2, 3, 4, 5, 6
P_STEP, P_ACTIVATE, P_RELEASE, P_RESTORE, P_PERTURB, P_FINALIZE, P_OUTER, P_START = range(7, 15)
P_RETEST = 19


tick = face.tick
tock = face.tock


@jit
def recompute_gradient(H: FloatArray, w: Workspace, rho: float) -> None:
    """``g ← (H + ρI) x + fk``. ``H`` has ``nh`` rows (none in the identity metric: ``g = fk``).

    Four rows at a time: their sums are independent, so interleaving them gives the
    processor four dependency chains, while each sum keeps its order (``j`` ascending).
    """
    nh = H.shape[0]
    i = 0
    while i + 3 < nh:
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for j in range(nh):
            xj = w.x[j]
            s0 += H[i, j] * xj
            s1 += H[i + 1, j] * xj
            s2 += H[i + 2, j] * xj
            s3 += H[i + 3, j] * xj
        w.g[i] = s0 + rho * w.x[i] + w.fk[i]
        w.g[i + 1] = s1 + rho * w.x[i + 1] + w.fk[i + 1]
        w.g[i + 2] = s2 + rho * w.x[i + 2] + w.fk[i + 2]
        w.g[i + 3] = s3 + rho * w.x[i + 3] + w.fk[i + 3]
        i += 4
    for i2 in range(i, w.g.shape[0]):
        s = 0.0
        if i2 < nh:
            for j in range(nh):
                s += H[i2, j] * w.x[j]
            s += rho * w.x[i2]
        w.g[i2] = s + w.fk[i2]


@jit
def _update_gradient(H: FloatArray, w: Workspace, step: float) -> None:
    """Update ``g += step · H d`` after ``x_F += step · d`` (free part from ``hd``)."""
    nh = H.shape[0]
    if nh == 0:
        return
    nF = w.cnt[NF]
    for r in range(nF):
        w.g[w.perm[r]] += step * w.hd[r]
    for i in range(nh):
        if w.pos[i] < 0:
            s = 0.0
            for r in range(nF):
                s += H[i, w.perm[r]] * w.d[r]
            w.g[i] += step * s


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
    for i in range(w.lam_x.shape[0]):
        if w.ws[i] == FREE:
            w.lam_x[i] = 0.0
        else:
            s = w.g[i]
            for j in range(m):
                lj = w.lam_A[j]
                if lj != 0.0:
                    s += w.A[j, i] * lj
            w.lam_x[i] = -s


@jit
def dual_threshold(p: Params, scale: float) -> float:
    """``tol_dual + tol_rel·scale``: the threshold of a dual quantity of size ``scale``."""
    return p.tol_dual + p.tol_rel * scale


@jit
def run(
    H: FloatArray,
    w: Workspace,
    rho: float,
    p: Params,
    max_iter: int,
    fresh: bool = True,
    final: bool = True,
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
    if fresh:
        t0 = tick()
        recompute_gradient(H, w, rho)
        tock(w, P_GRADIENT, t0)
        t0 = tick()
        rules.row_activity(w, n1)
        tock(w, P_ROWS, t0)
    fnorm = rules.norm_inf(w.fk, n1)
    g_exact = True
    at_min = False  # x is the minimizer on the current face: no solve needed
    last_zero = False  # the previous step was blocked at length zero
    restored = False  # the active rows were put back onto their bounds since the last step
    restores = 0
    same_face = 0  # full Newton steps without a change of the working set
    hnorm = rules.matrix_row_norm(H, rho)  # for the rounding floor of the residuals
    anorm = rules.norm_inf(w.A.ravel(), w.A.size) if m > 0 else 0.0
    perturbed = False  # the engine works on perturbed bounds (rules.perturb_bounds)
    perturbations = 0
    status = MAX_ITER
    for _ in range(max_iter):
        if p.deadline < INF and w.cnt[ITER] % TIME_CHECK == 0 and clock() > p.deadline:
            status = TIME_LIMIT
            break
        if w.cnt[SINCE_REFACT] >= refactor_every:
            t0 = tick()
            code = face.reset(H, w.A, w, rho, tau_dep)
            tock(w, P_REBUILD, t0)
            if code != face.OK:
                if TRACE:
                    print("  engine: reset failed")
                status = NUMERICAL_ERROR
                break
            t0 = tick()
            recompute_gradient(H, w, rho)
            rules.row_activity(w, n1)
            tock(w, P_GRADIENT, t0)
            g_exact = True
            at_min = False
        t0 = tick()
        refacts = w.cnt[REFACTS]
        code = face.transition(H, w.A, w, rho, tau_dep)
        tock(w, P_REBUILD if w.cnt[REFACTS] != refacts else P_TRANSITION, t0)
        if code != face.OK:
            if TRACE:
                print("  engine: transition failed")
            status = NUMERICAL_ERROR
            break
        w.cnt[ITER] += 1

        if at_min:
            phi = (
                0.0  # a full step lands on the face minimizer, and λ of the last solve still holds
            )
            t0 = tick()
            rules.reduced_gradient(w.A, w, n1)
            tock(w, P_RESIDUALS, t0)
        else:
            t0 = tick()
            face.solve(H, w.A, w)
            tock(w, P_SOLVE, t0)
            t0 = tick()
            rules.reduced_gradient(w.A, w, n1)
            # No free direction (the free variables are pinned by the rows): the residual is
            # rounding noise, and a step along it, unbounded in an LP, would be garbage.
            phi = 0.0 if w.cnt[NF] == w.cnt[K] else rules.free_residual_norm(w)
            tock(w, P_RESIDUALS, t0)
        t0 = tick()
        beta_x = rules.chopped_residual_norm(w, n1)
        beta_a = rules.chopped_residual_rows(w, n1)
        noise = face.noise_level(H, w)
        thresh = dual_threshold(p, max(fnorm, rules.norm_inf(w.g, n1)))
        # The face is minimized when φ and its part of the duality gap are small, or below
        # what the working precision resolves (rigorous rounding bounds, rules.residual_floor).
        floor = rules.residual_floor(w, n1, hnorm, anorm)
        phi_ok = phi <= max(thresh, floor)
        if phi_ok and phi != 0.0:
            gap, rounding = rules.free_gap(w, floor)
            phi_ok = abs(gap) <= dual_threshold(p, rules.objective_scale(w, n1)) + rounding
        tock(w, P_RESIDUALS, t0)

        if TRACE:
            print(w.cnt[ITER], "nF", w.cnt[NF], "K", w.cnt[K], "phi", phi, "bx", beta_x,
                  "ba", beta_a, "thr", thresh, "phi_ok", phi_ok, "kappa", w.x[n1 - 1])  # fmt: skip
        if phi_ok and beta_x <= thresh and beta_a <= thresh:
            if perturbed:  # optimal on the perturbed bounds: back to the true ones, continue
                t0 = tick()
                rules.unperturb_bounds(H, w, rho)
                tock(w, P_PERTURB, t0)
                perturbed = False
                restored = False
                g_exact = False
                at_min = False
                continue
            if not restored and restores < N_RESTORE:
                restored = True
                t0 = tick()
                shifted = face.restore(H, w.A, w)  # the active rows back onto their bounds
                tock(w, P_RESTORE, t0)
                if shifted:
                    restores += 1
                    g_exact = False
            if not g_exact:
                t0 = tick()
                recompute_gradient(H, w, rho)  # verify with a fresh gradient before the exit
                rules.row_activity(w, n1)
                tock(w, P_GRADIENT, t0)
                g_exact = True
                at_min = False
                continue
            if m > 0:
                t0 = tick()
                rules.row_activity(w, n1)
                violation = rules.row_violation(w, n1)
                tock(w, P_ROWS, t0)
                if violation > ROW_VIOLATION * tol_primal:
                    if TRACE:
                        print("  engine: row violation at exit", rules.row_violation(w, n1))
                    status = NUMERICAL_ERROR
                    break
            status = OPTIMAL
            break
        # Release. QP: the proportioning test, one test per constraint family: release when the
        # free residual is small against the chopped one. A release right after a zero-length
        # step would only undo that step, so it waits until x has moved, unless the face is
        # already minimized. LP: only at a face minimizer, one constraint at a time.
        moved = not last_zero
        release_x = beta_x > thresh and (phi_ok or (not lp and gamma_x * phi < beta_x and moved))
        release_a = beta_a > thresh and (phi_ok or (not lp and gamma_y * phi < beta_a and moved))
        if release_x or release_a:
            if TRACE:
                print("  release", release_x, release_a)
            stalled = w.cnt[STALL] >= N_STALL
            same_face = 0
            t0 = tick()
            if lp or stalled:
                rules.release_one(w, n1, thresh, stalled)
            else:
                if release_x:
                    rules.release_box(w, n1, thresh)
                if release_a:
                    rules.release_rows(w, n1, thresh)
            tock(w, P_RELEASE, t0)
            at_min = False
            last_zero = False
            continue

        bland = w.cnt[STALL] >= N_STALL
        t0 = tick()
        alpha, arg = rules.max_step_box(w, bland)
        alpha_rows, arg_row = rules.max_step_rows(w, tol_primal, noise, bland)
        tock(w, P_RATIO, t0)
        if alpha_rows < alpha:
            alpha = alpha_rows
            arg = -1
        elif alpha < alpha_rows or bland:  # Bland: the variable, if any, precedes the rows
            arg_row = -1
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
            print("  step", step, "alpha", alpha, "box", arg, "row", arg_row, "stall", w.cnt[STALL])
        t0 = tick()
        nF = w.cnt[NF]
        progress = step > 0.0 if not lp else rules.lp_progress(w, n1, step, tol_dual)
        for r in range(nF):
            w.x[w.perm[r]] += step * w.d[r]
        _update_gradient(H, w, step)
        rules.step_rows(w, step)
        tock(w, P_STEP, t0)
        g_exact = lp
        restored = False
        if lp or alpha <= 1.0:
            same_face = 0
            t0 = tick()
            rules.activate_blocking(H, w, rho, arg, tol_primal, bland)
            rules.activate_rows(w, arg_row, tol_primal, bland)
            tock(w, P_ACTIVATE, t0)
            last_zero = step == 0.0
            w.cnt[STALL] = 0 if progress else w.cnt[STALL] + 1
            if w.cnt[STALL] == N_STALL and not perturbed and perturbations < N_PERTURB:
                # a degenerate point: break the ties by perturbing the inactive bounds
                t0 = tick()
                rules.perturb_bounds(w, tol_primal, perturbations)
                tock(w, P_PERTURB, t0)
                perturbed = True
                perturbations += 1
                w.cnt[STALL] = 0
            elif lp and w.cnt[STALL] == N_STALL:
                rules.activate_tied(H, w, tol_primal)  # a degenerate vertex: pivot by Bland's rule
            at_min = False
        else:
            last_zero = False
            w.cnt[STALL] = 0
            at_min = True
            same_face += 1
            if same_face > N_SAME_FACE:
                # Newton steps on an unchanged face that do not end the run: the face solve
                # fails to reach the rounding floor of the residuals (accepted above)
                if TRACE:
                    print("  engine: stagnation")
                status = NUMERICAL_ERROR
                break
    t0 = tick()
    if perturbed:
        rules.unperturb_bounds(H, w, rho)
    if final or status != OPTIMAL:
        finalize(H, w, rho, status == OPTIMAL)
    tock(w, P_FINALIZE, t0)
    return status
