"""Proximal loop for a semidefinite Hessian (ROADMAP §6.6).

For ``H ⪰ 0`` the loop solves a sequence of strictly convex QPs

    minimize ½ xᵀ(H + ρI)x + (f − ρ·x_k)ᵀx        (same constraints)

with the unchanged engine. ``H + ρI`` never changes, so the face factor and
the working set carry over from one pass to the next: only ``fk = f − ρ·x_k``
differs, exactly as after ``Solver.update(f=…)``. At the subproblem optimum

    H x + f + lam_x + Aᵀ lam_A = −ρ (x − x_k),

so ``ρ‖x − x_k‖`` *is* the dual residual of the original problem and the
loop stops when it is small. If the original problem is unbounded, the passes
drift along a recession ray, and the proximal step ``x − x_k`` becomes one;
every pass tests it with :func:`certificate.ray_ok`.

With ``ρ = 0`` (a positive definite ``H``, or an LP) the first pass is the
whole solve: there is a single code path for every QP.
"""

from __future__ import annotations

from nppro._core import certificate, engine, kernels, rules
from nppro._core._jit import FALSE, TRUE, jit
from nppro._core.workspace import ITER, OUTER_ITER, REFACTS, UPDATES, Params, Workspace
from nppro._typing import FloatArray


@jit
def minimize_proximal(H: FloatArray, w: Workspace, rho: float, p: Params, max_iter: int) -> int:
    """Minimize ``½xᵀHx + fᵀx`` (``f`` in ``w.f``) from the feasible ``w.x`` and ``w.ws``.

    All passes share the budget ``max_iter``. On return ``w.cnt`` holds the
    engine counters summed over the passes and ``w.cnt[OUTER_ITER]`` their
    number; the multipliers belong to the original problem, not to the last
    subproblem. For ``UNBOUNDED`` the ray is in ``w.cert``.
    """
    n1 = w.W.shape[0]
    n = n1 - 1
    if rho == 0.0:
        w.cnt[OUTER_ITER] = 1
        return engine.iterate(H, w, 0.0, p, max_iter, TRUE, TRUE)
    iters = 0
    updates = 0
    refacts = 0
    status = engine.MAX_ITER
    for i in range(n1):
        w.xk[i] = w.x[i]
        w.fk[i] = w.f[i] - rho * w.xk[i]
    passes = 0
    hnorm = rules.matrix_row_norm(H, 0.0)
    eps = kernels.machine_eps(w.W)
    fresh = True
    while iters < max_iter:
        status = engine.iterate(H, w, rho, p, max_iter - iters, fresh, FALSE)
        passes += 1
        iters += w.cnt[ITER]
        updates += w.cnt[UPDATES]
        refacts += w.cnt[REFACTS]
        if status != engine.OPTIMAL:
            break
        t0 = engine.timer_start()
        step = 0.0
        gap = 0.0  # the duality gap of the original problem is about ρ|(x − x_k)ᵀx|
        xsum = 0.0
        size = 0.0
        for i in range(n):
            w.tmp[i] = w.x[i] - w.xk[i]
            step = max(step, abs(w.tmp[i]))
            gap += w.tmp[i] * w.x[i]
            xsum += abs(w.x[i])
            size += abs(w.x[i] * w.g[i])
        # ρ(x − x_k) is the dual residual of the original problem; below the rounding error of
        # evaluating H x + f (a rigorous bound) and of the gap it cannot be resolved further
        floor = kernels.rounding_gamma(n + 1, eps) * (
            hnorm * rules.norm_inf(w.x, n) + rules.norm_inf(w.f, n)
        )
        floor_gap = kernels.rounding_gamma(n, eps) * size + xsum * floor
        thresh = engine.dual_threshold(p, max(rules.norm_inf(w.f, n), rules.norm_inf(w.g, n)))
        thresh_gap = engine.dual_threshold(p, rules.objective_scale(w, n))
        engine.timer_stop(w, engine.P_OUTER, t0)
        if rho * step <= max(thresh, floor) and rho * abs(gap) <= thresh_gap + floor_gap:
            break
        for i in range(n):
            w.tmp[i] /= step
        w.tmp[n] = 0.0
        for i in range(n1):
            w.fk[i] = w.f[i]
        if certificate.ray_ok(H, w, w.tmp, p.tol_primal, p.tol_dual):
            certificate.set_ray(w, w.tmp)
            status = engine.UNBOUNDED
            break
        # next pass: centre x_k ← x; g = (H + ρI)x + fk follows the change of fk exactly
        # (fk_new − fk_old = −ρ(x − x_k), one rounding per entry); y = A x is unchanged
        for i in range(n1):
            shift = -rho * (w.x[i] - w.xk[i])
            w.xk[i] = w.x[i]
            w.fk[i] = w.f[i] - rho * w.xk[i]
            w.g[i] += shift
        fresh = False
        status = engine.MAX_ITER  # a pass that is not the last leaves the budget as the verdict
    # the multipliers of the original problem: gradient H x + f
    for i in range(n1):
        w.fk[i] = w.f[i]
    if status != engine.UNBOUNDED:
        t0 = engine.timer_start()
        engine.finalize(H, w, 0.0, status == engine.OPTIMAL)
        engine.timer_stop(w, engine.P_FINALIZE, t0)
    w.cnt[ITER] = iters
    w.cnt[UPDATES] = updates
    w.cnt[REFACTS] = refacts
    w.cnt[OUTER_ITER] = passes
    return status
