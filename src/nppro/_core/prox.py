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

from nppro._core import certificate, engine, rules
from nppro._core._jit import jit
from nppro._core.workspace import ITER, OUTER_ITER, REFACTS, UPDATES, Workspace
from nppro._typing import FloatArray


@jit
def run(
    H: FloatArray,
    w: Workspace,
    rho: float,
    tau_dep: float,
    tol_primal: float,
    tol_dual: float,
    gamma_x: float,
    gamma_y: float,
    max_iter: int,
    refactor_every: int,
) -> int:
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
        return engine.run(
            H, w, 0.0, tau_dep, tol_primal, tol_dual, gamma_x, gamma_y, max_iter, refactor_every
        )
    iters = 0
    updates = 0
    refacts = 0
    status = engine.MAX_ITER
    for i in range(n1):
        w.xk[i] = w.x[i]
        w.fk[i] = w.f[i] - rho * w.xk[i]
    passes = 0
    while iters < max_iter:
        status = engine.run(
            H, w, rho, tau_dep, tol_primal, tol_dual, gamma_x, gamma_y, max_iter - iters,
            refactor_every,
        )  # fmt: skip
        passes += 1
        iters += w.cnt[ITER]
        updates += w.cnt[UPDATES]
        refacts += w.cnt[REFACTS]
        if status != engine.OPTIMAL:
            break
        step = 0.0
        for i in range(n):
            w.tmp[i] = w.x[i] - w.xk[i]
            step = max(step, abs(w.tmp[i]))
        scale = max(1.0, rules.norm_inf(w.f, n), rules.norm_inf(w.g, n))
        if rho * step <= tol_dual * scale:
            break
        for i in range(n):
            w.tmp[i] /= step
        w.tmp[n] = 0.0
        for i in range(n1):
            w.fk[i] = w.f[i]
        if certificate.ray_ok(H, w, w.tmp, tol_primal, tol_dual):
            certificate.set_ray(w, w.tmp)
            status = engine.UNBOUNDED
            break
        for i in range(n1):
            w.xk[i] = w.x[i]
            w.fk[i] = w.f[i] - rho * w.xk[i]
        status = engine.MAX_ITER  # a pass that is not the last leaves the budget as the verdict
    # the multipliers of the original problem: gradient H x + f
    for i in range(n1):
        w.fk[i] = w.f[i]
    if status != engine.UNBOUNDED:
        engine.finalize(H, w, 0.0, status == engine.OPTIMAL)
    w.cnt[ITER] = iters
    w.cnt[UPDATES] = updates
    w.cnt[REFACTS] = refacts
    w.cnt[OUTER_ITER] = passes
    return status
