"""The active-set loop (ROADMAP §6.3: box and affine constraints, QP metric).

One routine runs every solve. The engine edits the working set ``ws`` and
nothing else: :func:`nppro._core.face.transition` brings the factor to the
face that ``ws`` describes, :func:`face.solve` returns the Newton direction on
it, and the rules of :mod:`nppro._core.rules` decide between stepping and
releasing.

Each pass of the loop does exactly one of

* an optimality exit (both residuals below tolerance, gradient verified exact),
* a release (proportioning test, thesis eq. 3.35), or
* a Newton step, capped at the first breakpoint (box: exact, affine rows:
  Harris); if blocked, the blocking constraints join the working set.

Both families share the loop. The reduced gradient ``ĝ = g + Āᵀλ`` carries the
free residual ``φ`` (on free variables) and the multipliers of the fixed
variables; the multipliers of the active rows come straight from the face
solve.
"""

from __future__ import annotations

from nppro._core import face, rules
from nppro._core._jit import jit
from nppro._core.workspace import (
    FREE,
    ITER,
    NF,
    REFACTS,
    SINCE_REFACT,
    STALL,
    UPDATES,
    K,
    Workspace,
)
from nppro._typing import FloatArray

# Engine status codes (mapped to ``nppro.Status`` by the API).
OPTIMAL: int = 0
MAX_ITER: int = 1
NUMERICAL_ERROR: int = 2
INFEASIBLE: int = 3
UNBOUNDED: int = 4

N_STALL: int = 20  # zero-length steps before the single-release (Bland) rule
ROW_VIOLATION: float = 100.0  # accepted row violation at exit, in units of tol_primal

# Rank-test thresholds τ_dep per dtype (ROADMAP §7.5).
TAU_DEP = {"float64": 1e-4, "float32": 3e-2}


@jit
def recompute_gradient(H: FloatArray, w: Workspace, n: int) -> None:
    """``g ← H x + f`` for the ``n`` real variables (``g`` of the κ slot is 0)."""
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += H[i, j] * w.x[j]
        w.g[i] = s + w.f[i]
    w.g[n] = 0.0


@jit
def _update_gradient(H: FloatArray, w: Workspace, n: int, step: float) -> None:
    """Update ``g += step · H d`` after ``x_F += step · d`` (free part from ``hd``)."""
    nF = w.cnt[NF]
    for r in range(nF):
        w.g[w.perm[r]] += step * w.hd[r]
    for i in range(n):
        if w.pos[i] < 0:
            s = 0.0
            for r in range(nF):
                s += H[i, w.perm[r]] * w.d[r]
            w.g[i] += step * s


@jit
def finalize(H: FloatArray, w: Workspace, n: int, optimal: bool) -> None:
    """Exact gradient and the output multipliers.

    ``lam_A`` is the face multiplier of the active rows (only trusted when the
    solve is optimal) and ``lam_x = −(g + Aᵀlam_A)`` on fixed variables.
    """
    recompute_gradient(H, w, n)
    m = w.A.shape[0]
    for j in range(m):
        w.lam_A[j] = 0.0
    if optimal:
        for q in range(w.cnt[K]):
            w.lam_A[w.rows[q]] = w.lam[q]
    for i in range(n):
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
    """Solve the QP held in ``w`` from the feasible ``x`` and ``ws``.

    Returns one of the status codes above. On return ``w.x`` is the last
    iterate (box-feasible, rows feasible to the Harris tolerance) and
    ``lam_x``, ``lam_A`` hold the multipliers.
    """
    n = w.W.shape[0] - 1
    n1 = n + 1
    m = w.A.shape[0]
    w.cnt[ITER] = 0
    w.cnt[UPDATES] = 0
    w.cnt[REFACTS] = 0
    w.cnt[STALL] = 0
    recompute_gradient(H, w, n)
    rules.row_activity(w, n)
    fnorm = rules.norm_inf(w.f, n)
    g_exact = True
    at_min = False  # x is the minimizer on the current face: no solve needed
    last_zero = False  # the previous step was blocked at length zero
    status = MAX_ITER
    for _ in range(max_iter):
        if w.cnt[SINCE_REFACT] >= refactor_every:
            if face.reset(H, w.A, w, rho, tau_dep) != face.OK:
                status = NUMERICAL_ERROR
                break
            recompute_gradient(H, w, n)
            rules.row_activity(w, n)
            g_exact = True
            at_min = False
        if face.transition(H, w.A, w, rho, tau_dep) != face.OK:
            status = NUMERICAL_ERROR
            break
        w.cnt[ITER] += 1

        if not at_min:
            face.solve(H, w.A, w)  # at a face minimizer λ from the last solve is still valid
        rules.reduced_gradient(w.A, w, n)
        phi = rules.free_residual_norm(w)
        beta_x = rules.chopped_residual_norm(w, n)
        beta_a = rules.chopped_residual_rows(w, n1)
        thresh = tol_dual * max(1.0, fnorm, rules.norm_inf(w.g, n))

        if phi <= thresh and beta_x <= thresh and beta_a <= thresh:
            if not g_exact:
                recompute_gradient(H, w, n)  # verify with a fresh gradient before declaring victory
                g_exact = True
                at_min = False
                continue
            if m > 0:
                rules.row_activity(w, n)
                if rules.row_violation(w, n) > ROW_VIOLATION * tol_primal:
                    status = NUMERICAL_ERROR
                    break
            status = OPTIMAL
            break

        # Proportioning (3.35), one test per constraint family: release when the free residual
        # is small against the chopped one. A release right after a zero-length step would only
        # undo that step, so it waits until x has moved, unless the face is already minimized.
        moved = not last_zero
        release_x = beta_x > thresh and (phi <= thresh or (gamma_x * phi < beta_x and moved))
        release_a = beta_a > thresh and (phi <= thresh or (gamma_y * phi < beta_a and moved))
        if release_x or release_a:
            single = w.cnt[STALL] >= N_STALL
            released = 0
            if release_x:
                released = rules.release_box(w, n, thresh, single)
            if release_a and not (single and released > 0):
                rules.release_rows(w, n1, thresh, single)
            if m > 0:
                rules.release_dependent(w, n)
            at_min = False
            last_zero = False
            continue

        if at_min:  # the gradient on the face is not small: it drifted, so rebuild it
            recompute_gradient(H, w, n)
            g_exact = True
            at_min = False
            continue

        alpha, arg = rules.max_step_box(w)
        alpha_rows, arg_row = rules.max_step_rows(w, tol_primal)
        if alpha_rows < alpha:
            alpha = alpha_rows
            arg = -1
        elif alpha < alpha_rows:
            arg_row = -1
        step = 1.0 if alpha > 1.0 else alpha
        nF = w.cnt[NF]
        for r in range(nF):
            w.x[w.perm[r]] += step * w.d[r]
        _update_gradient(H, w, n, step)
        rules.step_rows(w, step)
        g_exact = False
        if alpha <= 1.0:
            rules.activate_blocking(H, w, n, arg, tol_primal)
            rules.activate_rows(w, arg_row, tol_primal)
            last_zero = step == 0.0
            w.cnt[STALL] = w.cnt[STALL] + 1 if last_zero else 0
            at_min = False
        else:
            last_zero = False
            w.cnt[STALL] = 0
            at_min = True
    finalize(H, w, n, status == OPTIMAL)
    return status
