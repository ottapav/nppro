"""The active-set loop (ROADMAP §6.3, box-only in M2).

One routine runs every solve. The engine edits the working set ``ws`` and
nothing else: :func:`nppro._core.face.transition` brings the factor to the
face that ``ws`` describes, :func:`face.solve` returns the Newton direction on
it, and the rules of :mod:`nppro._core.rules` decide between stepping and
releasing.

Each pass of the loop does exactly one of

* an optimality exit (both residuals below tolerance, gradient verified exact),
* a release (proportioning test, thesis eq. 3.35), or
* a Newton step, capped at the first box breakpoint; if blocked, the blocking
  variables join the working set.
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
def finalize(H: FloatArray, w: Workspace, n: int) -> None:
    """Exact gradient and the output multipliers ``lam_x = −g`` on active bounds."""
    recompute_gradient(H, w, n)
    for i in range(n):
        w.lam_x[i] = 0.0 if w.ws[i] == FREE else -w.g[i]
    for j in range(w.lam_A.shape[0]):
        w.lam_A[j] = 0.0


@jit
def run(
    H: FloatArray,
    w: Workspace,
    rho: float,
    tau_dep: float,
    tol_primal: float,
    tol_dual: float,
    gamma_x: float,
    max_iter: int,
    refactor_every: int,
) -> int:
    """Solve the box-constrained QP held in ``w`` from the feasible ``x`` and ``ws``.

    Returns one of the status codes above. On return ``w.x`` is the last
    iterate (always box-feasible) and ``lam_x`` holds the multipliers.
    """
    n = w.W.shape[0] - 1
    w.cnt[ITER] = 0
    w.cnt[UPDATES] = 0
    w.cnt[REFACTS] = 0
    w.cnt[STALL] = 0
    recompute_gradient(H, w, n)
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
            g_exact = True
            at_min = False
        if face.transition(H, w.A, w, rho, tau_dep) != face.OK:
            status = NUMERICAL_ERROR
            break
        w.cnt[ITER] += 1

        if at_min:
            phi = rules.face_gradient_norm(w)
        else:
            face.solve(H, w.A, w)
            phi = rules.free_residual_norm(w)
        beta = rules.chopped_residual_norm(w, n)
        thresh = tol_dual * max(1.0, fnorm, rules.norm_inf(w.g, n))

        if phi <= thresh and beta <= thresh:
            if g_exact:
                status = OPTIMAL
                break
            recompute_gradient(H, w, n)  # verify with a fresh gradient before declaring victory
            g_exact = True
            at_min = False
            continue

        # Proportioning (3.35): release when the free residual is small against the chopped
        # one. A release right after a zero-length step would only undo that step, so it waits
        # until x has moved, unless the face is already minimized to tolerance.
        if beta > thresh and (phi <= thresh or (gamma_x * phi < beta and not last_zero)):
            rules.release_box(w, n, thresh, w.cnt[STALL] >= N_STALL)
            at_min = False
            last_zero = False
            continue

        if at_min:  # the gradient on the face is not small: it drifted, so rebuild it
            recompute_gradient(H, w, n)
            g_exact = True
            at_min = False
            continue

        alpha, arg = rules.max_step_box(w)
        step = 1.0 if alpha > 1.0 else alpha
        nF = w.cnt[NF]
        for r in range(nF):
            w.x[w.perm[r]] += step * w.d[r]
        _update_gradient(H, w, n, step)
        g_exact = False
        if alpha <= 1.0:
            rules.activate_blocking(H, w, n, arg, tol_primal)
            last_zero = step == 0.0
            w.cnt[STALL] = w.cnt[STALL] + 1 if last_zero else 0
            at_min = False
        else:
            last_zero = False
            w.cnt[STALL] = 0
            at_min = True
    finalize(H, w, n)
    return status
