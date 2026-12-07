"""Pure decision rules of the active-set loop (ROADMAP §6.2, §6.4).

Small compiled functions on the workspace: the reduced gradient, the residuals,
the ratio tests (box exact, affine Harris), the activation of blocking
constraints and the release of wrongly signed ones. They know nothing about
the loop or about the factor; the engine combines them.

Multiplier convention: ``H x + f + lam_x + Aᵀ lam_A = 0``. With the reduced
gradient ``ĝ = g + Āᵀλ`` (``λ`` from :func:`face.solve`) the multiplier of a
fixed variable is ``lam_x = −ĝ``, so at a lower bound ``ĝ`` must be
non-negative and at an upper bound non-positive; for an active affine row
``lam_A`` must be ``≤ 0`` at its lower bound and ``≥ 0`` at its upper bound.
A violation of such a sign is the chopped residual ``β``.
"""

from __future__ import annotations

from nppro._core._jit import jit
from nppro._core.kernels import eps_of
from nppro._core.workspace import (
    DEPENDENT,
    FIXED,
    FREE,
    LOWER,
    NF,
    UPPER,
    K,
    Workspace,
)
from nppro._typing import FloatArray

INF = float("inf")


@jit
def norm_inf(v: FloatArray, n: int) -> float:
    """Return ``max |v[:n]|`` (0 for ``n = 0``)."""
    out = 0.0
    for i in range(n):
        a = abs(v[i])
        if a > out:
            out = a
    return out


@jit
def reduced_gradient(A: FloatArray, w: Workspace, n: int) -> None:
    """Write ``ĝ = g + Āᵀλ`` (indexed by variable) into ``w.tmp``.

    ``λ`` is ``w.lam`` from the last :func:`face.solve`. On the free variables
    ``ĝ`` is the free residual ``φ``; on the fixed ones it is minus their
    multiplier.
    """
    for i in range(n):
        w.tmp[i] = w.g[i]
    for q in range(w.cnt[K]):
        lq = w.lam[q]
        if lq != 0.0:
            row = w.rows[q]
            for i in range(n):
                w.tmp[i] += A[row, i] * lq


@jit
def free_residual_norm(w: Workspace) -> float:
    """Return ``‖φ‖∞``: the largest ``|ĝ_i|`` over the free variables."""
    out = 0.0
    for r in range(w.cnt[NF]):
        a = abs(w.tmp[w.perm[r]])
        if a > out:
            out = a
    return out


@jit
def chopped_residual_norm(w: Workspace, n: int) -> float:
    """Return ``‖β_x‖∞``, the largest wrong-sign reduced gradient at an active bound."""
    out = 0.0
    for i in range(n):
        c = w.ws[i]
        v = 0.0
        if c == LOWER:
            v = -w.tmp[i]
        elif c == UPPER:
            v = w.tmp[i]
        if v > out:
            out = v
    return out


@jit
def chopped_residual_rows(w: Workspace, n1: int) -> float:
    """Return ``‖β_A‖∞``: the largest wrong-sign multiplier of an active affine row."""
    out = 0.0
    for q in range(w.cnt[K]):
        c = w.ws[n1 + w.rows[q]]
        v = 0.0
        if c == LOWER:
            v = w.lam[q]
        elif c == UPPER:
            v = -w.lam[q]
        if v > out:
            out = v
    return out


@jit
def release_box(w: Workspace, n: int, tol: float) -> int:
    """Release every variable whose reduced gradient has the wrong sign by more than ``tol``.

    Returns the number of released variables.
    """
    count = 0
    for i in range(n):
        c = w.ws[i]
        v = 0.0
        if c == LOWER:
            v = -w.tmp[i]
        elif c == UPPER:
            v = w.tmp[i]
        if v > tol:
            w.ws[i] = FREE
            count += 1
    return count


@jit
def release_rows(w: Workspace, n1: int, tol: float) -> int:
    """Release every active affine row whose multiplier has the wrong sign by more than ``tol``.

    Returns the number of released rows.
    """
    count = 0
    for j in range(w.rpos.shape[0]):
        q = w.rpos[j]
        if q < 0:
            continue
        c = w.ws[n1 + j]
        v = 0.0
        if c == LOWER:
            v = w.lam[q]
        elif c == UPPER:
            v = -w.lam[q]
        if v > tol:
            w.ws[n1 + j] = FREE
            count += 1
    return count


@jit
def release_one(w: Workspace, n1: int, tol: float, lowest: bool) -> int:
    """Release a single wrongly signed constraint, variables and rows together.

    This is the release of the identity metric (an LP vertex must not lose
    several constraints at once) and the anti-cycling rule after a stall.
    ``lowest`` picks the violator of lowest index (variables first, then rows;
    Bland's rule), otherwise the one with the largest violation. Returns 1 if
    a constraint was released, else 0.
    """
    best = tol
    pick = -1  # unified index
    for i in range(n1):
        c = w.ws[i]
        v = 0.0
        if c == LOWER:
            v = -w.tmp[i]
        elif c == UPPER:
            v = w.tmp[i]
        if v > best:
            best = v
            pick = i
            if lowest:
                break
    if not (lowest and pick >= 0):
        for j in range(w.rpos.shape[0]):
            q = w.rpos[j]
            if q < 0:
                continue
            c = w.ws[n1 + j]
            v = 0.0
            if c == LOWER:
                v = w.lam[q]
            elif c == UPPER:
                v = -w.lam[q]
            if v > best:
                best = v
                pick = n1 + j
                if lowest:
                    break
    if pick < 0:
        return 0
    w.ws[pick] = FREE
    return 1


@jit
def release_dependent(w: Workspace, n: int) -> None:
    """Return ``DEPENDENT`` rows to the inactive set after a release (ROADMAP §6.4).

    Whether a row lies in the span of the others depends on the face, which a
    release has just changed. If the row blocks again, the ordinary ratio test
    re-adds it and the rank test is repeated on the new face.
    """
    n1 = w.W.shape[0]
    for j in range(w.A.shape[0]):
        if w.ws[n1 + j] == DEPENDENT:
            w.ws[n1 + j] = FREE
            s = 0.0
            for i in range(n):
                s += w.A[j, i] * w.x[i]
            w.y[j] = s


@jit
def row_activity(w: Workspace, n: int) -> None:
    """Recompute ``y = A x`` exactly for every affine row."""
    for j in range(w.A.shape[0]):
        s = 0.0
        for i in range(n):
            s += w.A[j, i] * w.x[i]
        w.y[j] = s


@jit
def row_violation(w: Workspace, n: int) -> float:
    """Largest violation of ``lbA ≤ A x ≤ ubA`` beyond rounding, relative to the bound.

    ``y`` must be exact. From each violation the rounding error of evaluating
    ``y_j``, ``16·eps·‖A_j‖₁‖x‖∞``, is deducted, and the rest is divided by
    ``max(1, |bound|)``, so the result is comparable to a tolerance.
    """
    xmax = norm_inf(w.x, n)
    eps = eps_of(w.x)
    out = 0.0
    for j in range(w.A.shape[0]):
        v = 0.0
        scale = 1.0
        lo = w.lbA[j]
        hi = w.ubA[j]
        if w.y[j] < lo:
            v = lo - w.y[j]
            scale = max(scale, abs(lo))
        elif w.y[j] > hi:
            v = w.y[j] - hi
            scale = max(scale, abs(hi))
        if v > 0.0:
            row = 0.0
            for i in range(n):
                row += abs(w.A[j, i])
            v = max(0.0, v - 16.0 * eps * row * xmax) / scale
            if v > out:
                out = v
    return out


@jit
def max_step_box(w: Workspace, lowest: bool) -> tuple[float, int]:
    """Largest ``α ≥ 0`` with ``x + α d`` inside the box, over the free variables.

    Returns ``(α, r)`` where ``r`` is the factor position of the variable that
    limits the step (``-1`` and ``inf`` if none does). Among exact ties
    ``lowest`` picks the variable of lowest index (Bland's rule), else the
    first in factor order.
    """
    alpha = INF
    arg = -1
    for r in range(w.cnt[NF]):
        i = w.perm[r]
        dr = w.d[r]
        a = INF
        if dr < 0.0:
            lo = w.lb[i]
            if lo > -INF:
                a = (lo - w.x[i]) / dr
        elif dr > 0.0:
            hi = w.ub[i]
            if hi < INF:
                a = (hi - w.x[i]) / dr
        if a < 0.0:
            a = 0.0
        if a < alpha or (lowest and a == alpha and a < INF and i < w.perm[arg]):
            alpha = a
            arg = r
    return alpha, arg


@jit
def max_step_rows(w: Workspace, tol: float, noise: float, lowest: bool) -> tuple[float, int]:
    """Harris ratio test over the inactive affine rows.

    Computes ``dy = A d`` for every inactive row into ``w.dy``. A row moves only if
    ``|dy|`` exceeds ``noise`` times the size of its terms (``face.noise_level``);
    otherwise it, like every active row, gets ``dy = 0``. Pass 1 finds the largest step that
    keeps every row within its bound relaxed by ``tol·max(1, |bound|)``. Pass 2
    takes, among the rows whose exact breakpoint is within that step, the one
    with the largest ``|dy|``, the best-conditioned pivot for the factor, or,
    if ``lowest``, the one of lowest index (Bland's rule, used after a stall).
    The returned step is that row's exact breakpoint, clamped at zero.

    Returns ``(α, j)`` with the limiting row ``j`` (``-1`` and ``inf`` if none).
    """
    n1 = w.W.shape[0]
    nF = w.cnt[NF]
    alpha_max = INF
    for j in range(w.A.shape[0]):
        w.dy[j] = 0.0
        if w.ws[n1 + j] != FREE:
            continue
        s = 0.0
        sabs = 0.0
        for r in range(nF):
            t = w.A[j, w.perm[r]] * w.d[r]
            s += t
            sabs += abs(t)
        if abs(s) <= noise * sabs:
            continue
        w.dy[j] = s
        a = INF
        if s < 0.0:
            lo = w.lbA[j]
            if lo > -INF:
                a = (lo - tol * max(1.0, abs(lo)) - w.y[j]) / s
        else:
            hi = w.ubA[j]
            if hi < INF:
                a = (hi + tol * max(1.0, abs(hi)) - w.y[j]) / s
        if a < 0.0:
            a = 0.0
        if a < alpha_max:
            alpha_max = a
    alpha = INF
    arg = -1
    if alpha_max == INF:
        return alpha, arg
    best = 0.0
    for j in range(w.A.shape[0]):
        s = w.dy[j]
        if s == 0.0:
            continue
        a = INF
        if s < 0.0:
            if w.lbA[j] > -INF:
                a = (w.lbA[j] - w.y[j]) / s
        elif w.ubA[j] < INF:
            a = (w.ubA[j] - w.y[j]) / s
        if a < 0.0:
            a = 0.0
        if a <= alpha_max and (abs(s) > best if not lowest else arg < 0):
            best = abs(s)
            alpha = a
            arg = j
    return alpha, arg


@jit
def step_rows(w: Workspace, step: float) -> None:
    """Advance ``y`` of the inactive rows along the step just taken (``y += step·dy``)."""
    n1 = w.W.shape[0]
    for j in range(w.A.shape[0]):
        if w.ws[n1 + j] == FREE:
            w.y[j] += step * w.dy[j]


@jit
def activate_rows(w: Workspace, arg: int, tol: float, single: bool) -> int:
    """Activate the inactive rows that sit at a bound after a blocked step.

    Row ``arg`` is always activated; any other inactive row that moved toward
    a bound and ended within ``tol·max(1, |bound|)`` of it (or beyond it, by
    the Harris relaxation) is activated too, unless ``single`` (Bland's rule
    activates exactly one). ``y`` is snapped to the bound and equalities
    (``lbA == ubA``) become ``FIXED``. Returns the number activated.
    """
    n1 = w.W.shape[0]
    count = 0
    for j in range(w.A.shape[0]):
        if w.ws[n1 + j] != FREE:
            continue
        s = w.dy[j]
        if s == 0.0:
            continue
        lo = w.lbA[j]
        hi = w.ubA[j]
        code = 0
        bound = 0.0
        tie = not single
        if s < 0.0 and lo > -INF and (j == arg or (tie and w.y[j] - lo <= tol * max(1.0, abs(lo)))):
            code = LOWER
            bound = lo
        elif (
            s > 0.0 and hi < INF and (j == arg or (tie and hi - w.y[j] <= tol * max(1.0, abs(hi))))
        ):
            code = UPPER
            bound = hi
        if code != 0:
            w.y[j] = bound
            w.ws[n1 + j] = FIXED if lo == hi else code
            count += 1
    return count


@jit
def activate_blocking(
    H: FloatArray, w: Workspace, rho: float, arg: int, tol: float, single: bool
) -> int:
    """Fix the free variables that sit at a bound after a blocked step.

    The variable at position ``arg`` is always fixed; any other free variable
    that moved toward a bound and ended within ``tol·max(1, |bound|)`` of it is
    fixed too (ties), unless ``single`` (Bland's rule fixes exactly one).
    Each fixed variable is snapped to its bound, and the gradient is corrected
    for the snap (the metric is ``H + ρI``). Returns the number of fixed variables.
    """
    count = 0
    for r in range(w.cnt[NF]):
        i = w.perm[r]
        dr = w.d[r]
        code = 0
        bound = 0.0
        lo = w.lb[i]
        hi = w.ub[i]
        tie = not single
        if (
            dr < 0.0
            and lo > -INF
            and (r == arg or (tie and w.x[i] - lo <= tol * max(1.0, abs(lo))))
        ):
            code = LOWER
            bound = lo
        elif (
            dr > 0.0 and hi < INF and (r == arg or (tie and hi - w.x[i] <= tol * max(1.0, abs(hi))))
        ):
            code = UPPER
            bound = hi
        if code != 0:
            delta = bound - w.x[i]
            if delta != 0.0:
                w.x[i] = bound
                nh = H.shape[0]
                if i < nh:
                    for j in range(nh):
                        w.g[j] += delta * H[j, i]
                    w.g[i] += delta * rho
                for j in range(w.A.shape[0]):
                    if w.ws[w.W.shape[0] + j] == FREE:
                        w.y[j] += delta * w.A[j, i]
            w.ws[i] = code
            count += 1
    return count


@jit
def activate_tied(H: FloatArray, w: Workspace, tol: float) -> int:
    """Activate every inactive constraint that sits at a bound, whatever the direction.

    A stalled LP is at a degenerate point where many constraints are tied.
    Activating all of them makes the working set a maximal independent subset
    of the tied constraints (the face factor drops the dependent ones), so the
    next pivots are those of Bland's rule on a vertex, which cannot cycle.
    Variables are snapped to their bound with the gradient and the row values
    corrected, as in :func:`activate_blocking`. Returns the number activated.
    """
    n1 = w.W.shape[0]
    count = 0
    for r in range(w.cnt[NF]):
        i = w.perm[r]
        lo = w.lb[i]
        hi = w.ub[i]
        code = 0
        bound = 0.0
        if lo > -INF and w.x[i] - lo <= tol * max(1.0, abs(lo)):
            code = LOWER
            bound = lo
        elif hi < INF and hi - w.x[i] <= tol * max(1.0, abs(hi)):
            code = UPPER
            bound = hi
        if code != 0:
            delta = bound - w.x[i]
            if delta != 0.0:
                w.x[i] = bound
                nh = H.shape[0]
                if i < nh:
                    for j in range(nh):
                        w.g[j] += delta * H[j, i]
                for j in range(w.A.shape[0]):
                    if w.ws[n1 + j] == FREE:
                        w.y[j] += delta * w.A[j, i]
            w.ws[i] = code
            count += 1
    for j in range(w.A.shape[0]):
        if w.ws[n1 + j] != FREE:
            continue
        lo = w.lbA[j]
        hi = w.ubA[j]
        code = 0
        bound = 0.0
        if lo > -INF and w.y[j] - lo <= tol * max(1.0, abs(lo)):
            code = LOWER
            bound = lo
        elif hi < INF and hi - w.y[j] <= tol * max(1.0, abs(hi)):
            code = UPPER
            bound = hi
        if code != 0:
            w.y[j] = bound
            w.ws[n1 + j] = FIXED if lo == hi else code
            count += 1
    return count


@jit
def lp_progress(w: Workspace, n1: int, step: float, tol: float) -> bool:
    """Return True if the LP step lowers the objective by more than ``tol·max(1, |obj|)``.

    A step of rounding-error length is a stall like a zero step, and the
    stall counter must not reset on it (anti-cycling, ROADMAP §6.4). The
    decrease is ``-step·fkᵀd`` over the free variables.
    """
    obj = 0.0
    for i in range(n1):
        obj += w.fk[i] * w.x[i]
    gd = 0.0
    for r in range(w.cnt[NF]):
        gd += w.fk[w.perm[r]] * w.d[r]
    return -step * gd > tol * max(1.0, abs(obj))
