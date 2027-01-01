"""Pure decision rules of the active-set loop (ROADMAP §6.2, §6.4).

Small compiled functions on the workspace: the reduced gradient, the residuals,
the ratio tests (box exact, affine Harris), the activation of blocking
constraints and the release of wrongly signed ones. They know nothing about
the loop or about the factor; the engine combines them.

Multiplier convention: ``H x + f + lam_x + Aᵀ lam_A = 0``. With the reduced
gradient ``ĝ = g + Āᵀλ`` (``λ`` from :func:`face.newton_direction`) the multiplier of a
fixed variable is ``lam_x = −ĝ``, so at a lower bound ``ĝ`` must be
non-negative and at an upper bound non-positive; for an active affine row
``lam_A`` must be ``≤ 0`` at its lower bound and ``≥ 0`` at its upper bound.
A violation of such a sign is the chopped residual ``β``.
"""

from __future__ import annotations

import numpy as np

from nppro.core import data, metric
from nppro.core.arrays import FloatArray
from nppro.core.data import Matrix
from nppro.core.jit import TRACE, jit, jit_inline, plain_int
from nppro.core.kernels import rounding_gamma, scattered
from nppro.core.metric import Metric
from nppro.core.settings import (
    GAMMA,
    INF,
    ROUNDING,
    VIRTUAL_LEVEL,
)
from nppro.core.workspace import (
    DEP_BLOCKED,
    DEP_MEASURED,
    DEP_NONE,
    FIXED,
    FREE,
    LOWER,
    NF,
    UPPER,
    K,
    Params,
    Workspace,
    eps_of,
    n_vars,
)
from nppro.core.wset import TO_FREE, TO_LOWER, TO_UPPER, at_bound, margin, set_code, toward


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
def multipliers(w: Workspace) -> None:
    """Write the multiplier of every constraint into ``w.mu``, by the unified index.

    It is ``−ĝ_i`` of a fixed variable (``ĝ`` in ``w.tmp``: :func:`face.reduced_gradient`), ``λ`` of
    a factor row, and 0 for the others (free variables, inactive and dependent rows).
    """
    n1 = n_vars(w)
    for k in range(w.mu.shape[0]):
        w.mu[k] = 0.0
    for i in range(n1):
        if w.ws[i] != FREE:
            w.mu[i] = -w.tmp[i]
    for q in range(w.cnt[K]):
        w.mu[n1 + w.rows[q]] = w.lam[q]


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
def free_gap(w: Workspace, phi_floor: float) -> tuple[float, float]:
    """Return ``(x_Fᵀφ, floor)``: the part of the duality gap that the free residual makes.

    At a point that is feasible and complementary (fixed variables on their
    bounds, active rows on theirs) the duality gap ``xᵀ(Hx + f) + Σ bound·λ`` reduces
    to ``Σ_F x_i φ_i``. A small ``‖φ‖`` is not enough when ``x`` is large. ``floor`` is
    ``Σ_F |x_i|·(γ_{nF}|φ_i| + floor_φ)`` with the rounding floor ``floor_φ`` of each
    ``φ_i`` (:func:`residual_floor`, passed in): the gap cannot be resolved below it, and
    the caller adds it to its threshold.
    """
    out = 0.0
    size = 0.0
    xsum = 0.0
    for r in range(w.cnt[NF]):
        i = w.perm[r]
        out += w.x[i] * w.tmp[i]
        size += abs(w.x[i] * w.tmp[i])
        xsum += abs(w.x[i])
    return out, rounding_gamma(w.cnt[NF], eps_of(w)) * size + xsum * phi_floor


@jit
def matrix_row_norm(H: Metric, rho: float) -> float:
    """``‖H + ρI‖∞``, the largest absolute row sum (0 for an empty ``H``)."""
    out = 0.0
    for i in range(metric.rows(H)):
        out = max(out, metric.row_norm1(H, i, rho))
    return out


@jit
def residual_floor(
    w: Workspace, n1: int, hnorm: float, anorm: float, extra: int, offset: float
) -> float:
    """Rigorous bound on the rounding error of the reduced gradient ``ĝ = (H+ρI)x + fk + Āᵀλ``.

    Each component is a sum of at most ``n' + K + 1`` products, so its computed value is
    within ``γ_{n'+K+1}·(‖H+ρI‖∞‖x‖∞ + ‖fk‖∞ + max|A|·‖λ‖₁)`` of the exact one
    (``hnorm = ‖H+ρI‖∞``, ``anorm = max|A_ij|``). A free residual ``φ`` below this
    cannot be told apart from zero: it passes any threshold. ``extra`` adds the terms the
    metric's product has beyond ``n'`` (``metric.extra_terms``: the ``mc`` of ``Cᵀ(Cx)``,
    whose ``hnorm`` is ``‖|C|ᵀ|C| + ρI‖∞``), ``offset`` the part of the bound not scaled by
    ``x`` (``metric.offset_norm``: ``‖|C|ᵀ|d|‖∞``, ``0`` for a dense ``H``).
    """
    lam1 = 0.0
    for q in range(w.cnt[K]):
        lam1 += abs(w.lam[q])
    size = hnorm * norm_inf(w.x, n1) + norm_inf(w.fk, n1) + anorm * lam1 + offset
    return rounding_gamma(n1 + w.cnt[K] + 1 + extra, eps_of(w)) * size


@jit
def residual_floor_free(H: Metric, A: Matrix, w: Workspace, rho: float) -> float:
    """Componentwise rounding bound of the free residual, ``max_F γ·(|H+ρI||x| + |fk| + |Ā|ᵀ|λ|)``.

    The same rigorous bound as :func:`residual_floor`, taken per free variable instead of
    with norms: ``max|A|·‖λ‖₁`` charges every component with every multiplier times the
    largest entry, while ``φ_i`` only sums ``A_qi·λ_q`` over the rows that touch variable
    ``i``. On sparse rows with large multipliers the norm bound is orders of magnitude
    above the error it bounds (QSCAGR25: it accepted a free residual that is a genuine
    slope, 5e-8 in the original scale, as rounding). ``O(nF·(n + K))``.
    """
    nh = metric.rows(H)
    out = 0.0
    metric.prepare_abs(H, w.x)
    for r in range(w.cnt[NF]):
        i = w.perm[r]
        s = abs(w.fk[i]) + rho * abs(w.x[i])
        if i < nh:
            s = metric.row_abs_dot(H, i, w.x, s)
        s += data.column_abs_dot(A, i, w.rows, w.lam, w.cnt[K])
        out = max(out, s)
    return rounding_gamma(n_vars(w) + w.cnt[K] + 1 + metric.extra_terms(H), eps_of(w)) * out


@jit
def linear_norm(H: Metric, f: FloatArray, n: int) -> float:
    """``‖f − CᵀGd‖∞`` over ``n`` entries: the linear term of the problem as a QP (``‖f‖∞``)."""
    out = 0.0
    b = metric.fit_target(H)
    for i in range(n):
        a = abs(f[i] - (b[i] if i < b.shape[0] else 0.0))
        if a > out:
            out = a
    return out


@jit
def objective_terms(H: Metric, w: Workspace, f: FloatArray, n: int) -> tuple[float, float]:
    """Return ``(fᵀx, xᵀHx)`` of the problem as a QP, from ``w.g = Hx + f``.

    For least squares ``f − CᵀGd`` takes the place of ``f``: ``g`` holds ``CᵀG(Cx − d) + f``, whose
    product with ``x`` is small at a solution however large its two parts are.
    """
    lin = 0.0
    quad = 0.0
    b = metric.fit_target(H)
    for i in range(n):
        fi = f[i] - (b[i] if i < b.shape[0] else 0.0)
        lin += fi * w.x[i]
        quad += (w.g[i] - fi) * w.x[i]
    return lin, quad


@jit
def objective_scale(H: Metric, w: Workspace, n: int) -> float:
    """Return ``max(|fkᵀx|, |xᵀHx|)``: the size of the terms of the duality gap."""
    lin, quad = objective_terms(H, w, w.fk, n)
    return max(abs(lin), abs(quad))


@jit
def _wrong_sign(code: int, mu: float) -> float:
    """By how much the multiplier ``mu`` of an active constraint has the wrong sign (else 0).

    ``mu`` must be ``≤ 0`` at a lower bound and ``≥ 0`` at an upper bound; an equality
    (``FIXED``) takes either sign.
    """
    if code == LOWER:
        return mu
    if code == UPPER:
        return -mu
    return 0.0


@jit
def chopped_residual(w: Workspace, k0: int, k1: int) -> float:
    """Return ``‖β‖∞`` over the constraints ``k0 ≤ k < k1``: the largest wrong-sign multiplier.

    ``(0, n')`` gives ``β_x`` of the variables, ``(n', n'+m)`` ``β_A`` of the affine rows
    (multipliers ``w.mu`` from :func:`multipliers`).
    """
    out = 0.0
    for k in range(k0, k1):
        v = _wrong_sign(w.ws[k], w.mu[k])
        if v > out:
            out = v
    return out


@jit
def release(w: Workspace, k0: int, k1: int, tol: float) -> int:
    """Release the constraints ``k0 ≤ k < k1`` whose multiplier is wrong by more than ``tol``.

    Returns the number of released constraints.
    """
    count = 0
    for k in range(k0, k1):
        if _wrong_sign(w.ws[k], w.mu[k]) > tol:
            set_code(w, k, TO_FREE)
            count += 1
    return count


@jit
def release_one(w: Workspace, tol: float) -> int:
    """Release the constraint with the largest wrong-sign multiplier (above ``tol``).

    The release of a degenerate point, where the constraints that a larger release sets free would
    come back one per solve. Returns 1 if a constraint was released, else 0.
    """
    best = tol
    pick: int = np.int64(-1)  # type: ignore[assignment]  # not a literal (set_code compiles once)
    for k in range(w.ws.shape[0]):
        v = _wrong_sign(w.ws[k], w.mu[k])
        if v > best:
            best = v
            pick = k
    if pick < 0:
        return 0
    set_code(w, pick, TO_FREE)
    return 1


# first constraint index of the variables (not a literal: numba would compile a copy per call)
VARS = plain_int(0)
EMPTY = plain_int(0)  # a count, not a literal


@jit
def release_constraints(
    w: Workspace, p: Params, thresh: float, phi: float, phi_ok: bool, beta_x: float,
    beta_a: float, degenerate: bool, early: bool,
) -> int:  # fmt: skip
    """Release constraints from the working set if the rule says so; return their number.

    ``phi`` is the free residual, ``phi_ok`` whether the face is minimized, ``beta_x`` and
    ``beta_a`` the largest wrong-sign multiplier of the variables and of the rows, ``early``
    whether a release before the face is minimized is allowed.

    The rule is the same for a QP, an LP and Phase I.

    The proportioning test, one per constraint family: release the wrongly signed
    constraints of the family when the face is minimized, or when the free residual is small
    against the chopped one (``GAMMA·φ < β``), an early release. The engine allows none right after
    a zero-length step, which it would only undo, and at most ``n' + m`` between two minimized
    faces: with more it could go round the same faces for ever (ROADMAP §6.3).

    At a degenerate point only at a face minimizer, one constraint at a time, the largest
    violation. Degenerate is a point under the virtual perturbation (``degenerate``), and every
    point where a constraint is tied (:func:`any_tied`), before a step stalls there. Releases by
    proportioning would let the zero-length steps take them back, one per solve (the LP of QCAPRI:
    3200 of 4300 iterations) or in a cycle (QBRANDY: period 686 iterations).
    """
    proportion = early and not degenerate
    release_x = beta_x > thresh and (phi_ok or (proportion and GAMMA * phi < beta_x))
    release_a = beta_a > thresh and (phi_ok or (proportion and GAMMA * phi < beta_a))
    if not (release_x or release_a):
        return EMPTY
    single = degenerate or any_tied(w, p.tol_primal)
    if single and not phi_ok:
        return EMPTY
    if TRACE:
        print("  release", release_x, release_a, "single", single)
    if single:
        return release_one(w, thresh)
    n1 = n_vars(w)
    count = EMPTY
    if release_x:
        count += release(w, VARS, n1, thresh)
    if release_a:
        count += release(w, n1, w.ws.shape[0], thresh)
    return count


@jit
def move_to(H: Metric, w: Workspace, rho: float, k: int, value: float) -> None:
    """Set the value of constraint ``k``: ``x_k`` (``g`` and ``y`` follow) or ``y_j``.

    Moving a variable is exact; ``y`` of the rows outside the factor follows it (those in the
    factor stay at their bound, ``face._left``). A row's ``y`` is only snapped: the rounding
    gap to ``A_j x`` is closed by :func:`engine.restore` and the refresh of ``y`` at the exit.
    """
    n1 = n_vars(w)
    delta = value - w.val[k]
    if delta == 0.0:
        return
    w.val[k] = value
    if k >= n1:
        return
    nh = metric.rows(H)
    if k < nh:
        metric.column_axpy(H, k, delta, w.g)
        w.g[k] += delta * rho
    for p in range(data.col_begin(w.A, k), data.col_end(w.A, k)):
        j = data.col_row(w.A, k, p)
        if w.rpos[j] < 0:
            w.y[j] += delta * data.col_val(w.A, k, p)


@jit
def row_activity(w: Workspace) -> None:
    """Recompute ``y = A x`` exactly for every affine row."""
    data.mul(w.A, w.x, n_vars(w), w.y)


@jit
def row_violation(w: Workspace, y: FloatArray) -> float:
    """Largest violation of ``lbA ≤ A x ≤ ubA`` beyond rounding, relative to the bound.

    ``y`` holds ``A x``, computed exactly. From each violation the rounding error of evaluating
    ``y_j``, ``ROUNDING·eps·Σ|A_ji x_i|``, is deducted, and the rest is divided by
    ``max(1, |bound|)``, so the result is comparable to a tolerance. A row with a price
    (``w.cap``, while a penalized problem is predicted) may be violated.
    """
    n1 = n_vars(w)
    eps = eps_of(w)
    out = 0.0
    for j in range(w.A.shape[0]):
        if w.cap[j] < INF:
            continue
        v = 0.0
        scale = 1.0
        lo = w.lbA[j]
        hi = w.ubA[j]
        if y[j] < lo:
            v = lo - y[j]
            scale = max(scale, abs(lo))
        elif y[j] > hi:
            v = y[j] - hi
            scale = max(scale, abs(hi))
        if v > 0.0:
            _, size = data.row_dot_abs0(w.A, np.int64(j), w.x, n1)
            v = max(0.0, v - ROUNDING * eps * size) / scale
            if v > out:
                out = v
    return out


@jit
def feasible(w: Workspace, tol: float) -> bool:
    """Whether ``w.x`` satisfies every row to within ``tol`` (:func:`row_violation`).

    ``y`` is computed anew from ``x``: the engine's own ``y`` keeps the rows of its working set
    at their bounds and does not show drift. The box is kept exactly (``start.box_start``). The
    tolerance is the solver's own, at most the default (``Options.tol_primal``).
    """
    row_activity(w)
    return bool(row_violation(w, w.y) <= tol)


@jit
def rows_hold(w: Workspace, tol: float) -> bool:
    """Whether every active row is on its bound to within ``tol``, beyond rounding; ``y = A x``.

    A row that the factor could not take is active too. If it is not a combination of the others
    after all, the steps carry it off its bound, to either side.
    """
    n1 = n_vars(w)
    eps = eps_of(w)
    for j in range(w.A.shape[0]):
        code = w.ws[n1 + j]
        if code == FREE:
            continue
        bound = w.ubA[j] if code == UPPER else w.lbA[j]
        _, size = data.row_dot_abs0(w.A, np.int64(j), w.x, n1)
        if not abs(w.y[j] - bound) <= margin(tol, bound) + ROUNDING * eps * size:
            return False
    return True


@jit
def surely_feasible(w: Workspace, x: FloatArray, tol: float) -> bool:
    """Whether ``x`` satisfies all constraints to within ``tol``, whatever rounding hides.

    To the violation of a row it adds what :func:`row_violation` deducts. Far from the origin that
    alone exceeds the tolerance: a point there cannot be told from an infeasible one.
    """
    n = n_vars(w) - 1
    eps = eps_of(w)
    for i in range(n):
        if not w.lb[i] <= x[i] <= w.ub[i]:
            return False
    for j in range(w.A.shape[0]):
        y, size = data.row_dot_abs0(w.A, np.int64(j), x, n)
        error = ROUNDING * eps * size
        lo = w.lbA[j]
        hi = w.ubA[j]
        if abs(lo) < INF and not lo - y + error <= tol * max(1.0, abs(lo)):
            return False
        if abs(hi) < INF and not y - hi + error <= tol * max(1.0, abs(hi)):
            return False
    return True


@jit
def keep_feasible(w: Workspace, tol: float) -> None:
    """Keep ``x`` in ``w.safe`` if it satisfies the rows (one product with ``A``, in ``dy``)."""
    n1 = n_vars(w)
    if w.x[n1 - 1] != 0.0:
        return  # Phase I: κ still carries the violation
    data.mul(w.A, w.x, n1, w.dy)
    if row_violation(w, w.dy) <= tol:
        for i in range(n1):
            w.safe[i] = w.x[i]


@jit
def shorten(w: Workspace, x0: FloatArray, room: float) -> None:
    """Shorten the step from ``x0`` to ``x`` until no row misses its bounds by more than ``room``.

    ``room`` is relative, as in :func:`row_violation`, and holds at ``x0``. The rows are linear
    along the step, so its end is one ratio test away. Needs ``y = A x`` and keeps it.
    """
    n1 = n_vars(w)
    data.mul(w.A, x0, n1, w.dy)
    t = 1.0
    for j in range(w.A.shape[0]):
        move = w.y[j] - w.dy[j]
        up = move > 0.0
        bound = w.ubA[j] if up else w.lbA[j]
        over = w.y[j] - bound if up else bound - w.y[j]
        if not over > 0.0 or move == 0.0:  # a row that does not move ends no step
            continue
        slack = room * max(1.0, abs(np.float64(bound)))
        if over > slack:
            left = bound - w.dy[j] if up else w.dy[j] - bound
            t = min(t, max(0.0, (left + slack) / abs(np.float64(move))))
    for i in range(n1):
        w.x[i] = x0[i] + t * (w.x[i] - x0[i])
    row_activity(w)


@jit
def pull_back(w: Workspace, tol: float) -> bool:
    """Make ``x`` feasible if it left the rows: back on the segment to the feasible ``w.safe``.

    ``f`` is convex: the point is no worse than ``w.safe`` if ``x`` was not. Returns whether ``x``
    changed; ``y`` is then exact.
    """
    n1 = n_vars(w)
    for i in range(n1):
        if not abs(w.x[i]) < INF:  # left by a solve that broke down
            for q in range(n1):
                w.x[q] = w.safe[q]
            row_activity(w)
            return True
    row_activity(w)
    if row_violation(w, w.y) <= tol:
        return False
    shorten(w, w.safe, 0.0)
    return True


@jit
def lowers(H: Metric, w: Workspace, x0: FloatArray) -> bool:
    """Whether ``½xᵀHx + fᵀx``, penalties included, is lower at ``w.x`` than at ``x0``.

    The difference of a quadratic is its gradient halfway times the step: the objectives, which
    share most of their digits near the solution, are not subtracted. ``g``, ``tmp`` and ``dy``
    are scratch.
    """
    n1 = n_vars(w)
    for i in range(n1):
        w.tmp[i] = 0.5 * (w.x[i] + x0[i])
    metric.gradient_term(H, w.tmp, w.g)
    change = 0.0
    for i in range(n1 - 1):
        gi = np.float64(w.f[i])
        if i < metric.rows(H):
            gi += w.g[i]
        change += gi * (np.float64(w.x[i]) - x0[i])
    data.mul(w.A, w.x, n1, w.y)
    data.mul(w.A, x0, n1, w.dy)
    for j in range(w.A.shape[0]):
        if w.cap[j] < INF:
            now = max(w.lbA[j] - w.y[j], w.y[j] - w.ubA[j], 0.0)
            before = max(w.lbA[j] - w.dy[j], w.dy[j] - w.ubA[j], 0.0)
            change += np.float64(w.cap[j]) * (np.float64(now) - before)
    return bool(change < 0.0)


@jit
def directions(w: Workspace) -> None:
    """Write the direction of every constraint into ``dv``: ``d_i`` of a free variable, ``A_j d``.

    The constraints of the face do not move: fixed variables and the rows of the factor get
    0 (``A_j d = 0`` is what the direction solves for). A row outside the factor gets
    ``A_j d``, or 0 below the rounding of that product (``ROUNDING·eps`` times the size of its
    terms). ``x`` moves along the computed ``d``, so the row moves by ``A_j d`` however inaccurate
    ``d`` is: a rate taken for 0 would let it cross its bound unseen. Whether the motion of an
    active row is its own or the error of ``d`` is decided once it blocks (``DEP_BLOCKED``, then
    ``DEP_MEASURED``). A constraint moves with the step exactly when its ``dv`` is not 0.
    """
    n1 = n_vars(w)
    nF = w.cnt[NF]
    own = ROUNDING * eps_of(w)
    for i in range(n1):
        w.dv[i] = 0.0
    for r in range(nF):
        w.dv[w.perm[r]] = w.d[r]
    for j in range(w.A.shape[0]):
        w.dy[j] = 0.0
        if w.rpos[j] >= 0:
            continue
        s, sabs = data.row_dot_gather_abs(w.A, np.int64(j), w.perm, w.d, nF)
        w.dy[j] = 0.0 if abs(s) <= own * sabs else s


@jit
def ignored(dep: int | np.integer) -> bool:
    """Whether an active row never blocks: it did, and was measured dependent (``DEP_MEASURED``).

    Its motion is the error of the direction, or that of a row the factor takes for the same.
    """
    return dep == DEP_MEASURED


@jit
def _blocks(code: int, dep: int) -> bool:
    """Whether a moving constraint takes part in the ratio test as a blocker.

    Inactive constraints do (every moving variable is one); dependent active rows too,
    except those measured dependent after they blocked a step (``DEP_MEASURED``: their
    ``A_j d`` is the error of the direction, face.transition).
    """
    return bool(code == FREE or not ignored(dep))


@jit
def breakpoint_of(value: float, lo: float, hi: float, s: float, relax: float) -> float:
    """Step at which a constraint of value ``value`` moving at rate ``s`` reaches a bound.

    The bound is relaxed outward by ``relax·max(1, |bound|)`` (0 for an exact breakpoint).
    ``inf`` if it moves toward no finite bound; clamped at zero. Both passes of
    :func:`ratio_test` compute breakpoints here, with the same operations in the same
    precision, so a breakpoint of pass 2 never exceeds the identical one of pass 1.
    """
    if s < 0.0:
        if lo == -INF:
            return INF
        a = (lo - margin(relax, lo) - value) / s
    else:
        if hi == INF:
            return INF
        a = (hi + margin(relax, hi) - value) / s
    return a if a > 0.0 else 0.0


@jit
def _limits(code: int, dep: int, side: float, s: float, floor: float) -> bool:
    """Whether a constraint that moves at rate ``s`` can limit the step (:func:`ratio_test`).

    Scalars, not the workspace, as :func:`_quiet`.
    """
    return _blocks(code, dep) and not _quiet(side, s, floor)


@jit
def ratio_test(w: Workspace, tol: float, floor: float) -> tuple[float, int]:
    """Harris ratio test over the moving constraints (``dv`` from :func:`directions`).

    A dependent row that moves away from its bound into the feasible side leaves the
    working set first (it has no multiplier, so this changes neither the face nor the
    optimality conditions), and is then an inactive row like the others. Pass 1 finds
    the largest step that keeps every constraint within its bound relaxed by ``tol_k``:
    ``tol·max(1, |bound|)`` for a row, 0 for a variable (the box is kept exactly). Pass 2
    takes, among the constraints whose exact breakpoint is within that step, the one with
    the largest ``|dv|``, the best-conditioned pivot for the factor. The returned step is
    that constraint's exact breakpoint.

    Tied constraints at a noise rate (``floor``, :func:`rate_floor`) do not take part.

    Returns ``(α, k)`` with the limiting constraint ``k`` (``-1`` and ``inf`` if none).
    """
    n1 = n_vars(w)
    nk = w.ws.shape[0]
    alpha_max = INF
    for k in range(nk):
        s = w.dv[k]
        if s == 0.0:
            continue
        c = w.ws[k]
        if (c == LOWER and s > 0.0) or (c == UPPER and s < 0.0):
            set_code(w, k, TO_FREE)  # a dependent row leaves its bound into the feasible side
        dep = w.dep[k - n1] if k >= n1 else DEP_NONE
        if not _limits(w.ws[k], dep, w.vside[k], s, floor):
            continue
        relax = tol if k >= n1 else 0.0
        a = breakpoint_of(w.val[k], w.lo[k], w.hi[k], s, relax)
        if a < alpha_max:
            alpha_max = a
    alpha = INF
    arg = -1
    if alpha_max == INF:
        return alpha, arg
    best = 0.0
    for k in range(nk):
        s = w.dv[k]
        if s == 0.0:
            continue
        dep = w.dep[k - n1] if k >= n1 else DEP_NONE
        if not _limits(w.ws[k], dep, w.vside[k], s, floor):
            continue
        a = breakpoint_of(w.val[k], w.lo[k], w.hi[k], s, 0.0)
        if a <= alpha_max and abs(s) > best:
            best = abs(s)
            alpha = a
            arg = k
    return alpha, arg


@jit
def objective(w: Workspace) -> float:
    """Return the objective ``½xᵀ(H + ρI)x + fkᵀx``, as ``½(fk + g)ᵀx`` from the gradient."""
    obj = 0.0
    for i in range(n_vars(w)):
        obj += 0.5 * (w.fk[i] + w.g[i]) * w.x[i]
    return obj


@jit
def made_progress(decrease: float, obj: float, tol: float) -> bool:
    """Whether a step lowered the objective ``obj`` by more than ``tol·max(1, |obj|)``.

    The stall test of every step (:func:`step`, ``path.search``): a step of rounding-error
    length, or one that barely moves the objective, counts as a stall (ROADMAP §6.4).
    """
    return decrease > margin(tol, obj)


@jit
def step(H: Metric, w: Workspace, length: float, tol: float) -> bool:
    """Advance the constraints along the direction (``val += length·dv``) and ``g``.

    Returns whether the step lowered the objective by more than ``tol·max(1, |obj|)``. A
    step of rounding-error length, or one that barely moves the objective, is a stall like a
    zero step, and the stall counter must not reset on it (anti-cycling, ROADMAP §6.4): a QP
    can return to the same face again and again with full Newton steps of no consequence in
    between (QFORPLAN). The decrease is ``−(length·gᵀd + ½·length²·dᵀ(H + ρI)d)`` over the
    free variables (``hd = (H + ρI)d``; no quadratic term in the identity metric), the
    objective ``½(fk + g)ᵀx``, both before the step.
    """
    nF = w.cnt[NF]
    nh = metric.rows(H)
    obj = objective(w)
    gd = 0.0
    dhd = 0.0
    for r in range(nF):
        gd += w.g[w.perm[r]] * w.d[r]
        if nh > 0:
            dhd += w.d[r] * w.hd[r]
    progress = made_progress(-(length * gd + 0.5 * length * length * dhd), obj, tol)
    for k in range(w.ws.shape[0]):
        w.val[k] += length * w.dv[k]
    if nh == 0:
        return progress
    for r in range(nF):
        w.g[w.perm[r]] += length * w.hd[r]
    metric.prepare_gather(H, w.perm, w.d, nF)
    for i in range(nh):
        if w.pos[i] < 0:
            s = metric.row_gather_dot(H, i, w.perm, w.d, nF, 0.0)
            w.g[i] += length * s
    return progress


@jit
def activate(H: Metric, w: Workspace, rho: float, arg: int, tol: float, floor: float) -> int:
    """Activate the constraints that reached a bound in a blocked step.

    The blocking constraint ``arg`` is always activated; any other inactive moving
    constraint that moved toward a bound and ended within ``tol·max(1, |bound|)`` of it
    (or beyond it, by the Harris relaxation) is activated too, unless it is tied at a noise
    rate (``floor``, :func:`rate_floor`). Each is snapped to its bound (:func:`move_to`). If ``arg``
    is a dependent active row, it travelled ``tol`` beyond its bound along a direction of
    the face: that is evidence that it is not in the span of the factor rows, and it
    becomes ``DEP_BLOCKED`` (``face.transition`` tries it once more).
    Returns the number of constraints activated or marked.
    """
    n1 = n_vars(w)
    count = 0
    for k in range(w.ws.shape[0]):
        s = w.dv[k]
        if s == 0.0:
            continue
        lo = w.lo[k]
        hi = w.hi[k]
        c = w.ws[k]
        if c != FREE:  # dependent active row: only as the blocking constraint
            if k == arg and not ignored(np.int64(w.dep[k - n1])):
                w.val[k] = hi if c == UPPER or (c == FIXED and s > 0.0) else lo
                w.dep[k - n1] = DEP_BLOCKED
                count += 1
            continue
        if k == arg:  # the blocking constraint: at the bound it moves toward, wherever it is
            code = LOWER if s < 0.0 and lo > -INF else (UPPER if s > 0.0 and hi < INF else FREE)
        else:  # a tie, unless it moves at a noise rate under the virtual perturbation
            code = FREE if _quiet(w.vside[k], s, floor) else toward(w.val[k], lo, hi, s, tol)
        if code != FREE:
            _snap_active(H, w, rho, k, code)
            count += 1
    return count


@jit_inline
def _snap_active(H: Metric, w: Workspace, rho: float, k: int, code: int) -> None:
    """Constraint ``k`` joins the working set at the bound ``code``, its value snapped to it."""
    move_to(H, w, rho, k, w.lo[k] if code == LOWER else w.hi[k])
    set_code(w, k, code)


# --------------------------------------------------------------------------- virtual perturbation
# At a degenerate point the constraints tied at their bounds get *virtual* slacks (Wolfe 1963,
# "A technique for resolving degeneracy in linear programming"): distinct positive numbers on
# a scale below every real slack. The real point and bounds do not move. Tied constraints block
# by their virtual slacks, so a zero-length real step is a positive step of the local problem
# (the linear objective gᵀz over the cone of the tied constraints), whose objective falls at
# every step: no working set can repeat. The mode ends with a real step of positive length (no
# tied constraint blocks the direction) or at a face minimizer with every multiplier of the
# right sign, where the point is optimal. Nothing is restored. ``vslack`` holds the virtual slack
# and ``vside`` the side (−1 at the lower bound, +1 at the upper, 0 not tied) while the mode lasts.
@jit
def _virtual_slack(k: int) -> float:
    """Distinct, deterministic virtual slack of constraint ``k`` in [1, 2)."""
    return 1.0 + scattered(k)


@jit
def _tied_side(code: int, dep: int, value: float, lo: float, hi: float, tol: float) -> float:
    """Return the side at which a constraint is tied at the current point (−1, +1; 0: not tied).

    Tied are the inactive constraints at a bound (within ``tol``) and the dependent active
    rows (in the working set but not in the factor: they have no multiplier, and a working
    set that holds them is not a basis of the point; the caller takes them out of it). Not those
    measured dependent after they blocked a step (``DEP_MEASURED``: their rate is the error of
    the direction, and they never block). ``dep`` is the state of a row outside the factor, and
    ``DEP_MEASURED`` for every other constraint. Scalars, not the workspace, as :func:`_quiet`.
    """
    if code == FREE:
        code = at_bound(value, lo, hi, tol)
    elif ignored(dep):
        return 0.0
    return -1.0 if code == LOWER else (1.0 if code == UPPER else 0.0)


@jit
def any_tied(w: Workspace, tol: float) -> bool:
    """Whether some constraint is tied at the current point (:func:`_tied_side`): a degenerate one.

    Equalities and κ are never tied.
    """
    n1 = n_vars(w)
    for k in range(w.ws.shape[0]):
        if k == n1 - 1 or w.lo[k] == w.hi[k]:
            continue
        dep = w.dep[k - n1] if k >= n1 and w.rpos[k - n1] < 0 else DEP_MEASURED
        if _tied_side(w.ws[k], dep, w.val[k], w.lo[k], w.hi[k], tol) != 0.0:
            return True
    return False


@jit
def enter_virtual(w: Workspace, tol: float) -> int:
    """Give every constraint tied at the current point a virtual slack; return their number.

    The ties are those of :func:`_tied_side`; equalities and κ are never tied. A dependent row
    leaves the working set at the bound it sits at.
    """
    n1 = n_vars(w)
    kappa = n1 - 1
    count = 0
    for k in range(w.ws.shape[0]):
        w.vside[k] = 0.0
        if k == kappa or w.lo[k] == w.hi[k]:
            continue
        dep = w.dep[k - n1] if k >= n1 and w.rpos[k - n1] < 0 else DEP_MEASURED
        side = _tied_side(w.ws[k], dep, w.val[k], w.lo[k], w.hi[k], tol)
        if side != 0.0:
            if w.ws[k] != FREE:
                set_code(w, k, TO_FREE)
            w.vside[k] = side
            w.vslack[k] = _virtual_slack(k)
            count += 1
    return count


@jit
def join_virtual(w: Workspace, tol: float) -> None:
    """Tie the constraints that came to sit at a bound inside the virtual problem.

    These are the constraints released at a face minimizer and the active rows that became
    dependent after an activation. They sit at the current virtual point, so with slack 0
    they would tie among themselves: they get slacks of the next level of the perturbation
    (Wolfe's recursion; the ε² of the lexicographic rule), ``VIRTUAL_LEVEL`` times the smallest
    positive slack, distinct by index.
    """
    n1 = n_vars(w)
    kappa = n1 - 1
    smallest = 1.0
    for k in range(w.ws.shape[0]):
        if w.vside[k] != 0.0 and w.ws[k] == FREE and 0.0 < w.vslack[k] < smallest:
            smallest = w.vslack[k]
    for k in range(w.ws.shape[0]):
        if w.vside[k] != 0.0 or k == kappa or w.lo[k] == w.hi[k]:
            continue
        dep = w.dep[k - n1] if k >= n1 and w.rpos[k - n1] < 0 else DEP_MEASURED
        side = _tied_side(w.ws[k], dep, w.val[k], w.lo[k], w.hi[k], tol)
        if side != 0.0:
            if w.ws[k] != FREE:
                set_code(w, k, TO_FREE)
            w.vside[k] = side
            w.vslack[k] = VIRTUAL_LEVEL * smallest * _virtual_slack(k)


@jit
def leave_virtual(w: Workspace) -> None:
    """End the virtual perturbation: no constraint is tied any more."""
    for k in range(w.ws.shape[0]):
        w.vside[k] = 0.0


@jit
def rate_floor(w: Workspace, virtual: bool) -> float:
    """Under the virtual perturbation, ``ROUNDING·eps`` times the largest ``|dv|``, else -1.

    The rate of a tied constraint below it is rounding noise of the direction (a row dependent
    on the face, a variable the direction barely moves): it neither blocks nor ties
    (:func:`ratio_test`, :func:`activate`, :func:`virtual_ratio`). Its value still follows
    the step, which crosses its bound by at most the noise times the step, as the Harris
    relaxation allows.
    """
    if not virtual:
        return -1.0
    rmax = 0.0
    for k in range(w.ws.shape[0]):
        rmax = max(rmax, abs(w.dv[k]))
    return ROUNDING * eps_of(w) * rmax


@jit
def _quiet(side: float, s: float, floor: float) -> bool:
    """Whether a constraint is tied (``side ≠ 0``) and moves at a noise rate ``|s| ≤ floor``.

    Never with ``floor < 0`` (outside the mode). Scalars, not the workspace: called once per
    moving constraint, and numba passes the ``Workspace`` tuple by value.
    """
    return floor >= 0.0 and side != 0.0 and abs(s) <= floor


@jit
def virtual_ratio(w: Workspace, floor: float) -> tuple[int, float]:
    """Return the tied constraint the direction reaches first in virtual slack, and that step.

    A tied constraint moves toward its bound at the rate ``r = −dv`` (lower) or ``dv`` (upper);
    its virtual breakpoint is ``slack / r``. Ties (probability zero with the distinct slacks)
    go to the lowest index; rates up to ``floor`` (:func:`rate_floor`) are noise. ``(-1, inf)``
    if no tied constraint moves toward its bound: the real step is then positive.

    An equality row outside the factor that the direction moves has no slack on either side: it
    blocks before any tied constraint, at 0, and joins the factor (the fastest one first).
    Passed over, the virtual step would leave the cone of the tied constraints, and two nearly
    dependent equalities could take turns in the factor forever (the LP perold).
    """
    arg = -1
    best = INF
    n1 = n_vars(w)
    fastest = 0.0
    for k in range(n1, w.ws.shape[0]):
        if (
            w.ws[k] == FIXED and w.rpos[k - n1] < 0 and abs(w.dv[k]) > fastest
            and not ignored(np.int64(w.dep[k - n1]))
        ):  # fmt: skip
            fastest = abs(w.dv[k])
            arg = k
            best = 0.0
    if arg >= 0:
        return arg, best
    for k in range(w.ws.shape[0]):
        side = w.vside[k]
        if side == 0.0 or w.ws[k] != FREE:
            continue
        r = side * w.dv[k]
        if r > floor:
            a = w.vslack[k] / r
            if a < best:
                best = a
                arg = k
    return arg, best


@jit
def virtual_step(H: Metric, w: Workspace, rho: float, arg: int, tau: float) -> None:
    """Advance the virtual slacks by ``tau`` along ``dv`` and activate ``arg`` at its bound."""
    for k in range(w.ws.shape[0]):
        side = w.vside[k]
        if side == 0.0 or w.ws[k] != FREE or k == arg:
            continue
        s = w.vslack[k] - tau * side * w.dv[k]
        w.vslack[k] = s if s > 0.0 else 0.0
    if w.ws[arg] == FIXED:  # an equality row: tau = 0, nothing moves
        w.dep[arg - n_vars(w)] = DEP_BLOCKED
        return
    side = w.vside[arg]
    w.vside[arg] = 0.0
    w.vslack[arg] = 0.0
    _snap_active(H, w, rho, arg, TO_LOWER if side < 0.0 else TO_UPPER)
    n1 = n_vars(w)
    if arg >= n1:  # it blocked a step: if dependent, it is tried once more
        w.dep[arg - n1] = DEP_BLOCKED
