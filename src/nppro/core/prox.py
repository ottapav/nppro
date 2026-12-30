"""Proximal loop for a semidefinite Hessian (ROADMAP §6.6).

For ``H ⪰ 0`` the loop solves a sequence of strictly convex QPs

    minimize ½ xᵀ(H + ρI)x + (f − ρ·x_k)ᵀx        (same constraints)

with the unchanged engine. While ``ρ`` stays (see "Weight" below), ``H + ρI`` does not
change, so the face factor and the working set carry over from one pass to the next: only
``fk = f − ρ·x_k`` differs, exactly as after ``Solver.update(f=…)``. At the subproblem optimum

    H x + f + lam_x + Aᵀ lam_A = −ρ (x − x_k),

so ``ρ‖x − x_k‖`` *is* the dual residual of the original problem and the
loop stops when it is small. If the original problem is unbounded, the passes
drift along a recession ray, and the proximal step ``x − x_k`` becomes one;
every pass tests it with :func:`certificate.ray_ok`.

Extrapolation. If a pass moved by ``d = x − x_k`` with ``H d = 0`` (a direction of zero
curvature, the LP part of the problem), the optimality conditions of the pass,
``H x + f + ρ d + Nλ = 0``, hold at ``x + t·d`` for every ``t ≥ 0`` with the same ``λ``
and the weight ``ρ/(1 + t)``. So the next passes would repeat the step ``d`` until a
constraint blocks it, one pass each. The loop instead moves the centre at once to
``x + (t_max − 1)·d`` (``t_max`` the step to the first blocking constraint), which is one
proximal step with a smaller weight (convergent for weights bounded above), and leaves the
last step, with its activation, to the next pass. This needs a pass that kept its face (no
factor update: ``d`` lies in it) and a constraint that blocks ``d`` (otherwise ``d`` is a ray
candidate for :func:`certificate.ray_ok`), and goes no farther than the passes left in the
budget could. The computed ``d`` carries the rounding of the passes, so ``H d`` is zero only
up to it: the move also stops at the minimum of the objective along ``d``, which keeps it a
descent step and also shortens passes along weakly curved directions (QFORPLAN: 7 600
passes to 45).

Weight. The passes contract the error along a direction of curvature ``λ`` by ``ρ/(λ + ρ)``,
so where ``λ ≪ ρ`` (a badly scaled or nearly singular ``H``) they barely move. A pass that
leaves more than ``PROX_SLOW`` of the last residual divides the weight by ten, down to
``Params.prox_floor`` times the first one; the face factor holds ``H + ρI`` and is rebuilt. A
subproblem that then ends in a numerical error takes the weight back up and does not go that
low again.

Finish of a fit. For least squares ``ρ‖x − x_k‖`` hides what is left: along a singular direction
``σ`` of ``C`` an error ``e`` of ``x`` makes a residual of ``σ²e``, so a tolerance of 1e-9 is met
with errors of order one from ``κ(C) ≈ 10⁵``. The factor does not square ``C``, so the weight need
not stay: when the passes converge or get slow, :func:`finish_fit` solves on from the face they
found without a weight, or with one at the level of rounding if the free columns are dependent.
If neither works the loop goes on as for any other ``H``. Where the passes converge at a vertex (as
many active rows as free variables) no direction is left to correct, and the multipliers of a
smaller weight would only be worse.

With ``ρ = 0`` (a positive definite ``H``, or an LP) the first pass is the
whole solve: there is a single code path for every QP.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from nppro.core import certificate, data, engine, face, kernels, metric, rules, wset
from nppro.core.arrays import FloatArray, Int32Array
from nppro.core.jit import FALSE, TRACE, TRUE, jit, jit_entry, jit_inline
from nppro.core.metric import Metric
from nppro.core.profile import P_FINALIZE, P_OUTER, timer_start, timer_stop
from nppro.core.settings import (
    DIRECT_MARGIN_GIVEN,
    ENGINE_MAX_REFINE,
    INF,
    PROX_FINISH,
    PROX_RAISE,
    PROX_SHRINK,
    PROX_SLOW,
)
from nppro.core.workspace import (
    EV_SOLVES,
    FREE,
    ITER,
    NF,
    OUTER_ITER,
    REFACTS,
    RESTART_ITER,
    UPDATES,
    K,
    Params,
    Workspace,
    eps_of,
    n_vars,
)


class Weights(NamedTuple):
    """Proximal weights of the attempts of a solve (:func:`driver.minimize_with_restart`)."""

    first: float  # 0: H is solved directly
    retry: float  # after a numerical error
    last: float  # after the retry failed too (0: no such attempt)


class Policy(NamedTuple):
    """How a new ``H`` is to be solved: what the options say, whatever ``H`` is."""

    relative: Weights  # in units of max|H|
    margin: float  # H is solved directly if H − margin·max|H|·I factors
    given: bool  # the user set the weight (Options.prox_rho)
    limit: int  # iterations of an engine run without a proximal weight
    proximal_limit: int  # and with one: every pass costs a few


@jit_entry
def choose_weights(
    H: Metric, policy: Policy, unit: float, definite: bool, perm: Int32Array, W: FloatArray
) -> tuple[Weights, float, bool]:
    """Return the weights for ``H``, their unit ``max|H|``, and whether ``H`` is convex.

    ``(0, ρ_1, ρ_2)`` if ``H`` is solved directly, else ``(ρ_1, ρ_2, ρ_3)``: those of ``policy``
    times ``max|H|``. Two Cholesky attempts (ROADMAP D12): ``H + ρ_2 I`` decides whether ``H`` is
    convex to within the tolerance, ``H − margin·max|H|·I`` whether it is positive definite enough
    to be solved without a proximal term (a numerical error falls back to the proximal loop).
    If the user set the weight (``policy.given``), the margin is ``DIRECT_MARGIN_GIVEN·ρ_2``, and
    there is one restart at most. A least-squares factor has a test of its own
    (``settings.FACTOR_DIRECT_MARGIN``), and its proximal loop ends without the weight
    (:func:`finish_fit`).

    ``unit`` replaces ``max|H|`` when ``H = 0``: no row is left in a fit, and the proximal term
    keeps the size it had. ``definite`` skips both attempts: ``H`` is solved directly. ``perm``
    and ``W`` (at least ``n``, ``n × n``) are scratch.
    """
    relative, given = policy.relative, policy.given
    largest = np.float64(metric.max_abs(H))
    if largest > 0.0:
        unit = largest
    first = relative.first * unit
    retry = max(first, relative.retry * unit)
    kind = 0
    if not definite:
        strict = DIRECT_MARGIN_GIVEN * retry if given else policy.margin * unit
        kind = metric.definiteness(H, perm, -strict, retry, W)
    if kind != 0:
        return Weights(first, retry, relative.last * unit), unit, kind == 1
    if metric.refines_by_step(H):
        return Weights(0.0, retry, 0.0), unit, True  # a restart meets a dependent face
    if given:
        return Weights(0.0, 0.0, 0.0), unit, True
    return Weights(0.0, first, retry), unit, True


@jit
def _with_rows(w: Workspace, p: Params, status: int) -> int:
    """Return the status of an engine run with a weight that can be raised again.

    One too small for a nearly dependent face shows in the rows, which drift off their bounds:
    ``NUMERICAL_ERROR``.
    """
    if status == engine.OPTIMAL and not rules.feasible(w, p.tol_primal):
        return engine.NUMERICAL_ERROR
    return status


@jit_inline
def minimize_proximal(H: Metric, w: Workspace, rho: float, p: Params, max_iter: int) -> int:
    """Minimize ``½xᵀHx + fᵀx`` (``f`` in ``w.f``) from the feasible ``w.x`` and ``w.ws``.

    All passes share the budget ``max_iter``. On return ``w.cnt`` holds the
    ``w.cnt[ITER]`` summed over the passes and ``w.cnt[OUTER_ITER]`` their
    number; the multipliers belong to the original problem, not to the last
    subproblem. For ``UNBOUNDED`` the ray is in ``w.cert``.
    """
    n1 = n_vars(w)
    n = n1 - 1
    if rho == 0.0:
        w.cnt[OUTER_ITER] = 1
        return engine.iterate(H, w, 0.0, p, max_iter, TRUE, TRUE, TRUE)
    iters = 0
    status = engine.MAX_ITER
    for i in range(n1):
        w.xk[i] = w.x[i]
        w.fk[i] = w.f[i] - rho * w.xk[i]
    passes = 0
    hnorm = rules.matrix_row_norm(H, 0.0)
    eps = eps_of(w)
    fresh = TRUE
    rho_first = rho
    rho_floor = rho * p.prox_floor
    last = INF  # ρ‖x − x_k‖ of the last pass at this weight
    fit = metric.refines_by_step(H)  # least squares, not finished yet
    finish = False
    finished = False
    while iters < max_iter:
        if finish:
            status = finish_fit(H, w, hnorm, p, max_iter)
            finished = status != engine.NUMERICAL_ERROR
            if finished:
                iters += w.cnt[ITER]
                passes += w.cnt[OUTER_ITER]
                break
            fit = finish = False
            _reweight(w, rho)
            fresh = TRUE
            last = INF
        status = engine.iterate(H, w, rho, p, max_iter - iters, fresh, FALSE, FALSE)
        passes += 1
        iters += w.cnt[ITER]
        if rho < rho_first:
            status = _with_rows(w, p, status)
        if status == engine.NUMERICAL_ERROR and rho < rho_first:  # shrunk too far
            rho = min(PROX_RAISE * rho, rho_first)
            rho_floor = rho
            _reweight(w, rho)
            fresh = TRUE
            last = INF
            status = engine.MAX_ITER
            continue
        if status != engine.OPTIMAL:
            break
        t0 = timer_start()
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
        floor = kernels.rounding_gamma(n + 1 + metric.extra_terms(H), eps) * (
            hnorm * rules.norm_inf(w.x, n) + rules.norm_inf(w.f, n) + metric.offset_norm(H)
        )
        floor_gap = kernels.rounding_gamma(n, eps) * size + xsum * floor
        thresh = engine.dual_threshold(p, max(rules.linear_norm(H, w.f, n), rules.norm_inf(w.g, n)))
        thresh_gap = engine.dual_threshold(p, rules.objective_scale(H, w, n))
        timer_stop(w, P_OUTER, t0)
        if TRACE:
            print("  prox: pass", passes, "iterations", w.cnt[ITER], "rho*step", rho * step,
                  "of", max(thresh, floor), "rho*gap", rho * abs(gap))  # fmt: skip
        if rho * step <= max(thresh, floor) and rho * abs(gap) <= thresh_gap + floor_gap:
            if not fit or w.cnt[NF] == w.cnt[K]:
                break
            finish = True
            status = engine.MAX_ITER
            continue
        if _ray(H, w, step, p):
            status = engine.UNBOUNDED
            break
        # the passes would repeat the step along a direction of zero curvature until it is
        # blocked (module docstring): move there at once, one step short, and not beyond the
        # minimum of the objective along it (cᵀHc is zero only up to rounding)
        block = 0.0  # a pass that changed its face does not repeat
        curvature = 0.0
        if w.cnt[UPDATES] == 0 and w.cnt[REFACTS] == 0:
            block, curvature = blocking_step(H, w, w.tmp, eps)
        slope = 0.0  # (H x + f)ᵀc; w.g holds H x + f + ρ(x − x_k) = H x + f + ρ·step·c
        for i in range(n):
            slope += (w.g[i] - rho * step * w.tmp[i]) * w.tmp[i]
        reach = 0.0
        if slope < 0.0:
            reach = block if curvature <= 0.0 else min(block, -slope / curvature)
        # never farther than the passes left in the budget could go, one step each
        jump = min(reach, (max_iter - iters) * step) - step
        if jump > step and block < INF:  # unblocked: a ray, which ray_ok judges, not a jump
            if TRACE:
                print("  prox: extrapolate by", jump / step, "steps")
            for i in range(n):
                w.x[i] += jump * w.tmp[i]
            for i in range(n1):
                w.xk[i] = w.x[i]
                w.fk[i] = w.f[i] - rho * w.xk[i]
            fresh = TRUE  # g and y at the new x
            status = engine.MAX_ITER
            continue
        slow = rho * step > PROX_SLOW * last
        last = rho * step
        if slow and fit:
            finish = True
            status = engine.MAX_ITER
            continue
        if slow and rho > rho_floor:
            rho = max(PROX_SHRINK * rho, rho_floor)
            _reweight(w, rho)
            fresh = TRUE
            last = INF
            status = engine.MAX_ITER
            continue
        # next pass: centre x_k ← x; g = (H + ρI)x + fk follows the change of fk exactly
        # (fk_new − fk_old = −ρ(x − x_k), one rounding per entry); y = A x is unchanged
        for i in range(n1):
            shift = -rho * (w.x[i] - w.xk[i])
            w.xk[i] = w.x[i]
            w.fk[i] = w.f[i] - rho * w.xk[i]
            w.g[i] += shift
        fresh = FALSE
        status = engine.MAX_ITER  # a pass that is not the last leaves the budget as the verdict
    # the multipliers of the original problem: gradient H x + f
    for i in range(n1):
        w.fk[i] = w.f[i]
    if status != engine.UNBOUNDED:
        t0 = timer_start()
        engine.finalize(H, w, 0.0, status == engine.OPTIMAL)
        timer_stop(w, P_FINALIZE, t0)
    # the factor holds another H + ρI than the next solve starts with
    if finished or rho != rho_first:
        face.invalidate(w)
    w.cnt[ITER] = iters
    w.cnt[OUTER_ITER] = passes
    return status


@jit
def _ray(H: Metric, w: Workspace, step: float, p: Params) -> bool:
    """Whether the objective falls without bound along the pass ``w.tmp = x − x_k``.

    ``step > 0`` is its largest entry: ``w.tmp`` is divided by it. A ray goes to ``w.cert``.
    ``w.fk`` is ``f`` afterwards.
    """
    n = n_vars(w) - 1
    for i in range(n):
        w.tmp[i] /= step
    w.tmp[n] = 0.0
    for i in range(n + 1):
        w.fk[i] = w.f[i]
    if not certificate.ray_ok(H, w, w.tmp, p.tol_primal, p.tol_dual):
        return False
    certificate.set_ray(w, w.tmp)
    return True


@jit
def finish_fit(H: Metric, w: Workspace, hnorm: float, p: Params, max_iter: int) -> int:
    """Solve a least-squares problem to the accuracy of its factor, from a point near its solution.

    A direct solve (``ρ = 0``) from the face of ``w.ws``; if it breaks down (a face with
    dependent columns, ``metric.rank_floor``), proximal passes with the weight
    ``PROX_FINISH·ε·hnorm``, ``hnorm = ‖|C|ᵀ|C|‖∞``. The passes stop as the engine's refinement
    does, by the change of the fit (:func:`metric.fit_norm`): it no longer halves, or no digit
    is left. The gradient could not tell (module docstring). With a weight that small, a pass of an
    unbounded problem is a ray (:func:`_ray`); without the test it would end far out, where the
    rounding of ``x`` hides every residual.

    Each weight has the whole budget ``max_iter``. Returns the engine's status, or
    ``NUMERICAL_ERROR`` if both weights failed or needed more iterations; ``w.x`` and ``w.ws``
    are then the last good ones, but the factor is not. ``w.cnt[ITER]`` and ``w.cnt[OUTER_ITER]``
    count the weight that ended the solve; the iterations of a failed one are added to
    ``w.cnt[RESTART_ITER]``.
    """
    n1 = n_vars(w)
    eps = eps_of(w)
    least = eps * np.sqrt(hnorm)
    for k in range(w.ws.shape[0]):
        w.wk[k] = w.ws[k]
    for rho in (0.0, PROX_FINISH * eps * hnorm):
        _reweight(w, rho)
        iters = 0
        last = INF
        for i_pass in range(ENGINE_MAX_REFINE):
            status = engine.iterate(H, w, rho, p, max_iter - iters, TRUE, FALSE, TRUE)
            status = _with_rows(w, p, status)
            iters += w.cnt[ITER]
            w.cnt[ITER] = iters
            w.cnt[OUTER_ITER] = i_pass + 1
            if status != engine.OPTIMAL:
                break
            for i in range(n1):
                w.tmp[i] = w.x[i] - w.xk[i]
            step = metric.fit_norm(H, w.tmp)
            if TRACE:
                print("  prox: finish with", rho, "iterations", iters, "step", step)
            if rho == 0.0:
                return status
            moved = rules.norm_inf(w.tmp, n1)
            if moved > 0.0 and _ray(H, w, moved, p):
                _step_back(w)  # not from far out on the ray: the next solve starts at x
                return engine.UNBOUNDED
            if step <= least * rules.norm_inf(w.x, n1) or step > 0.5 * last:
                return status
            last = step
            for k in range(w.ws.shape[0]):
                w.wk[k] = w.ws[k]
            for i in range(n1):
                w.xk[i] = w.x[i]
                w.fk[i] = w.f[i] - rho * w.xk[i]
        limit = status == engine.MAX_ITER and w.cnt[EV_SOLVES] >= p.max_solves
        if limit or status in (engine.OPTIMAL, engine.TIME_LIMIT, engine.INTERRUPTED):
            return status
        w.cnt[RESTART_ITER] += iters
        _step_back(w)
    return engine.NUMERICAL_ERROR


@jit
def _step_back(w: Workspace) -> None:
    """Return to the centre ``w.xk`` of the last pass and its working set ``w.wk``."""
    for i in range(n_vars(w)):
        w.x[i] = w.xk[i]
    for k in range(w.ws.shape[0]):
        wset.set_code(w, k, np.int64(w.wk[k]))  # type: ignore[arg-type]  # compiled once


@jit
def _reweight(w: Workspace, rho: float) -> None:
    """Centre the next pass at ``x`` with the weight ``rho``: ``H + ρI`` changed, rebuild."""
    face.invalidate(w)
    for i in range(n_vars(w)):
        w.xk[i] = w.x[i]
        w.fk[i] = w.f[i] - rho * w.xk[i]


@jit
def blocking_step(H: Metric, w: Workspace, c: FloatArray, eps: float) -> tuple[float, float]:
    """``(t, cᵀHc)`` with ``t ≥ 0`` the largest step for which ``x + t·c`` is feasible.

    For a direction of a pass that kept its face (no factor update): the variables of the
    working set do not move, and the rows in the factor move only by the rounding of the
    face solve (the next pass puts them back onto their bounds), so neither blocks. Free
    constraints and dependent active rows do; a row that ``c`` moves only by the rounding
    error of evaluating ``A_j c`` (a rigorous bound) does not. Needs ``w.y = A x`` exact.
    """
    n = n_vars(w) - 1
    nh = metric.rows(H)
    curvature = 0.0
    metric.prepare_dot(H, c)
    for i in range(nh):
        hc = metric.row_dot(H, i, c, 0.0)
        curvature += c[i] * hc
    step = INF
    for i in range(n):
        if w.ws[i] != FREE:
            continue
        if c[i] > 0.0 and w.ub[i] < INF:
            step = min(step, (w.ub[i] - w.x[i]) / c[i])
        elif c[i] < 0.0 and w.lb[i] > -INF:
            step = min(step, (w.lb[i] - w.x[i]) / c[i])
    for j in range(w.A.shape[0]):
        if w.rpos[j] >= 0:
            continue
        cy, size = data.row_dot_abs0(w.A, j, c, n)
        floor = kernels.rounding_gamma(n, eps) * size
        if cy > floor and w.ubA[j] < INF:
            step = min(step, (w.ubA[j] - w.y[j]) / cy)
        elif cy < -floor and w.lbA[j] > -INF:
            step = min(step, (w.lbA[j] - w.y[j]) / cy)
    return max(step, 0.0), curvature
