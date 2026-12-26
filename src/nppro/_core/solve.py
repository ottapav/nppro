"""One solve in the units of the problem: proximal weights, solve, unscaling, refinement.

:func:`choose_weights` decides from ``H`` whether it is solved directly or with a proximal term.
:func:`solve` runs the driver, writes the outputs and judges them.

The engine stops on the residuals of the scaled problem, but the tolerances of a user are for the
residuals of the original one (:func:`nppro._core.measure.residuals`). If the stationarity or the
duality gap misses there, the solve is repeated from its result with tighter tolerances. That may
reach the rounding floor of the problem, where no tolerance helps: the result is then the best
point for the working precision, ``SUBOPTIMAL``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from nppro._core import driver, engine, measure, metric
from nppro._core._jit import jit
from nppro._core.kernels import IntArray
from nppro._core.metric import Metric
from nppro._core.settings import (
    DIRECT_MARGIN_GIVEN,
    REFINE_CUT,
    REFINE_GAIN,
    REFINE_MARGIN,
    REFINE_TRIES,
)
from nppro._core.workspace import (
    ATTEMPTS,
    EV_SOLVES,
    ITER,
    OUTER_ITER,
    PHASE1_ITER,
    RESTART_ITER,
    Params,
    Workspace,
)
from nppro._typing import FloatArray

INF = float("inf")

#: Status code of :func:`solve` next to those of the engine: optimal for the working precision,
#: but the residuals of the original problem miss the tolerances.
SUBOPTIMAL: int = -1

# What choose_weights found out about H.
DEFINITE: int = 0  # solved directly
SEMIDEFINITE: int = 1  # with a proximal term
NONCONVEX: int = 2

N_COUNTS: int = 5  # iterations, passes, Phase I iterations, discarded iterations, restarts


class WeightRule(NamedTuple):
    """The proximal weights in units of ``max|H|`` (:class:`nppro.Options`)."""

    first: float  # of the first attempt
    retry: float  # after a numerical error; decides what is convex
    last: float  # after another one (0: no third attempt)
    margin: float  # H is solved directly if H − margin·max|H|·I factors
    given: bool  # a prox_rho of the user: margin is DIRECT_MARGIN_GIVEN·ρ, no other weight


class Output(NamedTuple):
    """The original problem: its scaling, and the buffers for a result in its units."""

    D: FloatArray
    E: FloatArray
    c: float
    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    cert: FloatArray
    ws: NDArray[np.int8]
    copy_ws: bool  # not for a presolved problem, whose working set is mapped back


# primal, dual and gap residuals, the scales of the last two, objective, whether cert ≠ 0
Measures = tuple[float, float, float, float, float, float, bool]


@jit
def choose_weights(
    H: Metric, perm: IntArray, W: FloatArray, rule: WeightRule, old_scale: float, definite: bool
) -> tuple[int, float, float, float, float]:
    """Choose the weights of the three attempts of :func:`driver.minimize_with_restart`.

    Two factorizations on the scratch ``perm`` and ``W`` (ROADMAP D12): ``H + ρ₂I`` decides
    whether ``H`` is convex to within the tolerance, ``H − δ·max|H|·I`` whether it is positive
    definite enough to be solved without a proximal term. ``definite``: it is, no test.
    ``old_scale`` is used for ``H = 0`` (no row is left in a fit).

    Returns ``(kind, scale, ρ₁, ρ₂, ρ₃)``: the kind of ``H``, ``max|H|`` and the weights. A
    definite ``H`` has ``ρ₁ = 0`` and restarts with the others, unless the weight was given. For
    ``NONCONVEX`` ``ρ₂`` is the weight that was not enough.
    """
    fit = metric.refines_by_step(H)  # least squares: a test of its own, one proximal restart
    scale = np.float64(metric.largest(H))
    if scale == 0.0:
        scale = np.float64(old_scale)
    first = rule.first * scale
    rho = max(first, rule.retry * scale)
    # a least-squares factor has a test of its own (FACTOR_DIRECT_MARGIN), and its proximal loop
    # ends without the weight (prox.finish_fit)
    margin = DIRECT_MARGIN_GIVEN * rho if rule.given or fit else rule.margin * scale
    kind = DEFINITE if definite else metric.definiteness(H, perm, -margin, rho, W)
    if kind != DEFINITE:
        return kind, scale, first, rho, rule.last * scale
    if fit:
        return kind, scale, 0.0, rho, 0.0
    if rule.given:
        return kind, scale, 0.0, 0.0, 0.0
    return kind, scale, 0.0, first, rho


@jit
def _attempt(
    H: Metric, H0: FloatArray, w: Workspace, rho: tuple[float, float, float], p: Params,
    max_iter: int, out: Output, counts: NDArray[np.int64],
) -> tuple[int, Measures]:  # fmt: skip
    """Solve from ``w.x``, write and measure the result, and add up the counters."""
    code = driver.minimize_with_restart(H, H0, w, rho[0], rho[1], rho[2], p, max_iter)
    counts[0] += w.cnt[ITER]
    counts[1] += w.cnt[OUTER_ITER]
    counts[2] += w.cnt[PHASE1_ITER]
    counts[3] += w.cnt[RESTART_ITER]
    counts[4] += w.cnt[ATTEMPTS] - 1
    return code, measure.write_outputs(
        H, w, out.D, out.E, out.c, code == engine.UNBOUNDED, out.x, out.lam_x, out.lam_A,
        out.cert, out.ws, out.copy_ws,
    )  # fmt: skip


@jit
def _miss(result: Measures, tol: float, rel: float) -> float:
    """How many times the stationarity or the gap exceeds its tolerance (at most 1: both met)."""
    _, dual, gap, dual_scale, gap_scale, _, _ = result
    return max(dual / (tol + rel * dual_scale), gap / (tol + rel * gap_scale))


@jit
def _tighter(p: Params, factor: float) -> Params:
    """``p`` with the dual tolerances times ``factor``."""
    return Params(
        p.tau_dep, p.tol_primal, p.tol_dual * factor, p.tol_rel * factor, p.gamma_x, p.gamma_y,
        p.refactor_every, p.deadline, p.interruptible, p.predict, p.prox_floor, p.max_solves,
    )  # fmt: skip


@jit
def solve(
    H: Metric, H0: FloatArray, w: Workspace, rho: tuple[float, float, float], p: Params,
    max_iter: int, tol: float, rel: float, out: Output, counts: NDArray[np.int64],
) -> tuple[int, Measures]:  # fmt: skip
    """Solve the problem in ``w`` from ``w.x`` to the tolerances ``tol + rel·scale`` of the user.

    An optimal result whose stationarity or gap misses is solved again from the current point and
    working set, with the dual tolerances divided by ``REFINE_MARGIN`` times the miss (at least by
    ``REFINE_CUT``): at most ``REFINE_TRIES`` times, and only while each attempt divides the miss
    by ``REFINE_GAIN``. An attempt that does not end optimal is undone by one more solve with the
    first tolerances. The primal residual is not part of this: the engine enforces it on the
    unscaled bounds.

    Returns the status (an engine code or ``SUBOPTIMAL``) and the measures of the point in
    ``out``. ``counts`` (``N_COUNTS``) holds the counters, summed over all attempts.
    """
    for k in range(N_COUNTS):
        counts[k] = 0
    code, result = _attempt(H, H0, w, rho, p, max_iter, out, counts)
    if code != engine.OPTIMAL:
        return code, result
    q = p
    last = INF
    for tries in range(REFINE_TRIES + 1):
        miss = _miss(result, tol, rel)
        if miss <= 1.0:
            return code, result
        if tries == REFINE_TRIES or miss > last / REFINE_GAIN:
            break  # out of attempts, or the last one did not help: the rounding floor
        last = miss
        # the scaled thresholds that would meet the unscaled ones, with a margin
        q = _tighter(q, min(1.0 / REFINE_CUT, 1.0 / (REFINE_MARGIN * miss)))
        # the full budget: a refinement that cycles is stopped by the exact cycle detection
        # (cycle.py), not by a guessed iteration count
        code, result = _attempt(H, H0, w, rho, q, max_iter, out, counts)
        if (
            code in (engine.INTERRUPTED, engine.TIME_LIMIT)
            or (code == engine.MAX_ITER and w.cnt[EV_SOLVES] >= p.max_solves)
        ):  # fmt: skip
            return code, result  # the user's stop: another solve could hide it
        if code != engine.OPTIMAL:  # undo the refinement and judge that result
            code, result = _attempt(H, H0, w, rho, p, max_iter, out, counts)
            if code != engine.OPTIMAL or _miss(result, tol, rel) <= 1.0:
                return code, result
            break
    return SUBOPTIMAL, result
