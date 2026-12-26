"""A solve to the tolerances in the units of the problem: run, measure, refine.

:func:`minimize_refined` is the one compiled call that solves a QP, an LP or a least-squares problem
completely. Its arguments are plain data (the metric, the workspace, the proximal weights, the
parameters, the scaling and the output buffers), its result a :class:`Report` of numbers. A
binding from another language needs no more than this call and the setup of its arguments
(docs/cpp-port.md).

The engine stops on the residuals of the scaled problem. Here they are measured in the units of the
problem (:func:`measure.residuals`) and compared with the tolerances of the caller; an optimal
run that misses them is repeated from its point with tighter ones.
"""

from __future__ import annotations

from typing import NamedTuple

from nppro._core import driver, engine, measure
from nppro._core._jit import jit
from nppro._core.measure import Measures, Output
from nppro._core.metric import Metric
from nppro._core.prox import Weights
from nppro._core.scaling import Scaling
from nppro._core.settings import REFINE_CUT, REFINE_GAIN, REFINE_MARGIN, REFINE_TRIES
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


class Counts(NamedTuple):
    """The counters of the engine runs of a solve, added up: of the last attempt of each run."""

    iterations: int
    passes: int
    phase1: int  # iterations of Phase I
    discarded: int  # iterations of the attempts before the last one
    restarts: int


class Report(NamedTuple):
    """What a solve returns besides the arrays of :class:`~nppro._core.measure.Output`."""

    code: int  # of the engine, or engine.SUBOPTIMAL
    measures: Measures
    has_cert: bool  # the certificate is not zero
    counts: Counts


@jit
def tighten(p: Params, factor: float) -> Params:
    """``p`` with the dual tolerances multiplied by ``factor``."""
    return Params(
        p.tau_dep, p.tol_primal, p.tol_dual * factor, p.tol_rel * factor, p.gamma_x, p.gamma_y,
        p.refactor_every, p.deadline, p.interruptible, p.predict, p.prox_floor, p.max_solves,
    )  # fmt: skip


@jit
def _last_counts(w: Workspace) -> Counts:
    """Return the counters of the last call of :func:`driver.minimize_with_restart`."""
    c = w.cnt
    return Counts(
        int(c[ITER]), int(c[OUTER_ITER]), int(c[PHASE1_ITER]),
        int(c[RESTART_ITER]), int(c[ATTEMPTS]) - 1,
    )  # fmt: skip


@jit
def add_counts(a: Counts, b: Counts) -> Counts:
    """Return the counters of two runs together."""
    return Counts(
        a.iterations + b.iterations, a.passes + b.passes, a.phase1 + b.phase1,
        a.discarded + b.discarded, a.restarts + b.restarts,
    )  # fmt: skip


@jit
def misses(q: Measures, tol: float, rel: float) -> tuple[float, float]:
    """Return how far the dual residual and the gap miss ``tol + rel·scale`` (≤ 1: met)."""
    return q.dual / (tol + rel * q.dual_scale), q.gap / (tol + rel * q.gap_scale)


@jit
def minimize_refined(
    H: Metric, H0: FloatArray, w: Workspace, weights: Weights, p: Params, max_iter: int,
    scaling: Scaling, out: Output, tol: float, rel: float,
) -> Report:  # fmt: skip
    """Solve the problem held in ``w`` from the point ``w.x`` and write the result into ``out``.

    ``H`` is the scaled metric (no rows for an LP), ``H0`` an empty array of the same type, the
    identity metric of Phase I. ``p`` holds the tolerances of the scaled problem, ``tol`` and
    ``rel`` those of the caller. ``max_iter`` limits each engine run, ``p.max_solves`` the whole.

    If an optimal point misses the stationarity or the duality gap, the solve is repeated from it
    and its working set with the dual tolerances divided by ``REFINE_MARGIN`` times the miss (at
    least by ``REFINE_CUT``), at most ``REFINE_TRIES`` times, and only while each attempt divides
    the miss by ``REFINE_GAIN`` (it cannot go below the rounding floor of the problem). A refinement
    that does not end optimal is undone by one more solve with the original tolerances. The primal
    residual is not part of this check: the engine enforces it on the unscaled bounds.

    The code of the report is that of the engine, or ``engine.SUBOPTIMAL``: optimal for the working
    precision, but the tolerance is below the rounding floor of this problem.
    """
    code = driver.minimize_with_restart(H, H0, w, weights, p, max_iter)
    counts = _last_counts(w)
    has_cert = measure.write_outputs(w, scaling, code == engine.UNBOUNDED, out)
    quality = measure.residuals(H, w, scaling)
    if code == engine.OPTIMAL:
        tighter = p
        last = INF
        code = engine.SUBOPTIMAL
        undone = False
        for attempt in range(REFINE_TRIES + 1):
            dual, gap = misses(quality, tol, rel)
            ratio = max(dual, gap)
            if ratio <= 1.0:
                code = engine.OPTIMAL
                break
            if undone or attempt == REFINE_TRIES or ratio > last / REFINE_GAIN:
                break  # out of attempts, or the last one did not help: the rounding floor
            last = ratio
            # the scaled thresholds that would meet the unscaled ones, with a margin
            tighter = tighten(tighter, min(1.0 / REFINE_CUT, 1.0 / (REFINE_MARGIN * ratio)))
            # the full budget: a refinement that cycles is stopped by the exact cycle
            # detection (cycle.py), not by a guessed iteration count
            run = driver.minimize_with_restart(H, H0, w, weights, tighter, max_iter)
            counts = add_counts(counts, _last_counts(w))
            stopped = run in (engine.INTERRUPTED, engine.TIME_LIMIT) or (
                run == engine.MAX_ITER and w.cnt[EV_SOLVES] >= p.max_solves
            )
            if run != engine.OPTIMAL and not stopped:
                # undo the refinement with the original tolerances, then judge that result
                undone = True
                run = driver.minimize_with_restart(H, H0, w, weights, p, max_iter)
                counts = add_counts(counts, _last_counts(w))
            has_cert = measure.write_outputs(w, scaling, run == engine.UNBOUNDED, out)
            quality = measure.residuals(H, w, scaling)
            if run != engine.OPTIMAL:  # also the user's stop: no other solve may hide it
                code = run
                break
    return Report(code, quality, has_cert, counts)
