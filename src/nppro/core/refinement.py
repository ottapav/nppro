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

import numpy as np

from nppro.core import driver, engine, face, journal, measure
from nppro.core.arrays import FloatArray
from nppro.core.jit import jit, jit_entry
from nppro.core.measure import Measures, Output
from nppro.core.metric import Metric
from nppro.core.prox import Weights
from nppro.core.scaling import Scaling
from nppro.core.settings import INF, REFINE_GAIN, REFINE_MARGIN
from nppro.core.workspace import (
    ATTEMPTS,
    EV_SOLVES,
    ITER,
    OUTER_ITER,
    PHASE1_ITER,
    RESTART_ITER,
    Params,
    Workspace,
)


class Tolerances(NamedTuple):
    """The tolerances of the caller, in the units of the problem."""

    primal: float  # of the violation of a bound, relative to max(1, |bound|)
    dual: float  # of the stationarity and the gap, absolute
    rel: float  # of the same, relative to their scales


class Counts(NamedTuple):
    """The counters of the engine runs of a solve, added up: of the last attempt of each run."""

    iterations: int
    passes: int
    phase1: int  # iterations of Phase I
    discarded: int  # iterations of the attempts before the last one
    restarts: int


class Report(NamedTuple):
    """What a solve returns besides the arrays of :class:`~nppro.core.measure.Output`."""

    code: int  # of the engine, or engine.SUBOPTIMAL
    measures: Measures
    has_cert: bool  # the certificate is not zero
    counts: Counts


@jit
def going_on(p: Params, factor: float) -> Params:
    """``p`` for a run that goes on from the point of the last one, so without a prediction.

    The dual tolerances are multiplied by ``factor``.
    """
    return Params(
        p.tol_primal, p.tol_dual * factor, p.tol_rel * factor,
        p.deadline, p.interruptible, False, p.prox_floor, p.max_solves,
    )  # fmt: skip


@jit
def no_measures() -> Measures:
    """Return the measures of a solve that has no result."""
    return Measures(INF, INF, INF, INF, 0.0, 0.0, INF)


@jit
def no_counts() -> Counts:
    """Return the counters of a solve that has not started."""
    zero = int(np.int64(0))  # (not a literal)
    return Counts(zero, zero, zero, zero, zero)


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
def misses(q: Measures, t: Tolerances) -> tuple[float, float, float]:
    """Return how far violation, dual residual and gap miss their tolerances (≤ 1: met)."""
    dual = q.dual / (t.dual + t.rel * q.dual_scale)
    return q.violation / t.primal, dual, q.gap / (t.dual + t.rel * q.gap_scale)


@jit
def _record_check(w: Workspace, code: int, q: Measures) -> None:
    """Write the ``check`` line of the journal; without a point, nothing was measured."""
    point = code != engine.INFEASIBLE and code != engine.UNBOUNDED
    primal, dual, gap = (q.primal, q.dual, q.gap) if point else (INF, INF, INF)
    journal.stage(w, journal.CHECK, code, journal.NONE, primal, dual, gap)


@jit_entry
def minimize_refined(
    H: Metric, H0: FloatArray, w: Workspace, weights: Weights, p: Params, max_iter: int,
    scaling: Scaling, out: Output, wanted: Tolerances,
) -> Report:  # fmt: skip
    """Solve the problem held in ``w`` from the point ``w.x`` and write the result into ``out``.

    ``H`` is the scaled metric (no rows for an LP), ``H0`` an empty array of the same type, the
    identity metric of Phase I. ``p`` holds the tolerances of the scaled problem, ``wanted``
    those of the caller. ``max_iter`` limits each engine run, ``p.max_solves`` the whole.

    The engine is optimal when no step and no release is left for its working set. Whether the
    point is one, is measured here and nowhere else: if the violation of a bound, the stationarity
    or the gap misses its tolerance, the solve is repeated from the point and its working set, as
    long as each time divides the largest miss by ``REFINE_GAIN`` (it cannot go below the rounding
    floor of the problem). For stationarity and gap the dual tolerances are first divided by
    ``REFINE_MARGIN`` times their miss. A refinement that does not end optimal is undone by one
    more solve with the original tolerances. A repetition does not predict: that would leave a
    point which misses by a hair, and if a limit stops it, the result could lie far outside.

    The code of the report is that of the engine, or ``engine.SUBOPTIMAL``: the best that the
    working precision gave for this problem misses a tolerance.
    """
    counts = no_counts()
    now = p  # the tolerances of this run
    last = INF  # the miss before the last refinement, inf: there was none
    undone = False
    while True:
        # the full budget, also for a refinement: one that cycles is stopped by the exact cycle
        # detection (cycle.py), not by a guessed iteration count
        code = driver.minimize_with_restart(H, H0, w, weights, now, max_iter)
        counts = add_counts(counts, _last_counts(w))
        stopped = code in (engine.INTERRUPTED, engine.TIME_LIMIT) or (
            code == engine.MAX_ITER and w.cnt[EV_SOLVES] >= p.max_solves
        )
        if last < INF and code != engine.OPTIMAL and not (undone or stopped):
            undone = True  # solve with the original tolerances, then judge that result
            journal.rescue(w, journal.UNDO, journal.NONE, 0.0)
            now = going_on(p, 1.0)
            continue
        has_cert = measure.write_outputs(w, scaling, code == engine.UNBOUNDED, out)
        quality = measure.residuals(H, w, scaling)
        if code != engine.OPTIMAL:  # also the user's stop: no other solve may hide it
            _record_check(w, code, quality)
            break
        primal, dual, gap = misses(quality, wanted)
        miss = max(primal, dual, gap)
        if not (primal < INF and dual < INF and gap < INF):  # NaN or an overflow: no digit is left
            code = engine.NUMERICAL_ERROR
            face.invalidate(w)
            _record_check(w, code, quality)
            break
        stuck = undone or miss > last / REFINE_GAIN
        if miss > 1.0 and stuck:
            code = engine.SUBOPTIMAL  # the last one did not help: the rounding floor
        _record_check(w, code, quality)
        if miss <= 1.0 or stuck:
            break
        missed = max(dual, gap)
        # the scaled thresholds that would meet the unscaled ones, with a margin
        factor = 1.0 / (REFINE_MARGIN * missed) if missed > 1.0 else 1.0
        journal.rescue(w, journal.REFINE, journal.NONE, factor)
        now = going_on(now, factor)
        last = miss
    return Report(code, quality, has_cert, counts)
