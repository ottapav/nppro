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

from nppro.core import driver, engine, face, measure
from nppro.core.arrays import FloatArray
from nppro.core.jit import jit, jit_entry
from nppro.core.measure import Measures, Output
from nppro.core.metric import Metric
from nppro.core.prox import Weights
from nppro.core.scaling import Scaling
from nppro.core.settings import INF, REFINE_CUT, REFINE_GAIN, REFINE_MARGIN, REFINE_TRIES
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
def tighten(p: Params, factor: float) -> Params:
    """``p`` with the dual tolerances multiplied by ``factor``."""
    return Params(
        p.tau_dep, p.tol_primal, p.tol_dual * factor, p.tol_rel * factor, p.gamma_x, p.gamma_y,
        p.refactor_every, p.deadline, p.interruptible, p.predict, p.prox_floor, p.max_solves,
    )  # fmt: skip


@jit
def no_measures() -> Measures:
    """Return the measures of a solve that has no result."""
    return Measures(INF, INF, INF, 0.0, 0.0, INF)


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
def misses(q: Measures, tol: float, rel: float) -> tuple[float, float]:
    """Return how far the dual residual and the gap miss ``tol + rel·scale`` (≤ 1: met)."""
    return q.dual / (tol + rel * q.dual_scale), q.gap / (tol + rel * q.gap_scale)


@jit_entry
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
    counts = no_counts()
    now = p  # the tolerances of this run
    last = INF  # the miss before the last refinement
    refinements = 0
    undone = False
    while True:
        # the full budget, also for a refinement: one that cycles is stopped by the exact cycle
        # detection (cycle.py), not by a guessed iteration count
        code = driver.minimize_with_restart(H, H0, w, weights, now, max_iter)
        counts = add_counts(counts, _last_counts(w))
        stopped = code in (engine.INTERRUPTED, engine.TIME_LIMIT) or (
            code == engine.MAX_ITER and w.cnt[EV_SOLVES] >= p.max_solves
        )
        if refinements > 0 and code != engine.OPTIMAL and not (undone or stopped):
            undone = True  # solve with the original tolerances, then judge that result
            now = p
            continue
        has_cert = measure.write_outputs(w, scaling, code == engine.UNBOUNDED, out)
        quality = measure.residuals(H, w, scaling)
        if code != engine.OPTIMAL:  # also the user's stop: no other solve may hide it
            break
        dual, gap = misses(quality, tol, rel)
        if not (dual < INF and gap < INF):  # NaN or an overflow: no digit of the point is left
            code = engine.NUMERICAL_ERROR
            face.invalidate(w)
            break
        miss = max(dual, gap)
        if miss <= 1.0:
            break
        if undone or refinements == REFINE_TRIES or miss > last / REFINE_GAIN:
            code = engine.SUBOPTIMAL  # the last one did not help: the rounding floor
            break
        # the scaled thresholds that would meet the unscaled ones, with a margin
        now = tighten(now, min(1.0 / REFINE_CUT, 1.0 / (REFINE_MARGIN * miss)))
        last = miss
        refinements += 1
    return Report(code, quality, has_cert, counts)
