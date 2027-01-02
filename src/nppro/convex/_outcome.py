"""The :class:`~nppro.Result` of a solve, from the report of the core and the arrays it wrote."""

from __future__ import annotations

import math
from typing import NamedTuple, Self

import numpy as np

from nppro.convex.result import Result, Status
from nppro.core import engine, measure, refinement, workspace
from nppro.core.arrays import FloatArray, Int8Array, Int64Array

__all__ = ["EVENTS", "INCONSISTENT", "NO_RESULT", "Views", "result"]

#: The event counters of a solve (``Result.stats``) in the counters of a workspace.
EVENTS = slice(workspace.EV_RELEASES, workspace.EV_RELEASES + workspace.N_EVENTS)
#: The measures of a solver that has no result.
NO_RESULT = measure.Measures(math.inf, math.inf, math.inf, math.inf, 0.0, 0.0, math.inf)
#: The message for bounds that no point satisfies.
INCONSISTENT = "the bounds are inconsistent (lb > ub or lbA > ubA)"

_STATUS = {
    engine.OPTIMAL: (Status.OPTIMAL, "optimal"),
    engine.SUBOPTIMAL: (Status.SUBOPTIMAL, ""),  # the message names the limiting term
    engine.MAX_ITER: (Status.MAX_ITER, "iteration limit reached"),
    engine.NUMERICAL_ERROR: (
        Status.NUMERICAL_ERROR,
        "the factorization broke down, a certificate failed its check, or the problem is too "
        "ill-conditioned for the working precision",
    ),
    engine.INFEASIBLE: (Status.INFEASIBLE, "the constraints admit no point"),
    engine.UNBOUNDED: (Status.UNBOUNDED, "the objective is unbounded below"),
    engine.TIME_LIMIT: (Status.TIME_LIMIT, "time limit reached"),
    engine.INTERRUPTED: (Status.INTERRUPTED, "interrupted (Ctrl-C)"),
}


class Views(NamedTuple):
    """Read-only views of what every solve writes to: made once, the memory stays."""

    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    working_set: Int8Array
    certificate: FloatArray
    counters: Int64Array  # of the workspace
    stats: Int64Array  # the events among them
    journal: Int64Array  # and the journal

    @classmethod
    def of(
        cls, x: FloatArray, lam_x: FloatArray, lam_A: FloatArray, working_set: Int8Array,
        certificate: FloatArray, counters: Int64Array,
    ) -> Self:  # fmt: skip
        """Return the views of these arrays."""
        own = _readonly
        log = own(counters[workspace.JOURNAL :])
        return cls(own(x), own(lam_x), own(lam_A), own(working_set), own(certificate),
                   own(counters), own(counters[EVENTS]), log)  # fmt: skip


def _readonly[T: np.ndarray](a: T) -> T:
    if not a.flags.writeable:
        return a
    view = a.view()
    view.setflags(write=False)
    return view


def _describe_miss(q: measure.Measures, t: refinement.Tolerances) -> str:
    """Return the message of ``Status.SUBOPTIMAL``: every term that misses, and by how much."""
    texts = (
        f"a bound is violated by {q.violation:.2e} (relative to max(1, |bound|)) against the "
        f"tolerance {t.primal:.2e}",
        f"the dual residual (stationarity) is {q.dual:.2e} against the "
        f"tolerance {t.dual + t.rel * q.dual_scale:.2e}",
        f"the duality gap is {q.gap:.2e} against the tolerance {t.dual + t.rel * q.gap_scale:.2e}",
    )
    missed = [text for text, miss in zip(texts, refinement.misses(q, t), strict=True) if miss > 1.0]
    return f"no better point found in the working precision: {'; '.join(missed)}"


def _message(status: Status, text: str, report: refinement.Report, cnt: Int64Array) -> str:
    """Return ``text``, the usual message of ``status``, with what the counters add to it."""
    if status is Status.INFEASIBLE and not report.has_cert:
        return INCONSISTENT
    if cnt[workspace.STOPPED_INFEASIBLE]:  # stopped: limit, clock or Ctrl-C
        return text + (
            ", before a feasible point was found: x violates a constraint beyond the "
            "tolerance (primal_residual)"
        )
    if status is Status.NUMERICAL_ERROR and cnt[workspace.CYCLED]:
        return (
            "cycling: the working set and the iterate repeated exactly, so the run would "
            "never end (a degenerate vertex the anti-cycling rules did not resolve)"
        )
    return text


def result(
    report: refinement.Report, objective: float, wanted: refinement.Tolerances, views: Views,
    seconds: float,
) -> Result:  # fmt: skip
    """Return the result; ``objective`` is that of the problem, with all its penalties."""
    code, quality, has_cert, counts = report
    cnt = views.counters
    status, text = _STATUS[code]
    if status is Status.SUBOPTIMAL:
        message = _describe_miss(quality, wanted)
    else:
        message = _message(status, text, report, cnt)
    if status is Status.INFEASIBLE or status is Status.UNBOUNDED:
        quality = NO_RESULT
        objective = math.inf if status is Status.INFEASIBLE else -math.inf
        certified = has_cert
    else:
        certified = status is Status.OPTIMAL or status is Status.SUBOPTIMAL
    return Result(
        status=status,
        x=views.x,
        lam_x=views.lam_x,
        lam_A=views.lam_A,
        objective=objective,
        iterations=counts.iterations,
        outer_iterations=counts.passes,
        updates=int(cnt[workspace.TOTAL_UPDATES]),
        refactorizations=int(cnt[workspace.TOTAL_REFACTS]),
        phase1_iterations=counts.phase1,
        restart_iterations=counts.discarded,
        restarts=counts.restarts,
        working_set=views.working_set,
        stats=views.stats,
        journal=views.journal,
        certificate=views.certificate if certified else None,
        primal_residual=quality.primal,
        dual_residual=quality.dual,
        duality_gap=quality.gap,
        solve_time=seconds,
        message=message,
    )
