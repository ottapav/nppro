"""The journal of a solve: one line for each stage that ran and for each rescue it needed.

A solve is a chain of stages: the feasible start, the passes of the prediction, Phase I, the
active-set run with its proximal passes, and the check of the residuals. Where one of them fails,
something else is tried: a restart, a refinement, a restoration. The journal records both, in the
order in which they ended, so that a result can say how it was reached
(:attr:`nppro.Result.log`).

It lies in the counters of the workspace: a head of ``HEAD`` numbers, then ``LINES`` lines of
``WIDTH`` numbers, so nothing is allocated. A stage takes the Newton solves and the factorizations
done since the line before it: their sums over the lines are those of the solve. A rescue takes
none (its work is in the stage that it is part of), and one that repeats adds to the count of its
line. When the lines are full, the last one is kept up to date and ``OMITTED`` counts the lines that
are gone.

The journal only records. Nothing in the solver reads it.
"""

from __future__ import annotations

import numpy as np

from nppro.core.jit import jit, plain_int
from nppro.core.workspace import (
    EV_FACTORIZATIONS,
    EV_SOLVES,
    JOURNAL,
    JOURNAL_HEAD,
    JOURNAL_LINES,
    JOURNAL_WIDTH,
    Workspace,
)

__all__ = ["STAGES", "rescue", "reset", "stage"]

# the head, from cnt[JOURNAL]
LINES: int = 0  # lines written
OMITTED: int = 1  # lines lost because the journal was full
SOLVES: int = 2  # Newton solves that the lines hold
FACTORIZATIONS: int = 3  # factorizations that the lines hold

# a line
STAGE: int = 0
OUTCOME: int = 1
COUNT: int = 2  # proximal passes of a run, repetitions of a rescue
NEWTON: int = 3
FACTORS: int = 4
VALUE: int = 5  # three doubles, as their bits

# stages, in the order of nppro_stage (cpp/include/nppro.h) and of STAGES
START: int = 0  # outcome: start.ROWS_*; value: violation of the rows
PREDICT: int = 1  # outcome: 1 if it proposed a point; value: violation
PHASE1: int = 2  # outcome: engine status; value: violation that is left
RUN: int = 3  # outcome: engine status; count: proximal passes; value: violation
CHECK: int = 4  # outcome: status of the solve; values: primal, dual, gap in the user's units
# rescues
RESTART: int = 5  # after a numerical error; outcome: which restart, from 1; value: proximal weight
REFINE: int = 6  # solve on with tighter dual tolerances; value: their factor
UNDO: int = 7  # a refinement did not end optimal: solve with the caller's tolerances again
RESTORE: int = 8  # the active rows were put back onto their bounds
REBUILD: int = 9  # the factor did not fit its rows any more and was built from the data
DROP_PREDICTION: int = 10  # the predicted point was worse than the start and was given up
PULL_BACK: int = 11  # a stopped or failed run: x went back towards the last feasible point
KEEP_BETTER: int = 12  # the last restart was worse than the point before it
RAY_CHECK: int = 13  # unbounded without a known feasible point: look for one
REWEIGHT: int = 14  # the proximal weight had shrunk too far; value: the weight now

# a count or outcome of none, and of one: typed, as a literal would compile a copy of its own
NONE, ONCE = plain_int(0), plain_int(1)

#: Names of the stages, by code.
STAGES = (
    "start", "predict", "phase1", "run", "check", "restart", "refine", "undo", "restore",
    "rebuild", "drop_prediction", "pull_back", "keep_better", "ray_check", "reweight",
)  # fmt: skip


@jit
def reset(w: Workspace) -> None:
    """Empty the journal, at the start of a solve (with the event counters)."""
    for i in range(JOURNAL, JOURNAL + JOURNAL_HEAD):
        w.cnt[i] = 0


@jit
def _append(w: Workspace) -> int:
    """Return where the next line starts; when the journal is full, that of the last one."""
    head = JOURNAL
    n = int(w.cnt[head + LINES])
    if n == JOURNAL_LINES:
        w.cnt[head + OMITTED] += 1
        n -= 1
        last = head + JOURNAL_HEAD + n * JOURNAL_WIDTH
        # the line that goes gives its work back, for the new one to take
        w.cnt[head + SOLVES] -= w.cnt[last + NEWTON]
        w.cnt[head + FACTORIZATIONS] -= w.cnt[last + FACTORS]
    else:
        w.cnt[head + LINES] = n + 1
    return head + JOURNAL_HEAD + n * JOURNAL_WIDTH


@jit
def _write(
    w: Workspace, at: int, code: int, outcome: int, count: int, a: float, b: float, c: float
) -> None:
    w.cnt[at + STAGE] = code
    w.cnt[at + OUTCOME] = outcome
    w.cnt[at + COUNT] = count
    values = w.cnt[at + VALUE : at + VALUE + 3].view(np.float64)
    values[0] = a
    values[1] = b
    values[2] = c


@jit
def stage(w: Workspace, code: int, outcome: int, count: int, a: float, b: float, c: float) -> None:
    """Record a stage that has ended, with the work done since the line before."""
    at = _append(w)
    _write(w, at, code, outcome, count, a, b, c)
    solves = w.cnt[EV_SOLVES] - w.cnt[JOURNAL + SOLVES]
    factors = w.cnt[EV_FACTORIZATIONS] - w.cnt[JOURNAL + FACTORIZATIONS]
    w.cnt[at + NEWTON] = solves
    w.cnt[at + FACTORS] = factors
    w.cnt[JOURNAL + SOLVES] += solves
    w.cnt[JOURNAL + FACTORIZATIONS] += factors


@jit
def rescue(w: Workspace, code: int, outcome: int, a: float) -> None:
    """Record a rescue; the same one again only counts."""
    n = w.cnt[JOURNAL + LINES]
    if n > 0:
        last = JOURNAL + JOURNAL_HEAD + (n - 1) * JOURNAL_WIDTH
        if w.cnt[last + STAGE] == code and w.cnt[last + OUTCOME] == outcome:
            _write(w, last, code, outcome, w.cnt[last + COUNT] + 1, a, 0.0, 0.0)
            return
    at = _append(w)
    _write(w, at, code, outcome, ONCE, a, 0.0, 0.0)
    w.cnt[at + NEWTON] = 0
    w.cnt[at + FACTORS] = 0
