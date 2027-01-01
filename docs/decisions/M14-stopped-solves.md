# A stopped solve keeps what it has (2027-01-01)

The promise is in the [user guide](../user-guide.md): with `MAX_ITER`, `TIME_LIMIT` or `INTERRUPTED`, `x` is feasible
and no worse than a feasible start. The review before release 2.2 tested it on random problems: every kind of
problem, a feasible start, limits from 1 on. It was broken in four places, and the search found a defect of
solves that run to their end.

| Solves with a wrong end | 2.1.0 | `main` with #142 | now |
|---|---|---|---|
| **stopped**, worse than a feasible start or infeasible: | | | |
| QPs and LPs with rows, 128 000 | 0 | 2 | 0 |
| penalized rows, values of 1e6 / 1e8, 7200 each | 4 / 19 | 376 / 1041 | 0 / 0 |
| fits with ranges or limits, 13 300 | 205 | 213 | 0 |
| rank-deficient fits, 48 000 | 22 | 38 | 0 |
| **run to the end**, `SUBOPTIMAL` at a wrong point: | | | |
| fits with ranges and limits, 60 000 | 0 | 14 | 0 |

## The causes

**1. A repetition predicted again.** A point that misses a tolerance is solved on from. If it missed a row by a hair, the
start counted as infeasible, and that called for a prediction, which left the feasible set for a point that was
finished but for 1e-9. *Rule:* a run that goes on from the point of the last one does not predict
(`refinement.going_on`; the runs of the penalty loop already did it that way).

**2. Two measures for one question.** The penalty loop asked whether the hard rows hold with a function of its own, in
absolute numbers. At 1e6 rounding alone is more than 1e-9, so a feasible start did not count as one. *Rule:*
`rules.row_violation` measures it everywhere, relative to the bound and beyond rounding; it leaves out the rows that
have a price (`w.cap`). `penalty.hard_violation` is gone.

**3. A fit of some rows is not the problem.** Every step fits the rows that are outside now. Its solution can cost more
than the start, because other rows leave their ranges on the way. The line search between the two points was there, but
the first step and a stop did without it. *Rule:* a feasible start that was given is the base of the first
line search, and a stopped solve ends at the best point toward its last fit (`soft.end_at_base`), with
residuals of the whole problem.

**4. An active row off its bound.** The last stage of a rank-deficient fit (`prox.finish_fit`) works with the weight
`1e-2·ε‖H‖`. In that metric the free directions of the fit weigh 1e8 times more than the others. Two active rows can fill
them, and a third one is dependent to the factor. It stays active, never blocks, and moves with the step: by 14 in the case
traced. The check after the stage was there ("rows drift off their bounds"), but it asked whether rows are
*violated*, and this one had come to lie 0.15 inside its bound. *Rule:* after a run whose weight can be raised, every
active row is on its bound (`rules.rows_hold`), or the run failed and the larger weight takes over.

**5. An unfinished last stage.** The same stage may pass through worse points. *Rule:* it refines a point that is already
nearly right, so it counts only when it has ended. If a limit stops it, the point before it is the result.

## What it costs

3862 problems of 39 kinds, 928 variants of real ones and 137 large ones: one nearly dependent problem lost, none won, the
same work and time. 9000 more with nearly dependent rows: 7519 solved at 1e-9 (7529 before), 8953 at 1e-6 (8951).
Warm sequences of soft fits: 0 to 6 % more Newton solves, 3 to 8 % more time, from rule 3. No new setting.

`tests/test_incumbent.py` and `tests/test_robust_fits.py` hold all five; each case was seen to fail without its repair.

## Seen on the way

- One unbounded problem (penalties, semidefinite `H`) of 25 000 ends `MAX_ITER` at the default limit. With a larger one it
  is `UNBOUNDED`. The passes of the proximal loop creep along a direction that is not quite a ray yet.
- When a refinement does not help, the result is its point, not the one before, which can be nearer to the
  tolerance (1.36 instead of 1.03 times it). Only at the rounding floor.
- Behind cause 4 is the limit for dependent rows, `16·ε·κ(U)` of the length of the row in the metric. With a graded `D` that
  length is large (1e8 here), and the limit lets real motion pass. The check catches it afterwards.
