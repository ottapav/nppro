# A stopped solve keeps what it has (2027-01-01)

The promise is in the [user guide](../user-guide.md): with `MAX_ITER`, `TIME_LIMIT` or `INTERRUPTED`, `x` is feasible
and no worse than a feasible start. The review before release 2.2 tested it on random problems: every kind of
problem, a feasible start, limits from 1 on. It was broken in three places. The answers of solves that run to
their end were right.

| Stopped solves with a worse or an infeasible point | 2.1.0 | `main` (73d6904) | now |
|---|---|---|---|
| QPs and LPs with rows, 56 000 | 0 | 6, outside by up to 0.04 | 0 |
| penalized rows, values of 1e6 / 1e8, 7200 each | 4 / 19 | 376 / 1041 | 0 / 0 |
| fits with ranges or limits, 13 300 | 205 | 213 | 0 |

The first line needs both the first repair below and that of the correction
([M14-projections-on-demand](M14-projections-on-demand.md), "A result that left its rows"): either alone leaves 3.

## The three causes

**1. A repetition predicted again.** A point that misses a tolerance is solved on from. If it missed a row by a hair, the
start counted as infeasible, and that called for a prediction, which left the feasible set for a point that was
finished but for 1e-9. *Rule:* a run that goes on from the point of the last one does not predict
(`refinement.going_on`; the runs of the penalty loop already did it that way). Of 9000 problems with nearly dependent
rows, where repetitions happen, NEW9 are solved at 1e-9 (before OLD9) and NEW6 at 1e-6 (OLD6).

**2. Two measures for one question.** The penalty loop asked whether the hard rows hold with a function of its own, in
absolute numbers. At 1e6 rounding alone is more than 1e-9, so a feasible start did not count as one. *Rule:*
`rules.row_violation` measures it everywhere, relative to the bound and beyond rounding; it leaves out the rows that
have a price (`w.cap`). `penalty.hard_violation` is gone.

**3. A fit of some rows is not the problem.** Every step fits the rows that are outside now. Its solution can cost more
than the start, because other rows leave their ranges on the way. The line search between the two points was there, but
the first step and a stop did without it. *Rule:* a feasible start that was given is the base of the first
line search, and a stopped solve ends at the best point toward its last fit (`soft.end_at_base`), with
residuals of the whole problem. Price: in warm sequences 0 to 5 % more Newton solves, 3 to 8 % more time.

`tests/test_incumbent.py` holds all three; each new case fails without its repair.

## Seen on the way

- One unbounded problem (penalties, semidefinite `H`) of 25 000 ends `MAX_ITER` at the default limit. With a larger one it
  is `UNBOUNDED`. The passes of the proximal loop creep along a direction that is not quite a ray yet.
- When a refinement does not help, the result is its point, not the one before, which can be nearer to the
  tolerance (1.36 instead of 1.03 times it). Only at the rounding floor.
