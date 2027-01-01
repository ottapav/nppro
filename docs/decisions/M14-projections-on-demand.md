# Nearly dependent rows: project until it is exact, and correct `x` by steps (2026-12-31)

`QPLIB_4270` missed a row by 2e-8. The first repair was a third proximal weight
([M14-status-and-settings](M14-status-and-settings.md), section 3): it worked, but it cured a symptom. The
cause is in the face factor, and it is the one that [M14-near-dependent-rows](M14-near-dependent-rows.md) left
open: two rows that nearly depend on each other could not both be held.

## The cause

The factor keeps `X` and the triangle of `XᵀDX`, not an orthogonal basis of the rows. One projection through
that triangle leaves an error of `eps·κ²(X)` of what it is applied to; for rows that are 1e-7 apart that is
1 %. Two projections, "twice is enough", are enough only for an orthogonal basis. The rest of the error made the
direction move rows that it should not move, and a chain of rules lived off that: a floor for pivots, a
second lower one for rows with evidence, a proof that a row moves by itself, a state for rows that move and still
cannot be held, and the third weight.

## The rule

**A projection is repeated until it takes nothing away any more.** Each one takes away the error of the one before,
so the next one is known in advance; rows far from dependent need two, as before, and pay nothing.

What follows from it, without a new setting:

- **The direction** is exact on all rows of the factor (`face._solve_multipliers`).
- **Which rows are independent** is decided on what is left of a row after the same projection
  (`face._block_careful`). Dependent is what is rounding, or nearer to the others than `√eps` of its length. The
  fast formula, a difference, decides only while it keeps half of its digits, the same limit as for every other
  value that is updated as a difference.
- **The factor checks itself.** If a projection does not halve the error of the one before, the triangle
  is not that of the rows any more. It is built again, once, and the solve repeated; if that does not help, the solve
  ends with `NUMERICAL_ERROR` instead of a wrong direction.
- **Rows known to depend on the others** are tested with one product each, against a direction that the factor does
  not hinder (`face._still`), not with a projection of their own. The same direction answers the
  question that a cancelled pivot leaves open, whether the row is dependent or only near to the others; residuals
  are formed only for the second kind.

This is the owner's variant. The textbook one keeps the orthogonal basis `Q`, updated with the factor: the
same problems solved (1150 and 1476 of the 1500 semidefinite ones below), but it fills in where the rows are sparse,
and every update of the factor has to follow it.

## The second half: a correction is a step

With both rows held, their multipliers are the reciprocal of their distance, up to 1e8. A row counts as active
when it is within 1e-9 of its bound, so the objective can still be 0.1 from its minimum. Putting `x` back onto the
rows (`engine.restore`) is then no rounding matter: between rows that differ by 1e-8 it moves `x` by 0.1. So it
follows the rules for steps:

- The point on the rows is a **candidate**. A feasible `x` stays where it is if the candidate is not feasible
  (`engine.correct`, for the predicted point too).
- At the minimizer of a face the correction then goes **as far as the feasible set allows**. If the objective
  fell on the way, the constraint that ended it joins the working set and the solve goes on.
- It is **repeated by the rule of the projections**: once more for what it leaves, while its length at least halves
  (`face.correction`). If it stops to, the factor is built again, and if that does not help `x` stays.

## A result that left its rows

The first version checked the second projection only, and made one correction without looking at what it left. An
independent check found results far outside a row: of 1500 semidefinite QPs below, 32 at 1e-9 and 6 at 1e-6 missed one
by more than 1e-3 (30 and 21 without the prediction), all of them `SUBOPTIMAL`. Counting solved problems had not
shown it. With the two rules above, and a correction that is shortened if it carries `x` off a dependent row, which
the ratio test ignores, **no result misses a row by more than 1e-3**, and more problems are solved.

The same check found feasible problems called `INFEASIBLE`: 6 of 12 000 semidefinite ones, and one more that `main`
and 2.1.0 have too. The proof had a residual of 1e-9 and was itself worth 1e-9. What is left of the stationarity now
counts with the bound that it would cost (`certificate.evaluate`), so a residual cannot make up a proof: none of
24 000 is wrong, and the infeasible ones are recognized as before.

## A factor that was called broken and was not (2027-01-01)

The review before the release found solves that gave up although their factor was right: with nearly dependent rows and
without the prediction 12 of 9000 ended `NUMERICAL_ERROR` after a few steps, outside their rows by 2.6 to 11. 2.1.0
and `main` before the second half of this record (#142) solve all 12.

**The cause.** If the repetitions stop to help, the check has to tell rounding from a factor that does not fit. Between
rows that are 1e-7 apart `d̃` can be as short as 1e-9 of `D⁻¹y`, and each projection leaves rounding of its own. That
was compared with the length of `d̃` times the condition of the triangle, estimated from its diagonal. The estimate is
too small for three rows that are near to each other, and for a factor that is really broken it is huge, which excused
it. A factor built from the data has the same rounding, so every attempt ended the same way.

**What separates the two.** In 108 000 other solves (three families of nearly dependent rows, two tolerances, with and
without the prediction) the repetitions stopped 350 000 times. Where that was more than rounding of `D⁻¹y`, the last
projection took away less than 3e-9 of `‖d̃‖²` or, with a factor that does not fit, 2.5e-7 up to 2e5 of it; only four
different values lie between. The usual limit for a difference, half of the digits (`kernels.half_digits`, 1.5e-8), is
in that gap.

**The rule.** A direction is used if the repetitions helped to the end, or if what the last one took away is rounding of
`D⁻¹y` or less than half of the digits of `‖d̃‖²`. One rule for both exits of the loop, one branch and one estimate less,
no new setting.

| | 2.1.0 | before | now |
|---|---|---|---|
| 108 000 solves: `NUMERICAL_ERROR` | 2256 | 44 | 0 |
| a row missed by more than 1e-3 | 1 | 44 | 0 |
| 9600 solves of 8 critical problems, data perturbed by rounding: `NUMERICAL_ERROR` | 0 | 3025 | 0 |

The last line imitates other processors. A first repair, which only added the comparison with `D⁻¹y` to the later exit,
still failed there 528 times, and in one test on ARM. On the 4927 problems of the benches no status and no number of
Newton solves changes, and the results of the 1500 problems above stay.

## What is gone

The third weight and the return from it (section 3 of the record above), `face.prove`, the states
`DEP_PROVEN` and `DEP_UNRESOLVED`, the second floor `kernels.evidenced_tol2`, and the settings `FACE_TAU_DEP` and
`FACE_CANCEL`. The projected path, whose factor knows differences only, keeps `16·eps·κ²`. Settings: 52 → 50.

## Measured

Problems solved, checked independently (in brackets thousands of Newton solves). *Before* is `main` with the third
weight and the correction of #138.

| family, tolerance | 2.1.0 | before | now |
|---|---|---|---|
| 1500 semidefinite QPs, nearly dependent rows, 1e-9 | 1096 (441) | 1120 (870) | **1160** (167) |
| the same, 1e-6 | 1304 (330) | 1450 (303) | **1483** (133) |
| 750 strictly convex QPs and 750 LPs, nearly dependent rows, 1e-9 | 1115 (55) | 1164 (96) | **1213** (50) |
| the same, 1e-6 | 1404 (58) | 1476 (45) | **1483** (40) |
| 400 with copies of a third of the rows, 1e-9 | 332 (64) | **376** (108) | 372 (26) |
| the same, 1e-6 | 377 (47) | 393 (83) | **400** (25) |
| 6000 infeasible LPs with copies, recognized | 5881 (1104) | 5960 (626) | **5991** (552) |

- **Ordinary problems do not change**: 5830 random ones, cold and warm, with and without the prediction, have the
  same status and objective, the same number of Newton solves (0.0 %) and no more time. Maros–Mészáros, 63 QPs
  and their LPs in three orders and at two tolerances: none lost, 2 % fewer Newton solves for the QPs, 9 % less time.
- **Real LPs** (53 of up to 3000 variables from the test set of HiGHS): the same status, 0.86 of the time on
  average, 0.71 from 400 variables on. One of them, `perold`, takes anything between 5 700 and more than 15 000 Newton
  solves, before and now, depending on the order of its columns; without it the rest takes 6.5 s instead of 14.6 s.
- **The hardest problems are cheaper**: they need no second and third solve with another weight.
- **Fits with soft or limited rows** (`wA`, `wC`): 5600 random ones, float64 and float32, have the same results with
  half the Newton solves. On 1400 of them, three quarters of those of 2.1.0.
- **float32**: of 14 000 other solves, 7 are not `OPTIMAL` any more and 5 are now.

QPs with a planted row at the distance `δ` from two others (`tests/test_near_dependent.py`), solved of 1000:

| `δ`, tolerance | before | now | before, no prediction | now, no prediction |
|---|---|---|---|---|
| 1e-7, 1e-9 | 989 | 1000 | 993 | 995 |
| 1e-8, 1e-9 | 964 | 987 | 955 | 974 |
| 1e-9, 1e-9 | 998 | 999 | 999 | 990 |
| 1e-7, 1e-6 | 1000 | 1000 | 1000 | 999 |
| 1e-8, 1e-6 | 1000 | 1000 | 1000 | 998 |
| 1e-9, 1e-6 | 1000 | 1000 | 1000 | 998 |

**The weak spot** is the lower half: at a loose tolerance it is easier to ignore a row that nearly depends on others
than to hold it. Without the prediction 0.2 % of these problems end `SUBOPTIMAL`, with bounds that hold and a
gap between 1e-6 and 0.1. There the correction is blocked at length 0: the constraint in the way would have
to take the place of one of the rows.

**What the benchmark found.** The first version was up to twice as slow on large sparse LPs. Three causes, each a
question asked with the wrong measure (`roll3000` is still about twice as slow, 6 to 7 s instead of 3.6 s, with 12 % fewer
Newton solves):

1. Near a vertex most entries of the test direction are 0. A row without the others moves by rounding only, but by as
   much as its own terms, and was projected in vain after every step. Rounding is measured by the length of the
   direction now.
2. One dependent row in a block of 32 sent all of them to the residuals. The test direction tells first whether the
   rows that cancelled are dependent, which most are, or only near to the others.
3. A difference was given up when a row kept less than 1 % of its length (`FACE_CANCEL`), with 12 of its 16 digits
   left. Half of the digits do.

## Tried and dropped

- Residuals only for the rows of a block that cancelled: the others keep a pivot whose rounding is as large as that of
  a near row, and 20 of 4000 fewer are solved without the prediction.
- An orthogonal basis kept with the factor (above).
- A stricter limit when a variable is fixed, or a refinement of that step: a rebuild at `√eps` is cheaper and safer.
- A correction that is blocked at length 0 activates the constraint as well: it can cycle (2 % `NUMERICAL_ERROR`).
- Predicted points are not moved onto their rows at all: multipliers of ill-conditioned vertices lose digits,
  and 9 % of the infeasible LPs with copies at 1e-8 are not recognized.
