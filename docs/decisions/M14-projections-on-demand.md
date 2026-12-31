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
- **The factor checks itself.** If the second projection does not halve the error of the first, the triangle
  is not that of the rows any more. It is built again, once, and the solve repeated.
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

## What is gone

The third weight and the return from it (section 3 of the record above), `face.prove`, the states
`DEP_PROVEN` and `DEP_UNRESOLVED`, the second floor `kernels.evidenced_tol2`, and the settings `FACE_TAU_DEP` and
`FACE_CANCEL`. The projected path, whose factor knows differences only, keeps `16·eps·κ²`. Settings: 52 → 50.

## Measured

Problems solved, checked independently (in brackets thousands of Newton solves). *Before* is `main` with the third
weight and the correction of #138.

| family, tolerance | 2.1.0 | before | now |
|---|---|---|---|
| 1500 semidefinite QPs, nearly dependent rows, 1e-9 | 1096 (441) | 1120 (870) | **1156** (232) |
| the same, 1e-6 | 1304 (330) | 1450 (303) | **1478** (156) |
| 750 strictly convex QPs and 750 LPs, nearly dependent rows, 1e-9 | 1115 (55) | 1164 (96) | **1184** (50) |
| the same, 1e-6 | 1404 (58) | 1476 (45) | **1487** (40) |
| 400 with copies of a third of the rows, 1e-9 | 332 (64) | **376** (108) | 369 (29) |
| the same, 1e-6 | 377 (47) | 393 (83) | **400** (28) |
| 6000 infeasible LPs with copies, recognized | 5881 (1104) | 5960 (626) | **5991** (552) |

- **Ordinary problems do not change**: 5830 random ones, cold and warm, with and without the prediction, have the
  same status and objective, the same number of Newton solves (0.0 %) and no more time. Maros–Mészáros, 63 QPs
  and their LPs in three orders and at two tolerances: none lost, 2 % fewer Newton solves for the QPs, 9 % less time.
- **Real LPs** (53 of up to 3000 variables from the test set of HiGHS): the same status, 0.86 of the time on
  average, 0.71 from 400 variables on, 13.2 s instead of 21.4 s in total.
- **The hardest problems are cheaper**: they need no second and third solve with another weight.
- **Fits with soft or limited rows** (`wA`, `wC`): 5600 random ones, float64 and float32, have the same results with
  half the Newton solves. On 1400 of them, three quarters of those of 2.1.0.
- **float32**: of 14 000 other solves, 7 are not `OPTIMAL` any more and 5 are now.

QPs with a planted row at the distance `δ` from two others (`tests/test_near_dependent.py`), solved of 1000:

| `δ`, tolerance | before | now | before, no prediction | now, no prediction |
|---|---|---|---|---|
| 1e-7, 1e-9 | 991 | 998 | 990 | 991 |
| 1e-8, 1e-9 | 932 | 979 | 917 | 973 |
| 1e-9, 1e-9 | 998 | 998 | 994 | 983 |
| 1e-7, 1e-6 | 1000 | 1000 | 1000 | 996 |
| 1e-8, 1e-6 | 1000 | 999 | 1000 | 996 |
| 1e-9, 1e-6 | 1000 | 1000 | 1000 | 992 |

**The weak spot** is the lower half: at a loose tolerance it is easier to ignore a row that nearly depends on others
than to hold it. Without the prediction 0.5 % of these problems end `SUBOPTIMAL`, with bounds that hold and a
gap between 1e-6 and 0.1. There the correction is blocked at length 0: the constraint in the way would have
to take the place of one of the rows.

**What the benchmark found.** The first version was up to twice as slow on large sparse LPs. Three causes, each a
question asked with the wrong measure:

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

## Two places that the rule had not reached (2026-12-31, night)

An independent set (24 000 solves: copies of rows, nearly dependent rows, ill-conditioned and low-rank `H`)
showed 18 results that miss a row or a bound by more than 1e-3, all `SUBOPTIMAL`; before this record there was none.
Traced step by step, they came from two places:

1. **The correction (`face.correction`) was one solve.** Its error is `eps·κ²` of a step that can be 0.1 long, so it
   moved the very rows that it is to put right, by up to 1000 times their miss. It is repeated from what is left now,
   while that halves. The first solve may leave more than there was, so only the later ones are compared.
2. **The factor checked itself only once.** `face._solve_multipliers` compared the second projection with the first. If
   a later one took away more instead of less, the loop ended and the direction, by then noise, counted as exact:
   a step of length 1e-8 along a direction of length 1e6 moved the rows of the factor by 0.1. Now every
   projection is held to the rule. What is left does no harm if it is rounding, or below half of the digits of the
   direction.

No new setting. On that set and on a second one with new seeds, 48 000 solves:

| | with #138 | first version | now |
|---|---|---|---|
| solved at 1e-9, of 24 000 | 22 307 | 22 606 | **22 665** |
| solved at 1e-6, of 24 000 | **23 893** | 23 826 | 23 880 |
| rows or bounds missed by more than 1e-3 | 2 | 35 | 4 |
| Newton solves, millions | 5.17 | 4.12 | **3.97** |

Two of the four are unbounded LPs, whose point is far out on the ray, in all versions; the other two are not traced
yet. If a new factor cannot hold its rows either, its direction is taken as it is: to give up there
(`NUMERICAL_ERROR`) solves fewer, 11 849 instead of 11 942 of 12 000 at 1e-6. Ordinary problems keep their path and their time. Shortening the
corrected step until no row is missed (`rules.shorten`) as well changes nothing that counts, and was dropped.
