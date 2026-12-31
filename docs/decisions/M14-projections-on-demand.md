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
  fast formula, a difference, decides only while it keeps its digits (`FACE_CANCEL`).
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
`DEP_PROVEN` and `DEP_UNRESOLVED`, the second floor `kernels.evidenced_tol2`, and the setting `FACE_TAU_DEP`. The
projected path, whose factor knows differences only, keeps `16·eps·κ²`. Settings: 52 → 51.

## Measured

Problems solved, checked independently (in brackets thousands of Newton solves). *Before* is `main` with the third
weight and the correction of #138.

| family, tolerance | 2.1.0 | before | now |
|---|---|---|---|
| 1500 semidefinite QPs, nearly dependent rows, 1e-9 | 1096 (441) | 1120 (870) | **1139** (201) |
| the same, 1e-6 | 1304 (330) | 1450 (303) | **1480** (145) |
| 750 strictly convex QPs and 750 LPs, nearly dependent rows, 1e-9 | 1115 (55) | 1164 (96) | **1187** (50) |
| the same, 1e-6 | 1404 (58) | 1476 (45) | **1487** (40) |
| 400 with copies of a third of the rows, 1e-9 | 332 (64) | **376** (108) | 374 (29) |
| the same, 1e-6 | 377 (47) | 393 (83) | **400** (28) |
| 6000 infeasible LPs with copies, recognized | 5881 (1104) | 5960 (626) | **5991** (552) |

- **Ordinary problems do not change**: 5830 random ones, cold and warm, with and without the prediction, have the
  same status and objective, the same number of Newton solves (0.0 %) and the same time. Maros–Mészáros, 63 QPs
  and their LPs in three orders and at two tolerances: none lost, 2 % fewer Newton solves for the QPs, 5 % less time.
- **The hardest problems are cheaper**: they need no second and third solve with another weight.
- **Fits with soft or limited rows** (`wA`, `wC`): 5600 random ones, float64 and float32, have the same results with
  half the Newton solves. On 1400 of them, three quarters of those of 2.1.0.
- **float32**: of 14 000 other solves, 7 are not `OPTIMAL` any more and 5 are now.

QPs with a planted row at the distance `δ` from two others (`tests/test_near_dependent.py`), solved of 1000:

| `δ`, tolerance | before | now | before, no prediction | now, no prediction |
|---|---|---|---|---|
| 1e-7, 1e-9 | 991 | 998 | 990 | 988 |
| 1e-8, 1e-9 | 932 | 977 | 917 | 971 |
| 1e-9, 1e-9 | 998 | 997 | 994 | 982 |
| 1e-7, 1e-6 | 1000 | 1000 | 1000 | 995 |
| 1e-8, 1e-6 | 1000 | 998 | 1000 | 993 |
| 1e-9, 1e-6 | 1000 | 1000 | 1000 | 995 |

**The weak spot** is the lower half: at a loose tolerance it is easier to ignore a row that nearly depends on others
than to hold it. Without the prediction 0.6 % of these problems end `SUBOPTIMAL`, with bounds that hold and a
gap between 1e-6 and 0.1. There the correction is blocked at length 0: the constraint in the way would have
to take the place of one of the rows.

**Speed of large sparse LPs.** The first version was up to twice as slow there; two runs of the benchmark showed it.
(1) Near a vertex most entries of the test direction are 0. A row without the others moves by rounding only, but by as
much as its own terms, and was projected in vain after every step. Rounding is measured by the length of the
direction now. (2) One dependent row in a block of 32 sent all of them to the residuals, twice the work of a rebuild.
LPs of 300 to 1000 variables, time against `main`: random sparse ones 0.93, facility location 0.50.

## Tried and dropped

- Residuals only for the rows of a block that cancelled: the others keep a pivot whose rounding is as large as that of
  a near row, and 20 of 4000 fewer are solved without the prediction.
- An orthogonal basis kept with the factor (above).
- A stricter limit when a variable is fixed, or a refinement of that step: a rebuild at `√eps` is cheaper and safer.
- A correction that is blocked at length 0 activates the constraint as well: it can cycle (2 % `NUMERICAL_ERROR`).
- Predicted points are not moved onto their rows at all: multipliers of ill-conditioned vertices lose digits,
  and 9 % of the infeasible LPs with copies at 1e-8 are not recognized.
