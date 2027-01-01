# What `OPTIMAL` promises, and 25 settings less (2026-12-30, 2026-12-31)

Two decisions of the owner: a result that misses a tolerance is `SUBOPTIMAL`, not `OPTIMAL`; and the
method should be robust instead of having parameters.

## 1. The status is measured, once

`OPTIMAL` promised that every residual is within its tolerance. For stationarity and the gap that was
so: no break in 14 000 solves, checked independently. For the bounds it was not. The engine
accepted a violation of `100·tol_primal`, after deducting what rounding explains, and nothing looked
again. With the default `1e-9`, per 300 problems:

| family | `OPTIMAL`, but a bound violated by more than `tol_primal` | worst |
|---|---|---|
| ordinary, integer, low rank, badly scaled, ill-conditioned, Maros–Mészáros | 0 | |
| bounds of 1e8, LP | 56 | 192 × |
| nearly dependent rows, QP / LP | 22 / 42 | 15 × / 98 × |
| solutions of 1e6, QP / LP | 146 / 117 | 14 × / 4 × |
| solutions of 1e9, QP / LP | 290 / 124 | 47 560 × / 4 089 × |

Now `refinement.minimize_refined` measures the violation with the other residuals (sums of twice the
precision, in the units of the problem, relative to `max(1, |bound|)`) and compares it with the
`tol_primal` of the caller. This is the only place that decides. After it: 0 in every family.

What follows from it:

- **`ENGINE_ROW_VIOLATION` is gone**, in the engine and in Phase I. It had two jobs. As a limit for the
  result it was arbitrary: beyond it the solve ended `NUMERICAL_ERROR` with a feasible point, but
  the objective of nearly dependent LPs was off by 85 % in the median. Now the solve goes on from the point. As a signal it was
  useful: a proximal weight that has shrunk too far shows in rows that drift off their bounds. That
  job is done where the larger weight is (`prox._with_rows`), with `tol_primal` as the measure.
  (Without it 7 of 300 robust fits and 16 of 300 constrained fits were lost.)
- **`REFINE_TRIES` is gone.** A solve is repeated from its point while that halves the largest miss. That
  rule ends by itself.
- `NUMERICAL_ERROR`, 5400 hard problems at 1e-9 and at 1e-6: 219 → 3 and 215 → 3. Of those at 1e-6,
  about 150 are `OPTIMAL` now. Work: −4 % and −17 %.
- 22 of 5400 that were solved at 1e-6 are not any more (nearly parallel rows, where the restart from a
  feasible point happened to work). Starting the repetition from a feasible point, or with a larger
  weight, or both: no better in sum.
- `UNBOUNDED` still needs a point that is feasible to `tol_primal`. 15 of 1500 LPs with nearly dependent
  rows, where the best point violates them by about 1e-8, are `NUMERICAL_ERROR` instead.
- Verdicts of infeasibility are the same (margins 1e-10 to 1e-4, 800 solves each).
- **A presolved problem is measured on its own rows** (`presolve_map.postsolve_primal`). A row that is a
  large multiple of another is dropped, and what is small in the other need not be small in it.

## 2. The settings

Every constant of `core/settings.py` was varied at run time in a scratch build, one at a time, by a
factor of ten or more in both directions, on two sets of 3800 solves (all kinds of problems, cold and
warm, with and without prediction, float32, penalties, fits, sparse) and on the Maros–Mészáros problems
(63 as they are; 45 smaller ones in eight random orders of rows and columns, since the work on a
single order can change by a factor of two for no reason). Measured were lost and gained solutions and
Newton solves; times on the test machine vary by 40 %.

**Removed, because nothing depends on them**

| what | was | now |
|---|---|---|
| `ENGINE_ROW_VIOLATION`, `REFINE_TRIES` | 100, 2 | section 1 |
| `ENGINE_MAX_REFINE`, `LDL_MAX_REFINE`, `LDL_REFINE_GAIN`, `REFINE_CUT` | 10, 10, 2, 10 | every refinement goes on while it halves the error (`REFINE_GAIN`) |
| `VIRTUAL_NOISE`, `PREDICT_NOISE`, `PENALTY_ROUNDING`, `PENALTY_PROGRESS`, `PATH_VANISHED` | 1024, 64, 8, 1e-12, 1e-12 | `ROUNDING·eps` of the size of the terms, the rule for every other comparison with zero |
| `PROVE_MARGIN`, `FACE_RESTORE` | 2, 4 | 1, that is, no factor |
| `PREDICT_MAX_FAILS`, `PREDICT_RAISE`, `PREDICT_LOWER` | 3, 10, 0.01 | a pass that breaks down ends the prediction. Infeasible problems need 0.4 to 0.6 of the solves |
| `PREDICT_FAST_GROWTH`, `PREDICT_SLOW` | 100, 0.3 | one growth of the penalties. Of 1440 real problems 2 lost, 9 won, work +1.4 % |
| `PREDICT_NEAR` | 0.03 | the point of the last pass always goes to the engine: −1.5 % solves. (Corrected on 2027-01-01, see below) |
| `PROX_LAST_WEIGHT`, `PROX_RAISE` | 1e-2, 100 | no third weight; a weight that shrank too far goes back to the first |

**Corrected (2027-01-01).** `PREDICT_NEAR` also kept the prediction from building a face for a point that is far from its rows.
Without it every pass tried, and a try costs a factorization, which the number of Newton solves does not show. Cold
solves of dense problems, in ms:

| n × m | 2.1.0 | without the threshold | now |
|---|---|---|---|
| 300 × 300 | 24 | 32 | 24 |
| 400 × 200 | 31 | 37 | 31 |
| 400 × 400 | 55 | 73 | 55 |

Now a point that misses its rows by more than a tenth is not tried, with the tenth that the passes use anyway
(`PREDICT_PASS_TOL`), so there is no new setting. From 0.03 to 0.3 times and results are the same. Without any threshold (no try while
rows join, or while a multiplier changes by more than its size): 2 to 5 % more Newton solves. *Learned:* judge a
mechanism that saves factorizations by time, or count them.

**Tried and kept**

| | |
|---|---|
| `PATH_VANISHED = (16·eps)²` | the path then follows rounding: an unbounded LP failed. Section 4 has the reason |
| `FACE_RESTORE = ROUNDING` | solutions of 1e9 at 1e-6: 107 of 200 instead of 129; with 1 it is 147 |
| one proximal weight 1e-4 instead of 1e-6, then 1e-4 | 27 of 1440 real problems lost (QSHARE1B, QISRAEL) |
| the proximal weight does not shrink | twice the iterations (QETAMACR) |
| the weight of the prediction falls after every pass (`PREDICT_EASY`, `PREDICT_VERY_EASY`) | +63 % iterations on real problems. (Not so in a second study, after the merge with #130: `MASTER_PLAN.md` §0.3, step 3) |
| no second projection (`FACE_REORTH`, part of `FACE_CANCEL` since section 4) | QSTAIR lost at 1e-9 without prediction |

**The options of the user**, on the first set:

| option | effect |
|---|---|
| `gamma_x`, `gamma_y` | 1 is best. 0.01 to 100: +3 to +7 % solves, nothing gained |
| `refactor_every` | none is best. 50: the same; 1: 97 solutions lost |
| `prox_rho` | 1e-4: the same. 1e-8: convex problems are refused, since it is also the tolerance of the convexity test |
| `scaling=False` | 155 of 3800 lost, twice the work |

**The first four are fixed now (owner, 2026-12-30)**, described at their constants in
`core/settings.py`: `GAMMA` for both parameters, `PROX_WEIGHTS`, and no periodic rebuild at all. The code
that only a given value reached is gone: the convexity margin of a given `prox_rho`, the rebuild after a
number of updates and its counter. With the defaults no bit changes (21 630 solves, dense and sparse,
float32, fits, penalties, cold and warm). The names stay until 3.0: `Options` accepts them with a
`DeprecationWarning`, `nppro_options` keeps its layout. What can change for a user: an `H` that was
accepted only because of a large `prox_rho` (an eigenvalue below `−1e-4·max|H|`) is refused.

## 3. A missed row calls for a larger proximal weight (2026-12-31, replaced the same day)

`QPLIB_4270` (n = 1600, `H` semidefinite) was `OPTIMAL` before section 1 and `SUBOPTIMAL` after it: a row
missed by 2e-8. The old limit of the engine had a third job that section 1 overlooked. A point that missed
its rows was a numerical error, and that brought the next proximal weight. Since then the point was
accepted and the solve repeated with the same weight, which leads to the same point.

The rule was: if a repetition does not help and the rows still miss by more than rounding, go on with the next
larger weight, up to a third one, `ρ₃ = ρ₂·(ρ₂/ρ₁)`, and return to the better point if that ends worse. It
solved more than 2.1.0 everywhere (1106 and 1433 of 1500 semidefinite QPs with nearly dependent rows at 1e-9
and 1e-6), at up to 100 times the work where nothing helped.

The question of the owner, whether that is systematic, led to the cause: the larger weight only improves the
condition of a factor that loses nearly dependent rows. Since the factor holds them
([M14-projections-on-demand](M14-projections-on-demand.md)), more is solved without the rule and for a sixth of the
work. The rule and the third weight are gone.

## 4. One convention for the limits on pivots (2026-12-31)

Question of the owner: is a factor squared anywhere? That could be non-systematic. It was. The factors are
`UᵀDU`, so a pivot is a squared length. Two limits were squared before the comparison (`FACE_TAU_DEP`,
`FACTOR_RANK`), four were not (`FACTOR_DIRECT_MARGIN`, `FACE_CANCEL`, `FACE_REORTH`, `PREDICT_PIVOT`). Two
settings of 100 next to each other, on the same pivot, meant `κ(C) = 4·10¹³` and `7·10⁶`.

**The convention.** A limit is a relative *length*, about the reciprocal of a condition number, and is squared
where it meets a pivot. `FACTOR_DIRECT_MARGIN` is 10 in units of `√eps` (was 100 in units of `eps`: the same
number). Not a setting, since it follows from the rounding of the pivot itself: `ROUNDING·eps·κ` and
`ROUNDING·eps·κ²` of the rank test.

**The same question, the same limit**

| question | was | now |
|---|---|---|
| Has an updated value lost its digits? | a row leaves: `√eps` in fits and for a changed metric, `1e4·eps` in the prediction, where a variable joins too; the path: `‖d‖² ≤ 16·eps·‖d₀‖²` | `√eps` of its terms, so half of the digits are left (`kernels.half_digits`) |
| Has a projection cancelled? | `1e-4` and `1e-6` of the squared length | `1e-2` of the length (`FACE_CANCEL`) |

**Corrected on 2027-01-01: no limit for the matrix of the prediction, its steps are measured.** With `√eps` there,
`roll3000` took twice the time; the studies of this section count Newton solves and could not show it. Large penalties
make small pivots the rule, and each refusal was a new factorization. No limit is right, because a pivot does not tell
how exact a step is. Two facts do without it:

- Positive pivots make every solve a descent direction, and the line search is exact. So an update needs positive
  pivots, no more.
- Only one place relies on an exact step: a full Newton step ends a pass as its minimizer, whatever is left of the gradient.
  That was taken on trust, with every limit: in 24 000 hard solves (all with updated matrices) 33 of 58 such ends after an update had not
  even halved the gradient at `√eps`. Now only a matrix just built ends a pass so. After a step with an updated one the pass goes on
  while the gradient halves (`REFINE_GAIN`, as every refinement), and if it does not, the matrix is built anew.

Time of `roll3000` in eight orders of its rows and columns, on one machine: 31.4 s before #139, 46.3 s with `√eps`,
**23.3 s** now. 33 real LPs whose matrices are updated instead of factored sparsely (forced): 69 s before, 37 s without the limit.

| set | solves | lost | won |
|---|---|---|---|
| nearly dependent rows and other hard cases | 24 000 | 3 | 2 |
| the same in float32 | 18 000 | 1 | 0 |
| all kinds of problems | 3 825 | 0 | 0 |
| Maros–Mészáros and their LPs, eight orders, 1e-9 and 1e-6 absolute | 1 440 | 2 | 0 |

The two are QISRAEL at an absolute 1e-9, which is 4e-17 of its objective: with changes of 1e-14 in the data both
versions solve it in 2 of 200 cases, and in 200 of 200 with the default relative tolerance.

Tried: repeating every full step until the gradient stops falling (5 % more Newton solves, nothing gained); accepting a step
that halved the gradient as exact (halving is progress, not exactness: a test with a damaged matrix fails).

**The end of the path is counted, not measured.** In 45 of 45 cases in which its direction nearly vanished there
were as many rows as moving variables: `Ā` is square, the direction is 0, and the projection leaves only
its rounding. That can be of any size below `eps·κ²`, so no limit is right: `(16·eps)²` would have
followed it in 10 of the 45, `16·eps` did in one. Now the path ends when no direction is left. The limit
stays for a gradient that lies in the span of fewer rows.

Before and after, every `OPTIMAL` of the first two rows checked independently:

| set | solves | lost | won | Newton solves |
|---|---|---|---|---|
| nearly dependent rows, copies, ill-conditioned and low-rank `H`, 1e-9 and 1e-6 | 57 600 | 15 | 16 | +0.2 % |
| the same families in float32, 1e-4 and 1e-3 | 36 000 | 0 | 0 | 0.0 % |
| all kinds of problems, cold and warm | 7 639 | 1 | 0 | −0.1 % per problem |
| Maros–Mészáros and their LPs, eight orders | 1 440 | 0 | 1 | +0.04 % per problem |
| unbounded LPs and semidefinite QPs | 2 880 | 0 | 0 | +0.05 % |

No verdict changed from one certain answer to another. Two settings less (`FACE_REORTH`, `PREDICT_PIVOT`): 52. (`FACE_TAU_DEP` and `FACE_CANCEL` followed the same day: 50,
[M14-projections-on-demand](M14-projections-on-demand.md).)
