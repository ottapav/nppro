# What `OPTIMAL` promises, and 21 settings less (2026-12-30, 2026-12-31)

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
  weight, or both: no better in sum. (Not so for a semidefinite `H`: section 3.)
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
| `PREDICT_NEAR` | 0.03 | the point of the last pass always goes to the engine: −1.5 % solves |
| `PROX_LAST_WEIGHT`, `PROX_RAISE` | 1e-2, 100 | a weight that shrank too far goes back to the first; the third weight follows from the first two (section 3) |

**Tried and kept**

| | |
|---|---|
| `PATH_VANISHED = (16·eps)²` | the path then follows rounding: an unbounded LP failed. `‖d‖²` is a difference of terms of the size of `‖d₀‖²`, so its error is `eps·‖d₀‖²` |
| `FACE_RESTORE = ROUNDING` | solutions of 1e9 at 1e-6: 107 of 200 instead of 129; with 1 it is 147 |
| one proximal weight 1e-4 instead of 1e-6, then 1e-4 | 27 of 1440 real problems lost (QSHARE1B, QISRAEL) |
| the proximal weight does not shrink | twice the iterations (QETAMACR) |
| the weight of the prediction falls after every pass (`PREDICT_EASY`, `PREDICT_VERY_EASY`) | +63 % iterations on real problems. (Not so in a second study, after the merge with #130: `MASTER_PLAN.md` §0.3, step 3) |
| no second projection (`FACE_REORTH`) | QSTAIR lost at 1e-9 without prediction |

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

## 3. A missed row calls for a larger proximal weight (2026-12-31)

`QPLIB_4270` (n = 1600, `H` semidefinite) was `OPTIMAL` before section 1 and `SUBOPTIMAL` after it: a row
missed by 2e-8. The old limit of the engine had a third job that section 1 overlooked. A point that missed
its rows was a numerical error, and that brought the next proximal weight. Since then the point was
accepted and the solve repeated with the same weight, which leads to the same point.

Why the weight matters: the face factor has the condition `‖H‖/ρ`, and two rows that nearly depend on each other
are told apart only as well as that allows. The passes converge to the same solution with any `ρ`; a
larger one takes more passes and holds the rows better.

**The rule.** If a repetition does not help and the rows still miss by more than rounding, the solve goes on
with the next larger weight. If that ends worse, it returns to the better point. There are three weights:
`ρ₁`, `ρ₂` (`PROX_WEIGHTS`) and `ρ₃ = ρ₂·(ρ₂/ρ₁)`, so there is no new setting.

Problems solved, checked independently (in brackets thousands of Newton solves):

| family, tolerance | 2.1.0 | after section 1 | `ρ₁`, `ρ₂` | `ρ₁`, `ρ₂`, `ρ₃` |
|---|---|---|---|---|
| 1500 semidefinite QPs, nearly dependent rows, 1e-9 | 1096 (441) | 923 (469) | 1027 (742) | **1106** (1113) |
| the same, 1e-6 | 1304 (330) | 1280 (306) | 1374 (452) | **1433** (602) |
| 750 strictly convex QPs and 750 LPs, nearly dependent rows, 1e-9 | 1115 (55) | 1159 (64) | 1168 (94) | **1168** (94) |
| the same, 1e-6 | 1404 (58) | 1479 (44) | 1484 (45) | **1484** (45) |
| 400 with copies of a third of the rows, 1e-9 | 332 (64) | 165 (90) | 328 (132) | **378** (140) |
| the same, 1e-6 | 377 (47) | 173 (79) | 346 (130) | **395** (125) |

- **No problem is lost** against section 1 (9 700 comparisons, with and without prediction).
- **Nothing changes where the rows hold**: about 8 000 ordinary, sparse, least-squares, float32 and real
  problems keep every bit; the test sets and MIPLIB relaxations keep every status.
- **The price** is paid by problems that cannot be solved: they try all weights before they say `SUBOPTIMAL`,
  in the median 3 times the work, and up to 100 times where a run with a large weight wanders to its iteration limit.

Tried and dropped: the larger weight at once, without a repetition first (some lost); a fourth weight (three
times the work for 2 more solved); the larger weight also where the miss is only rounding (up to 2.8 times the
work for solutions of 1e6 to 1e8, nothing solved); no return to the better point (a few end worse).
