# Block changes with many rows (M14)

## Question

The method changes many constraints per Newton solve. That held for bounds and for faces with
few active rows (the projected path, ROADMAP §4.3). With many active rows the engine takes one
row per iteration: n = 200 with 300 rows needed 339 iterations for 186 active constraints.
A longer Euclidean path does not help, because a row that joins the projection costs as much as
the factor update it replaces.

## Decision

Rows are cheap in the line search when they are a **penalty** instead of a projection: a row
that meets a bound only starts or stops to count, `O(n + m)`, and the search goes on.
`core/predict.py` uses this to predict the working set before the engine starts:

* **Passes** of the proximal method of multipliers over the box, in the workspace of the
  solver. Each is minimized by the method itself: Newton direction, exact projected line search,
  block release.
* **One factor.** The Newton matrix `H_F + ρI + Σσaaᵀ` is held as `UᵀDU` in the buffer of the
  face factor and updated by the core's dyadic rotations. It is a sum of squares: rows never
  become dependent.
* **The engine decides.** It starts from the predicted working set, once a point with it is
  feasible, and ends with its usual checks. A prediction that fails puts `x` back, and the solve
  goes on as before (Phase I included).

It runs at a cold start and when the start violates a row, where it also replaces Phase I. A
feasible warm start goes straight to the engine. `Options(predict=False)` switches it off.

## Measured

Random dense QPs, cold start, median of 5 (`benchmarks/block_changes.py`; ms, one thread):

| n × m | active | Newton solves on / off | on | off | DAQP | PIQP | quadprog |
|---|---|---|---|---|---|---|---|
| 50 × 100 | 46 | 24 / 74 | 0.86 | 2.11 | 0.34 | 0.69 | 0.68 |
| 100 × 100 | 80 | 23 / 110 | 2.3 | 6.2 | 1.3 | 1.6 | 3.1 |
| 200 × 10 | 94 | 13 / 13 | 1.8 | 3.0 | 2.6 | 2.2 | 10 |
| 200 × 300 | 186 | 32 / 339 | 15 | 66 | 16 | 12 | 38 |
| 200 × 1000 | 192 | 48 / 492 | 35 | 169 | 71 | 52 | 96 |
| 400 × 400 | 346 | 29 / 511 | 71 | 353 | 107 | 58 | 254 |

Test sets (n ≤ 700, 143 problems, the same solver with the prediction on and off):

* `tol = 1e-6`: 143 solved either way; geometric mean time 2.1× lower (Maros–Mészáros dense),
  1.3× (MPC), 1.35× (free-for-all). QSTAIR 23×, QSCSD1 18×, QGROW15 9×, DUALC* 13–22×.
* `tol = 1e-9`, absolute: 131 either way.
* Variables and rows rescaled by random `10^±3`: 135 solved either way.
* Infeasible problems pay for a prediction that cannot succeed: 5–10 % for n ≥ 50, up to 2×
  for n = 10 (0.2 ms).

## Tried

| Idea | Result |
|---|---|
| Large first weights (100×, 10⁴×) | fewer passes, but up to 3× more Newton solves: the path along stiff rows is short |
| Weights that always grow tenfold | nearly linear objectives (QSCSD1, QSTAIR) never get close; hence the hundredfold step after a slow pass |
| The dual box QP, solved by the engine | 116 iterations where the passes need 32; `m + n` variables |
| Starting the engine from a point that meets its rows to the tolerance (1e-9) | at ill-conditioned vertices (11 of 1200 solves) multipliers off by up to 0.5, although the residuals pass; the point is now put exactly on its active rows |
| Building the face factor after every pass | half of the time for m = 1000; now only when the rows are nearly satisfied or few |

## Open

* QFORPLAN still goes through Phase I and one row per iteration. QBANDM, QSCFXM1, QSCAGR25 and
  **LPs** did too until 2026-12-25; see below.
* The prediction adds about 15 % to the time and memory of the first compilation.

## LPs (2026-12-25)

An LP is a QP with `H = 0`. The prediction needs a positive definite matrix, so an LP gets the
proximal weight there, first `ρ = 0.01·max|f|` (scaled problem), now the adaptive one of the next
section. `ρI` is all there is of the metric, so any weight is well conditioned and the choice only
moves the number of passes (1e-4 to 1 all gave the right answers). The engine then solves the LP itself, without the weight:
the final checks, the unbounded rays and warm starts are what they were.

Cold solves, milliseconds (iterations), one thread:

| LP | Before | With the prediction |
|---|---|---|
| random, 50 × 50 | 2.0 (148) | 0.44 (1) |
| random, 100 × 200 | 42 (1129) | 2.5 (1) |
| random, 200 × 600 | 575 (4092) | 16 (1) |
| dense polytope, 100 × 300 | 12.6 (227) | 4.9 (3) |
| QISRAEL without `H` | 9.7 (408) | 8.4 (218) |
| QPCBOEI2 without `H` | 27 (654) | 15.5 (239) |
| QSCAGR7 without `H` | 10.9 (210) | 6.7 (86) |
| QSHARE2B without `H` | 5.9 (280) | 2.1 (35) |
| least absolute deviations, 1000 × 10 | 135 (2626) | 7.7 (41) |

640 random LPs (infeasible, unbounded, degenerate, badly scaled) agree with HiGHS. Tried and
rejected: the proximal loop for the whole solve. It is as fast from a cold start, but up to 1.7×
slower than before on the real LPs, and up to 7× slower after an update of `f`, because the passes
move away from the vertex that the warm start already has.

## Nearly linear QPs: the weights of the passes (2026-12-25)

**Problem.** Seven Maros–Mészáros problems took most of the time of the set, with 700 to 5000
iterations each. All are nearly linear: `H` has low rank and small entries. The prediction gave up
on them, for three reasons that a trace of the passes shows:

1. The proximal weight was the one of the engine, `1e-6·max|H|`. A pass then moves far away along
   the directions without curvature.
2. The penalties `σ` grew tenfold or more in every pass, without a limit, until
   `H + ρI + Σσaaᵀ` could not be factored.
3. Late passes ran to the limit of Newton solves for a residual below the rounding error: `σ_j`
   multiplies the error of `a_jᵀx`.

When a prediction did succeed, it stopped at the first feasible point, and the proximal term
still held that point away from the optimum.

**Decision.** The proximal method of multipliers converges for any bounded positive weights
(Rockafellar 1976), so the weights are chosen for the arithmetic, in the prediction only:

* `ρ` starts at `1e-3·max|f|`, falls after an easy pass and rises after one that fails;
* `σ_j‖a_j‖²` stays below `ε^(−3/4)·ρ` (5.5e11, in float32 1.6e5);
* a pass ends at its rounding floor `64·ε·max σ_j|a_jᵀx|`;
* the passes end when the proximal term no longer moves `x`;
* a last point within `NEAR` of feasible goes to the engine, not back to the start;
* if the solve still fails numerically, the last restart leaves the prediction behind and starts
  from the origin. On 1200 problems with nearly dependent rows (`tests/test_near_dependent.py`)
  65 fail, 71 before this change and none with a wrong answer.

Strictly convex problems have no proximal term; for them only the rounding floor, the limits and the
last item are new. The engine still decides, with its own weights and checks.

**Measured.** All 62 dense Maros–Mészáros problems, setup and solve, one thread, before and after:

| | 1e-6 | 1e-9 |
|---|---|---|
| Solved | 61 → 61 | 49 → 51 |
| Newton solves | 24 905 → 10 859 | 25 006 → 11 445 |
| Total time | 10.4 → 3.0 s | 10.4 → 3.1 s |
| Geometric mean | 3.9 → 2.9 ms | 3.9 → 3.0 ms |

| 1e-6 | Iterations | ms |
|---|---|---|
| QBANDM | 2380 → 3 | 2063 → 120 |
| QSCTAP1 | 2896 → 26 | 1223 → 120 |
| QSCFXM1 | 2826 → 232 | 2121 → 419 |
| QSCAGR25 | 1298 → 20 | 1435 → 176 |
| QCAPRI | 1545 → 160 | 729 → 168 |
| QBRANDY | 1870 → 54 | 541 → 58 |
| QE226 | 1866 → 8 | 398 → 34 |

The two problems gained at 1e-9 (QSCFXM1, QSHARE1B) are within the rounding error of the measures.
Variables and rows rescaled by random `10^±3`, default tolerances, 8 s limit: 122 of 124 correct
objectives (121 before) in 44 s (69 s before).

Slower: QSHARE1B (15 → 26 ms), QISRAEL (4 → 7 ms), PRIMAL2 and PRIMAL3 (1.3×), QUADCMPC2 of the
MPC set (93 → 137 ms) and random LPs by 1.4× against the fixed weight of the previous section. The MPC and
free-for-all sets solve the same problems, small MPC problems take the same time (ratio 1.007).

**Sensitivity.** `NEAR` from 1e-3 to 3e-2 gives the same results. Without handing over a nearly
feasible point, the outcome of QISRAEL and QSCAGR25 changed with the last digits of the weights.

## Real LPs (2026-12-25)

QPLIB, MIPLIB and the real LPs in the test data of HiGHS (Netlib and user problems) showed failures
that the QP sets do not. Causes and changes:

* **Rates taken for noise.** `rules.directions` set the rate of a row to 0 below
  `face.noise_level` (removed since), which grows with the squared condition number of the face. For an inactive row
  that is wrong: `x` moves along the computed `d`, so the row moves by `A_j d` whatever the error of
  `d`. Active rows outside the factor drifted away the same way. Now only the rounding of the product
  counts, for every row (also in the projected path).
* **Equalities outside the factor.** The virtual step at a degenerate point looked at the tied
  inequalities only, and could leave the cone along a moving equality. Such an equality now blocks at
  0. And as an equality is active for good, it is tried for the factor under the rounding test alone
  from the start: left out by the conditioning test, it only came back by blocking a step.
* **False cycles.** The cycle detector compares the state of the active rows as well: an equality
  that joins the factor changes neither `x` nor the working set.
* **The prediction gave up too early.** A pass that reaches its limit of Newton solves is an inexact
  pass, which the proximal method of multipliers allows. It counted as a failure, raised the weight
  for good, and three of them threw the work away. Now the prediction goes on as long as the
  violation falls.

  (Later every pass is solved and nothing is judged by the violation: the last section.)

Still open: perold (Netlib) is not solved. The passes of the prediction stall at a violation of
0.2, and the engine needs more than 20 000 iterations.

## Every pass is solved (2026-12-29)

`roll3000` (MIPLIB relaxation, n 1166, m 2295) took 7 s up to 1.3.0 and 70 to 120 s since 1.3.1, where
only the last digits of the factor updates changed. The prediction gave up after six passes in a row
that did not halve the violation. Most of those passes had been cut off at 150 Newton solves.
Permuted or slightly perturbed copies of the problem showed the same toss of a coin before and after.

Two of the rules had no basis in the method: the multipliers were updated from passes that were not
solved, and the violation need not fall from pass to pass. Now:

1. A pass is solved before the multipliers and weights change. Only the limit of the whole solve holds,
   and the Newton solves of a pass that breaks down count too.
2. A pass also ends after a full Newton step that crosses no event, clips no variable and leaves no bound
   to release: that is the minimizer of a strictly convex, piecewise quadratic function. Without this, a
   reordered QGROW7 repeats one step 18 000 times: its gradient stays at 2.1e-11 by rounding, for a
   tolerance of 1.6e-11 and an estimated rounding floor of 2e-13.
3. The prediction gives up only on a proof: when `x` stands still, the change of the multipliers is tested
   as a Farkas certificate. Standing still alone proves nothing (HS118 rests at a corner of the box until
   the multipliers have grown), and without the test an infeasible QP ran 30 empty passes.

4. The Newton matrix is that of the piece on which the search ended. It was read from `y` again: a row that
   the search had crossed, and that rounding put back on its bound, did not count, so the same step
   came again, for ever (QBANDM, QSCFXM1, QFFFFF80, `roll3000`). The limit of 150 had hidden this too.
5. A pass can still crawl: on QGFRDXPN it falls in every step, but by a few digits in a thousand solves. A
   pass that is not solved after as many Newton solves as there are variables and rows ends the prediction.

`PREDICT_MAX_SOLVES`, `PREDICT_STUCK` and `PREDICT_MAX_MISSES` are gone; no parameter is new.

51 Maros-Meszaros problems (n 60 to 1000, up to 700 rows), as QPs and without `H` as LPs, given and in two
random orders, 306 runs of at most 4 s: Newton solves 47 541 → about 36 000 (QP) and 31 796 → 30 043
(LP), geometric mean 0.949 and 0.977; no objective differs, one LP goes from SUBOPTIMAL to OPTIMAL.
36 random infeasible problems: median solves from half to the same. Slower: QGFRDXPN as an LP, where
both versions mostly need more than 15 s.

## One rule from pass to pass (2026-12-30)

**Now:** after every pass `ρ` is a hundred times smaller and `σ` ten times larger, within the bounds of the
arithmetic, and `σ` never falls. Before, `ρ` fell only after passes of at most 15 Newton solves, by 10, and by
100 after at most 3 (`PREDICT_EASY`, `PREDICT_VERY_EASY`, both gone), and `σ` fell with its bound when `ρ` did. The
[proof of convergence](../convergence.md) assumes the new rule; now the code keeps it by construction.

Newton solves against `main` 1fc8902, C++ core, geometric mean over the problems (standard error). No status
and no objective changes in 3624 runs.

| | runs | mean | total |
|---|---|---|---|
| 41 problems of the test sets, 16 orders of rows and columns, 1e-6 / 1e-9 | 1312 | 1.02 / 1.03 (0.02) | 1.15 |
| the same as LPs | 1312 | 1.03 / 1.03 (0.02) | 1.10 |
| random QPs and LPs, also semidefinite, infeasible and integer | 1000 | 1.00 (0.005) | 1.00 |

Most of the difference in the totals is one problem, QSCAGR7 (about twice the solves). The total time does not
change. That `σ` never falls changes nothing by itself; the rest is the price of not judging the passes.

A first version of this change divided `ρ` by 10. On up to 63 problems that took 2 to 7 % more solves than `main`, where
100 took 0 to 1 %.

Tried and not taken: `PREDICT_SETTLED` = 0, the passes go on to the dual tolerance (1.5 to 3 % more solves); at most 20
passes (21 % more on rescaled problems); no limit on the passes (54 % more).

## One line search for both phases (2026-12-31)

The engine and a pass of the prediction walk along the same path: the projection of a ray on the box. They differ
in what a row does. The engine holds the active rows, so a row that is met ends the walk and the projection takes
over. In a pass the rows are springs, so a row is passed and changes the curvature. `core/line.py` (`cpp/src/line.hpp`)
is the one walk, with the rows as an argument. The prediction gains the engine's way of not touching `x`, the
gradient and `Hd` until the end of the walk.

| Against the branch before (C++ core) | |
|---|---|
| Engine alone, 4752 solves with 148 076 Newton solves | same bits |
| Prediction, 3624 runs (test sets in 16 orders, random) | no status or objective changes; Newton solves 0.996 to 1.000 |
| Time, runs in turn | 0.97 to 1.01; QP 50 x 2000: 0.68 |

The code is not shorter: 1118 lines in C++ without comments, 1087 before. Soft fits keep their own search: no variable
stops in it, and it finds the minimizer by bisection over the breakpoints. The two factors stay apart as well: a
pass can have more acting rows than free variables, and the matrix of the prediction does not grow with them.

## The prediction only proposes (2026-12-29)

The passes keep the bounds but may break rows. Their point used to replace `x` at once, also when the
solve had started from a feasible point, so a solve that was stopped could return an infeasible or
worse point than its start. Now a feasible start is stored (`w.best`), and the point of the prediction,
made feasible by Phase I if needed, replaces it only if it is feasible and has a lower objective
(`rules.lowers`). The same holds for the last restart, from the origin, which has to beat the point it
left, and for penalized rows. A run that broke down is pulled back to the feasible set like a stopped one.

1487 solves from feasible starts, stopped at different limits: none returned an infeasible or worse point
(before: 4 infeasible ones).

## A ray needs a feasible point (2026-12-30)

On a problem with a ray of falling cost the prediction runs to `|x|` of about 1e9. There the rounding error of
`Ax` is 1e-6 and more, and `rules.row_violation` deducts it, so rows that contradict each other by 1e-5 looked
satisfied: Phase I was skipped and the problem called `UNBOUNDED`. Now that needs a point that satisfies the rows
whatever rounding hides (`rules.surely_feasible`: the allowance is added, not deducted). `x`, the last feasible
point kept and the origin are tried. If none is, Phase I looks for one from the origin, and the ray, which does not
depend on the point, is kept (`driver._feasible_ray`).

| 1500 random problems each | 2.0.0 | now |
|---|---|---|
| infeasible LPs with a ray, three families: called unbounded | 559 of 4500 | 0 |
| 40 variables, 5 rows, infeasible by 1e-5: called unbounded | 1378 | 0 |
| nearly dependent rows, infeasible: called unbounded | 59 | 0 |
| infeasible, single precision (602): called unbounded | 189 | 0 |
| a solver that comes back from an unbounded solve: called unbounded | 772 | 0 |
| unbounded problems of all these families: recognized | 10 319 | 10 318 |

The price: Phase I on unbounded LPs whose start is infeasible, about 30 Newton solves instead of 3.

Rejected:

* Judging every predicted point so. Where the solution itself is large (`|x|` from 1e6) up to a third of 1500
  right `OPTIMAL` results became `NUMERICAL_ERROR`, and a few `INFEASIBLE`.
* Judging the point without an allowance, and Phase I from it. Cheaper (about 10 Newton solves), but far out
  Phase I cannot see the violation either: 37 of 4500, and 213 of 1500 solvers that come back, stayed wrong.
* A second solve from the origin. It loses the ray: 138 right answers less with nearly dependent rows.
