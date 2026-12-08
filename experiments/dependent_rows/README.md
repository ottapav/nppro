# Rows declared DEPENDENT that move: root cause analysis (M9 item 5)

Maros–Mészáros dense at 1e-6 (benchmark measures). Unsolved at the start: QCAPRI, QFORPLAN,
QBRANDY (`NUMERICAL_ERROR`), QGROW15, QSHARE1B (`OPTIMAL_INACCURATE`).

## Method

`NPPRO_TRACE=1` builds print, per iteration, the exact row activities by working-set class
(`rules.trace_rows`: inactive, in the factor, `DEPENDENT`) and the drift of the tracked `y`
from `A x`. Scripts: `trace_exit.py` (engine events), `trace_rows.py` (first violations),
`trace_watch.py`, `tail_before.py` (the lines before an event); `load.py` reads the cached
test-set problems.

## Root cause

All five fail the same way. Phase I finds a feasible point, then a row declared `DEPENDENT`
leaves its bound while the engine believes it is at the bound:

| problem | row | first seen | violation at the exit check |
|---|---|---|---|
| QFORPLAN | 60 (Phase I), 153 | it 309 / it 12 | 2.0, then 847 |
| QBRANDY | 204, 201 | it 11 (1.3e-3, growing) | 25.6, then 2.7 |
| QCAPRI, QGROW15 | | | 12.7, 1.3e6 |

In every case the violation equals the drift of `y`: `DEPENDENT` rows are not followed by the
ratio test and their `y` is not advanced (`_moves` was `FREE` only), so nothing sees them
until the exact check at the exit. The run ends `NUMERICAL_ERROR`; the restart begins at the
violated point and Phase I itself breaks down there.

Why the rows move: a row is declared dependent when its pivot falls below
`max(τ², 16·eps·κ²)`. Near a badly conditioned face the κ² floor catches rows that are not
in the span (QBRANDY row 204: relative residual 8.6e-5). A second, independent source shows up
once these rows are followed: at a nearly vertex face (QSHARE1B: nF 94, K 93) a truly
dependent row (measured pivot exactly 0) moves because the direction `d` carries the error of
the factor rows it is a combination of, amplified by its coefficients.

## Fix tried (branch `dependent-rows`)

1. `DEPENDENT` rows are followed like inactive ones (`y` tracked, Harris ratio test).
2. Only a blocking `DEPENDENT` row is activated; it joins the factor under the linear
   rounding floor `16·eps·κ` (`kernels.evidenced_tol2`).
3. A blocking row whose pivot is still below that floor is *measured* dependent on this
   face (`w.moved = -1`) and ignored by the ratio test until the face grows (dependency is
   monotone: adding rows or fixing variables keeps it; freeing a variable or removing a row
   may not).

Steps 1–2 alone cycled (QSHARE1B, QFORPLAN: noise-level `A_j d` of ~1e-10 on a stalled
direction released rows that were re-inserted and rejected); a first version that released
rows on `|A_j d|` above the product's rounding bound was wrong for the same reason (the bound
did not include the error of `d`).

## Result

| | before | with the fix |
|---|---|---|
| Maros–Mészáros 1e-6 | 57/62 | 57/62 (+QBRANDY, −QSCSD1) |
| Maros–Mészáros 1e-9 | 31/62 | 32/62 (+QE226) |
| MPC, FFA | 64/64, 21/22 | unchanged |
| regression set | pass | QADLITTL at 1e-9: `OPTIMAL_INACCURATE` (gap 3.6e-7) |

No row leaves its bounds unseen any more (the traces show no `DEPENDENT` violation), but the
rows accepted under the linear floor make the factor worse conditioned on some problems
(QADLITTL, QSCSD1), and QCAPRI, QFORPLAN end in cycles between near-dependent rows. Not merged.

## Next

The blocking rows are mostly *not* independent: they move because the factor rows drift
(direction error amplified by large combination coefficients). Two directions, both exact:

- Remove the cause: project the iterate back onto the active rows (`face.restore`) when a
  `DEPENDENT` row blocks, instead of inserting it; a truly dependent row returns with its
  factor rows.
- Measure the evidence properly: compare `|A_j d|` with the residuals `|a_i d|` of the factor
  rows weighted by the combination coefficients `t = R_S⁻ᵀXᵀz` already computed when the row
  was declared dependent (`|A_j d| ≤ Σ|t_q|·|x_qᵀd̃| + ρ‖d̃‖`); only the excess is evidence.

## Outcome (2026-12-08, merged)

1. **Working-set model** (`ws` = membership and side, `dep` = what was measured on the
   face, canonical rank-revealing insertion, one family of constraints): Maros–Mészáros
   59/62.
2. **Evidence against the direction** (`face.prove`, the second item above): a row measured
   dependent (`DEP_MEASURED`, pivot below `16·eps·κ`) that the direction moves is solved for
   its coefficients `c` over the factor rows; a motion `A_j d − Σ c_q A_q d` beyond the noise
   of both products is its own, and the row joins the factor (`DEP_PROVEN`, pivot tested
   against rounding alone). On QFORPLAN the factor rows had `|A_q d| ≤ 8e-12` while four
   rows marked dependent moved at 49–413 per unit step, clean of cancellation: a pivot below
   the floor meant "cannot tell", not "dependent", and the ratio test let the step carry
   them 2e8 tolerances past their bounds.
3. **Stalls are judged by the objective** (`rules.step` reports progress): a full Newton step
   that does not lower the objective by `tol·max(1, |obj|)` no longer resets the stall
   counter. QFORPLAN cycled through nine iterations (release all, seven zero steps back to
   the same face, a full step of no consequence) for 23 000 iterations without ever reaching
   the perturbation or Bland's rule.

Maros–Mészáros 60/62 at 1e-6 (+QCAPRI, +QGROW15, −QSCSD1), MPC and FFA unchanged, same
speed. Left: QFORPLAN cycles at a degenerate point after the perturbations are used up (an
exact cycle, caught by the detector, also after the restart); QSCSD1 needs its many small
blocked steps counted as progress (with `step > 0` for blocked QP steps it is solved, but
QCAPRI and QGROW15 are lost again; a rounding-level threshold loses three of the four).
