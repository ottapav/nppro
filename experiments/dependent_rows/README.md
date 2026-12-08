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

## Third fix tried: rank-revealing insertion (branch `pivoted-rows`)

`face._add_rows` (rebuild and re-test of `DEPENDENT` rows) becomes a pivoted Cholesky of the
block's Schur complement: each step takes the column with the largest relative pivot
`S_cc/‖z_c‖²` and tests it against the floor (QR with column pivoting, on the factor's own
numbers; no extra work beyond one comparison per candidate).

| Maros–Mészáros at 1e-6 | solved | gained | lost |
|---|---|---|---|
| index order (main) | 57/62 | | |
| pivoting alone | 56/62 | QBRANDY, QGROW15, QSHARE1B | QPCBLEND, QGROW7, QSCSD1, QSHARE2B |
| pivoting + following `DEPENDENT` rows | (11 targeted) | QBRANDY, QGROW15, QSHARE1B, QSHARE2B kept | QPCBLEND, QGROW7, QSCSD1 |

MPC 64/64 and FFA 21/22 unchanged; MPC geometric mean 0.78 ms. Pivoting alone also brings
QADLITTL at 1e-9 back to `OPTIMAL` (gap 1.2e-10).

**Why it loses QPCBLEND:** the run cycles (no row violation). Rows join the factor in two
ways: one at a time in `transition` (index order) and in blocks at a rebuild (now pivoted,
every `refactor_every` updates). The two choose different `DEPENDENT` rows for the same
working set, so the invariant "`transition` equals `reset` on the target face" (M1) no
longer holds, and on a degenerate problem the alternation is a cycle.

**Next:** make the choice canonical: pivot in `transition` as well (rows that become active
in one step, together with the `DEPENDENT` ones, are inserted as one pivoted block), and let a
rebuild keep the rows of the old factor first (pivot only among the others), so both paths
pick the same basis.
