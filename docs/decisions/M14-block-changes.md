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
`_core/predict.py` uses this to predict the working set before the engine starts:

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

* **LPs** (`H` absent) and problems where the passes give up (QBANDM, QSCFXM1, QSCAGR25) still
  go through Phase I and one row per iteration.
* The prediction adds about 15 % to the time and memory of the first compilation.
