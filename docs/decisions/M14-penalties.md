# Exact penalties (M14)

## Question

A bound that may be violated at a linear cost needs a slack variable and a row in a QP. With
`m` soft rows the problem grows by `2m` variables. The exact line search passes a kink of the
cost as easily as a breakpoint: can the solver take the cost as it is?

## Decision

Weights `wx`, `wA` belong to the bounds; `inf` is a hard bound. The size of the problem stays.

* **Sides** (`core/penalty.py`; one compiled call, `penalty.minimize`, since 2026-12-26). Below,
  inside and above its range a penalized constraint is an ordinary one with another range and a constant force `±w·a` in the
  linear term. For given sides the engine solves an ordinary QP or LP, unchanged. A multiplier
  outside `[−w, w]` at its solution says that the constraint should be on another side. All of
  them change at once, and the next run starts from the same point with the same factor. The
  objective falls with every change, so the runs end. At a degenerate point, where it may
  stay, one side changes at a time. A run is judged by its cost with the sides it was solved
  with: that is the penalized objective at its point.
* **Prediction** (`core/predict.py`). In the passes the multiplier of a row is `σ·distance`,
  now cut off at its weight: the cost of the row is quadratic near its range and linear farther
  out. The line search gets two more breakpoints per row, where only the curvature jumps, as
  at the others. The sides then come from the predicted point.
* **Hard rows first.** If the start violates a hard row and there is no prediction, the first
  run leaves the penalized bounds out and serves as Phase I.

The multipliers, the objective, `kkt_residuals`, the certificates and the derivatives are those of
the penalized problem.

## Measured

One thread, cold solve (`runs`: engine runs until the sides are right).

| Problem | Runs | Time | With slacks |
|---|---|---|---|
| QP, 100 variables, 80 soft rows | 1 | 3.9 ms | 5.8 ms |
| QP, 200 variables, 300 rows, half of them soft | 1 | 19 ms | – |
| the same without the prediction | 6 | 132 ms | – |
| Hinge SVM, 300 samples, 10 features | 10 | 4.9 ms | 24 ms |
| Least absolute deviations, 200 × 5 (LP) | 38 | 8.4 ms | 56 ms |
| Lasso, 300 variables, 500 rows | 2–4 | 1.2–4 ms | – |

100 random problems (hard, soft, equality rows; soft variables; LPs) agree with the slack
formulation (`tests/test_penalty.py`).

## The search of the prediction (2026-12-27)

Two errors in `predict._search` made most of the Newton solves of a prediction useless. The results were
right, because the engine starts from the point and computes `Ax` anew.

* A row farther out than the reach of its quadratic part, and on its way back, was taken for a row on that
  part. The slope was wrong, and when a variable stopped and turned the row around, `Ax` was overwritten with
  the value at the reach. Now the distance decides, and the direction only at the reach itself.
* When the last moving variable had met its bound, the search went on with the rounding error of the rates.
  Now it ends there.

A pass is exact now: with `σ = 1` it minimizes the Huber cost over a box in 3 to 9 Newton solves
(`tests/test_predict.py`).

Cold solves, one thread, median of 9 random problems, before → after:

| Problem | Newton solves | ms |
|---|---|---|
| Least absolute deviations, 200 × 5 | 1389 → 20 | 8.9 → 0.46 |
| 1000 × 10 | 1519 → 30 | 31 → 2.9 |
| 5000 × 20 | 1712 → 38 | 278 → 44 |
| Hinge SVM, 300 samples, 10 features | 406 → 32 | 4.7 → 0.84 |
| 2000 samples, 20 features | 398 → 44 | 26 → 10 |
| QP, 20 variables, 40 soft rows | 257 → 34 | 1.4 → 0.44 |
| QP, 100 variables, 80 soft rows | 266 → 56 | 5.4 → 2.6 |
| QP, 200 variables, 300 rows, half of them soft | 391 → 106 | 43 → 29 |

300 random penalized problems (QPs, LPs, least absolute deviations, hinge SVMs) end with the same objective.

The second correction also changes some problems without penalties. Of 2000 random ones (400 each, solutions
equal to 3e-14, no status changed) the Newton solves went from 2664 to 2655 for QPs, 7344 to 7215 for LPs,
4818 to 4813 for semidefinite QPs, 8401 to 8186 for LPs with narrow rows in a box, and 10 126 to 8040 for
nearly linear QPs with narrow rows in a box. The worst single case took 1.44 times as many.

## Open

* Variables with a penalty and rows with one in the same QP: no prediction, only runs.
* LPs changed sides without a prediction until 2026-12-25 and needed the most runs; the table
  above is from before.
