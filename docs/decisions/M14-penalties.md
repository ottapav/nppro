# Exact penalties (M14)

## Question

A bound that may be violated at a linear cost needs a slack variable and a row in a QP. With
`m` soft rows the problem grows by `2m` variables. The exact line search passes a kink of the
cost as easily as a breakpoint: can the solver take the cost as it is?

## Decision

Weights `wx`, `wA` belong to the bounds; `inf` is a hard bound. The size of the problem stays.

* **Sides** (`_core/penalty.py`; one compiled call, `penalty.minimize`, since 2026-12-26). Below,
  inside and above its range a penalized constraint is an ordinary one with another range and a constant force `±w·a` in the
  linear term. For given sides the engine solves an ordinary QP or LP, unchanged. A multiplier
  outside `[−w, w]` at its solution says that the constraint should be on another side. All of
  them change at once, and the next run starts from the same point with the same factor. The
  objective falls with every change, so the runs end. At a degenerate point, where it may
  stay, one side changes at a time. A run is judged by its cost with the sides it was solved
  with: that is the penalized objective at its point.
* **Prediction** (`_core/predict.py`). In the passes the multiplier of a row is `σ·distance`,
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

## Open

* Variables with a penalty and rows with one in the same QP: no prediction, only runs.
* LPs changed sides without a prediction until 2026-12-25 and needed the most runs; the table
  above is from before.
