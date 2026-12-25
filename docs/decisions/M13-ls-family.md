# The least-squares family on one row factor (M13)

## Question

`solve_ls` fits targets under hard constraints. Three relatives were missing: rows that arrive
over time (recursive least squares), rows that cost only when they leave a range (soft
constraints, the squared-hinge SVM), and both under hard constraints. Can they share the core?

## Decision

The metric of a tall fit is already the dyadic QR `U, D, e` of `[C | d]`. That factor is now an
object of its own, `RowFactor` (`_core/rows.py`), and the engine reads it as `H`:

| Problem | Rows in the factor |
|---|---|
| Tall least squares | all, rotated in at setup |
| `add_rows`, `remove_rows`, `forget` | rotated in or out by the caller; `forget` scales `D` |
| Soft least squares, SVM | those outside their range now |

* **A row in or out costs `O(n²)`**: `kernels.dyadic_add_row` (the rotation of the face
  factor) and its inverse `kernels.dyadic_remove_row`, the general form of `ldl_downdate`. The
  last pivot is the residual sum of squares, so the objective needs no data. A row leaves only
  if `α² > √ε`; otherwise the factor is built again (soft) or the call refused (`remove_rows`).
* **Soft rows are a Newton loop around the engine** (`_core/soft.py`, `_solve_loops.solve_soft`). The
  objective is convex and piecewise quadratic. Fit the rows outside under all hard constraints,
  then go to that point, or to the exact minimizer on the segment if rows changed sides. The
  segment is feasible, so the hard constraints never enter the line search.
* **The end is checked on the data**: the gradient `Cᵀr` from `C` must equal the one the engine
  used. That proves the set of rows, and it exposes a drifted factor, which is rebuilt.

## Alternative not taken

Soft rows inside the engine: breakpoints of soft rows in the projected path and rank-one updates
of the face factor `[U | X]` when a row changes sides. It would save the rebuild of the face per
Newton step (1 to 5 seen under hard constraints), at the price of a downdate of the whole face factor, the
numerically weakest operation, and of a second kind of breakpoint in the path search.

## Results

* Soft rows, targets, a linear term, box and rows mixed at random (4000 problems, `n ≤ 8`,
  `mc < 30`): all `OPTIMAL`, objective within `3·10⁻¹⁵` of the QP with one slack per row.
* SVMs, 960 with `ρ ≥ 0.01` against the dual QP: within the tolerance of the latter. 480 with
  `ρ = 0` or `10⁻³`: all `OPTIMAL`.
* 1970 steps of a sliding window of 30 rows: the solution within `10⁻¹⁰` of a new solver.

Times in ms (2 cores, best of 2 or 3 after a warm-up; the slack QP once):

| | this | alternative |
|---|---|---|
| SVM, 5000 × 50 | 20 | dual QP: 33 000 |
| SVM, 100 000 × 50 | 420 | |
| Soft and hard, `n = 40`, 800 soft rows | 2.2 | QP with slacks: 1800 |
| New row and solve in a box, `n = 50`, 5000 rows | 0.20 | new `solve_ls`: 7.9 |
| The same, `n = 200` | 0.73 | new `solve_ls`: 76 |
