# The least-squares family on one row factor (M13)

## Question

`solve_ls` fits targets under hard constraints. Three relatives were missing: rows that arrive
over time (recursive least squares), rows that cost only when they leave a range (soft
constraints, the squared-hinge SVM), and both under hard constraints. Can they share the core?

## Decision

The metric of a tall fit is already the dyadic QR `U, D, e` of `[C | d]`. That factor is now an
object of its own, `RowFactor` (`core/rows.py`), and the engine reads it as `H`:

| Problem | Rows in the factor |
|---|---|
| Tall least squares | all, rotated in at setup |
| `add_rows`, `remove_rows`, `forget` | rotated in or out by the caller; `forget` scales `D` |
| Soft least squares, SVM | those outside their range now |

* **A row in or out costs `O(n²)`**: `kernels.dyadic_add_rows` (the rotations of the face
  factor) and its inverse `kernels.dyadic_remove_row`. The
  last pivot is the residual sum of squares, so the objective needs no data. A row leaves only
  if `α² > √ε`; otherwise the factor is built again (soft) or the call refused (`remove_rows`).
* **Soft rows are a Newton loop around the engine** (`core/soft.py`). The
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

Keeping the face factor when a solve starts with the rows of the last one (not built; estimated
from the times of the parts, 2026-12-26): it would save 17 % (`n = 200`) to 24 % (`n = 400`) of a solve
that changes nothing, for a second state to keep in step with the factor, and nothing once a row
changes sides.

## The loop is compiled (2026-12-26)

`soft.minimize` is one compiled call, as `refinement.minimize_refined`, which it calls for each set
of rows. The method is that of the Python loop it replaced. Two things differ:

* The line search finds the breakpoints around the minimizer by bisection over them, with the
  derivative at one (a median of three) deciding on which side to go on. The Python loop sorted
  them. No memory is needed but the list, and the result is the same exact minimizer.
* `Solver` no longer factors the rows at setup, only to do it again if the first ranges change: the
  first solve does it.

13 104 solves of random problems (`n ≤ 12`, half in `float32`; cold, new `f`, new ranges, a given
start, few iterations) against the Python loop: in `float64` every status is the same and `x` agrees to
`4·10⁻⁹`; in `float32` three statuses differ, of fits that are too ill-conditioned for that precision
and that neither loop solved.

| µs, before → after | new `f` | new `lbC` |
|---|---|---|
| 10 × 50 | 249 → 67 | 229 → 70 |
| 50 × 1000, with 25 rows and a box | 716 → 358 | 1554 → 1241 |
| 50 × 100 000 | 23 300 → 11 500 | 117 000 → 105 000 |
| 200 × 5000 | 4310 → 3040 | 46 500 → 43 000 |

## Derivatives of soft fits (2026-12-28)

Near a solution the rows outside their range stay outside, so there the soft fit is the plain fit of these
rows to the bounds they violate, on the final face. The factor of that face gives its derivatives as for any
problem (`core/sensitivity.py`); new is only how a change of `lbC` and `ubC` reaches the targets, and that
`soft.minimize` returns the proximal weights of its last fit. With those of the setup, where no row is in
the fit yet, a factor that had to be built again was refused in 146 of 150 fits with `κ(C) = 10⁴`; with its
own weights in none, nor at `10⁶`.

1500 random fits (`n < 8`, a quarter each plain, with columns scaled by `10^±4`, with `κ(C) = 10⁴`, with fewer
rows than variables) against central differences: errors up to 5e-9, 6e-7 at `κ(C) = 10⁴`. Four with fewer
fitted rows than free variables and `κ(C) = 10⁴` are refused, as the ordinary fits of the same rows are.

## A limit on the force of a row: robust fits (2026-12-28)

With `wC` a row costs `½·dist²` up to the distance `wC` and goes on linearly beyond it: Huber's loss, on
targets and on ranges. Two ways were built and compared.

* **In the loop of `core/soft.py`** (taken). A third state joins *inside* and *fitted*: a row farther out
  than its limit is *pushed*. It leaves the factor, and its constant force `±wC·C_q` joins the linear term.
  The line search has two more breakpoints per row. The rest of the loop is as before. This is the Newton
  method of Madsen and Nielsen (BIT 30, 1990) with an exact line search and hard constraints; without them
  Chen and Pınar (BIT 38, 1998) prove that a version of it ends after finitely many steps for any data.
* **As one pass of the prediction** (`predict._minimize_pass` with `σ = 1` and the limit of penalized rows).
  It moves many rows per Newton solve and needs 3 to 5 instead of 10 to 12. But its matrix is
  `ρI + Σ C_q C_qᵀ`, and its gradient subtracts what the rows add, so the error grows as `κ(C)²`.

Error of `x` against a solve with the right rows in extended precision, relative, median and largest of 60
random fits (`n ≤ 8`, up to 59 rows, limits and ranges mixed):

| `κ(C)` | loop | one pass, started from the ordinary fit |
|---|---|---|
| 1 | 5e-16, 2e-15 | 2e-13, 8e-13 |
| 10² | 9e-15, 4e-13 | 3e-10, 5e-9 |
| 10⁴ | 1e-13, 7e-11 | 8e-7, 7e-5 |
| 10⁶ | 3e-12, 7e-9 | 9 of 60 did not end |
| 10⁸ | 2e-9, 1.5e-6 | 18 of 60 did not end |

`solve_ls` promises an accuracy that goes with `κ(C)`, so the pass is out, for plain soft fits as well.

750 random fits with rows, a box, ranges and mixed limits (150 for each `κ(C)` of the table): all `OPTIMAL` up
to `10⁶`; at `10⁸` 145, 3 `SUBOPTIMAL` and 2 that reach the iteration limit of the engine (plain bounded fits
with this `C` do so too, from some starts).

Cold solves, 15 % outliers, ms (2 cores, best of 5, median of 12 random fits; the QP of 4, for 200 and more
rows solved once):

| | robust | the same rows without a limit | QP with a variable per row |
|---|---|---|---|
| 5 × 40 | 0.10 | 0.08 | 0.8 |
| 10 × 200 | 0.21 | 0.13 | 16 |
| 30 × 300 | 0.54 | 0.28 | 49 |
| 30 × 300, bounds | 1.2 | 0.33 | 34 |
| 50 × 1000 | 2.5 | 1.3 | |
| 100 × 5000 | 27 | 13 | |

**Lowering the limits step by step** (not taken): start with limits so large that half of the rows stay fitted,
then halve. It avoids fits of very few rows on the way. Mean Newton solves on 300 fits: 15.3 instead of 17.7 at
`κ(C) = 1`, but 16.0 instead of 15.4 at `10²`, with a worst case of 404 instead of 66; larger fits in a box
took between 40 % less and 8 % more time. Not enough for a second state and 70 lines. The large counts come
from fits with fewer rows than unknowns under hard rows, which cost as much outside this loop.

**A ray that the rows stop.** With a nearly dependent `C` the engine can take the smallest direction for a ray
although the rows fitted have a little curvature along it. The loop searched along the ray, found the minimizer
at once, and asked again, up to 47 000 Newton solves (in 1.4.0; 1 of 1200 plain soft fits at
`κ(C) = 10⁶`, 4 at `10⁸`, 6 at `10¹⁰`). It now goes to the best point on the way to the engine's own last point first, which is feasible, and
then along the ray; if neither moves and no row changes, the factor is built anew, and after that the solve
ends as `NUMERICAL_ERROR`. Of these 11 fits 6 now end `OPTIMAL`, 2 `SUBOPTIMAL` (dual residuals of
3e-9) and 3, at `10¹⁰`, with that error, each within 205 Newton solves.

**Found by the check before 1.5.0.** Long-lived solvers under random changes of the data were compared with new
ones, about 38 000 sequences of up to 9 solves in double precision, with `wC` in most of them. 33 went wrong, none
with a wrong `OPTIMAL`. Three causes:

* Beyond the last breakpoint of a ray the slope is constant if every row outside pushes with its limit. The search
  compared two slopes there, and a rounding difference of 1e-16 made an unbounded problem look bounded at a
  distance of 1e17. The end of the line is now decided by the rows: a limit adds to the slope, no limit adds
  curvature.
* With one or two rows fitted the engine can come to no end (720 iterations where a new solver takes 10: the open
  weakness with rank-deficient fits in a box). Its last point is feasible, so the loop goes on from there, and
  ends only if no row changes.
* After an unbounded fit the next solve chose its first rows at the last point, far out on the ray. It now starts
  as at first.

In about 68 700 new sequences 2 are left, both on fits of very few rows, where the engine ends `SUBOPTIMAL` far out.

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
