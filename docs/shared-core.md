# One core, many problems

NPPro has no separate solvers for QPs, LPs, least squares, support vector machines or penalties. All of
them are the same question to one engine: *which constraints are active, and what is the minimizer on that
face?* This page shows what the problems share, what each of them gains from it, and what the shared parts
could still do. How the parts work is in [how-it-works.md](how-it-works.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_shared_core-dark.svg">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_shared_core.svg" alt="Problems of NPPro against the building blocks of its core. Every solve runs the dyadic rotations, the face factor, the engine and the checked exit. Prediction, projected path, proximal passes, the row factor and loops of warm runs serve several problems each. Of the code that an LP runs, a QP runs 96 percent too; least squares 78, soft fits 73, penalties 93 percent. Within reach: soft fits in one pass, Huber fits, derivatives of soft fits, mixed-integer QPs." width="640">
</picture>

- [How each problem reaches the engine](#how-each-problem-reaches-the-engine)
- [What is shared](#what-is-shared)
- [How much is shared](#how-much-is-shared)
- [What it has brought](#what-it-has-brought)
- [Within reach](#within-reach)
- [Tried and left](#tried-and-left)

## How each problem reaches the engine

The engine sees a metric `H`, a linear term, bounds and rows. A problem class is a choice of these, and at
most a short loop around the engine.

| Problem | What the engine is given | Around it |
|---|---|---|
| QP | `H` and `f` as they are | – |
| QP, semidefinite `H` | `H + ρI`, a linear term that follows `x` | proximal passes, `core/prox.py` |
| LP | the identity as metric | – |
| No feasible start (Phase I) | an LP in the same memory, with one more variable | – |
| Least squares | the row factor `UᵀDU` of `C`, read in place of `H` | – |
| Rows added and removed | the same factor, with rows rotated in or out | – |
| Nonlinear least squares | the fit `½‖Jp + r‖²` of a step `p`; the trust region is a box, so it is bounds | Gauss–Newton loop above the core, `nppro/nonlinear/nls.py` |
| Soft fit, squared-hinge SVM | the row factor of the rows outside their range | Newton loop, `core/soft.py` |
| Penalties: `wx`, `wA`, hinge SVM, least absolute deviations | a QP or LP whose crossed bounds became a force `±w·a` in `f` | loop over the sides, `core/penalty.py` |
| Derivatives | the face of the solution | one solve, `core/sensitivity.py` |

## What is shared

**One rotation.** Every factor is a dyadic sum of rows, and every change of one is a row or a column that
enters or leaves. The kernels for that (`core/kernels.py`) do not know which problem they serve:

| Kernel | A QP or an LP uses it when | A fit uses it when |
|---|---|---|
| `dyadic_add_rows`, `dyadic_add_row` | a variable is released; a row enters the prediction; `update_hessian` adds a term | `C` is factored; `add_rows`; a soft row leaves its range; a face is factored |
| `dyadic_remove_row` | a variable meets a bound (Schur factor, projected path); a row leaves the prediction | `remove_rows`; a soft row returns into its range |
| `dyadic_delete` | a variable meets a bound; a row is released | the same |

**One factor for the face.** `[U | X]` and the Schur factor give the Newton direction, the multipliers, the
step that puts a point back on its active rows, the test whether a row is dependent, and at the end the
derivatives. A problem that reaches the engine gets all of these.

**`H` and `A` are interfaces.** The engine reads `H` through `core/metric.py` (dense, sparse, or the row
factor of a fit) and `A` through `core/data.py` (dense or sparse). It is written once for the six
combinations. Least squares keeps the accuracy `κ(C)·ε` in this way, together with constraints, warm starts
and certificates: what it has of its own is mostly how it reads `H`.

**An LP is a QP without curvature.** Phase I is an LP, so every QP already contains the LP solver. The
other way round, the prediction made for QPs with many rows solves LPs too, with a small proximal term.

**One cost for every row.** The prediction sees each row as a spring: no force inside its range, outside a
force `σ·distance` of at most `w`. (For a hard row the range also shifts by the multiplier found so far.) Two
numbers, stiffness and limit, give the rows of all problems:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_row_costs-dark.svg">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_row_costs.svg" alt="Four costs of a row by its distance to its range. Stiffness that grows pass by pass gives a hard row, or with a limited force a penalized row. Stiffness 1 gives the soft row of a fit, or with a limited force the Huber cost, which is not offered yet." width="640">
</picture>

The sum of such costs is convex and piecewise quadratic, and the exact line search walks over its
breakpoints at `O(n + m)` each. That is why one Newton solve can move many rows, whatever they cost.

**Warm runs instead of new algorithms.** Proximal passes, soft rows, penalties and the refinement at the
end are sequences of ordinary solves. Each starts from the point and the working set of the last one, in the
same memory, and keeps the factor as long as `H` stays.

**One exit.** Residuals in the units of the problem, refinement, certificates of infeasibility and the
limits on time and solves belong to the engine run, so every problem class has them.

## How much is shared

Measured on 300 random problems of each class (100 nonlinear ones): the statements of `core` that a class runs, and how many
of them a QP runs too. (Derivatives without the solve before them.)

<!-- shares:start -->
| Problem | Statements it runs | A QP runs them too | Where the others are |
|---|---|---|---|
| QP | 2982 | 100% | – |
| QP, semidefinite H | 3184 | 93% | `prox` 121, `cycle` 33, `certificate` 20 |
| LP | 2401 | 96% | `certificate` 41, `predict` 39, `engine` 4 |
| Least squares | 3483 | 78% | `metric` 229, `prox` 170, `kernels` 79 |
| Rows added and removed | 2752 | 86% | `metric` 207, `kernels` 78, `rows` 63 |
| Nonlinear least squares | 2998 | 85% | `metric` 216, `kernels` 78, `rows` 51 |
| Soft fit, squared-hinge SVM | 3681 | 73% | `soft` 260, `metric` 242, `prox` 168 |
| Penalties, hinge SVM | 3114 | 93% | `penalty` 167, `predict` 46, `engine` 3 |
| Derivatives | 262 | 62% | `sensitivity` 100 |

1784 statements run in every one of these solves (all rows but the last).
<!-- shares:end -->

Statements are not time. Half of the QPs start without a prediction and may need Phase I, which is an LP;
against QPs without it, an LP shares 90 %. `python tools/shared_core.py --update` measures again and redraws
the figures.

## What it has brought

Parts built for one problem that then served another, with the measurements of the decision records:

| Built for | Then used for | Gain |
|---|---|---|
| Prediction of the working set, for QPs with many rows | LPs | 200 variables, 600 rows: 575 → 16 ms ([record](decisions/M14-block-changes.md)) |
| Row factor of a tall fit | recursive fits | new row and solve, `n = 200`: 0.73 ms, a new `solve_ls` 76 ms ([record](decisions/M13-ls-family.md)) |
| the same | soft fits, squared-hinge SVM | 5000 × 50: 20 ms, the dual QP 33 s |
| Constrained fits with warm starts | nonlinear least squares | with `κ(J) = 7·10⁷` a residual of 2e-15, where steps on `JᵀJ` end at 3e-8 (measured on a prototype); a step tried again only moves bounds ([user guide](user-guide.md)) |
| Exact penalties, for soft constraints | hinge SVM, least absolute deviations, lasso | no new solver ([record](decisions/M14-penalties.md)) |
| Four rows per pass, for the setup of fits | `add_rows`, soft rows, the face of a fit | 64 rows at once: 2.1 times faster ([record](decisions/M14-rows-at-once.md)) |
| Proximal passes, for semidefinite QPs | ill-conditioned and rank-deficient fits | digits as from a backward stable method up to `κ(C)` of about `10¹³` (`10¹⁰` with several active rows); before, `x` could be wrong from `10⁸` ([record](decisions/M14-ill-conditioned-fits.md)) |
| Face factor | derivatives | two passes over it, `O(n_F²)` |

The other side of it: a change of a kernel or of the engine changes every problem. The recorded solves
(`tests/golden`) and the test sets show where.

## Within reach

The numbers are those of the figure. Ideas 1 to 3 were tried on 2026-12-27 with the functions of the core
as they are (1 and 2 with the corrected search, see
[the record on penalties](decisions/M14-penalties.md)); nothing of it is in the package. Counts are medians
of 12 random problems per size, 5 × 40 to 50 × 1000. The times of a pass are without the checks at the end.

| | Idea | What is reused | What was seen | What is missing |
|---|---|---|---|---|
| 1 | **Soft fits in one pass.** A pass of the prediction with `σ = 1` is the soft fit itself | `predict._minimize_pass` | 3 to 4 Newton solves instead of 10 to 24, the same `x` to 1e-14; 30 × 300 in a box: 0.33 ms instead of 0.69; 50 × 1000: no gain | hard rows (`σ` grows) and soft ones (`σ = 1`) in the same pass; accuracy for ill-conditioned `C`. It could replace the loop of `core/soft.py` and its own line search |
| 2 | **Huber fits.** The same pass with the force limited to `w` | the limit that penalized rows use | 4 to 8 Newton solves, stationary to 1e-12; 30 × 300 in a box: 0.5 ms, as a QP with a variable per row 25 ms | an argument of `solve_ls`, the measures and the multipliers |
| 3 | **Derivatives of soft fits.** The rows outside their range are a plain fit on the final face | `core/sensitivity.py` | 200 random fits against finite differences: error below 5e-10 | the interface: `Solver.gradient` refuses soft rows today |
| 4 | **Mixed-integer QPs.** A branch moves one bound; the factor can be saved and restored | everything but the row factor | the prototype (`nppro.discrete`) takes 3.5 to 4.1 times the iterations per node of BnB-DAQP: no advantage yet | see [MASTER_PLAN.md](../MASTER_PLAN.md) |

Ideas 1 and 2 together would do more than add a class. Hard, soft, penalized and Huber rows would be four
settings of one row, free to stand in the same problem. Today penalties and soft rows exclude each other. And
`solve_nls` would get robust losses with it, because its steps are fits.

## Tried and left

Sharing is not a goal in itself. These looked natural and were measured or estimated:

| Idea | Why not |
|---|---|
| Rows that enter and leave in one pass | 3 to 8 % of a predicted solve, next to nothing in the engine, for a second code path. It stays the candidate for nearly dependent rows ([ROADMAP.md](../ROADMAP.md) §8) |
| The matrix of the prediction kept beside its factor | slower: a changed row costs more there than in the factor |
| The right-hand side carried in the face factor, as the row factor carries its target | 4 % of the engine, for a second state to keep in step |
| Soft rows inside the projected path of the engine | needs downdates of the whole face factor, its weakest operation ([record](decisions/M13-ls-family.md)) |
| Householder reflectors for many rows, rotations for single ones | equally fast, two methods instead of one ([record](decisions/M14-rows-at-once.md)) |
