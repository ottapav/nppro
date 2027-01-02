# How NPPro works

The method first, then how it is implemented. The problem and the interface are in the
[user guide](user-guide.md); what differs from the published algorithm is in
[paper-differences.md](paper-differences.md), and what the problem classes share, with measurements and
ideas, in [shared-core.md](shared-core.md).

- [The method](#the-method)
- [From start to result](#from-start-to-result)
- [One factor for every step](#one-factor-for-every-step)
- [One engine, one family of constraints](#one-engine-one-family-of-constraints)
- [Least squares, soft rows and penalties](#least-squares-soft-rows-and-penalties)
- [Static memory, compiled core](#static-memory-compiled-core)
- [Numerical safeguards](#numerical-safeguards)

## The method

NPPro is a primal active-set method. It keeps a feasible iterate `x` and a **working set**:
the constraints currently held at a bound. Fixing those constraints defines a **face** of
the feasible set. On it, the variables that are not at a bound are *free*, and the active
affine rows restrict how they can move. Each iteration does exactly one of three things.

1. **Newton step on the face.** The direction `d` minimizes the objective on the face
   from `x`, so it solves the equality-constrained QP of the face. The step follows the
   projected line search of the method: the piecewise linear path of the Newton direction,
   projected (in the Euclidean metric) onto every bound and row it meets, to its first local
   minimizer, so one solve can activate many constraints. On faces with many active rows
   (more than one per eight free variables), the step instead stops at the first constraint
   it would cross, the *breakpoint*; that constraint joins the working set, and the next
   direction is the Newton direction of the new face, the projection of the remaining step in
   the metric of `H`. A cold start with rows therefore first *predicts* the working set, with
   the rows as penalties, which the search passes as cheaply as bounds: 32 Newton solves
   instead of 339 for 186 active constraints
   ([the two searches side by side](projected-search.md)). Each penalty problem is solved
   before the multipliers and penalties change. It is piecewise quadratic, so it is solved
   exactly when a full Newton step crosses no breakpoint and leaves no bound to release.
2. **Proportioning release.** The face solve also gives the multipliers `λ`. Two residuals
   compare progress on the face with progress from leaving it:
   - the *free residual* `φ`, the gradient left on the free variables;
   - the *chopped residual* `β`, the multipliers with the wrong sign, which mark the
     constraints that block descent.

   When `β` dominates (`Γ‖φ‖ < ‖β‖`, tested separately for variables and rows), the
   constraints with wrong-sign multipliers are released together, not one at a time. This
   is what lets the method change many constraints per iteration where a classical active-set
   method changes one. After `n + m` such releases in a row the face is minimized first, so the
   method cannot go round the same faces for ever.
3. **Exit.** When both `φ` and `β` are below tolerance, the point is a KKT point. Before
   returning `OPTIMAL`, the solver recomputes the gradient and the row activities exactly
   and checks stationarity, the duality gap and the constraint violation.

The same loop solves every problem class:

- **Positive definite QP:** one run of the loop.
- **LP:** the prediction treats it as a QP with `H = 0` and a small proximal term, so an LP
  changes as many constraints per Newton solve as a QP does. It mostly ends at the solution. The
  same loop then finishes without the term, in the identity metric: the direction is projected
  steepest descent and there is no step cap. Constraints join and leave as in a QP.
- **Feasible start:** `x` stays feasible and the objective never rises. The prediction may break rows
  on its way, so it only proposes a point: that replaces `x` if it is feasible and better. A solve
  that is stopped returns the best feasible point it has. This holds for penalties and for every kind of
  fit too ([what it took](decisions/M14-stopped-solves.md)).
- **Infeasible start:** the prediction above also gives a feasible point. If it fails, a Phase I
  LP finds one. It runs on the same workspace, with one extra variable `κ` that
  measures the violation.
- **Semidefinite QP:** a proximal loop solves a sequence of strictly convex problems
  `½xᵀ(H + ρI)x + (f − ρx_k)ᵀx`. Each pass is a warm start; the factor is kept as long as
  the weight `ρ` is, and `ρ` shrinks while the passes converge slowly. A nearly singular
  positive definite `H` is solved directly, with the loop as the fallback.

**Degeneracy.** A degenerate vertex can make the iterates cycle through working sets
without progress. At the first step that does not lower the objective, the constraints tied
at the point get distinct *virtual* slacks (Wolfe's perturbation, the lexicographic rule in
effect): they block in that order while the real point and bounds stay put, so every step of
the local problem makes progress and no working set repeats. Nothing has to be restored. A
detector of exact repetition remains as a safety net against rounding and ends a true cycle
with `NUMERICAL_ERROR` rather than running to the iteration limit.

**Certified failures.** `INFEASIBLE` is returned only with a Farkas vector and `UNBOUNDED`
only with a recession ray. Both come from work the solver has already done, such as the
start pass over `A`, the Phase I multipliers and the step that found no breakpoint, and
both pass an independent check. A ray proves nothing if there is no feasible point, and far
along it rounding hides the violation of a row. So `UNBOUNDED` also needs a point known to be
feasible whatever rounding hides; if none is known, Phase I looks for one from the origin.
Rows whose bounds force their variables (implicit equalities)
are detected in the same start pass and held fixed.

## From start to result

```
presolve()   once, optional   structure of A             → PresolvedProblem
Solver(...)  setup            workspace, scaled data, data map
solve()      every call       map data → start pass (certificates, forcing rows)
                              → prediction of the working set (rows; cold or infeasible start)
                              → Phase I if x is still infeasible
                              → a feasible start stays unless the new x is feasible and better
                              → proximal loop of engine.iterate
                              → exact verification, refinement → map back
```

**Presolve.** `nppro.presolve()` is an explicit, separate step. It analyses the structure of `A` once:
empty and singleton rows, row normalization, parallel rows with merged bounds, and early
infeasibility. The `PresolvedProblem` can be saved and shipped. The solver applies only an
O(n + m), allocation-free data map at each solve, and returns `x`, multipliers and
certificates in the original variables.

## One factor for every step

Every operation of the method is served by a single factorization of the face. With `F`
the free variables, `H̄ = H[F,F] + ρI` and `Ā` the active rows restricted to `F`:

```
W  = [ U | X ]    UᵀDU  = H̄          (dyadic factor of the face Hessian)
                  UᵀD X = Āᵀ         (the active rows in the metric of H̄)
U_S, D_S          U_SᵀD_SU_S = XᵀDX = Ā H̄⁻¹ Āᵀ   (Schur complement of the rows)
```

The factors are *dyadic* (square-root free): `U` is unit upper triangular and the weights
`D` are kept on its diagonal, so they cost no extra memory. A matrix is the dyadic sum
`Σ dᵢ uᵢᵀuᵢ` of the rows of its factor, and every update is a sequence of dyadic rotations
(V. Peterka's dyadic reduction, the paper's appendix A) that keeps that sum. The rotations
need no square roots and are at least as accurate as Givens rotations on a Cholesky factor:
on face factors kept through long random update sequences, they give the same or smaller
reconstruction and solve errors, from well-conditioned to `cond = 1e14` matrices, and up to
half the error in float32 (`experiments/dyadic`).

`U` and `X` share rows, so every row operation on the Hessian factor carries the row factor
along. One solve with `W` and the Schur factor gives the Newton direction `d`, the
multipliers `λ` and `(Hd)_F`. The gradient is therefore updated without a product with `H`,
and the multipliers need no separate least-squares problem. Working-set changes are rank-one
updates:

| Event | Operation | Cost |
|---|---|---|
| a variable hits a bound | delete a column of `U`, dyadic rotations over `[U \| X]`, downdate the Schur factor | O(n_F² + n_F k + k²) |
| a variable is released | append a row and column to `U` and a row to `X`, update the Schur factor | O(n_F² + n_F k + k²) |
| a row becomes active | border `X` and the Schur factor; the pivot decides linear dependence | O(n_F² + n_F k + k²) |
| a row is released | delete a column of `X` and of the Schur factor, dyadic rotations on it | O(n_F k + k²) |
| many changes, or a breakdown | rebuild in place: `UᵀDU`, then the rows in blocks | O(n_F³/3 + n_F² k + n_F k²) |

The downdate of the Schur factor computes its new weights as ratios of sums of positive
terms, so rounding cannot make a weight negative. In the identity metric (LP, Phase I) `U`
and `D` are the identity and are not stored. The same code then maintains the Gram factor of
the active rows.

**Linearly dependent rows.** The factor keeps no orthogonal basis of the rows. A projection on them is
repeated until only rounding is left, and that also tells which rows are independent. A row that is
rounding after it, or nearer to the others than half of the digits (`√eps` of its length), stays active but
outside the factor. Rows enter the factor in one canonical order: rows already in the factor keep their
place, and new rows are chosen rank-revealing, largest relative pivot first. An updated factor and a rebuilt
one therefore choose the same rows. The repetition is also a check: each one takes away the error of the
one before, and if it does not, the factor is built again.

## One engine, one family of constraints

A single compiled routine, `engine.iterate`, runs the QP, the LP, Phase I and every proximal
pass. The only difference between them is the metric, `H + ρI` or the identity, and the
step cap follows from it. There are no mode flags or strategy classes.

Variables and affine rows share one index `k` (`k < n'` is a variable, `k = n' + j` is row
`j`). Each constraint has a value `[x | Ax]`, two bounds, a rate of change `[d | Ad]`, a
multiplier and an `int8` working-set code. One ratio test (Harris-relaxed for rows, exact
for the box), one activation, one release and one virtual perturbation serve both families.

## Least squares, soft rows and penalties

Every problem goes through one engine and one set of kernels (which parts each problem uses:
[shared-core.md](shared-core.md)):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_architecture.svg" alt="Architecture of NPPro. solve_svm calls solve_ls; solve_ls, solve_qp and solve_lp build a Problem for Solver. The rows of least squares are held in a row factor: all rows at setup, rows added or removed by the caller, or the soft rows outside their range, chosen by a Newton loop around the engine. The engine reads H (dense, sparse or the row factor) and A (dense or sparse) through two interfaces, and works on the face factor. The row factor and the face factor use the same dyadic kernels." width="640">
</picture>

- **Least squares** keeps a factor of the rows of `C`, which is the `H` that the engine reads. The
  accuracy is about `κ(C)·ε`, where the form `H = CᵀC` loses `κ(C)²`
  ([decision record](decisions/M13-least-squares.md)). A fit with an ill-conditioned or rank
  deficient `C` starts in the proximal loop and ends without its weight
  ([decision record](decisions/M14-ill-conditioned-fits.md)). Rows are rotated into that factor and out of
  it, for recursive and for soft least squares ([decision record](decisions/M13-ls-family.md)). In a
  robust fit a row whose force has reached its limit leaves the factor and pushes through `f`.
- **Exact penalties** split the cost of a bound into sides on which it is linear. The engine
  solves an ordinary problem on the current sides, and all sides that turn out wrong change
  at once ([decision record](decisions/M14-penalties.md)).
- **Derivatives** are one more solve with the face factor of the solution.

## Static memory, compiled core

- **One workspace.** All arrays are views of three buffers (float, int32, int8) allocated
  once by `Solver`. Their size is known before setup: for n = m = 1000 the workspace is
  33 MB in float64 (17 MB in float32), and `Solver.estimate_footprint`, which also counts the
  scaled copy of `H`, the outputs and the scratch of the set-up, gives 47 MB (26 MB). `solve()` allocates
  no arrays inside the engine: the C library calls no function that allocates, and a test
  checks it.
- **C++ core, thin Python shell.** The complete solver is C++17, the same for Python and C. Python checks the
  data, hands them over and shows the result, so there is no per-iteration Python overhead. The
  modules of `nppro.core` are the reference of the C++ code: the same functions in Python, one
  file for one, with the same results to the last bit ([more](cpp-port.md)).
- **Warm start.** `update()` overwrites `f`, the bounds or a least-squares target in place and
  keeps the final face factor. Rows added to or removed from a least-squares problem, and
  low-rank changes of `H`, update their factor in `O(n²)` each; new matrices `H` and `A` keep the
  start and rebuild it. The next solve moves the factor to the new working set
  with a few updates instead of a factorization, which is the typical MPC step.

## Numerical safeguards

- **Exact scaling.** Ruiz equilibration of the KKT matrix uses powers of two, so scaling and
  unscaling introduce no rounding. Results and tolerances refer to the unscaled problem.
- **Verified exit.** At the end the active rows are restored onto their bounds. Between nearly dependent rows
  that step can be long, so it is a step like any other: it ends where another constraint is met, and if the
  objective fell on the way, the solve goes on from there. Then the violation of
  the bounds, the stationarity and the duality gap are measured on the problem as it was given,
  with sums of twice the precision. This measurement alone decides the status. A point that misses
  a tolerance is solved on from, with its working set and without a new prediction, as long as that at least
  halves the miss.
  One that cannot reach the tolerance is reported as `SUBOPTIMAL`, with every term that misses.
- **No exceptions on numerical trouble.** A breakdown restarts the solve from the last
  iterate with a larger proximal weight (at most twice), and from the origin if it had started from
  a prediction; the better of the two points is kept. If that fails, the solver returns
  `NUMERICAL_ERROR` with the last good iterate. Invalid input raises `ValueError`.
