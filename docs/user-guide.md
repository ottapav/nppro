# NPPro user guide

```
minimize    ½ xᵀ H x + fᵀ x
subject to  lb  ≤ x  ≤ ub
            lbA ≤ A x ≤ ubA
```

`H` is symmetric positive semidefinite (or absent: an LP). Bounds may be `±inf`; an equality
is `lbA[i] == ubA[i]`. Nonconvex `H` raises `ValueError`.

**Contents:** [Entry points](#entry-points) · [Installation](#installation) ·
[Statuses](#what-a-status-guarantees) · [Degenerate problems](#degenerate-problems) ·
[Diagnostics](#diagnostics) · [Options](#options) ·
[Warm start](#repeated-solves-warm-start-update) · [Least squares](#least-squares) ·
[Nonlinear least squares](#nonlinear-least-squares) ·
[Exact penalties](#bounds-that-may-be-violated-exact-penalties) ·
[Derivatives](#derivatives-of-the-solution) · [Results](#result-lifetime) · [Memory](#memory) ·
[float32](#float32) · [Time limits](#time-limits-and-ctrl-c) · [Threads](#threads) ·
[Presolve](#presolve) · [Sparse data](#sparse-data) · [Empty problems](#empty-problems) ·
[Public API](#public-api)

In the examples `H`, `f`, `A`, `C`, `d` and so on are your data, and `import numpy as np` and
`from nppro import …` are left out.

## Entry points

| | |
|---|---|
| `solve_qp(H, f, A=…, lb=…, ub=…, lbA=…, ubA=…, options=…, presolve=…)` | one-shot QP |
| `solve_lp(f, …)` | one-shot LP |
| `solve_ls(C, d, …, presolve=…)` | one-shot least squares `½‖Cx − d‖²`, accurate to `κ(C)` (not `κ(C)²`); `lbC=…, ubC=…` instead of `d` for soft rows, `wC=…` for a robust fit |
| `solve_svm(X, y, rho, …)` | linear support vector machine: squared hinge loss, on soft `solve_ls`; `loss="hinge"` for the standard hinge, on penalized rows |
| `solve_nls(residual, x0, jacobian, …)` | [nonlinear least squares](#nonlinear-least-squares) under the same constraints, a local minimum; `wr=…` for a robust fit |
| `Problem(H, f, A, lb, ub, lbA, ubA, dtype=…)` | validated, immutable problem data; `C=…, d=…` (or `lbC=…, ubC=…`, and `wC=…`) instead of `H` for least squares `+ fᵀx` |
| `Solver(problem, options)` | static workspace for repeated solves |
| `presolve(problem)` | structure of `A` analysed once (`Solver(presolved)`) |
| `kkt_residuals`, `certificate_residuals` | independent checks of a result (the residuals in extended precision, with no code of the solver) |

## Installation

`pip install nppro` brings a compiled package for Linux with glibc (x86-64 and ARM), macOS (Apple silicon)
and Windows (x86-64), for Python 3.12 and later. On x86-64 it uses AVX2 where the processor has it; the
results are the same. Elsewhere pip compiles the source package, in a few minutes, with g++ or
clang. On Windows that is the clang of Visual Studio, with `CMAKE_GENERATOR_TOOLSET=ClangCL` in the
environment.

Nothing is compiled when you solve. Up to version 1.5.0 the first solve compiled the core;
`nppro.compile()`, which did so ahead of it, does nothing now and will be removed in 3.0.0.

## What a status guarantees

| `Status` | Meaning |
|---|---|
| `OPTIMAL` | A KKT point whose residuals, **measured on the problem as you gave it (unscaled)**, are within `Options.tol_primal` (bound violation, relative to `max(1, |bound|)`), `tol_dual` and `tol_rel` (stationarity and duality gap). `Result.ok` is true. |
| `SUBOPTIMAL` | The solver stopped at a KKT point of its working set, but the violation of a bound, the stationarity or the duality gap misses its tolerance, and solving on from the point does not help any more. Usually the tolerance is below what the rounding errors of *this* problem allow: an ill-scaled `H` of norm 1e14, solutions of 1e6 and more against `1e-9`, rows that nearly depend on each other. `x`, `lam_*` and the residuals are delivered; `message` names every term that misses and says by how much. If that is a large violation of a bound, the problem may have no feasible point, and rounding prevented the proof. Not `ok`. |
| `INFEASIBLE` | No point satisfies the constraints. `Result.certificate` is a Farkas vector that `certificate_residuals(problem, result).is_valid()` checks. Inconsistent bounds (`lb > ub`) are reported without a certificate. |
| `UNBOUNDED` | The objective decreases without limit along a ray (`Result.certificate`). `Result.x` satisfies the rows, but for rounding. Never for a strictly convex QP. |
| `MAX_ITER` | `Options.max_iter` was reached; `x` is the last feasible iterate, and no worse than a feasible start. If no feasible point was found before the limit, `x` violates constraints: `message` says so, `primal_residual` by how much. |
| `TIME_LIMIT` | `Options.time_limit` was reached; `x` as for `MAX_ITER`. |
| `INTERRUPTED` | Ctrl-C during the solve (see below); `x` as for `MAX_ITER`. |
| `NUMERICAL_ERROR` | The factorization broke down, a final check failed, or the run **cycled** (the working set and the iterate repeated exactly: `message` says "cycling"; rare since degenerate points are resolved exactly, see below). The solver has already restarted from the last iterate with a larger proximal weight (up to twice), and from the origin if it had started from a prediction. `x` is the last good iterate, and feasible if a feasible point was known. |

Solver code never raises on numerical trouble; invalid input raises `ValueError`.

## Degenerate problems

At a degenerate point many constraints pass through the iterate and steps of length zero are
common (near-LPs, problems with redundant rows). From the first step that does not lower the
objective, the solver gives the constraints tied at the point distinct *virtual* slacks
(Wolfe's perturbation, the lexicographic rule in effect): they take part in the ratio test in
that order while the point stays put, and every step makes progress on the local problem, so a
working set cannot repeat. Nothing has to be restored afterwards, and the path through such a
point is deterministic. A detector of exact repetition remains as a safety net (`NUMERICAL_ERROR`
with "cycling"). `Result.events` counts the degenerate points met and the zero-length steps.

## Diagnostics

| `Result` field | Meaning |
|---|---|
| `iterations` | Newton solves of the main run, summed over its proximal passes |
| `outer_iterations` | proximal passes: 1 when `H` is solved directly, and for an LP |
| `phase1_iterations` | iterations of the Phase I run that found a feasible start |
| `restarts`, `restart_iterations` | restarts after a numerical failure, and the iterations they discarded |
| `updates`, `refactorizations` | factor updates and rebuilds from scratch of the active-set iterations, over every run of the solve (not those of the prediction, see `events`) |
| `primal_residual`, `dual_residual`, `duality_gap` | at `x`, unscaled, as benchmarks measure them |
| `working_set` | final codes: 0 free, -1 lower, +1 upper, 2 equality, 3 dependent row |
| `events` (a dict; `stats` has the same numbers as an array) | `releases` (iterations that released constraints), `zero_steps`, `degenerate_points`, `virtual_steps` (zero-length steps blocked by a virtual slack), `prediction_solves` (Newton solves before the first iteration, `Options.predict`), `newton_solves` (all of them: what `Options.max_iter` limits), `factorizations` (factors built from the data, those of the prediction included) |

The work of a solve is `events["newton_solves"]` and `events["factorizations"]`; on dense problems one factorization
costs as much as many Newton solves. The counters only describe the path; the solver
reads none of them but that one, for the limit.

## The log of a solve

`Result.log` says how a result was reached: one line for each stage that ran and for each rescue it needed, in the
order in which they ended. `Result.explain()` prints it as a table, and C has `nppro_log()`. The same two-variable
problem, solved cold and then warm with a new `f`:

```python
import numpy as np
import nppro

solver = nppro.Solver(nppro.Problem(np.eye(2), [-2.0, -2.0], [[1.0, 1.0]], ubA=[1.0]))
print(solver.solve().explain())
solver.update(f=[-2.0, 1.0])
print(solver.solve().explain())
```

```text
stage           outcome          times  solves factors  residuals
start           rows hold                    0       0  violation 0.0e+00
predict         point proposed               3       4  violation 0.0e+00
run             OPTIMAL              1       1       0  violation 0.0e+00
check           OPTIMAL                      0       0  1.1e-16 / 2.2e-16 / 1.1e-16

stage           outcome          times  solves factors  residuals
start           rows hold                    0       0  violation 0.0e+00
run             OPTIMAL              1       3       0  violation 0.0e+00
check           OPTIMAL                      0       0  0.0e+00 / 0.0e+00 / 0.0e+00
```

Cold, the prediction proposed a working set in 3 Newton solves and the active-set loop confirmed it with one. Warm,
there is a point and its working set, so there is nothing to predict: the loop starts at once.

The stages:

| `stage` | What ran | `residuals` |
|---|---|---|
| `start` | the point and its working set; `rows violated` means a feasible point has to be found | largest violation of a row |
| `predict` | the passes of the [prediction](#the-prediction-predict) | the same, at the proposed point |
| `phase1` | the Phase I run that finds a feasible point | the violation that is left |
| `run` | the active-set loop; `times` is its proximal passes | violation of a row |
| `check` | the residuals in the units of the problem: they alone decide the status | primal, dual, gap |

Violations of the first four are relative to the bound, in the scaled problem the core works on.

The rescues: `restart` (after a numerical error), `refine` (solve on with tighter tolerances), `undo` (a refinement
failed), `restore` (active rows put back onto their bounds), `rebuild` (a factor built anew from the data),
`drop_prediction`, `pull_back`, `keep_better`, `ray_check` and `reweight`
(`nppro.core.journal` says what each does). A rescue that repeats is one line, and `times` counts it.

`newton_solves` and `factorizations` of the lines add up to those of `events`. A log holds 24 lines; a longer one,
as a penalized problem may have, keeps its last line up to date, and `Result.log_omitted` counts the lines left out.

## Options

`tol_primal`, `tol_dual`, `tol_rel` (default `1e-9` for float64, `1e-4` for float32;
`tol_rel` defaults to `tol_dual`), `max_iter` (limit on the Newton solves of the whole solve,
`Result.events["newton_solves"]` is the number used), `time_limit`, `scaling` (Ruiz scaling by powers of
two, exact; default on), `predict` (find the working set of a problem with rows by a few Newton
solves before the first iteration; default on, see [below](#the-prediction-predict)), `verbose`. All are validated in `Options`.

`prox_rho`, `gamma_x`, `gamma_y` and `refactor_every` have no effect since 2.2.0: no other value was better
than the defaults ([measurements](decisions/M14-status-and-settings.md)), which are fixed constants now. They are
accepted with a `DeprecationWarning` until 3.0.0. An `H` with an eigenvalue below `-1e-4` times its largest entry
(float32: `-1e-2`) is refused, whatever `prox_rho` says.

### The prediction (`predict`)

With many active rows, the active-set method alone needs a Newton solve or more per row. The
prediction finds most of the working set in a few solves, by treating the rows as penalties
([how](projected-search.md)).

- **It runs** if there are rows and the start is cold, or the start violates a row.
- **It is skipped** with bounds only, and for a feasible warm start with multipliers (the usual MPC step).
- **It only proposes.** From a feasible start, its point replaces `x` only if it is feasible and has a
  lower objective. So `x` stays feasible and the objective never rises. The active-set iterations
  decide the result.
- **Turn it off** with `Options(predict=False)` (C: `no_prediction = 1`) to save its memory in C, to run
  the active-set method alone for a comparison, or if a problem is faster without it. The solution has
  the same objective; with several optimal points, `x` may differ.

All tolerances are checked at the end, on the unscaled problem. If one is missed, the solver continues
from the current point, with tighter internal tolerances where stationarity or gap missed theirs, as
long as each time at least halves the miss. Then it reports `SUBOPTIMAL`.

## Repeated solves, warm start, `update`

```python
solver = Solver(Problem(H, f, A=A, lbA=lbA, ubA=ubA))
r = solver.solve()
r = solver.update(f=new_f, lbA=new_lbA).solve()      # new data, warm start from r
r = solver.solve(x0)                                  # explicit start (clipped into the box)
r = solver.update(H=new_H, A=new_A).solve()           # new matrices, same sizes (SQP)
r = solver.update_hessian([y, H @ s], [1 / (y @ s), -1 / (s @ H @ s)]).solve()  # BFGS
```

`update` changes `f`, `lb`, `ub`, `lbA`, `ubA` and, for least squares, the target `d` or the
ranges `lbC`, `ubC` (for `C` and its rows see [Least squares](#least-squares)). A solve starts
from the previous solution and working set; an infeasible start triggers a prediction of the
working set, or Phase I if that fails. No solve allocates memory (checked by the test suite), and
new vectors do not either.

New `H` and `A` keep the start and the scaling, and the factor is built again. If `H` changes by
a few terms `g·vvᵀ`, `update_hessian` changes the factor too, `O(n²)` per term. Measured for 200
variables, 300 rows and two terms per step: 1.5 ms for update and solve, 3.0 ms with
`update(H=…)`, 12 ms with a new solver.

## Least squares

Five problems share one interface, and all of them take the hard constraints of a QP
(`lb ≤ x ≤ ub`, `lbA ≤ A x ≤ ubA`):

| | |
|---|---|
| Targets | `solve_ls(C, d)`: `½‖Cx − d‖²` |
| Soft ranges | `solve_ls(C, lbC=l, ubC=u)`: `½ Σ dist(C_i x, [l_i, u_i])²`; a row costs only outside its range, `l_i = u_i` is a target |
| Data with outliers | `solve_ls(C, d, wC=w)`: a row costs `½·dist²` up to the distance `w` and `w·dist − ½w²` beyond it, the loss of Huber |
| Rows arriving over time | `solver.add_rows(C, d, forget=1.0)`, `solver.remove_rows(C, d)`: recursive least squares |
| Classification | `solve_svm(X, y, rho)`, squared hinge loss: soft rows `y_i X_i w ≥ 1` and the ridge term `½‖ρ∘w‖²` |

```python
# a target next to a soft limit and a hard one
solve_ls(np.vstack([C, G]), lbC=np.r_[d, np.full(k, -np.inf)], ubC=np.r_[d, g], lb=0.0)

# no measurement pulls with more than 1.5 times the noise
solve_ls(C, d, wC=1.5 * sigma, lb=0.0)

solver = Solver(Problem(None, np.zeros(n), C=C0, d=d0, lb=0.0))
for c, y in stream:
    x = solver.add_rows(c, y, forget=0.99).solve().x
```

* The weight `g` of a row is `√g` times the row and its target or range (and its `wC`).
* `wC` is the largest force of a row, a number or one per row; `inf` (the default) is no limit, and 0
  leaves the row out. It goes with targets and with ranges. A smaller limit makes the fit more robust, a
  very small one gives least absolute deviations; about 1.5 times the noise of `d` is a common choice.
  A fit with `wC` is a soft one: a solver holds the target `d` as `lbC = ubC = d`, for `update` too.
* `solver.update(C=…, d=…)` replaces the whole fit and starts from the last solution and working
  set: the step of a Gauss-Newton method ([`solve_nls`](#nonlinear-least-squares) does the rest),
  with the Jacobian as `C`, minus the residual as `d` and the trust region in `lb` and `ub`. A step tried again in a smaller region is `update(lb=…, ub=…)`,
  without a new factorization of `C`. The number of rows may change if `d` comes with it.
* A new row costs `O(n²)`, independent of the rows before it, and rows are not stored. To
  start without data give no rows, `C=np.zeros((0, n)), d=[]` (until there are enough, `x` is one of
  many solutions), or a small ridge, `C=δ·I, d=0`. After the first `add_rows` or
  `remove_rows` the target `d` can only be updated together with a new `C`.
* `remove_rows` takes the rows as they were added and trusts you that they are in the fit. It
  refuses (`ValueError`, nothing changed) if the rows left would not have full column rank.
* Rows cannot be added to a soft problem yet; build a new `Solver`.
* Soft rows reach the multiplier convention below through `Cᵀr`, with `r` the distance of `Cx`
  to its range (signed, and at most `wC`). A dual residual below the rounding error of `Cᵀr` counts as zero.

## Nonlinear least squares

`solve_nls(residual, x0, jacobian)` minimizes `½‖r(x)‖²` under the hard constraints of a QP:

```python
t, y = ...                                        # data
def residual(b): return b[0] * np.exp(-b[1] * t) + b[2] - y

fit = solve_nls(residual, [1.0, 1.0, 0.0], lb=0.0, A=[[1.0, 0.0, 1.0]], ubA=5.0)
fit.x, fit.status, fit.optimality
```

For data with outliers `wr` limits the force of each residual, as `wC` does in `solve_ls`: a residual costs
`½r²` up to the size `wr` and `wr·|r| − ½wr²` beyond it, the loss of Huber.

```python
fit = solve_nls(residual, [1.0, 1.0, 0.0], lb=0.0, wr=1.5 * sigma)   # sigma: the noise of y
outliers = abs(fit.residual) > 1.5 * sigma
```

* **The result is a local minimum**, and which one depends on `x0`. `OPTIMAL` means a stationary point.
  If several minima are possible, start from several points and compare `objective`.
* It is a Gauss-Newton method with a trust region. Each step is a `solve_ls` with the Jacobian as `C`, so
  `JᵀJ` is never formed and ill-conditioned models keep their digits. Fits with a small residual
  converge in a few steps. With a large residual and a strongly curved model it can take hundreds,
  because second derivatives are neglected.
* `optimality` is the part of `‖r‖` that the linearized fit could still remove; the method stops below
  `tol`. The message says if rounding was the limit instead. In a robust fit `r` is clipped to `±wr` here
  and in the multipliers, so the size of an outlier plays no role.
* `wr` is a number or one per residual; `inf` is no limit, and 0 leaves a residual out. An outlier still
  pulls with the force `wr`, so it does not vanish from the fit. A limit does not help against a bad `x0`
  or a wrong model.
* Give a `jacobian` if you can: without one, each step calls `residual` `n` times more, `2n` near the end.
* `x0` is moved to the nearest point that satisfies the constraints, and `residual` is only called at such
  points (the bounds exactly, the rows to 1e-9). A value that is not finite shortens the step.
* A wrong `jacobian` usually shows as `SUBOPTIMAL`.
* Nonlinear constraints are not supported, and neither are sparse Jacobians.

Checked on the 27 certified regression problems of NIST from both starts each: all 54 runs end at the
certified fit. On problems with a few parameters SciPy's `least_squares` is two to three times faster (the
time is Python around the steps); with 60 and 150 parameters and active bounds `solve_nls` took half
its time.

Robust fits were checked on the same problems with a tenth of the data off by 20 to 40 times the noise, four
random sets each. Of 216 runs 206 ended at the best fit known, with `loss="huber"` of `least_squares` 192; the
median time was 6.9 ms against 5.7 ms. The outliers moved the curve 13 times less than in an ordinary fit
(median of 81 fits).

## Bounds that may be violated: exact penalties

A weight makes a bound soft. Violating it costs `weight·distance`, without slack variables:

```python
# keep the output in [-1, 1] if possible; every unit beyond costs 100
solve_qp(H, f, A=A, lbA=-1.0, ubA=1.0, wA=100.0)

w = np.full(m, np.inf)      # inf: a hard row
w[outputs] = 100.0
```

* The penalty is **exact**: the bound holds to the solver's tolerance as long as that costs
  less than the weight per unit, that is, while its multiplier is smaller. The multiplier never
  exceeds the weight, and equals it where the bound is violated.
* A problem whose hard constraints are consistent cannot become infeasible through soft ones,
  and any start point satisfies them, so they need no Phase I.
* `lb = ub = 0` with `wx = μ` is the term `μ‖x‖₁`.

| | |
|---|---|
| Soft output limits (MPC) | `solve_qp(H, f, A=A, lbA=l, ubA=u, wA=w)` |
| Lasso | `solve_ls(C, d, lb=0, ub=0, wx=mu)`: zeros are exact |
| Least absolute deviations | `solve_lp(np.zeros(n), A=C, lbA=d, ubA=d, wA=1)` |
| SVM with the hinge loss | `solve_svm(X, y, rho, loss="hinge")`, which is `solve_qp(rho**2 * np.eye(n), np.zeros(n), A=y[:, None] * X, lbA=1, wA=1)` |

Soft rows `lbC`, `ubC` of least squares cost the *square* of the distance: they give way a
little under any force. An exact penalty does not give way until the force reaches its weight.
Not available with presolve, nor together with `lbC`, `ubC`.

## Derivatives of the solution

After a solve, the solver can differentiate it. The face factor is there already, so this costs
one more solve with it, not a new problem:

```python
solver = Solver(problem)
x = solver.solve().x
g = solver.gradient(x - x_wanted)   # L(x) = ½‖x − x_wanted‖²
g.f, g.lbA, g.H, g.A                # ∂L/∂f, ∂L/∂lbA, ∂L/∂H, ∂L/∂A

dx = solver.derivative(f=df).x      # one direction, all of the solution
```

* `gradient` (reverse mode) serves one scalar and any number of data: tuning the weights of a
  controller, or a QP as a layer of a trained model. `derivative` (forward mode) serves one change
  of the data and gives `x` and both multipliers.
* Least squares has `g.d` and `g.C` in place of `H`, soft least squares `g.lbC`, `g.ubC`, `g.wC`
  and `g.C`; the soft rows inside their range get 0, and a row at its limit has only `g.wC`.
* Derivatives are `float64` arrays, also for a `float32` solver.
* The derivative is that of the final working set. Where an active constraint has a zero
  multiplier, or a soft row lies exactly at the end of its range or where its force reaches the limit,
  the solution has a kink, and it is one of the one-sided derivatives.
* `ValueError` if `v` asks for a part of the solution that is not unique (a part that the data determine
  has a gradient all the same), if the data changed since the solve, and for presolved problems or rows
  added after the setup.

## Result lifetime

The arrays of a `Result` from `Solver.solve()` (`x`, `lam_x`, `lam_A`, `working_set`,
`certificate`) are **read-only views of the solver's buffers**, valid until the next `solve()` or
`update()`. Use `result.copy()` to keep them. `solve_qp`, `solve_lp`, `solve_ls` and `solve_svm` return copies.

Multipliers follow `H x + f + lam_x + Aᵀ lam_A = 0`: positive at an upper bound and negative at a
lower bound.

## Memory

The workspace is static: about `5 n²` numbers for `n` variables and `m ≈ n` rows (`W = [U | X]`
factor, Schur factor, a scaled copy of `H`, the data). `Solver.estimate_footprint(n, m, dtype)`
gives the bytes before you build anything; `solver.memory_footprint` the bytes of an instance.
`float32` halves it.

## float32

`Problem(..., dtype=np.float32)` runs the whole solver in single precision (default tolerances
`1e-4`). Expect `SUBOPTIMAL` for tolerances below what single precision supports; the
rounding bounds are rigorous for the dtype.

## Time limits and Ctrl-C

`time_limit` and Ctrl-C are checked every 16 iterations, so a solve can run up to 16 iterations
(milliseconds, for large dense problems longer) past the limit; one iteration is never
interrupted. In the main thread, Ctrl-C during `Solver.solve()` ends the solve with
`Status.INTERRUPTED` and the last iterate (not for problems with fewer than 40 unknowns, `n + m`,
which finish in microseconds); the interrupt is consumed, so a loop of solves
should test `result.status is Status.INTERRUPTED` and stop. A SIGINT handler installed by your
application, `SIG_IGN`, and solves in other threads are left alone (not interruptible).

## Threads

A `Solver` is **not thread-safe**: use one per thread. The compiled core releases the GIL
(`nogil`), so independent solvers in different threads run in parallel.

## Presolve

`presolve(problem)` inspects `A` once (empty rows, singleton rows turned into bounds, parallel
rows merged) and returns an object for `Solver`; later `update` calls map new bounds through it in
`O(n + m)` without allocating. `PresolvedProblem.save` / `load` store it. Results are always
reported in the original variables and rows.

## Sparse data

A matrix is stored as it is given. `H`, `A` and the least-squares `C` given as scipy sparse
matrices (anything with `tocsr()`), or as `nppro.CsrMatrix`, are kept sparse: `Problem` holds a
read-only `CsrMatrix` (column indices sorted, duplicates summed, explicit zeros dropped), and the
solver stores the matrix by compressed rows. Arrays stay dense. scipy is not a dependency:
nppro reads the arrays of the matrix.

The results are bitwise those of the same problem given dense. Sparsity is used for the storage
of the data, and for the factor of the prediction when that is cheaper; the solver finds the zeros of
a dense array too. The face factor is dense, so memory still grows with `n²`. Give a mostly dense matrix as an array: stored by rows
it solves up to about twice as slowly. A large, very sparse problem (tens of thousands of
variables) is better served by a sparse interior-point or first-order solver.

`presolve`, soft rows and the least-squares factor read a sparse matrix dense while they work, with a
`SparseInputWarning` above 4 million elements and a `ValueError` above 400 million (3.2 GB as
float64). The reduced rows of a presolved problem are sparse again if `A` was.

`CsrMatrix` supports `M @ x`, `M.T`, `abs(M)`, `astype`, `toarray` and `copy`; convert it
back with `scipy.sparse.csr_array((M.data, M.indices, M.indptr), shape=M.shape)`.

## Empty problems

`n = 0` is allowed: the result is `OPTIMAL` with empty arrays if every row accepts `0`
(`lbA ≤ 0 ≤ ubA`), else `INFEASIBLE` with a certificate.

## Public API

The public interface is what `nppro` exports (`nppro.__all__`) and `nppro.testing` (random
planted QP, LP and infeasible problems, for testing code that calls a solver). It follows
[semantic versioning](https://semver.org/): code written for 2.0 keeps working with later 2.x
releases, which may add arguments, attributes and names.

Not covered, and free to change in any release:

* the modules under `nppro.core`, `nppro.convex`, `nppro.nonlinear` and `nppro.discrete`: import from
  `nppro`;
* the node operations of `Solver` (`set_bounds`, `snapshot`, `restore`, `fork`,
  `reserve_checkpoints`, `checkpoint`, `rollback`) and `NodeState`: **provisional**, they serve
  the branch-and-bound layer under development;
* the constructor of `PresolvedProblem` and its `map` (build one with `presolve` or `load`);
* the path of a solve: iteration and update counts, `Result.stats`, message texts, run times
  and the last bits of the numbers, which change when the algorithm improves.
