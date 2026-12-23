# NPPro user guide

```
minimize    ½ xᵀ H x + fᵀ x
subject to  lb  ≤ x  ≤ ub
            lbA ≤ A x ≤ ubA
```

`H` is symmetric positive semidefinite (or absent: an LP). Bounds may be `±inf`; an equality
is `lbA[i] == ubA[i]`. Nonconvex `H` raises `ValueError`.

## Entry points

| | |
|---|---|
| `solve_qp(H, f, A=…, lb=…, ub=…, lbA=…, ubA=…, options=…, presolve=…)` | one-shot QP |
| `solve_lp(f, …)` | one-shot LP |
| `solve_ls(C, d, …, presolve=…)` | one-shot least squares `½‖Cx − d‖²`, accurate to `κ(C)` (not `κ(C)²`) |
| `Problem(H, f, A, lb, ub, lbA, ubA, dtype=…)` | validated, immutable problem data; `C=…, d=…` instead of `H` for `½‖Cx − d‖² + fᵀx` |
| `Solver(problem, options)` | static workspace for repeated solves |
| `presolve(problem)` | structure of `A` analysed once (`Solver(presolved)`) |
| `nppro.compile(dtypes)` | compile ahead of the first solve (see the README) |
| `kkt_residuals`, `certificate_residuals` | independent checks of a result |

## What a status guarantees

| `Status` | Meaning |
|---|---|
| `OPTIMAL` | A KKT point whose residuals, **measured on the problem as you gave it (unscaled)**, are within `Options.tol_primal` (bound violation, relative to `max(1, |bound|)`), `tol_dual` and `tol_rel` (stationarity and duality gap). `Result.ok` is true. |
| `SUBOPTIMAL` | The solver stopped at a KKT point, but after a refinement the unscaled stationarity or duality gap still misses the tolerance: the tolerance is below what the rounding errors of *this* problem allow (an ill-scaled `H` of norm 1e14 will do it). `x`, `lam_*` and the residuals are delivered; `message` names the limiting term and the residuals say by how much. Not `ok`. |
| `INFEASIBLE` | No point satisfies the constraints. `Result.certificate` is a Farkas vector that `certificate_residuals(problem, result).is_valid()` checks. Inconsistent bounds (`lb > ub`) are reported without a certificate. |
| `UNBOUNDED` | The objective decreases without limit along a ray (`Result.certificate`). Never for a strictly convex QP. |
| `MAX_ITER` | `Options.max_iter` was reached; `x` is the last feasible iterate. |
| `TIME_LIMIT` | `Options.time_limit` was reached; `x` is the last feasible iterate. |
| `INTERRUPTED` | Ctrl-C during the solve (see below); `x` is the last feasible iterate. |
| `NUMERICAL_ERROR` | The factorization broke down, a final check failed, or the run **cycled** (the working set and the iterate repeated exactly: `message` says "cycling"; rare since degenerate points are resolved exactly, see below). The solver has already restarted from the last iterate with a larger proximal weight (up to twice). `x` is the last good iterate. |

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
| `updates`, `refactorizations` | factor updates and rebuilds from scratch, over every run of the solve |
| `primal_residual`, `dual_residual`, `duality_gap` | at `x`, unscaled, as benchmarks measure them |
| `working_set` | final codes: 0 free, -1 lower, +1 upper, 2 equality, 3 dependent row |
| `events` (dict; `stats` the array, order `STAT_NAMES`) | `releases` (iterations that released constraints), `zero_steps`, `degenerate_points`, `virtual_steps` (zero-length steps blocked by a virtual slack) |

The work of a solve is `iterations + phase1_iterations + restart_iterations`. The counters only
describe the path; no decision of the solver reads them.

## Options

`tol_primal`, `tol_dual`, `tol_rel` (default `1e-9` for float64, `1e-4` for float32;
`tol_rel` defaults to `tol_dual`), `max_iter`, `time_limit`, `scaling` (Ruiz scaling by powers of
two, exact; default on), `prox_rho` (proximal weight for a semidefinite `H`), `refactor_every`,
`gamma_x`, `gamma_y` (proportioning parameters of the paper), `verbose`. All are validated in
`Options`.

Residual tolerances are checked on the unscaled problem; if the scaled solve meets them there but
the unscaled one does not, the solver tightens its internal tolerances and continues from the
current point (at most twice) before it reports `SUBOPTIMAL`.

## Repeated solves, warm start, `update`

```python
solver = Solver(Problem(H, f, A=A, lbA=lbA, ubA=ubA))
r = solver.solve()
r = solver.update(f=new_f, lbA=new_lbA).solve()      # new data, warm start from r
r = solver.solve(x0)                                  # explicit start (clipped into the box)
```

`update` changes `f`, `lb`, `ub`, `lbA`, `ubA` and, for least squares, the target `d`
(not `H`, `C` or `A`, which fix the workspace). A solve
starts from the previous solution and working set; an infeasible start triggers Phase I. Nothing
is allocated after construction (checked by the test suite).

## Result lifetime

The arrays of a `Result` from `Solver.solve()` (`x`, `lam_x`, `lam_A`, `working_set`,
`certificate`) are **read-only views of the solver's buffers**, valid until the next `solve()` or
`update()`. Use `result.copy()` to keep them. `solve_qp` and `solve_lp` return copies.

Multipliers follow `H x + f + lam_x + Aᵀ lam_A = 0`.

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
`Status.INTERRUPTED` and the last feasible iterate (not for problems with fewer than 40 unknowns, `n + m`,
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
of the data and how it is read; the face factor is dense, so a sparse problem is not solved
faster, and memory still grows with `n²`. Give a mostly dense matrix as an array: stored by rows
it solves up to about twice as slowly. A large, very sparse problem (tens of thousands of
variables) is better served by a sparse interior-point or first-order solver.

`presolve` and the least-squares factor read a sparse matrix dense while they work, with a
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
[semantic versioning](https://semver.org/): code written for 1.0 keeps working with later 1.x
releases, which may add arguments, attributes and names.

Not covered, and free to change in any release:

* `nppro.core`, `nppro.discrete` and every module with a leading underscore;
* the node operations of `Solver` (`set_bounds`, `snapshot`, `restore`, `fork`,
  `reserve_checkpoints`, `checkpoint`, `rollback`) and `NodeState`: **provisional**, they serve
  the branch-and-bound layer under development;
* the constructor of `PresolvedProblem` and its `map` (build one with `presolve` or `load`);
* the path of a solve: iteration and update counts, `Result.stats`, message texts, run times
  and the last bits of the numbers, which change when the algorithm improves.
