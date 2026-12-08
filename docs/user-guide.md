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
| `Problem(H, f, A, lb, ub, lbA, ubA, dtype=…)` | validated, immutable problem data |
| `Solver(problem, options)` | static workspace for repeated solves |
| `presolve(problem)` | structure of `A` analysed once (`Solver(presolved)`) |
| `nppro.compile(dtypes)` | compile ahead of the first solve (see the README) |
| `kkt_residuals`, `certificate_residuals` | independent checks of a result |

## What a status guarantees

| `Status` | Meaning |
|---|---|
| `OPTIMAL` | A KKT point whose residuals, **measured on the problem as you gave it (unscaled)**, are within `Options.tol_primal` (bound violation, relative to `max(1, |bound|)`), `tol_dual` and `tol_rel` (stationarity and duality gap). `Result.ok` is true. |
| `OPTIMAL_INACCURATE` | The solver stopped at a KKT point, but after a refinement the unscaled stationarity or duality gap still misses the tolerance: the tolerance is below what the rounding errors of *this* problem allow (an ill-scaled `H` of norm 1e14 will do it). `x`, `lam_*` and the residuals are delivered; `message` names the limiting term and the residuals say by how much. Not `ok`. |
| `INFEASIBLE` | No point satisfies the constraints. `Result.certificate` is a Farkas vector that `certificate_residuals(problem, result).is_valid()` checks. Inconsistent bounds (`lb > ub`) are reported without a certificate. |
| `UNBOUNDED` | The objective decreases without limit along a ray (`Result.certificate`). Never for a strictly convex QP. |
| `MAX_ITER` | `Options.max_iter` was reached; `x` is the last feasible iterate. |
| `TIME_LIMIT` | `Options.time_limit` was reached; `x` is the last feasible iterate. |
| `INTERRUPTED` | Ctrl-C during the solve (see below); `x` is the last feasible iterate. |
| `NUMERICAL_ERROR` | The factorization broke down, a final check failed, or the run **cycled** (the working set and the iterate repeated exactly: `message` says "cycling"). The solver has already restarted once from the last iterate with a larger proximal weight. `x` is the last good iterate. |

Solver code never raises on numerical trouble; invalid input raises `ValueError`.

## Options

`tol_primal`, `tol_dual`, `tol_rel` (default `1e-9` for float64, `1e-4` for float32;
`tol_rel` defaults to `tol_dual`), `max_iter`, `time_limit`, `scaling` (Ruiz scaling by powers of
two, exact; default on), `prox_rho` (proximal weight for a semidefinite `H`), `refactor_every`,
`gamma_x`, `gamma_y` (proportioning parameters of the paper), `verbose`. All are validated in
`Options`.

Residual tolerances are checked on the unscaled problem; if the scaled solve meets them there but
the unscaled one does not, the solver tightens its internal tolerances and continues from the
current point (at most twice) before it reports `OPTIMAL_INACCURATE`.

## Repeated solves, warm start, `update`

```python
solver = Solver(Problem(H, f, A=A, lbA=lbA, ubA=ubA))
r = solver.solve()
r = solver.update(f=new_f, lbA=new_lbA).solve()      # new data, warm start from r
r = solver.solve(x0)                                  # explicit start (clipped into the box)
```

`update` changes `f`, `lb`, `ub`, `lbA`, `ubA` (not `H` or `A`, which fix the workspace). A solve
starts from the previous solution and working set; an infeasible start triggers Phase I. Nothing
is allocated after construction (checked by the test suite).

## Result lifetime

The arrays of a `Result` from `Solver.solve()` (`x`, `lam_x`, `lam_A`, `working_set`,
`certificate`) are **read-only views of the solver's buffers**, valid until the next `solve()` or
`update()`. Use `result.copy()` to keep them. `solve_qp` and `solve_lp` return copies.

Multipliers follow `H x + f + lam_x + Aᵀ lam_A = 0`.

## Memory

The workspace is static: about `5 n²` numbers for `n` variables and `m ≈ n` rows (`W = [R | X]`
factor, Schur factor, a scaled copy of `H`, the data). `Solver.estimate_footprint(n, m, dtype)`
gives the bytes before you build anything; `solver.memory_footprint` the bytes of an instance.
`float32` halves it.

## float32

`Problem(..., dtype=np.float32)` runs the whole solver in single precision (default tolerances
`1e-4`). Expect `OPTIMAL_INACCURATE` for tolerances below what single precision supports; the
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

The solver stores `H` and `A` densely. `scipy.sparse` (anything with `toarray()`) is accepted and
**converted**: silently up to 4 million elements, with a `SparseInputWarning` above that, and
`ValueError` above 400 million elements (3.2 GB as float64). Sparse storage is planned
(ROADMAP M11).

## Empty problems

`n = 0` is allowed: the result is `OPTIMAL` with empty arrays if every row accepts `0`
(`lbA ≤ 0 ≤ ubA`), else `INFEASIBLE` with a certificate.

## Public API

Everything exported by `nppro` is public and follows semantic versioning from 1.0.
`nppro.testing` (random planted QP/LP/infeasible problem generators used by the test suite) is
public too, for testing code that calls a solver. `nppro._core` and every module with a leading
underscore are private.
