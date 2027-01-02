# Changelog

All notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/);
versions follow [Semantic Versioning](https://semver.org/) (before 1.0 any minor version could change the API).

## [Unreleased]

## [2.4.0] - 2027-01-02

A result can now tell how its solve went: which stages ran, what each cost and which rescue was needed. The settings were
put on trial: six less, and a test notices a change of every one that decides a result.

### Added
- `Result.log` and `Result.explain()`: one line for each stage of a solve (start, prediction, Phase I, engine runs, the
  final check) and for each rescue (restart, refinement, restoration), with its Newton solves, factorizations and
  residuals. The user guide explains them in "The log of a solve".
- C library: `nppro_log` and `nppro_log_f32` give the same lines, and `cpp/examples/mpc.c` prints them.
- `benchmarks/sweep.py` tries every setting: on its own problems and on Maros–Mészáros, or against the test suite
  (`--tests`). It needs a build with `NPPRO_SWEEP=ON`.

### Changed
- 43 settings instead of 49. Each of the six was the same as another one or can be computed from one: `PARALLEL_ROWS`,
  `SMALL_SQUARE`, `COST_LIMITS`, `CYCLE_STALL_CAP`, `PROX_SHRINK` and `TARGET_ERROR`. Only the last changes a number (16
  instead of 20 rounding units): a tall fit with a new target may rotate its rows again where it did not.
- The released wheels are 0.66 MB smaller: they leave out the functions that only the reference in Python calls. A build
  from the source has them. Their tests are skipped where they are missing.
- Each solver holds 1.6 kB more, for its log.

## [2.3.0] - 2027-01-02

Python runs the same C++ solver as C now, so small problems take a third to a half of the time. Warm solves after a large change
need fewer Newton solves, and cold ones with many rows less time. The interface is the same. On 14 460 hard and real
problems no objective differs from 2.2.0, and 12 statuses at the limit of the precision do: 7 are `OPTIMAL` now that were
`SUBOPTIMAL`, 5 the other way.

### Changed
- The prediction keeps the products of its rows from one Newton matrix to the next and changes only what the
  rows and variables that come or go contribute. Cold dense QPs take 0.83 to 0.89 of the time from 200 variables and 100
  rows on, dense LPs 0.9 to 0.97, with the same results.
- Constraints that a release sets free in vain return to the working set in one step. They returned one per Newton
  solve, as at a degenerate point. Warm solves after a large change of `f` need 15 to 40 % fewer Newton solves.
- The line search of the prediction no longer looks at every row at each of its events. Cold solves with many rows and few
  variables take less time: 0.6 at 20 variables and 5000 rows, 0.7 to 0.75 at 50 and 2000.
- Back substitution takes four rows at a time, like the other kernels of the core, and needs 0.4 to 0.8 of its time. Warm
  solves of model predictive control take 4 to 14 % less. The last digits of a result can differ.
- **Python runs the complete solver of the C library.** The set-up, new data and the result were a second implementation in
  Python. `solve_qp` for 5 variables and 5 rows takes 43 instead of 151 µs, a warm solve with a new `f` 9 instead of 16 µs,
  and 20 variables with 40 rows 84 instead of 216 µs. Large problems take the same. Results, statuses and messages are the same,
  to the last bit in 28 920 solves. What differs:
  - Small problems can be interrupted by Ctrl-C too, and one that comes too late for a solve raises `KeyboardInterrupt`
    after it, where it was lost.
  - In single precision new rows, targets and terms of `H` are rounded to single precision, as the problem is.
  - `Solver.memory_footprint` is 10 to 25 % larger: it counts the scratch of the set-up, which was not reported.
  - A pickled solver can be loaded by the same version of nppro only.
- C library: `n = 0` is accepted. The rows then say whether the problem is feasible.
- `Solver.fork` copies the factor and the result too, so the copy goes on from where the solver is. It had to build its
  factor again.

### Fixed
- `Solver.rollback` to a slot in which nothing was saved is refused. It gave the solver whatever the memory held.

## [2.2.0] - 2027-01-01

`OPTIMAL` now means that the bounds hold as well, within the tolerance that was set; what misses it is `SUBOPTIMAL`, and the
message says by how much. Problems with nearly dependent rows rarely end in a numerical error any more, and real linear
programs from 400 variables on take about half of the time. Four options that never helped have no effect
any more.

### Changed
- `OPTIMAL` now also means that the bounds hold: a result that violates one by more than `tol_primal` (relative to
  `max(1, |bound|)`) is `SUBOPTIMAL`, like one that misses `tol_dual`, and the message says by how much. Before, the
  solver accepted 100 times its tolerance, and more where rounding hid it, and called the result `OPTIMAL`. With
  the default `1e-9` this concerns solutions or bounds of about 1e6 and more and rows that nearly depend on each
  other. If that accuracy is enough, set `tol_primal`: it is the measure of this check now, also when it is
  larger than the default.
- Where the solver gave up with `NUMERICAL_ERROR` because its point violated the bounds, it goes on from there
  and returns the result with its residuals, `OPTIMAL` if it meets the tolerances and `SUBOPTIMAL` if not.
- Nearly dependent rows: the projection on the active rows is repeated until it is exact, so rows are held together
  down to a distance of about `1e-8`, and the correction that puts `x` back onto its rows is a step that other
  constraints can end. Of 1500 semidefinite QPs with such rows 1483 are solved at `1e-6` (2.1.0: 1304), with less
  than half of the Newton solves, and 5991 of 6000 infeasible LPs are recognized (5881). Problems without
  such rows give the same results. Real LPs with 400 to 2200 variables take 0.4 of the time of 2.1.0 on average,
  this and the changes below together.
- `INFEASIBLE` needs a proof that rounding cannot make up: what the certificate leaves of the stationarity counts
  with the bounds of the variables. One feasible problem of 24 000 with nearly dependent rows was called infeasible.
- Presolved problems: `primal_residual` and the status refer to the original rows. A row that is a large multiple
  of another could miss the tolerance unnoticed.
- LPs and Phase I follow the same rules as QPs: several constraints are released at once
  (proportioning), and the projected path adds several per step. Before, an LP released one at a
  time. Where a constraint outside the working set sits at its bound, one is released at a time, now
  in QPs too. This matters without the prediction (`predict=False`) and where it fails: random LPs
  need 0.22 to 0.62 of the iterations; LPs with bounds and few rows can take twice the time.
- A solve no longer repeats work: products with `A` and `H` that are known, the activity range of rows
  that cannot be forced, residuals of rows that hold for certain. The results keep every bit. A warm solve after
  a small change takes 0.2 to 0.75 of the time from 20 variables on, least with many rows.
- 21 internal thresholds are gone. Each was varied by a factor of ten or more on 7600 problems, and they decided
  nothing; the rest follows one rule for rounding and one for refinement. Infeasible problems need about half of
  the Newton solves, because a prediction that breaks down is not tried again.
- The prediction changes its weights by the same factors after every pass and no longer judges how easy the pass was,
  and its penalties never fall. This is what the proof of its convergence assumes. Two thresholds less.
- The engine and the prediction share one exact line search (`core/line.py`). Problems with many rows and few variables
  are solved faster (50 variables, 2000 rows: a quarter less time).
- The limits on the pivots of a factor follow one convention, and the same question has the same limit
  everywhere. The projected path ends by counting when the active rows leave no direction, where it compared
  the rounding of the direction with a threshold. Two thresholds less; in 105 000 solves the results are as good as before.
- The prediction no longer factors its matrix anew because a pivot is small. It measures whether a step with the
  updated matrix was exact instead. LPs with many rows of large penalties (`roll3000`) take three quarters of the time.

### Added
- `Result.events["factorizations"]` (the last entry of `Result.stats`): all factors built from the data in a solve, those
  of the prediction included. `refactorizations` counts the active-set iterations only.

### Deprecated
- The options `prox_rho`, `gamma_x`, `gamma_y` and `refactor_every` have no effect any more. In 3 800 test problems no
  other value was better than the defaults, which are fixed constants now; results with the defaults keep every
  bit. `Options` accepts the names with a `DeprecationWarning`, the C library keeps the fields without
  reading them, and both will be removed in 3.0.0. An `H` with an eigenvalue below `-1e-4` times its largest entry is
  refused now, also where a larger `prox_rho` had allowed it.

### Fixed
- Problems with nearly dependent rows (copies of a row that differ by 1e-10 to 1e-5, for example) end
  `NUMERICAL_ERROR` less often. The search for a feasible point goes on from the point of the least violation
  unless the problem is proved infeasible, and the multipliers are refined.
- Linear programs with penalized bounds (`wx`, `wA`) that are unbounded without them: when the start violated a
  hard row, some were called infeasible or ended in a numerical error although they have a solution (92 of 30 000
  random LPs, most with `predict=False`). The solve went on from a point far out on the ray (1e16 and more).
- With nearly dependent rows the result could violate a bound by up to 0.6 (it was reported as `SUBOPTIMAL`). The
  last step, which puts the active rows exactly onto their bounds, moved `x` across other rows. It ends at such
  a row now. Semidefinite QPs with such rows need about half the Newton solves.
- A solve that a limit stops returns a feasible point that costs no more than a feasible start, as the documentation
  says. It did not always: with penalized rows (`wA`) and values of about 1e6 and more, where the hard rows were
  measured in absolute numbers; in fits with ranges or limits (`lbC`, `ubC`, `wC`), where 1 of 60 stopped solves
  cost more than the start; and, rarely, in fits whose columns depend on each other.
- A change that is refused with a `ValueError` (`update`, `set_bounds`, `restore`, `rollback`) keeps the solution, so
  `gradient` and `derivative` still work after it.
- `Options` takes the numbers of NumPy (`np.float32(1e-6)`, `np.int64(100)`) and refuses `True` for a tolerance or a
  time limit.

### CI
- A draft pull request runs the quick jobs only. Ready for review adds the comparison with the reference (now a job of
  its own, `bits`), `reference` and `compile-check`, unless nothing the tests see has changed.
- macOS runs on main and by hand, not on pull requests.

## [2.1.0] - 2026-12-30

The C library can do what the Python solver does between two solves: new matrices, changes of low rank,
checkpoints and derivatives. It fits on a microcontroller, and works there: with 32-bit addresses 2.0.0 did not.
For Python it fixes two wrong answers: infeasible problems that were called unbounded, and `Solver.update(H=0)`.

### Added
- C library: build options that leave out a precision, sparse matrices or least squares. A library for dense
  problems in one precision has about 120 to 260 kB of code instead of 2 MB. A problem that needs a part left out is
  refused with the new error `NPPRO_NOT_BUILT`.
- C library: `nppro_update` takes new matrices `H`, `A` and `C` and new weights `wx` and `wA`, in the memory of the
  setup and with a warm start.
- C library: `nppro_update_hessian` for changes of `H` of low rank, `nppro_add_rows` and `nppro_remove_rows` for
  recursive least squares and moving windows. A copy of the solver's memory is a checkpoint.
- C library: derivatives of the solution, `nppro_derivative` and `nppro_gradient`, in memory of the caller.
- The C library is built and tested for bare Cortex-M4 and Cortex-M7 processors, on emulated boards.

### Changed
- C library: a solver needs about 0.7 kB more memory than in 2.0.0. `nppro_size` gives the new number; a program
  with a fixed buffer may have to enlarge it.

### Fixed
- A problem without a feasible point could be called `UNBOUNDED`, if its cost falls along a ray and its rows
  contradict each other by little (about 1e-5; more in single precision, or after an earlier unbounded solve). It is
  `INFEASIBLE` now.
- C library: on processors with 32-bit addresses every solve ended at once with `NPPRO_MAX_ITER`.
- `Solver.update(H=...)` with a zero `H` was ignored, and the solver went on with the old `H`; with a sparse `H`
  it raised a wrong error. The problem is a linear program then, and can take another `H` later.
- The tests of the C++ core that need no Python run again: since the C library was added, `ctest` found none.

## [2.0.0] - 2026-12-29

The solver is C++ now. Nothing is compiled at the first solve any more, which took a minute or two, and the
package needs only numpy. All existing calls work. The start of a solve is new too: hard problems need fewer
steps, and a feasible start is never lost. Results can differ from 1.5.0 in the last digits, and so can the
number of Newton solves; the two fixes below change more.

### Changed
- The package is compiled: wheels for Linux (x86-64 and ARM), macOS (Apple silicon) and Windows (x86-64),
  each for Python 3.12 and later. Elsewhere, for example on Alpine Linux or a Mac with an Intel
  processor, pip compiles the source and needs g++ or clang.
- numba is no longer a dependency. The Python code that it compiled stays as the reference for tests
  (`NPPRO_BACKEND=numba`).
- The switches for development `NPPRO_TRACE`, `NPPRO_PROFILE` and `NPPRO_CHECK` need `NPPRO_BACKEND=numba`.
- The prediction of the working set solves each of its penalty problems to the end, and gives up only when
  the rows are proved inconsistent, not when the violation falls slowly. Three internal limits are gone.
  Most problems need about as many Newton solves as before, hard ones often fewer: the MIPLIB relaxation
  `roll3000` 4 400 instead of 18 200.
- From a feasible start, `x` stays feasible and the objective never rises, however the solve ends. The result
  of the prediction replaces `x` only if it is feasible and better. Before, a solve stopped by a limit could
  lose a feasible start.

### Deprecated
- `nppro.compile()` does nothing, warns and returns 0. It will be removed in 3.0.0.

### Removed
- The variable `NPPRO_CPP` of 1.5.0: the C++ core is always built.

### Added
- A C library with the interface `nppro.h`, for programs without Python: QPs, LPs and all kinds of least
  squares, dense and sparse, in double and single precision, with the same results as the package. It has no
  dependencies and allocates no memory ([NPPro from C](docs/c-interface.md)).

### Fixed
- Least squares with fewer rows than variables that is unbounded, or nearly so, could run until the
  iteration limit and return `MAX_ITER` (72 of 4400 random fits with 1 to 5 rows and half-open bounds). It
  now ends as `UNBOUNDED`, or `OPTIMAL` where wide bounds hold it. Other results do not change.
- `Solver.update(d=...)` of a least-squares problem with an ill-conditioned `C` and active bounds or rows:
  the solution was less accurate than that of a new solver, by up to 3e-11 of its size at `κ(C)` = 1e5 and
  2e-7 at 1e9. It is as accurate now. With such a `C` the update takes longer from about 50 variables on.

## [1.5.0] - 2026-12-28

Fits for data with outliers are new, linear (`solve_ls`) and nonlinear (`solve_nls`). Existing calls work as
before, with the same results. Update if you use soft least squares (`lbC`, `ubC`): with an ill-conditioned
`C` a solve could run until the iteration limit. Presolved problems saved by this version cannot be read by
older ones.

### Added
- Robust least squares for data with outliers: `wC`, the largest force of a row of `C`, in `solve_ls`,
  `Problem` and `Solver.update`. A row costs `½·dist²` up to the distance `wC` and goes on linearly beyond
  it (the loss of Huber). It goes with targets and ranges, bounds and constraints, as accurate as
  `solve_ls`, without the extra variable per row that a QP needs for it.
- Robust nonlinear least squares: `solve_nls(..., wr=…)` limits the force of each residual in the same way.
- An optional C++ core for all solves (QPs, LPs, least squares, penalties, soft and robust fits), with the
  same results to the last bit. Build from source with `NPPRO_CPP=1` (g++ or clang) and set
  `NPPRO_BACKEND=cpp`. Nothing is compiled at the first solve then, and numba is not imported. The
  published package is still pure Python on numba.
- Derivatives of soft least squares: `Solver.gradient` and `Solver.derivative` with `lbC`, `ubC` and `wC`.

### Changed
- A file written by `PresolvedProblem.save` has format 2, which 1.4.0 and older refuse to read. Files of
  format 1 are still read.

### Fixed
- Soft least squares with an ill-conditioned `C` (`κ(C)` from about 1e6) could repeat the same step until
  the iteration limit (in 11 of 3600 random fits with `κ(C)` from 1e6 to 1e10). Of these 6 now end
  `OPTIMAL`, 2 `SUBOPTIMAL` and 3, at 1e10, soon with `NUMERICAL_ERROR`.
- `solve_nls` measures rounding by the present Jacobian, not by the largest one of the run. After a far
  start it could stop too early, as "stationary to working precision".
- After an unbounded soft fit the next solve of the same solver started from a point far out, which could
  spoil it. It starts as at first now.
- Penalized problems (`wx`, `wA`): after the first run only one side was changed instead of all, as if
  the point were degenerate. The solutions were right; about 1 % fewer Newton solves on average, up to a
  third in single cases.

## [1.4.0] - 2026-12-28

Nonlinear least squares is new, and a wrong answer of `solve_ls` is fixed: update if the entries of your
`C` range over many orders of magnitude. Existing calls work as before. This release includes 1.3.1 below,
which was not published on its own: read its notes on module paths and pickled objects if you come from
1.3.0.

### Added
- `solve_nls`: nonlinear least squares under bounds and affine constraints, a local minimum, by a
  Gauss-Newton method that never forms `JᵀJ`. All 27 nonlinear regression problems certified by NIST are
  solved from both starts.
- `Solver.update(C=...)`, with `d` or with `lbC` and `ubC`: a new least-squares matrix, also with
  another number of rows, solved from the last solution and working set. This is the step of a
  Gauss-Newton method for nonlinear least squares.

### Changed
- New project icon in CTU blue: a pentagon with thin contours, a line tangent to one of them, and a
  yellow dot for the optimal solution.

### Fixed
- **Wrong least-squares fits with tiny entries in `C`.** Entries below about 1e-70, as in the Jacobian
  of a sum of peaks, could make `solve_ls` return `OPTIMAL` with a wrong `x`, `NUMERICAL_ERROR` or
  `ZeroDivisionError`: the weights of the rotations underflowed. A weight that gets that small is now
  moved into the entries of its row.
- Penalized rows (`wA`: soft constraints, least absolute deviations, `solve_svm(..., loss="hinge")`)
  took far too many Newton solves since 1.2.0: the prediction mistook rows far outside their range for
  near ones. Cold solves are 1.5 to 19 times faster (hinge machine with 300 samples and 10 features:
  4.7 to 0.8 ms). Solutions are the same.
- The prediction did not stop when every variable had met a bound, and went on with rounding errors.
  Nearly linear problems with narrow rows in a box take up to a fifth fewer Newton solves.

### Documentation
- [One core, many problems](docs/shared-core.md): what the problem classes share in the implementation, how
  much (measured by `tools/shared_core.py`), what each gained from the others, and what is within reach.

## [1.3.1] - 2026-12-27

A compatible release: one fix, faster least squares, honest benchmark numbers, and a package made of
three layers that can stand alone. What `nppro` exports is unchanged.

### Fixed
- `kkt_residuals` took a point with NaN for optimal: `max` was 0 and `is_optimal` true. It raises
  `ValueError` now.

### Changed
- Least squares is faster: rows enter the factor four at a time. `solve_ls` takes 1.3 to 2.4 times less
  time from 20 to 400 columns, `add_rows` with 64 rows and 100 columns half the time.
- Rows and columns enter and leave the factor by one and the same rotation, which divides once and
  not per entry. Large predicted solves of QPs and LPs take 3 to 5 % less time, and `float32` solves
  compute in `float32` throughout. The last digits of results change.
- One rule checks the arrays of every entry point: `Problem`, `Solver.update` and `kkt_residuals` name
  a bad argument with the same message.
- The layers are folders: `nppro.core` (the compiled core, before `nppro._core`), `nppro.convex` (the
  solver, before the modules directly in `nppro`) and `nppro.discrete`. Each runs without the ones
  above it. Import from `nppro`, as documented: `nppro.api`, `nppro.problem` and the other module
  paths are gone, and objects pickled by an earlier version do not load.

### Removed
- `nppro.discrete`, a prototype, from the wheel.
- From `nppro.testing`: the writers of the golden data, the reference of the projected path and the
  mixed-integer families. They are in `tests/` and `nppro.discrete` of the repository.

### Documentation
- The closed-loop benchmark compares warm solvers with warm ones. It had set a warm NPPro against cold
  starts of the others and called it the fastest; a warm DAQP is about four times faster.

## [1.3.0] - 2026-12-27

A compatible release: wrong or failed solves after a stop, after infeasible data and after
`update(H=...)` are fixed, LPs and nearly linear QPs are much faster, and the standard support vector
machine is new. Update if you use one `Solver` for many solves.

### Added
- `solve_svm(..., loss="hinge")`: the standard support vector machine. The default stays the
  squared hinge loss, which the README now names.

### Fixed
- **Wrong answers after a stopped or infeasible solve.** A solve that ended in Phase I (a limit,
  Ctrl-C, or infeasible data) left the factor of Phase I behind, and the next solve of the same
  `Solver` could start from it: `OPTIMAL` with a wrong `x`, `SUBOPTIMAL` for no reason, or a
  `ZeroDivisionError`. Mostly with `predict=False`: with prediction, Phase I seldom runs.
- `Solver.update(H=...)` kept the factor of the old `H` unless the proximal weight changed. The next
  solve took several times more iterations and could end in `MAX_ITER` (13 of 300 random problems).
- Unbounded least-squares problems with fewer rows than variables could end `SUBOPTIMAL` with `x`
  near 1e16, and so could every later solve of the same `Solver`. They are `UNBOUNDED` now, and the
  next solve starts from the last point before the ray.
- Least squares with a rank-deficient `C` and a solution at a vertex: multipliers with three correct
  digits (`SUBOPTIMAL`).
- A point whose residuals are not numbers cannot be `OPTIMAL` any more, nor start a later solve.
- `Solver.update` and `set_bounds` accepted what `Problem` refuses: a lower bound of `+inf` or an
  upper one of `-inf` (the result was `OPTIMAL` with infinite `x`), and `lower > upper` for a
  penalized bound. They raise `ValueError` now, before anything changes.
- The objective of a fit with an all-zero `C` lacked `½‖d‖²`, and rows could not be added to it. It
  stays a least-squares problem now (`Problem.is_lp` is false). `C` may have no rows at all, to
  start recursive least squares without data.
- `Result.working_set` called every active row dependent (code 3) when the solve had dropped its
  factor at the end, as least squares with a rank-deficient `C` does.
- `Options(verbose=True)` printed nothing for a presolved problem with contradictory bounds.
- Exact penalties: a run was judged by its cost with the sides chosen after it, not those it was
  solved with, so the test for a degenerate point could fire wrongly. On 4010 test solves 88
  penalized ones change, none ends at a worse objective, and they take 12 % fewer iterations.
- On ill-conditioned faces the step could carry a row past its bound: its motion was taken for
  rounding noise. The solve then ended in `NUMERICAL_ERROR`, or the row was crossed (also in
  least squares). The measured error of the direction decides now.
- Nearly dependent equality rows could take turns in the active set forever at a degenerate point
  (`NUMERICAL_ERROR`, "cycling"), and an equality that joined the active set was itself mistaken for
  a cycle.
- Some infeasible problems (about one in ten of small random ones with equality rows) were
  reported as `NUMERICAL_ERROR` without a certificate; they are now `INFEASIBLE` with one.
- `Result.iterations` repeated the Phase I iterations when a solve ended in Phase I (`MAX_ITER`,
  `TIME_LIMIT`, `NUMERICAL_ERROR`); it is now 0 there.
- Complex input was silently cut to its real part (`H`, `A`, `C`, bounds and others); it is
  now a `ValueError`.
- A pickled or deep-copied `Solver` was broken: most later solves ended in `NUMERICAL_ERROR`,
  and the arrays of its results were not updated.
- Least squares (`solve_ls`, soft rows, the squared hinge of `solve_svm`) with ill-conditioned or
  dependent columns could end `OPTIMAL` far from the solution: from `κ(C)` of about `1e8`, or `1e4`
  with dependent columns, `x` could be wrong in every digit along the weak directions, which the
  stopping test on the gradient cannot see. Such fits now end with a direct solve on the factor
  of `C`, and the error of `x` stays within the bound of a backward stable method up to `κ(C)` of
  about `1e13` (`1e10` with several active rows). Tall fits take about the same time, fits with more columns than rows somewhat longer.
- The relative tolerance (`tol_rel`) of least squares was next to nothing: its scale was taken from
  the gradient, in which `CᵀCx` and `Cᵀd` cancel near a solution. Good fits with large data ended
  `SUBOPTIMAL`. The scales are now those of the same problem given as a QP.
- `Solver.update(H=...)` with a column-major (Fortran-ordered) dense matrix raised
  `NotImplementedError`.
- `MAX_ITER`, `TIME_LIMIT` and `INTERRUPTED` could return a point that violates a row, by
  21 % on the unscaled Klee–Minty cube with 18 variables and more on larger ones. The point is
  now feasible, within the same limit. If the limit comes before any feasible point is found,
  `Result.message` says so.

### Changed
- A warm solve of least squares no longer costs more with more rows: the objective comes from the
  factor, not from `C` (with 100 000 rows and 50 variables 8 ms before).
- The loop of exact penalties (`wx`, `wA`) is one compiled call, `penalty.minimize`, and
  `nppro.compile()` reaches it. Its results are those of the Python loop it replaced, bit for
  bit but for the last bit of a few objectives.
- So is the loop of soft least-squares rows (`lbC`, `ubC`, the squared hinge of `solve_svm`),
  `soft.minimize`, with the same results to rounding. After a new `f` a solve takes 1.3 to 3.7 times
  less time (10 columns and 50 rows: 67 µs instead of 249 µs), and small problems are set up and
  solved about twice as fast. The first factorization moved from the constructor of `Solver` into the
  first solve. The first soft solve after an install compiles for half a minute more.
- The prediction of the working set uses a sparse factorization when `H` and `A` have few nonzeros
  (also as dense arrays): on real LPs of more than 1000 variables a solve is up to three times
  faster. The solver chooses by the operation counts. Face factor and presolve are still dense.
- Tall least-squares fits (`solve_ls`, the squared hinge of `solve_svm`, soft rows, `add_rows` with
  many rows) are reduced in blocks that are merged in pairs. The rounding error no longer grows with
  the number of rows. With 20 columns the solution is 6 to 48 times more accurate at 20 000 to
  200 000 rows, with 200 columns twice (20 000 rows), in about the same time.
- The prediction of the working set gives up only when it stops making progress, not after three
  long passes, and its proximal weight may fall again after a hard pass.
- The residuals of a result are accurate to about the last digit (`primal_residual`,
  `dual_residual`, `duality_gap`, and `kkt_residuals`): their sums carry the rounding errors along.
  Plain float64 sums were off by more than a tolerance of `1e-9` on problems with a large objective,
  and `OPTIMAL` or `SUBOPTIMAL` was then a matter of rounding (5 of the 62 dense Maros–Mészáros
  problems at `tol_rel=0`). Solutions are unchanged unless the status check now asks for a refinement.
  Warm solves of medium size take up to 10 % longer.
- `Options.max_iter` limits the whole solve: all Newton solves, including the prediction, Phase I,
  restarts and refinements, which each got the limit anew before. The default (`None`) is
  unchanged. `Result.events["newton_solves"]` is the number used (`Result.stats` has six entries).
- Nearly linear QPs (`H` of low rank with small entries) are predicted reliably: the proximal
  weight of the prediction adapts to its passes. The dense Maros–Mészáros set takes 3.4 times less
  time in total, with fewer than half the Newton solves. A solve that fails numerically after a
  prediction gets one more restart, from the origin.
- LPs start from a predicted working set, as QPs do (`Options.predict`): cold solves of random LPs
  are 3 to 20 times faster, least absolute deviations 6 to 17 times; warm starts are as before. An
  LP that skips Phase I this way returns no `implicit_equalities` certificate.
- The state of the engine runs moved from `Solver` into an internal module (no change of
  results). A `Solver` pickled by 1.2.0 cannot be loaded.
- Error messages for wrong input name the argument and its shape the same way in every method
  (`add_rows` said "C and d must be finite").

### CI
- All benchmarks run once a week and report by themselves; a merge runs none. `docs/benchmarks.md`
  now shows how many instances of QPLIB and MIPLIB 2017 are solved, by class and by the status
  (easy, hard, open) that MIPLIB gives them.

## [1.2.0] - 2026-12-24

A compatible release: soft constraints and soft fits, derivatives, new matrices with a warm
start, and much faster cold solves with many active rows.

### Added
- Exact (L1) penalties: weights `wx` and `wA` make bounds of `x` and `A x` soft, at the cost
  `weight·distance` (`Problem`, `solve_qp`, `solve_lp`, `solve_ls`, `Solver.update`). For soft
  constraints of a controller, `‖x‖₁` terms, least absolute deviations and hinge losses,
  without slack variables.
- Soft least squares: `solve_ls(C, lbC=…, ubC=…)` and `Problem(…, C=…, lbC=…, ubC=…)`
  minimize `½ Σ dist(C_i x, [lbC_i, ubC_i])²` under the same hard constraints as before.
  `Solver.update` takes `lbC` and `ubC`; `kkt_residuals`, `certificate_residuals` and
  `presolve` know soft rows.
- Recursive least squares: `Solver.add_rows` (with a forgetting factor) and
  `Solver.remove_rows`, `O(n²)` per row, under hard constraints.
- `solve_svm`: a linear support vector machine with the squared hinge loss.
- `Solver.gradient(v)` and `Solver.derivative(...)`: derivatives of the solution with respect to
  all data (`H`, `f`, `A`, the bounds; `C`, `d` for least squares), one solve with the face
  factor that the solver holds.
- `Solver.update(H=..., A=...)`: new matrices of the same size with a warm start, for
  sequential quadratic programming and time-varying models.
- `Solver.update_hessian(V, g)`: `H + Σ g_k v_k v_kᵀ` with the factor updated, `O(n²)` per term.
- `Options.predict` and the event count `prediction_solves` (see Changed).

### Fixed
- After a solve that ended in a restart, the next solve started from a factor with the weight of
  the restart. The factor is now built again.
- `Solver.update` with one bad argument raises and changes nothing; before, the arguments
  checked earlier in the same call stayed applied.

### Changed
- **Block changes with many rows.** At a cold start, or when the start violates a row, a QP
  with rows first predicts its working set by a few Newton solves that change many rows and
  bounds each. Cold solves with many active rows are 3–5× faster, and Phase I is rarely
  needed. `Options(predict=False)` gives the previous path. Iteration counts of cold solves
  change (`docs/decisions/M14-block-changes.md`).
- Least squares uses the core's own factorization: a tall `C` is held as its dyadic QR
  `UᵀDU`, and `CᵀC` and `|C|ᵀ|C|` are no longer stored. For `n = 1000`: 35–43% less memory and
  14–40% faster solves; setup is 1.5–3× slower. Results agree to rounding.

## [1.1.0] - 2026-12-23

A compatible release: new data through `update(d=...)`, and far better convergence on badly
scaled problems.

### Added
- `Solver.update(d=...)`: a new target for a least-squares problem, with a warm start. For a
  `C` with more rows than columns the compressed target comes from the triangle and `C`
  (corrected seminormal equations, no `Q`); a near rank-deficient `C` is factored again.

### Changed
- Badly scaled and nearly singular problems converge far better (ROADMAP §6.6), with the default
  `prox_rho=None` only: `H` is solved directly whenever it is positive definite beyond rounding
  (`H ⪰ 1e-11·max|H|·I`; float32 `1e-5`) instead of only if `H ⪰ 1e-6·max|H|·I`; the proximal
  loop shrinks its weight while the passes converge slowly (float64); and a numerical error
  allows a second restart (`Result.restarts` can be 2). On the test sets rescaled by random
  `10^±3` factors, 137 of 143 problems are solved instead of 123, in 3× fewer iterations; none
  that was solved before is lost. Solutions within the tolerances may differ from those of 1.0.0.
- Faster, same results bit for bit: rebuilding the factor takes its rows four at a time (dense
  problems: 1.35–1.5× faster rebuilds, sparse ones a few percent), and the scaling loop compares
  instead of calling `max` (about 1.7× faster, noticeable in one-shot solves of small problems).

### Removed
- The trial port of four kernels to another language under `experiments/` (never part of the
  package; its measurements are kept in ROADMAP §11.2).

### Documentation
- README, user guide, roadmap and master plan brought up to date with the code.

## [1.0.0] - 2026-12-22

The public interface is now stable and follows semantic versioning (`docs/user-guide.md`,
"Public API").

### Highlights
- **Dense and sparse problems.** `H`, `A` and `C` may be scipy sparse matrices or
  `nppro.CsrMatrix`; they are stored by rows and give the results of the same data dense. The
  factorization is dense: sparsity saves memory for the data, not time.
- **Least squares** with the factor kept (`solve_ls`), accurate to `κ(C)` instead of `κ(C)²`.

### Added
- Sparse data: `H`, `A` and `C` given as scipy sparse matrices (anything with `tocsr()`) or as
  the new `nppro.CsrMatrix` are kept sparse by `Problem` (a read-only canonical `CsrMatrix`;
  scipy stays optional) and stored by the solver by compressed rows: `A` as `_core/data.Csr`
  with no dense block in the workspace, `H` as a third storage of the metric. Scaling, the KKT
  and certificate measures and `PresolvedProblem.save`/`load` read them sparse; presolve and
  the least-squares factor read a dense copy while they work, and the reduced rows of a sparse
  `A` are sparse again. The results are bitwise those of
  dense input (296 test-set solves, `tests/test_sparse.py`). The face factor stays dense, so
  this is not yet a speed-up: on the dense test sets a solve with `A` by rows takes 0.9× to
  1.1× the dense time (median per set), at most 1.9× (`docs/decisions/E3-data-access.md`); a
  mostly dense `H` given sparse costs about 1.8×. `nppro.compile(sparse=True)` also compiles those paths.
- Least squares with the factor kept: `solve_ls(C, d, …)` (with `presolve=True` if wanted) and `Problem(None, f, …, C=…, d=…)`
  for `½‖Cx − d‖² + fᵀx`. The solver computes the gradient as `Cᵀ(Cx − d)`, factors the face
  by a row-by-row dyadic QR of `C`, and refines the optimum by corrected seminormal steps: the
  solution is accurate to about `κ(C)·ε` up to `κ(C) ≈ 10⁸`, where the same problem given as
  `H = CᵀC` loses `κ(C)²ε` and fails from `κ(C) ≈ 10⁶` (`docs/decisions/M13-least-squares.md`).
  `Problem.qp_f` is the linear term of its QP form, `f − Cᵀd`.
- Least squares, speed: a tall fit (`mc > n`) is reduced once to the triangle of `[C | d]`
  (R-only QR, no `Q`), a low-rank fit (`4·mc ≤ n`) is read through `C` without an `n × n`
  array, and `nppro.compile()` compiles the least-squares path. Low-rank fits solve up to
  2.5× faster than the same data as a QP.
- `benchmarks/compare.py`: the Maros–Mészáros problems at 1e-9 with nppro and 15 other solvers
  (Clarabel, CVXOPT, DAQP, ECOS, HiGHS, jaxopt OSQP, KVXOPT, OSQP, PIQP, ProxQP, QPALM, qpax,
  quadprog, SCS, SIP) on one machine, each judged by the benchmark's measures. On every merge to
  `main` the Benchmarks workflow runs it and redraws its performance profile (shown in the
  README) and the time plot (`benchmarks/plot.py`).

### Changed
- A sparse `H`, `A` or `C` is no longer converted to a dense array: `Problem.H`, `.A` and `.C`
  are then a `CsrMatrix` (code that indexes them as arrays can use `.toarray()`), and
  `SparseInputWarning` is raised only where a copy is still made dense (presolve, least-squares
  factor) or for an object with `toarray()` but no `tocsr()`.
- The helper methods of `Options` and `PresolveOptions` (`primal_tolerance`, `dual_tolerance`,
  `relative_tolerance`, `internal_primal_tolerance`, `proximal_weights`, `iteration_limit`,
  `direction_tolerance`) are private now. The fields are unchanged.
- Every read of `H` by the compiled core goes through the new module `_core/metric.py` (results
  bitwise unchanged); `ldl_inplace` and `definiteness` moved there from `_core/kernels.py`. A
  test keeps the core from reading `H` directly, so that another storage of the quadratic term
  (a factor `C` with `H = CᵀC`) replaces one module.
- Constants named and their rounding model made explicit (results bitwise unchanged): one
  `kernels.ROUNDING` for every test that tells a computed value from zero (the γₖ worst case
  stays for the stopping floors), `face.RESTORE_FLOOR` as its measured exception, and the
  refinement factors and the low-rank switch of `solve_ls` as named constants in `api.py`.
  `metric.py` chooses the storage without generated code (`exec`).
- Every read of `A` by the compiled core goes through `_core/data.py` (results bitwise
  unchanged): loops over a row's or a column's entries, single entries, Phase I's κ column and
  the whole-matrix products. A test forbids any other read, so a sparse storage of `A`
  replaces one module (MASTER_PLAN E3, `docs/decisions/E3-data-access.md`).

### Fixed
- A free residual above the threshold is accepted as rounding only below a componentwise
  bound of its rounding error, `max_F γ·(|H+ρI||x| + |fk| + |Ā|ᵀ|λ|)_i`
  (`rules.residual_floor_free`), not only below the norm bound `γ·max|A|·‖λ‖₁`, which charges
  every component with every multiplier. On QSCAGR25 the norm bound accepted a genuine
  slope along the free directions as rounding: stationarity 1.2e-7 at 1e-9, `SUBOPTIMAL`;
  now 2.2e-11, `OPTIMAL`.
- A refinement of a free residual below its rounding floor is a polish, not a move: it no
  longer activates constraints. If a constraint would block the full Newton step, or at a
  degenerate point the virtual ratio test would take the step, the residual is accepted
  instead. Its noise rates had fixed and released a variable in turn on QFORPLAN at 1e-9, a
  three-iteration cycle ending in `NUMERICAL_ERROR` (stationarity 3.7e5); it now ends
  `SUBOPTIMAL` within the rounding of the measures (stationarity 5.6e-9).

## [0.2.0] - 2026-12-17

### Highlights
- **Rank decisions on nearly dependent rows** no longer trust a pivot that cancelled: a row
  is admitted to the factor on a sum of squares, from its explicit residual (corrected
  seminormal equations), with the factor's representation and its sparsity unchanged. QCAPRI,
  which looped until the iteration limit in 0.1.3, is solved.
- **Proximal loop** (semidefinite `H`): passes that keep their face jump along the direction
  of zero curvature; QFORPLAN stops after 45 passes instead of 7 600.
- Maros–Mészáros (dense subset), as measured by CI: solved at 1e-6 60 → 61 of 62, at 1e-9
  47 → 50; QFORPLAN at 1e-6 and QPCBOEI2 at 1e-9 stop within the rounding of the measures.
  MPC 64/64 and free-for-all 21/22 and 20/22, unchanged. Total time at 1e-9 −35 %
  (`docs/decisions/M13-csne-pivots.md`).

### Breaking
- `Status.OPTIMAL_INACCURATE` is renamed `Status.SUBOPTIMAL` (value `"suboptimal"`): a KKT point
  whose unscaled residuals still miss the tolerance after refinement. The old name read as a
  contradiction. Code that compares against the old name or its string must change.

### Changed
- The proximal loop (semidefinite `H`) extrapolates along a direction of zero curvature: when
  a pass kept its face, the following passes would repeat its step until a constraint blocks
  it, so the centre moves there at once (one step short, and not past the minimum of the
  objective along the direction). QFORPLAN took 7 600 passes and hit the iteration limit; it
  now stops after 45 passes at its rounding floor (`SUBOPTIMAL`, 3 057 iterations instead of
  26 010). QUADCMPC2 at 1e-9: 97 → 52 iterations. No other problem of the three test sets
  changes.
- The engine accepts a free residual `φ` between its threshold and the rigorous rounding floor
  of its evaluation only once a refinement on the face no longer halves it. The floor is a
  worst-case bound that the actual error mostly stays far below, so faces were taken as
  minimized too early. QCAPRI at 1e-6: from the iteration limit (26 015 iterations, a loop
  that re-entered the same face) to `SUBOPTIMAL` at its rounding floor in 3 982; PRIMALC8 now
  solved at 1e-9 (duality gap 4e-7 → 1e-10); Maros–Mészáros at 1e-9: 47 → 48 solved.
- A row's insertion pivot no longer trusts a cancelled difference `‖z‖² − ‖t‖²`. When a
  pivot the block accepts falls below 1e-4 of `‖z‖²`, the block is decided on explicit residuals
  `x − Xc` instead, with one correction (corrected seminormal equations), and a pivoted
  Gram–Schmidt within the block, so every pivot is a sum of squares. The representation of
  the factor is unchanged (`X` sparse, the dyadic factor of `XᵀDX`). QCAPRI is now solved
  at 1e-6 (was `SUBOPTIMAL`); at 1e-9, QADLITTL, QSHARE2B and QSHARE1B are solved
  (Maros–Mészáros 48 → 50), and QPCBOEI2 stops within the rounding of the measures
  (below). The difference formula's false verdicts were
  exactly dependent rows accepted with pivots just above `τ_dep²`; rejections stand, so the
  dependent rows re-tested at every transition stay cheap. Total time unchanged at 1e-6,
  -35 % at 1e-9; geometric mean +5 to +9 % on Maros–Mészáros, from changed paths
  (`docs/decisions/M13-csne-pivots.md`).
- An active row that `face.prove` shows to move with the direction but whose Schur pivot is
  still below `eps` times its size becomes `DEP_UNRESOLVED` and is not proven again until the
  face grows. Before, it was proven and rejected at every iteration, with no change of the
  iterate, until the cycle detector ended the run. Found on a new family of small problems
  with nearly dependent tight rows (`experiments/near_dependent`, test
  `test_near_dependent.py`): at `δ = 1e-7`, 104 → 160 of 200 solved cleanly. No problem of
  the three test sets changes.

### Changed (benchmarks)
- The regression gate (`benchmarks/report.py`) judges a `SUBOPTIMAL` point by the benchmark's
  measures and their rounding floors, as it judges an `OPTIMAL` one: within the floors of the
  level, the loss is reported as undecidable, not failed (`benchmarks/testsets.py` now records
  the measures of a `SUBOPTIMAL` point). QPCBOEI2 at 1e-9 stops at a duality gap of 3.7e-9 on
  an objective of 8.2e6, two units in the last place; whether nppro calls that `OPTIMAL`
  depends on the platform and the order of operations.

### Changed (documentation)
- The *Package layout* section of the README is generated from the first lines of the module
  docstrings (`tools/readme_layout.py --update`) and lists every module and package; it had
  missed 25 modules, `core/`, `convex/` and `discrete/` among them, and still named the old
  `testing.py`. A note explains `_core` (the implementation) against the `core` and `convex`
  layers.
- `tests/test_docs.py` fails when the layout block is stale, when a module lacks a docstring,
  and when the README or a document in `docs/` names a repository path that does not exist.
  CI lints `tools/` with `src` and `tests`.

## [0.1.3] - 2026-12-16

### Highlights
- **Projected path search with affine rows** (the paper's Alg. 1): one Newton solve follows
  the projected path through every bound and row it meets. QPs with few active rows solve
  2–5× faster; in the paper's oscillating-masses MPC the largest warm-started step takes 16–22
  iterations instead of 135–216, and the worst case of warm starts is no longer worse than a
  cold start (9–23 against 8–22 iterations over 20 configurations).
- **Degenerate points resolved exactly** by a virtual perturbation (Wolfe; the lexicographic
  rule in effect) instead of bound perturbation and Bland's rule: no working set repeats.
  Maros–Mészáros (dense): the same problems solved, geometric mean time −21 %, total time
  halved, restarts 10 → 2.
- `Solver()` setup 2.5× faster on small problems.

### Breaking (alpha API)
- `Result.stats` / `nppro.result.STAT_NAMES`: `perturbations` and `bland_steps` are replaced by
  `degenerate_points` (virtual perturbations entered) and `virtual_steps` (zero-length steps
  blocked by a virtual slack); `Result.events` has the new keys.

### Changed
- Degenerate points (ROADMAP §6.4): at the first step that does not lower the objective, the
  constraints tied at the point (and the dependent active rows) get distinct virtual slacks and
  block in that order while the real point stays put; ties inside that problem get slacks of
  the next level; rates at the noise floor neither block nor tie. Every step of the local
  problem makes progress, so no working set repeats, and nothing has to be restored.
  Maros–Mészáros (dense): the same problems solved at 1e-6 and 1e-9 (QISRAEL and QPCBOEI2
  trade places at 1e-9, both below their rounding floor), geometric mean −21 %, total
  29.2 → 14.6 s, restarts 10 → 2 (QSCSD1 3.7 → 0.36 s, QSCORPIO 1.7 → 0.6 s, CVXQP3_S
  42 → 7 ms). MPC +2 %, free-for-all +1 %; degenerate random QPs about 15 % slower (ties
  are activated one per Newton solve).
- The projected path search runs on QP faces with active and inactive affine rows, not only
  on box QPs: one Newton solve activates every bound and row the path meets, the direction
  projected in the Euclidean metric onto all of them (`_core/path.py`; ROADMAP D4, §4.3). The
  path keeps the Gram factor of `ĀĀᵀ` (downdated and bordered), `N = H̃Āᵀ` and `Z = AĀᵀ` for
  its duration only; corrections come from the exact residual `Ā d`. It is used while the
  projection holds at most `n_F/8` rows (32 at most), every active row is in the factor and
  the point is not degenerate; otherwise the ratio test stops at the first breakpoint. Cold
  solves with few active rows take 12–30 iterations instead of 110–250. Rows tied at a path
  event are activated together, as after a ratio-test step.
- A pass with no affine row (box QP, positive or semidefinite `H`) follows the thesis'
  projected line search to the first local minimizer of the path (Euclidean projection by
  zeroing `d_i`): cold box QPs take 7–14 iterations where they took about one per active
  bound (up to 394 at n = 400), 1.4–12.6× less time; warm solves unchanged.
  `rules.move_to` and `rules.breakpoint_of` are public; the profile gains a `path` part.
- The golden corpus (`tests/golden/problems`) is re-recorded for these changes and the new
  event names (same optima; qp_12_6, qp_30_20_eq and psd_20_10_rank12 take other paths).

### Added
- Node operations of `Solver` for a branch-and-bound layer: `set_bounds(idx, lb, ub)` (one
  branching decision, `O(len(idx))`), `snapshot()` / `restore()` (`NodeState`: the iterate and the
  working set, no factor), `fork()` (an independent solver sharing the scaled `H`, the scalings
  and the presolve map), and `reserve_checkpoints()` / `checkpoint()` / `rollback()` (a copy of
  the whole state including the factor into a preallocated slot, no allocation).
- `Result.stats` and `Result.events`: event counts of the solve (iterations that released
  constraints, zero-length steps, degenerate points, virtual steps). They only count; the
  solver never reads them. The user guide documents them with the other diagnostic fields.
- `nppro.core` and `nppro.convex`: façade packages over the existing modules (the top-level
  imports are unchanged and are the same objects); `tests/test_architecture.py` enforces the
  layering on the import graph (MASTER_PLAN phase E0).
- `nppro.core.propagate`: bound tightening from row activities for `nppro.discrete` (integer
  rounding, infeasibility detection, infinite terms counted), in place, no allocation.
- `nppro.discrete.tree` (internal, stage P): a reference branch and bound over the node
  operations, with BnB-DAQP's search rules, switchable start strategy, child bound,
  integers-last order, reduced-cost fixing and binary regularization, and a per-node log.
  `nppro.testing.miqp`: seeded families (random MIQP, hybrid MPC, cardinality portfolio) and a
  brute-force oracle. `benchmarks/node_study.py` and `docs/decisions/E1-node-solve.md`: the E1
  node-solve study (same tree as BnB-DAQP: equal node counts, 3.5 to 4.1 times its iterations
  per node on the primal route).
- Golden artifacts for the C++ translation, three kinds, all raw little-endian arrays plus JSON:
  problems with reference results (`nppro.testing.golden`, `tests/golden/problems`), recorded
  face-factor operation sequences replayed bitwise (`nppro.testing.golden_face`,
  `tests/golden/face`), and the per-iteration structure of the engine
  (`nppro.testing.golden_trace`; opt-in replay: `NPPRO_GOLDEN_TRACE=1`).
- Documentation: `docs/paper-differences.md` (the implementation against the paper draft: what
  is missing, fixed, extended); the user guide gains *Degenerate problems* and *Diagnostics*.
- Benchmarks: `benchmarks/vs_active_set.py` (nppro against DAQP and quadprog, the measurement
  behind the *done when* of M8; results of 2026-12-16 in `benchmarks/results/`),
  `benchmarks/warm_budget.py` (warm start with an iteration budget; no safeguard was needed).
- Project icon in `docs/assets/` (SVG and PNG, light and dark, a social preview); the README
  shows it.

### Removed
- The bound perturbation and Bland's rule: `rules.perturb_bounds`, `unperturb_bounds`,
  `activate_tied`, the Bland options of `ratio_test`, `activate` and `release_one`,
  `engine.N_STALL` and `N_PERTURB`. The workspace buffers `lo0`, `hi0` are now `vslack`, `vside`.

### Performance
- `Solver()` setup is 2.5× faster on small problems (116 → 45 µs for n = 2–16): the workspace
  carve computed the size of each of its ~40 views with `np.prod`; plain integer arithmetic now.

### Internal (no change of results)
- Long functions split along their stages: `face._add_rows` (a driver over blocks of candidate
  rows and one kernel per stage: `_block_y`, `_block_s`, `_block_schur`, `_block_pivot`,
  `_block_write`), `face.newton_direction` (`_forward`, `_project`, `_backward`),
  `path.search` (`_lazy`, `_explicit`, `_finish`), `propagate` (`_activity`, `_implied`,
  `_widen`, `_gains`, `_done`), `discrete.branch_and_bound` (`_prepare`, `_resume`,
  `_branch_variable`, `_children`, `_park`, `_result`). Bitwise unchanged; time 0.98–1.00.
- Code review: one tie test for every activation (`wset.toward`, `wset.at_bound`); one
  objective and one progress (stall) rule for both step routes (`rules.objective`,
  `rules.made_progress`); `engine._step` holds the step of an iteration (inlined,
  `_jit.jit_inline`); one segment rule and one breakpoint helper per constraint family in
  `path.py`; `propagate._term`. ROADMAP §7.1 records the cost of a compiled call (about 10 ns
  per array argument, 0.5 µs with the workspace) and the rules that keep the hot path cheap.
- Data-access layer `_core.data` (`row_dot`, `row_dot_abs`, `row_dot_gather`,
  `row_dot_gather_abs`, `row_gather`, `row_gather_axpy`, `row_norm1`, `column`): the loops over a
  row of `A` in `rules`, `face` and `certificate`, same summation order; a test pins the
  remaining direct accesses of `A` so they can only decrease.
- `tests/test_translation_lint.py`: the numba core is checked for translation readiness (a short
  whitelist of numpy calls, no library reductions or matrix products, no recursion).
- Experiments recorded and not adopted: local repair of the `fix_var` breakdown
  (`experiments/fix_var_repair/`).

### CI
- The qpbenchmark test sets are regression tests (`.github/workflows/benchmarks.yml`,
  `benchmarks/report.py`): each set is solved at 1e-6 and at 1e-9 with absolute tolerances
  equal to the level, and a problem solved in `benchmarks/results/baseline.json` that is not
  solved now fails the job, unless the miss is within the rounding error of the benchmark's
  measures (`testsets.rounding_floors`). The check runs on pull requests that change the
  solver, the benchmarks or the dependencies, and by hand; on `main` the baseline ratchets up and
  CI rewrites the results table and the time plot in the README when the solved sets change.
- CI installs from `uv.lock` only (`UV_LOCKED`): a stale lock fails the job instead of being
  re-resolved. The lock now covers Python `>= 3.12`; the benchmark tools are the locked group
  `testsets`, and the three test-set repositories are fetched at pinned commits. The weekly
  scheduled runs are gone: updating a dependency is `uv lock --upgrade` in a pull request.
- The benchmark job left `ci.yml`: it gated on solved counts, which a new solve could offset
  against a lost one, and judged the 1e-9 column of the README on runs made at 1e-6.

## [0.1.2] - 2026-12-09

### Changed (code review, no change of results)
- Every iteration count and status of the three dense test sets is identical to 0.1.1 with the
  dyadic factor; times are within noise.
- `Result.updates` and `Result.refactorizations` count every engine run of a solve (Phase I,
  proximal passes, a discarded attempt, refinement): the engine adds them up in one place
  instead of the proximal loop and the solver summing per-run counters.
- The release decision is one function (`rules.release_constraints`) instead of a block of the
  engine loop.
- The profiled engine parts, their indices and the timers live in one module
  (`_core/profile.py`) instead of three.
- `nppro.testing.random_qp` gains `dependent_rows` (active rows that are combinations of
  other active rows), `near_rows` (inactive rows with a slack at or below the tolerances) and
  `coupling` (`"mmatrix"` or `"mixed"`: `s·I − B` with dense `B`); the defaults draw exactly
  the problems of earlier versions.
- `Options(verbose=True)` prints `Result.summary()`, one line per solve (the option did
  nothing before); `Result.summary()` is new.
- Removed: the single-row `face.remove_row` (the engine uses `remove_rows`), the dense
  reference factor moved from the package to `tests/`.

### Fixed
- Documentation that contradicted the code: a `tol_primal` looser than the default has no
  effect (it was said to loosen the acceptance checks); `max_iter` is a budget per run (Phase
  I, a restart and each refinement solve get it anew), not per solve; `prox_rho` is relative
  to the largest entry of the scaled `H`; `solve_qp` accepts a semidefinite `H`.

### Changed
- The face factor is dyadic (square-root free, `UᵀDU`, the weights on the diagonal) and is
  kept up to date by dyadic rotations (V. Peterka's dyadic reduction, the NPPro paper's
  appendix A) instead of a Cholesky factor and Givens rotations; the Schur factor's downdate
  computes its weights from sums of positive terms. Measured on maintained face factors: the
  same or smaller reconstruction and solve errors at every condition number up to 1e14, up
  to half in float32 (`experiments/dyadic`).

### Added
- `Result.restart_iterations` and `Result.restarts`: the iterations of a first attempt that
  failed numerically and was discarded for a restart, and how many restarts there were.
  `Result.iterations` still counts the last attempt only, so the work of a solve is
  `iterations + phase1_iterations + restart_iterations`. `benchmarks/testsets.py` reports
  it (`it=445+2659`): on Maros–Mészáros the discarded attempts were most of the work of the
  restarted problems.
- `benchmarks/oscillating_masses.py`: the closed-loop MPC benchmark of the NPPro paper
  (oscillating masses, horizons 5 to 50, warm start through `Solver.update`), with maximum
  and mean iterations and solve time against the solvers available through qpsolvers.

## [0.1.1] - 2026-12-08

### Fixed
- A Ctrl-C or time limit that arrives during the refinement of an `OPTIMAL` result is no
  longer hidden by the solve that undoes the refinement (the result was `OPTIMAL_INACCURATE`
  instead of `INTERRUPTED` / `TIME_LIMIT`).

### Changed
- `Problem` accepts a Hessian that is symmetric up to a relative 1e-6 (was 1e-10) and uses its
  symmetric part, as other solvers do with data that went through a file or a product.
- The working set is a property of the iterate: `ws` holds only membership and bound side,
  dependency is measured per face (`dep`), rows are inserted into the face factor in one
  canonical, rank-revealing order (fixes the dependent-row failures of M9 item 5).
- A row judged dependent by its pivot that the search direction moves is checked against its
  combination of the factor rows and joins the factor when its motion is its own (before,
  the step could carry it past its bound). A step that does not lower the objective counts
  toward the stall limit, full Newton steps included. Maros–Mészáros dense: 60/62 at 1e-6.
- Variables and affine rows are treated as one family of constraints: one ratio test, one
  activation, one release and one bound perturbation (internal; same results on the
  benchmark sets at 1e-6, same speed).
- Internal tidy-up with identical results (all 148 benchmark problems: same iterations and
  residuals): the workspace is carved from three buffers instead of 44 allocations, every
  working-set change goes through `wset.set_code`, one row-insertion routine, one "at a
  bound" margin (`wset.margin`). CI requires 58 of 62 Maros–Mészáros problems (was 56).

## [0.1.0] - alpha

First public version.

### Added
- `solve_qp`, `solve_lp`, `Solver` (static workspace, `update`, warm start), `Problem`, `Options`,
  `Result`, `Status`; dense convex QP (positive definite or semidefinite) and LP with box and
  affine constraints; one engine for QP, LP and Phase I.
- `presolve` (empty and singleton rows, parallel rows) with `save`/`load`.
- Farkas and ray certificates with independent checkers (`certificate_residuals`, `kkt_residuals`).
- `Status.OPTIMAL_INACCURATE`: `OPTIMAL` guarantees the tolerances on the unscaled problem.
- Exact cycle detection (a cycling run ends as `NUMERICAL_ERROR` "cycling" and is restarted once).
- Ctrl-C support (`Status.INTERRUPTED`); `time_limit`.
- `nppro.compile(dtypes)` to compile ahead of the first solve (about 50 s for all paths).
- float32 mode; Ruiz scaling by powers of two; `n = 0` problems.
- Python 3.12-3.15 on Linux, macOS and Windows; the compiled core releases the GIL.

### Notes
- Sparse input is converted to dense (warning above 4e6 elements, refused above 4e8); sparse
  storage is planned.
- Maros-Meszaros dense subset: 57 of 62 problems solved at 1e-6 by the benchmark's own measures;
  MPC 64/64; free-for-all dense 21/22 (ROADMAP).
