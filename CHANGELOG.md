# Changelog

All notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/);
versions follow [Semantic Versioning](https://semver.org/) (before 1.0 any minor version may change the API).

## [Unreleased]

### Changed (degeneracy)
- Degenerate points are resolved by a **virtual perturbation** (Wolfe 1963; the lexicographic
  rule in effect) instead of a real perturbation of the bounds followed by Bland's rule. At the
  first step that does not lower the objective, the constraints tied at the point (and the
  dependent active rows) get distinct virtual slacks and block in that order while the real
  point stays put; ties inside that problem get slacks of the next level. Every step of the
  local problem makes progress, so no working set repeats, and nothing has to be restored
  (ROADMAP §6.4). Maros–Mészáros (dense): the same problems solved at 1e-6 and 1e-9, the
  geometric mean time −21 %, the total time halved, restarts 10 → 2 (QSCSD1 3.7 → 0.36 s,
  QSCORPIO 1.7 → 0.6 s). MPC and free-for-all unchanged. Degenerate random QPs take about 15 %
  longer (ties are activated one per Newton solve).
- `Result.stats` / `STAT_NAMES`: `perturbations` and `bland_steps` are replaced by
  `degenerate_points` (virtual perturbations entered) and `virtual_steps` (zero-length steps
  blocked by a virtual slack). The golden manifests are re-recorded with the new names;
  qp_12_6, qp_30_20_eq and psd_20_10_rank12 take other paths (same optima).
- Removed: `rules.perturb_bounds`, `unperturb_bounds`, `activate_tied`, the Bland options of
  `ratio_test`, `activate` and `release_one`, `engine.N_STALL` and `N_PERTURB`. The workspace
  buffers `lo0`, `hi0` are now `vslack`, `vside`.

### Added (benchmarks)
- `benchmarks/vs_active_set.py`: nppro against DAQP and quadprog on the dense test sets, the
  measurement behind the *done when* of M8 (results of 2026-12-16 in `benchmarks/results/`).

### Performance
- `Solver()` setup is 2.5× faster on small problems (116 → 45 µs for n = 2–16): the workspace
  carve computed the size of each of its ~40 views with `np.prod`; plain integer arithmetic now.

### Changed (CI)
- The benchmark check against `benchmarks/results/baseline.json` also runs on pull requests that
  change the solver, the benchmarks or the dependencies, and by hand; a newer push cancels a
  running check. Before, a regression showed only after the merge.

### Changed
- The projected path search (the paper's Alg. 1) now runs on QP faces with active and inactive
  affine rows, not only on box QPs: one Newton solve activates every bound and row the path
  meets, the direction projected in the Euclidean metric onto all of them
  (`_core/path.py`; ROADMAP D4, §4.3). The path keeps the Gram factor of `ĀĀᵀ` (downdated and
  bordered), `N = H̃Āᵀ` and `Z = AĀᵀ` for its duration only; corrections come from the exact
  residual `Ā d`. It is used while the projection holds at most `n_F/8` rows (32 at most) and
  every active row is in the factor; otherwise the ratio test stops at the first breakpoint
  as before. Cold solves with few active rows take 12–30 iterations instead of 110–250
  (2–5× faster); the paper's oscillating-masses MPC benchmark needs at most 16–22 warm
  iterations instead of 135–216 at horizon 50. Solved counts of the test sets are unchanged.
- Rows tied at a path event are activated together, as after a ratio-test step.
- The golden corpus (`tests/golden/problems`) is re-recorded: qp_12_6 and qp_25_15_degenerate
  take fewer iterations, the LP problems are unchanged.

### Changed (long functions split along their stages, no change of results)
- `face._add_rows` (183 lines): a driver over blocks of candidate rows, and one kernel per
  stage on arrays: `_block_y` (`Y = U⁻ᵀĀᵀ`), `_block_s` (`S = U_S⁻ᵀXᵀY`), `_block_schur`,
  `_block_pivot` (the pivoted, rank-revealing `LDLᵀ`), `_block_write`.
- `face.newton_direction`: the three passes over `W` as `_forward`, `_project`, `_backward`.
- `path.search`: setup, then `_lazy`, `_explicit` and `_finish`, one function per state.
- `propagate`: `_activity`, `_implied`, `_widen`, `_gains`, `_done` (one exit instead of three).
- `discrete.branch_and_bound`: `_prepare`, `_resume`, `_branch_variable`, `_children`,
  `_park`, `_result`; the loop reads as the method.

Bitwise unchanged (golden corpus; test-set iteration counts; node logs of 36 trees and 200
propagations); time against the previous commit 0.98–1.00 (geometric mean, three test sets).

### Changed (code review, no change of results)
- One tie test for every activation (`wset.toward`, `wset.at_bound`): the ratio test's
  (`rules.activate`, `rules.activate_tied`) and the projected path's (variables and rows).
- One objective and one progress (stall) rule for both step routes: `rules.objective`,
  `rules.made_progress` (`rules.step`, `path.search`).
- `engine._step`: the step of an iteration in one place, the projected path or a ratio-test
  step with its activation (and the LP ray exit); inlined into `engine.iterate`
  (`_jit.jit_inline`), so the split costs no call.
- `path.py`: one segment rule (`_segment`) and one breakpoint helper per constraint family
  (`_var_breakpoint`, `_row_breakpoint`) for both states of the search; the vanished-direction
  threshold is a named constant (`VANISHED`).
- `propagate`: the range of one term `a·x` in one place (`_term`), used by both passes.
- Data-access layer: `data.row_gather_axpy` (`face.newton_direction`) and `data.row_norm1`
  (`rules.row_violation`); direct reads of `A`: `face` 4 → 3, `rules` 3 → 2.
- ROADMAP §7.1 records the cost of a compiled call (about 10 ns per array argument, 0.5 µs
  with the workspace) and the rules that keep the engine's hot path cheap.

All results are bitwise unchanged (golden corpus; test-set iteration counts); time is within
±1 % of the version before.

### Added
- `docs/paper-differences.md`: the implementation compared with the paper draft (what is
  missing, what is fixed, what is extended), linked from ROADMAP §10.
- `data.row_dot_gather` and `data.column` in the data-access layer.
- Ecosystem groundwork (`MASTER_PLAN.md` phase E0). `nppro.core` and `nppro.convex` are façade
  packages over the existing modules (the top-level imports are unchanged and are the same
  objects); `tests/test_architecture.py` enforces the layering on the import graph.
- Node operations of `Solver` for a branch-and-bound layer: `set_bounds(idx, lb, ub)` (one
  branching decision, `O(len(idx))`), `snapshot()` / `restore()` (`NodeState`: the iterate and the
  working set, no factor), `fork()` (an independent solver sharing the scaled `H`, the scalings
  and the presolve map), and `reserve_checkpoints()` / `checkpoint()` / `rollback()` (a copy of
  the whole state including the factor into a preallocated slot, no allocation).
- `Result.stats` and `Result.events`: event counts of the solve (iterations that released
  constraints, zero-length steps, perturbations, Bland steps). They only count; the solver
  never reads them.
- Golden artifacts for the C++ translation, three kinds, all raw little-endian arrays plus JSON:
  problems with reference results (`nppro.testing.golden`, `tests/golden/problems`), recorded
  face-factor operation sequences with codes and directions, replayed bitwise
  (`nppro.testing.golden_face`, `tests/golden/face`), and the per-iteration structure of the
  engine (`iteration, nF, K`, `nppro.testing.golden_trace`, `trace.json` in each problem
  artifact; the replay compiles the trace in and is opt-in: `NPPRO_GOLDEN_TRACE=1`).
- Data-access layer: `_core.data` holds the row kernels (`row_dot`, `row_dot_abs`,
  `row_dot_gather_abs`, `row_gather`) that replace the loops over a row of `A` in `rules`, `face`
  and `certificate`; same summation order, bitwise-identical results. A test pins the remaining
  direct accesses of `A` so they can only decrease, and another checks that block and
  one-at-a-time row insertion agree.
- `nppro.core.propagate`: bound tightening from row activities for `nppro.discrete` (integer
  rounding, infeasibility detection, infinite terms counted), in place, no allocation.
- `benchmarks/warm_budget.py`: warm start with an iteration budget and a cold fallback, evaluated
  on the closed-loop MPC; it did not improve the worst case, so no safeguard was added.
- `tests/test_translation_lint.py`: the numba core is checked for translation readiness (a short
  whitelist of numpy calls, no library reductions or matrix products, no recursion).
- Project icon in `docs/assets/`: a 5-edge polytope with level sets of the objective closing in
  on the active vertex. SVG and PNG, light and dark versions, and a 1280×640 social preview.
  The README shows it, switching to the dark version in GitHub's dark mode.
- The qpbenchmark test sets are regression tests (`.github/workflows/benchmarks.yml`,
  `benchmarks/report.py`): each set is solved at 1e-6 and at 1e-9 with absolute tolerances
  equal to the level, and a problem solved in `benchmarks/results/baseline.json` that is not
  solved now fails the job. A miss within the rounding error of the benchmark's measures
  (`testsets.rounding_floors`: `γ_k` times the sum of the magnitudes of the terms) is reported,
  not failed: QISRAEL's duality gap is 0 on one machine and 7.5e-9 (one ulp of its objective
  terms) on the CI runner, against a floor of 7.2e-6. On main the baseline ratchets up and CI
  rewrites the results table in the README, and the time plot of the Maros–Mészáros set at
  1e-9 (`benchmarks/plot.py`), when the solved sets change.
- `nppro.discrete.tree` (internal, stage P): a reference branch and bound over the node operations,
  with BnB-DAQP's search rules, switchable start strategy, child bound, integers-last order,
  reduced-cost fixing and binary regularization, and a per-node log of the counts of the solve.
  `nppro.testing.miqp`: seeded families (random MIQP, hybrid MPC, cardinality portfolio) and a
  brute-force oracle. `benchmarks/node_study.py` and `docs/decisions/E1-node-solve.md`: the E1
  node-solve study (same tree as BnB-DAQP: equal node counts, 3.5 to 4.1 times its iterations
  per node on the primal route).

### Changed
- A pass with no affine row (box QP, positive or semidefinite `H`) follows the thesis'
  projected line search: the whole piecewise linear path `P(x + αd)` of the Newton direction to
  its first local minimizer (`_core/path.py`, Euclidean projection by zeroing `d_i`), instead of
  stopping at the first bound and solving again. Cold solves of box QPs take 7–14 iterations
  where they took about one per active bound (up to 394 at n = 400), 1.4–12.6× less time in
  the measured cases; warm solves are unchanged. Passes with rows, LP and Bland's rule keep the
  ratio test. Results agree on 400 random problems (objective and status); iteration counts and
  golden iteration traces of box problems change by design. `rules.move_to` and
  `rules.breakpoint_of` are now public; the profile gains a `path` part.
- CI installs from `uv.lock` only (`UV_LOCKED`: a stale lock fails the job instead of being
  re-resolved), so a run depends on the code and not on the day. The committed lock had
  `requires-python >= 3.15`, so the 3.12–3.14 jobs ignored it; it now covers `>= 3.12`. The
  benchmark tools (`qpbenchmark`, `matplotlib`) are the locked group `testsets`, and the
  three test-set repositories are fetched at pinned commits. The weekly scheduled runs
  (new numpy/numba releases) are gone: updating a dependency is `uv lock --upgrade` in a pull
  request, which the matrix then tests.
- The benchmark job left `ci.yml`. It gated on solved counts (58, 64, 21), which a new solve
  could offset against a lost one, and judged the 1e-9 column of the README on runs made at
  1e-6.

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
