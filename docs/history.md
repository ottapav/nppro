# Milestones M0 to M14

The record of the work on the convex solver: what each milestone delivered, measured, tried and
rejected, as it was written at the time. Paths and names are those of that time. Section numbers
(§) refer to the [design](../ROADMAP.md).

Milestones M0–M10 are delivery steps. The algorithm's own Phase I (feasible
start) and Phase II (optimization) are different things and keep their names.
Dependencies: `M0 → M1 → M2 → M3 → M4 → M5 → M6`, then `M6 → M7 → M8 → M9`: reliability
on the benchmark test sets before speed, both before the release. M10 is optional.
Since 2026-12-16 M13 (finish the convex solver) comes before the mixed-integer work of the
master plan (E1 go/pivot, E2).

## M0 – Foundations ✅ (`17a0a67`)

`Problem`, `Options`, `Result`/`Status`, KKT oracle, planted QP/LP
generators, 41 tests, CI.

## M1 – Workspace, kernels, face factor ✅

- Runtime dependency `numba`; scipy moves to the test group (D1).
- `workspace.py`: the buffers of §5.1, `nbytes()`, views by active size.
- `kernels.py`: the kernel set of §4.4 with the signatures of §7.3. `W` is
  row-major; a micro-benchmark confirms it, because every kernel streams
  along rows.
- `face.py`: the operations of §4.2 with the contracts of §7.4, both metrics,
  dependency detection and `transition`.
- `tests/reference.py`: `ReferenceFace` (numpy, rebuilds on every operation).
- **Tests:**
  - Hypothesis state machine: random sequences of the five operations, with
    `solve` results equal to the reference after every step, in float64 and
    float32, in both metrics, with cond up to 1e3 (the gray-zone rule of §7.4
    handles near-dependent rows).
  - Dependent rows detected; downdate breakdown triggers a refactorization.
  - `transition` equals `reset` on the target face.
  - Zero allocation inside compiled code: the runtime allocation count of a
    compiled driver loop is independent of the number of operations.
  - The whole suite also runs once with `NUMBA_DISABLE_JIT=1` (96 % line
    coverage of the compiled core).
- **Result:** 91 tests, `mypy --strict` and ruff clean. A deep run of the state
  machine (1500 sequences × 40 steps) finds no mismatch.

## M2 – Box-QP engine and first public API ✅

- `rules.py` (box residual norms, release selection, box breakpoints,
  blocker activation) and `engine.iterate` (§6.3 with `m = 0`). The ws codes live
  in `workspace.py`.
- `start.box_start`: clips `x`, classifies `ws`, pins the κ slot, and reports
  `lb > ub` as infeasible.
- `api.solve_qp` for box-only problems. `m > 0` raises `NotImplementedError`
  naming M3, and an LP (`H` absent) names M4.
- `Options` holds only `max_iter` (default `5(n+m)+50`), `tol_primal`,
  `tol_dual` (dtype defaults, D7), `gamma_x`, `gamma_y`, `refactor_every`
  and `verbose`. Internal thresholds (`τ_dep`, `τ_tie`) are derived from the
  dtype, not exposed. `Options.presolve` is removed.
- `Result`: `working_set`, `updates`, `refactorizations`.
- `benchmarks/run.py`: random planted box-QP (n = 50…500, 30 % and 70 %
  active) and condensed box-MPC (n = 20…200); nppro vs quadprog, HiGHS and
  OSQP through `qpsolvers`; median of 7 timed calls after a warm-up (so JIT
  compile time is excluded); JSON with environment metadata in
  `benchmarks/results/`.
- **Result:** 126 tests (119 + 7 compiled-only with `NUMBA_DISABLE_JIT=1`,
  96 % line coverage). Stress runs: 300 random cases plus 400 float64
  (n ≤ 200, cond ≤ 1e5) and 400 float32, no failures. Baseline
  (`benchmarks/results/box_qp_20261207.json`): all four solvers reach
  relative objective gap ≤ 1e-6 on every problem; nppro is the fastest or
  within a factor of 2 of the fastest at every size (HiGHS is the closest at
  n = 500), and 2–5× faster than quadprog at n ≥ 200 (e.g. 3.3 vs 14.7 ms at
  n = 200, 51.6 vs 255 ms at n = 500, both with 70 % active). quadprog wins
  below n ≈ 50, where per-call overhead dominates.

## M3 – Affine constraints ✅

- `rules.py`: reduced gradient, chopped residual of rows (`β_A`), `release_rows`,
  `release_dependent`, Harris `max_step_rows` (fills `dy`), `step_rows`,
  `activate_rows`, `row_activity`, `row_violation`. `activate_blocking` keeps `y`
  consistent with its snaps.
- `engine.iterate`: independent Γx and Γy tests, rows in the same passes as bounds,
  `DEPENDENT` rows return to inactive after every release, the exit check
  of the row violation. `finalize` assembles `lam_A` and `lam_x = −(g + Aᵀlam_A)`.
- `start.row_start`: `y = Ax` and the row part of `ws` (`FIXED` equalities,
  active within tolerance); reports violated rows (`ROWS_VIOLATED`) or
  inconsistent bounds (`ROWS_INCONSISTENT`).
- `solve_qp(A=, lbA=, ubA=)` from a feasible `x0` (the default origin is checked).
  An infeasible start raises `NotImplementedError` naming the Phase I of M4;
  `lbA > ubA` returns `INFEASIBLE`. `Result.lam_A` and the row part of
  `working_set` are filled.
- **Tests** (`tests/test_solve_qp.py`, helpers in `tests/planted.py`):
  - planted QPs with `m` up to 60, degenerate multipliers and equalities,
    started at the solution, at a vertex of the feasible set (random LP via
    HiGHS) and between the two; solution and multipliers match the plant;
  - dependent active sets: scaled copies and sums of active rows, and a fan of
    40 rows through one point in R³ (`≥ m − n` rows end as `DEPENDENT`);
  - `m ≫ n`, `n ≫ m`, one-sided rows, float32, inconsistent rows, infeasible
    start, iteration limit;
  - the single-release path (`N_STALL = 0`, only under `NUMBA_DISABLE_JIT=1`);
  - the engine allocates nothing with rows either (compiled-only test).
- **Result:** 140 tests, 97 % line coverage with JIT off. Stress runs: 2 000
  float64 cases (n ≤ 120, m ≤ 200), 400 float32 cases, and 1 200 cases with
  redundant rows (85 % end with `DEPENDENT` rows), with no failure.
  Benchmark (`benchmarks/results/qp_20261207.json`, constrained MPC from the
  feasible origin): n = 200 with 400 state rows takes 17 ms against 37 ms for
  quadprog, 86 ms for OSQP and 123 ms for HiGHS. quadprog is
  still faster on small problems (n ≤ 50 in the box families, n = 20 with rows).
  The box benchmarks are unchanged.

## M4 – LP mode, Phase I, `Solver` ✅

- LP through the same `engine.iterate` (identity metric: `H` of shape `(0, 0)`), `UNBOUNDED`
  with a ray. The engine works on `fk` and `n' = n + 1` variables (κ's slot); the step
  is uncapped for an LP, and one constraint is released per pass (§6.4).
- `solve.py`: the driver of every solve. It clears the certificate, takes the box start and
  the row start (activity bounds, forcing rows), runs Phase I through the same engine when the
  rows are violated (§6.5), restores the problem, runs the main engine, repairs the
  multipliers of forced rows, and restarts once after a `NUMERICAL_ERROR` (§6.4).
- `start.py`: `phase1_setup`, `phase1_feasible`, `phase1_restore`, the forcing-row pass.
- `certificate.py` (§6.7): `farkas_ok`, `ray_ok`, `fill_multipliers`, `fill_ray`, `repair`,
  `force_row`. The `cert` buffer in `Workspace` (footprint `12n' + 7m`),
  `Result.certificate`, public `certificate_residuals` (`certificates.py`).
- `Solver(problem, options)`: allocates the workspace once, convexity check by Cholesky
  (`ValueError` if `H` is not positive definite; since M5 only if it is not convex), `solve(x0=None)`,
  `update(f, lb, ub, lbA, ubA)`, `memory_footprint`, warm start. Its results are read-only
  views of the solver's buffers; `solve_qp` and `solve_lp` return copies.
- Anti-cycling for degenerate LPs: progress-based stall counter, Bland mode, one-time
  `activate_tied`, the `NF == K` rule, a tighter `τ_dep`, an additive row-violation check
  and one restart (§6.4, §7.5).
- Generators `random_infeasible` (planted Farkas vector), `random_unbounded_lp`
  (planted ray), and an `implicit_fraction` option of `random_qp`/`random_lp`
  that plants forcing rows.
- **Tests** (`test_solve_lp`, `test_phase1`, `test_certificates`, `test_solver`,
  `test_rules`, `test_engine_allocation`):
  - LP against HiGHS: random, with infinite bounds, small-integer degenerate LPs (cycling
    traps), Phase I from infeasible starts; Bland mode forced on every pass (`N_STALL = 0`,
    JIT off only).
  - Every `INFEASIBLE` and `UNBOUNDED` result carries a certificate that
    `certificate_residuals` accepts; planted Farkas vectors and rays are found; corrupted or
    missing certificates are rejected by the checker, and a solve whose own check fails
    reports `NUMERICAL_ERROR`, not a false status (JIT off only).
  - Planted forcing rows are found and `FIXED`, and the repaired multipliers pass
    `kkt_residuals` on the original problem.
  - `Solver`: `update` equals a fresh solver, warm start is cheaper than a cold start,
    `x0` validation, non-positive-definite `H`, read-only views, ownership of one-shot results,
    status changes after an update, footprint equals `Workspace.nbytes`.
  - The compiled `core.solve` allocates the same number of runtime blocks whatever the
    amount of work: LP, Phase I, certificate paths, repeated `update`/`solve`.
- **Result:** ruff, ruff format and mypy `--strict` clean; 335 tests pass compiled (62 skipped
  by design), 385 pass with `NUMBA_DISABLE_JIT=1`, 96 % line coverage. Stress runs (scratch
  scripts, not in the repository): more than 6 000 float64 LPs agree with HiGHS with no
  failure; 4 000 planted infeasible and unbounded problems all end with a verified
  certificate; 1 200 forcing-row problems are all solved; the QP stress runs of M3 are
  unchanged. In float32 about 0.3 % of the LPs end in an honest `NUMERICAL_ERROR` or `MAX_ITER`,
  and none gives a wrong answer.
- **Known limitations** (candidates for M7): the drift of `DEPENDENT` rows is handled at
  exit and by one restart, not monitored inside the ratio test; float32 LPs are less
  robust than float64; the noise threshold of the ratio test is a heuristic; Phase I
  multipliers yield Farkas but never reducing certificates, so implicit equalities are
  found from forcing rows only; if a restart happened, the counters in `Result` are those of the last pass.
- Not done here: LP/Phase I benchmark families against HiGHS (`benchmarks/run.py`) and the
  tag `v0.1.0` (the version is 0.1.0 and the release workflow publishes to PyPI, §7.8).

## M5 – Semidefinite QP (proximal loop) ✅

- `_core/prox.py` (§6.6) is the main run of every solve; `solve.py` calls it after Phase I.
  `ρ` enters the engine as the shift of the metric: `recompute_gradient`, `finalize` and the
  snap of `activate_blocking` use `(H + ρI)`; the face factor already did.
- `Solver` setup: the two Cholesky attempts of D12 (`H ⪰ δ·max|H|·I` → direct, `H ⪰ −ρI` →
  proximal, else `ValueError`).
- `Options.prox_rho` (relative to `max|H|`; default two-stage `1e-6 → 1e-4` / `1e-3 → 1e-2`,
  chosen from data in §6.6); `Result.outer_iterations`; a `cnt[OUTER_ITER]` counter (footprint `4·9` bytes of
  counters); the iteration budget of a semidefinite problem is four times larger.
- `UNBOUNDED` for semidefinite QPs through `certificate.ray_ok(H, w, c, …)` on the
  normalized proximal step, tested every pass; `certificate.set_ray` stores it.
- Bland rules also for QPs with `ρ > 0` (§6.6, Degeneracy).
- Generators `random_psd_qp(rank=…)` (planted optimal value, `x*` not unique) and
  `random_unbounded_psd_qp` (planted ray in the null space of `H`).
- `benchmarks/prox_rho.py` and its result file.
- **Tests** (`tests/test_prox.py`, allocation tests in `tests/test_engine_allocation.py`):
  - positive definite QPs and LPs take exactly one pass; an infeasible problem none;
  - 80 random semidefinite QPs (rank 0 to n−1, with Phase I, degenerate and equality
    variants) reach the planted optimal value and pass the KKT oracle; `x` is not compared;
  - 40 unbounded semidefinite QPs return `UNBOUNDED` with a ray that
    `certificate_residuals` accepts; a ray blocked by curvature is not reported;
  - the convexity band follows `prox_rho`; indefinite `H` raises `ValueError`;
  - the iteration budget is shared by the passes; `update` + `solve` on a semidefinite solver;
    float32; option validation;
  - proximal passes allocate nothing beyond the first (the number of runtime allocations
    does not depend on the number of passes).
- **Result:** the stress set of §6.6 (3 000 float64 and 1 000 float32 semidefinite QPs, not the
  test cases) ends `OPTIMAL` in all but one case (the 164-pass case that hits the budget); the
  positive definite stress runs of M3 and M4 are unchanged (float32: 0 of 400 failures, mean 11.0
  iterations, as before M5). Mean passes 2.4 (float64 `1e-4`), 2.4 (float32 `1e-2`).
- **Not done:** the semidefinite MPC benchmark family against OSQP/HiGHS and an acceleration
  of the passes on a fixed face (M8).

## M6 – Presolve as a separate step (Sec. 3.1) ✅

Presolve is split into a structural part, which runs once in
`nppro.presolve()`, and a data map, which runs in `solve()`/`update()` at
O(n+m) with no allocation:

| Reduction | Structural part (once, from `A`) | Data map (each solve) | Postsolve (each solve) |
|---|---|---|---|
| Empty rows | find rows with no non-zeros, drop them | check `lbA_j ≤ 0 ≤ ubA_j`, else `INFEASIBLE` | `lam_A_j = 0` |
| Singleton rows | record `(j, k, a_jk)`, drop row `j` | merge `lbA_j/a`, `ubA_j/a` into the bounds of `x_k` (swapped if `a < 0`); remember which bound binds | if the row bound was binding, move `lam_x_k` to `lam_A_j = lam_x_k / a_jk` |
| Row normalization | `‖A_j‖`, store `A_j/‖A_j‖` in the reduced `A` | scale `lbA_j`, `ubA_j` by `1/‖A_j‖` | `lam_A_j = lam_scaled / ‖A_j‖` |
| Bound compatibility | – | `lb ≤ ub`, `lbA ≤ ubA`, else `INFEASIBLE` | – |
| Parallel rows (facial reduction, §6.7) | find rows that are multiples of each other (hash of the normalized rows), keep one | intersect the scaled bounds: equal → implicit equality (`FIXED`); crossing → `INFEASIBLE` with a two-row Farkas certificate | split the multiplier back by the scales |
| Bound tightening (3.2)–(3.5) | infeasibility check on the data given to `presolve()` | not repeated (O(nnz)) | – |

- `PresolvedProblem` holds the reduced `Problem`, the `PresolveMap` (index
  arrays and scales, all fixed-size) and `stats`. It is immutable and has
  `save()`/`load()` (`.npz`), so presolve can run offline.
- `PresolveOptions` switches each reduction on or off.
  `Options.presolve` was removed in M2: the solver never presolves,
  and the one-shot functions take a `presolve=` argument (default `False`).
- **Tests:**
  - `Solver(presolve(p))` and `Solver(p)` give the same `x`.
  - Postsolved multipliers pass the KKT oracle on the original problem.
  - `update()` through the map equals presolving the updated problem from
    scratch.
  - `solve()` on a `PresolvedProblem` is allocation-free, and its time
    differs from `Solver(p)` only by the O(n+m) map.
  - `save`/`load` round trip.
- **Done:** `src/nppro/presolve.py` (structure, `PresolvedProblem`, `.npz`) and
  `src/nppro/_core/presolve_map.py` (compiled data map, Farkas of the map, postsolve of
  multipliers, rays and working set). Variables are never removed; only rows are dropped or
  merged, so `x` keeps its meaning. `Solver` accepts a `PresolvedProblem`, takes original-size
  `update()` data and returns original-size multipliers and certificates, which
  `certificate_residuals` accepts on the original problem. 109 tests in `tests/test_presolve.py`.

## Review and benchmark status (2026-12-07)

The goal from here on: **solve every problem of the dense qpbenchmark test sets, to high accuracy,
as fast as possible**, with the code staying as structured and tested as it is. This review
measured where the solver stands against that goal; M7–M9 below are planned from it.

**Coverage** (`benchmarks/testsets.py`; results in `benchmarks/results/testsets_20261207/`).
Default options, each problem in its own process, a problem is *solved at tol* when the status
is `OPTIMAL` and the absolute primal residual, dual residual and duality gap that qpbenchmark
computes are all below tol.

| Test set | Problems | Solved at 1e-6 | Solved at 1e-9 | Statuses |
|---|---|---|---|---|
| Maros–Mészáros dense (n, m ≤ 1000) | 62 | 30 (48 %) | 26 (42 %) | 38 `OPTIMAL`, 17 `MAX_ITER`, 7 `NUMERICAL_ERROR` |
| MPC (LIPMWALK, WHLIPBAL, QUADCMPC) | 64 | 64 (100 %) | 60 (94 %) | all `OPTIMAL` |
| free-for-all dense | 22 | 20 (91 %) | 16 (73 %) | all `OPTIMAL` |

For scale, the stored qpbenchmark report of the Maros–Mészáros dense subset (other machine,
older versions, judged at tolerance 1 with default settings) has PIQP at 98 %, ProxQP 86 %,
HiGHS 73 %, and the active-set solvers DAQP 31 %, quadprog 32 %, qpOASES 24 %.

**Failure classes** (every miss falls in one of them; the small problems of each class become
the regression set of M7):

1. **Phase I** (20 of the 24 non-`OPTIMAL` results). 14 of the 17 `MAX_ITER` spend the whole
   budget in the Phase I LP (CVXQP1_S, CVXQP3_S, QE226, QBORE3D, QSHARE1B, QPCBOEI1, QPCBOEI2,
   QSCTAP1, QBANDM, QCAPRI, QSCORPIO, QSCAGR25, QSCSD1, QBRANDY), and 6 of the 7
   `NUMERICAL_ERROR` come from it (QFORPLAN, QGROW7, QSHARE2B, QSCAGR7, QISRAEL, QSCFXM1), most
   within 3–90 iterations. These problems are equality-heavy and degenerate (up to all rows
   equalities, `H` of rank 8–56 on most), with `|A|` entries up to 3e3. Phase I also rebuilds the
   factor far too often: one rebuild per 3–4 updates on most of them (912 in 3200 iterations on
   CVXQP1_S, 5640 in 16940 on QSCSD1); the cause is not yet diagnosed (suspected: dependency
   churn when `nF < K` in the identity metric, or the change limit of `face.transition`).
2. **Stagnation of the face solve** (DPKLO1, 4400 iterations without one factor update). After a
   full Newton step the free residual stays at 3.3e-9 while the threshold is 1e-9: the face
   solve has an accuracy floor above the tolerance, the engine takes the same full step forever.
   The projection goes through the normal equations of `X` (error `eps·κ(R_S)²`), and the
   "twice is enough" refinement of `face._refine_projection` runs only in the identity metric.
   The engine has no progress invariant that would notice.
3. **Stopping test vs. the benchmark's measures** (the 8 `OPTIMAL` results that miss 1e-6 on
   Maros–Mészáros, every miss on MPC and free-for-all). `tol_dual` is relative,
   `tol·max(1, ‖f‖, ‖g‖)`, the benchmark measures absolute residuals; and the proximal loop
   stops on `ρ‖x − x_k‖`, the dual residual, without looking at the duality gap, which for the
   proximal solution is about `ρ|(x − x_k)ᵀx|`. QUADCMPC1–4 meet 1e-9 in the residuals and miss
   it in the gap (3.9e-9 to 2.8e-8); PRIMALC1/2/8, QSTAIR, QPCSTAIR, QADLITTL miss 1e-6 in the gap;
   DUALC2/8 in the dual residual (‖f‖ large). ICULS0/1 (unconstrained least squares, `P` entries
   up to 3e14, rank 2) miss in the dual residual; no other solver of the stored report solves
   ICULS1 at all, and 1e-9 absolute may be below `eps·‖P‖·‖x‖`.
4. **Main run** (4 results): DPKLO1 (class 2), QPCBLEND (positive definite, `MAX_ITER` after
   835 iterations for n = 83, m = 74), QGROW15 (`MAX_ITER`, one rebuild per 5 updates like
   Phase I) and QBEACONF (`NUMERICAL_ERROR` after 9 proximal passes): diagnosed one by one once
   1–3 are fixed.

**Speed as the benchmark measures it.** qpbenchmark times the whole `qpsolvers` call, not
`Result.solve_time`. On the small problems that is mostly Python, not the method:

| Problem | nppro, whole call | of it build / solve | DAQP | quadprog |
|---|---|---|---|---|
| GNAR0 (n = 2) | 89 µs | 51 / 30 µs | 7 µs | 11 µs |
| LIPMWALK0 (n = 16) | 149 µs | 88 / 88 µs | 11 µs | 17 µs |
| WHLIPBAL0 (n = 50) | 191 µs | 105 / 97 µs | 79 µs | 53 µs |

Under cProfile the build splits about evenly between `nppro.Problem` validation (a dozen
`np.isfinite`/`np.all` reductions on tiny arrays) and `Solver` construction (26 workspace
arrays, two classification Cholesky factorizations of `H` in `prox.choose_weights`). The classification
factor is thrown away and the first `reset` factors `H[F,F]` again: on ICULS1 that is one of the
two 95 ms factorizations (229 ms in the benchmark, 105 ms in `solve`). On the large semidefinite
MPC problems the solve is slow for the reasons of the profile below (QUADCMPC1: 2.2 s; Clarabel
7 ms, SIP 10 ms, DAQP 178 ms in the stored report).

**Code review.** The structure holds up: one-directional layers, one engine for QP/LP/Phase I,
a small kernel set, the factor checked against a reference, 197 test functions with a JIT-off
coverage run, static memory tested. The findings:

- *The tests never see real problems.* Every test problem is generated (planted optimum,
  controlled conditioning). The failure classes above — degenerate equality-heavy LPs in
  Phase I, badly scaled data, accuracy floors of the face solve — do not occur in the
  generators. A regression set of real problems is the largest test gap (M7).
- *No progress invariant in `engine.iterate`.* An iteration may leave `ws`, `x` and the residuals
  unchanged (class 2) and the loop runs to the budget. Every iteration must change the working
  set, decrease the objective, or end the run.
- *Classification lived in the API layer.* The two Cholesky factorizations that choose the
  proximal weights are now `prox.choose_weights` in `_core`. They are still discarded:
  `face.reset` could reuse the factor.
- *Tolerances are undocumented as relative.* `Options` says "tolerance on the optimality
  residuals"; users (and the qpsolvers mapping `tol_dual = eps`) read it as absolute.
- *`benchmarks/profile_engine.py` duplicates `engine.iterate`.* It checks its counters against the
  real solve, so drift is caught, but cheap integer counters inside the engine (exit
  verifications, rebuilds by cause, Phase I rebuilds) would make most of that profile
  available from `Result` without a second copy of the loop.
- *Per-call Python work.* `Result` builds five read-only views, the objective and a certificate
  test on every solve (9 µs); `Problem` validates with a dozen reductions over tiny arrays.
- No wall-clock limit: a benchmark run depends on `max_iter` alone.

## M7 – Reliability: solve the test sets ✅ (except the items marked open)

**Guiding rule (from here on): prefer exact approaches to heuristics and approximations.**
Decisions rest on quantities with a meaning (rounding-error bounds, residuals of the problem,
rank tests), not on counters or tuned factors. Where M7 still uses a heuristic device, it is
named below as such.

**Results** (`benchmarks/results/testsets_m7/`, nppro called with the benchmark's absolute
tolerances, `tol_rel = 0`; solved = `OPTIMAL` and primal residual, stationarity and gap below
the tolerance):

| Test set | Before M7, 1e-6 / 1e-9 | Settings 1e-6: solved at 1e-6 | Settings 1e-9: solved at 1e-9 |
|---|---|---|---|
| Maros–Mészáros dense (62) | 30 / 26 | 56 (90 %) | 49 (79 %) |
| MPC (64) | 64 / 60 | 64 | 64 |
| free-for-all dense (22) | 20 / 16 | — | 20 (ICULS0/1 hit the budget; fixed afterwards by the floor of item 3) |

Regression set (`tests/data/benchmarks/`, 42 problems): 42 pass at 1e-6, 38 at 1e-9; the four
others are below the rounding floor of their scale (strict `xfail`).

**Done:**
1. *Regression set* of real problems with reference values (`benchmarks/make_regression_set.py`,
   `tests/test_regression_set.py`); the benchmark measures in the oracle (`kkt_residuals.gap`).
2. *Progress and accuracy.* `face.newton_direction` refines the projection in both metrics ("twice is
   enough"; DPKLO1: from 4400 iterations without an update to 6). Acceptance of `φ` and of the
   gap at a **rigorous rounding bound** (`rules.residual_floor`, `γ_k = k·eps/(1−k·eps)` times
   the size of the terms); a run whose Newton steps cannot reach it ends `NUMERICAL_ERROR` after
   `N_SAME_FACE` full steps on one face (a safety net, not an acceptance rule).
3. *Stopping test* (§6.3, §7.9): `tol_dual + tol_rel·scale`, the duality gap in the engine exit
   and in the proximal stop, active-row restoration, residuals of the problem in `Result`,
   refinement re-solves. The proximal loop also stops at the rigorous floor of `ρ‖x − x_k‖`.
4. *Phase I.* The causes were not the LP: dependent-row churn (`DEPENDENT` rows now stay active
   and are re-tested when the face grows, §6.4) and the unnormalized κ column (§6.5). Phase I
   iterations: CVXQP1_S 3200 → 53. The equality-first start moves to M8 as a speed item.
5. *Scaling* (§7.9): Ruiz equilibration by powers of two, exact; tolerances converted.
6. *Degenerate cycling*: bound perturbation at a stall (§6.4), Bland's rule for every stalled
   run. **Heuristic** (the amounts are deterministic but arbitrary); the exact alternative is a
   lexicographic ratio test, kept as an open item.
7. *Time limit*: `Options.time_limit`, status `TIME_LIMIT`.
8. *Diagnostics*: `NPPRO_TRACE=1` (compiled iteration log). Counters by cause: open.
9. *Benchmark job*: `benchmarks/testsets.py` (direct or through qpsolvers, process isolation,
   time limit, `--min-solved`), non-blocking CI job `benchmarks` with JSON artifacts.

**Open (moved on):**
- Six Maros–Mészáros problems fail at 1e-6: QCAPRI, QFORPLAN, QSCFXM1 (`NUMERICAL_ERROR`) and
  QSTAIR, QSCAGR25, QBANDM (time); at 1e-9 also QGROW7 and QSCSD1. All are low-rank
  semidefinite, almost LPs (n = 300–760). They pass Phase I and fail in the first proximal pass:
  about ten factor changes per iteration (mass release and activation with the tiny curvature
  `ρ ≈ 1e-6` relative) and, on QSCSD1, degenerate stalls that outlast the perturbations. Tried
  without success: larger weights (1e-4 to 1e-2), more and larger perturbations, single
  releases in proximal passes. Next: an exact anti-degeneracy rule (lexicographic ratio test)
  and an exact treatment of the zero-curvature subspace (the LP part) instead of the proximal
  term on it.
- The scaled problem needs more iterations on well-scaled random LPs (2200–2500 → 2600–3500 at
  n = 300, m = 200); the budget was raised to `10(n+m)+100`.
- Engine counters by cause; the CI job's thresholds after its first run on GitHub.

## M8 – Speed as the benchmark measures it

- **Results so far (2026-12-08, commits `8e3c7ff`, `64886ba`, `0c175c2`).** All exact: the
  same quantities and tests, only the order of independent work changed.
  - *Factor routines:* blocked Cholesky (rank-8 trailing updates), batched row insertion
    (one forward substitution and one pass over `X` per block of 32 rows, rank tests as
    pivots of the block's Schur complement), batched row removal, the face solve in three
    passes over `[U | X]`. Rebuild at nF = 570, K = 400: 86 → 18–31 ms.
  - *Vectorization:* numba emitted scalar code for every loop of the form
    `for j in range(i + 1, n)`; over a zero-based slice it vectorizes (AVX). Rewriting
    the inner loops this way made Cholesky, Givens sweeps, `chol_update` and the triangular
    solves 2–3× faster with bitwise the same results (measured with the trial port of §11.2).
  - *Dyadic reduction* (Peterka's square-root-free rotations) measured on the rotation
    kernel: at most 2–6 % faster than Givens, which is bound by memory bandwidth; not
    adopted.
  - *Periodic rebuilds off* (`refactor_every=None`): a rebuild only after a breakdown or
    a failed accuracy check.
  - *Proximal passes* carry `g` (exact shift) and `y = A x` over; no `finalize` between
    passes.
  - *Python layers:* one compiled `measure.write_outputs`, result views created once, compiled
    scaling copies: `Solver.solve` wrapper 19 → 11 µs, construction 44 → 34 µs (GNAR0).
  - Timings: QUADCMPC1 1000 → 214–250 ms, QUADCMPC2 970 → 72–95 ms, QUADCMPC4 55 →
    20–25 ms, ICULS1 108 → 61 ms; MPC set geometric mean 0.85 → 0.70 ms (64/64).
  - *Regression found by the test sets, not by the unit tests:* the M8 changes alter
    rounding, and degenerate near-LP problems take other paths. Two causes found:
    (1) a QP stalled at a degenerate point released constraints by proportioning, which
    the zero-length steps took back, in a cycle (QBRANDY, period 686 iterations): fixed,
    a stalled QP now releases only at a face minimizer, one constraint by Bland's rule
    (QE226, QSCSD1, QBANDM solved again); (2) rows declared `DEPENDENT` under the
    `16·eps·κ²` floor that are not dependent (QBRANDY row 204: relative residual 8.6e-5)
    leave their bounds, unseen until the exit check, because their activity is not
    tracked (`dy = 0` for active rows). A linear floor `16·eps·κ` fixes QBRANDY and
    QGROW15 but loses QPCBLEND and QADLITTL: a threshold cannot fix it (see *Dependent
    rows* below). Maros–Mészáros at 1e-6: 54/62 (M7: 56/62); MPC 64/64; FFA 21/22
    (ICULS1: ‖H‖ = 3e14, the dual residual 8e-3 is below the rounding floor).
- **Refinement of the face solve: measured, not adopted** (`experiments/face_refinement`).
  The face solves are backward stable (normwise backward error: mean 1e-17, worst 5e-12
  over all 148 test-set problems, factors updated without rebuilds). One or two steps of
  iterative refinement leave MPC and FFA unchanged and scatter Maros–Mészáros outcomes in
  both directions (54 → 56 → 55 solved for 0/1/2 steps); the 2-step control shows the
  scatter is path sensitivity of degenerate problems, not direction quality. Revisit for
  the sparse Schur-complement face (§12) or float32 factors (mixed precision).
- **Dependent rows (next, exact).** Compute `dy = A_j d` for the `DEPENDENT` rows too (it is
  the ratio test's product, over at most K rows) and compare it with its rounding bound
  (`noise·Σ|A_ji d_i|`). A row that moves beyond it is not dependent on this face: it
  enters the factor with the pivot just measured, whatever the conditioning floor said.
  This replaces a judgement by evidence and leaves the factor's conditioning floor as is.
  Test: QBRANDY, QGROW15, QPCBLEND, QADLITTL together.

- **Done so far:** two-stage proximal weight (§6.6): 60× to 90× fewer iterations on the
  semidefinite MPC problems, no loss of robustness on the stress set.

- **Profile** (`benchmarks/results/profile_20261207.txt`; 2 vCPU Xeon at 2.3 GHz on a shared VM,
  absolute times vary by 25 % between runs, shares and orderings do not). No sampling profiler can
  see into compiled code, so three drivers measure it: `profile_engine.py` replays `engine.iterate` from
  Python with every compiled helper timed (call overhead subtracted, counters checked against the
  real solve; sound for n of a few hundred or more), `profile_api.py` times the layers of a cold
  solve, `profile_kernels.py` times the kernels against candidates.
  - *Semidefinite MPC, many passes* (QUADCMPC1/2: 260–315 proximal passes of 3–4 iterations). A
    third of the time (30 % and 35 %) is **fixed work per pass** that the pass does not need:
    gradient recomputed at the start and again at the exit verification (10 %), `row_activity` at
    the start and again at the exit (11–13 %), `finalize` (7 %, although `prox.minimize_proximal` finalizes
    again at the end) and `row_violation` (2.5 %). *Every* pass also ends with the exit
    verification, a fresh gradient and one more iteration with a full face solve (315 of 315 and 260 of 260 passes): 42 % of all face
    solves. The face solve itself is 25–27 %, factor rebuilds 15–20 %, updates 10 %.
  - *Semidefinite MPC, few passes* (QUADCMPC3/4: 10–17 passes) is dominated by keeping the factor:
    updates plus rebuilds 55–75 %, the face solve 12–18 %.
  - *Rebuilds.* A `reset` at nF = 570, K = 400 takes 86 ms; the Cholesky of `H[F,F] + ρI` is
    17 ms of it (kernel timing at that size), the other 70 ms are the K row insertions (one
    triangular solve of size nF each; the difference, not timed separately).
    An update costs 0.42 ms (255 ms for 612 updates), so a rebuild every `refactor_every = 100`
    updates adds 0.86 ms per update, twice the update itself. QUADCMPC1 spends 20 % of its time in
    six rebuilds (one of them in Phase I).
  - *Kernels are bound by memory bandwidth*, not by the order of the floating-point sums: the dot
    form of `gemv_x` / `trsv_upper` runs at 3–4 GFlop/s like the axpy form, and four accumulators
    or `fastmath` change it by at most 25 %, in either direction. The face solve (0.2–0.8 ms at the
    MPC sizes) is about the sum of its kernels (checked at nF = 570, K = 400). Only the Cholesky
    gains from blocking: rank-4 and rank-8 row blocks give 1.9× and 2.4× (3.7 → 8.8 GFlop/s) with the same rounding error. It is
    89 % of ICULS1 (one factorization of n = 1000, 93 of 105 ms).
  - *Small problems* (n ≤ 100, 25–200 µs). `Solver.solve` is the Python wrapper, 10–14 µs, plus the
    compiled solve; the wrapper alone is 40 % of GNAR (26 µs) and 16 % of LIPMWALK (67 µs). Of its
    9 µs in `_result`: `_objective` 2.4, five read-only views 1.7, `np.any(cert)` 1.1, the
    dataclass 1.5. The call into compiled code is 3.3–5.5 µs (a no-op with the same arguments).
    When the origin violates a row (GNAR, DOCSLS, LIPMWALK) the start with its Phase I LP and the
    second factor build is 35–70 % of the compiled work (8.8 µs of 15.5 for GNAR0, 19 of 56 for
    LIPMWALK0).
- **Plan**, in the order of the measured share (estimates are upper bounds from the tables).
  *Priority under the master plan (2026-12-12):* item 1 is deferred, because the C++ core
  removes the Python boundary (§11.2) and only cheap wins are taken now; items 2–6 are needed
  by `nppro.discrete` (semidefinite nodes, rebuild cost for jumps, start without Phase I) and
  move into the node-solve study (master plan E1, Appendix B):
  1. *Lean Python layers* (deferred, see above): `Problem` validation in one compiled pass; the workspace as one
     allocation with views; the classification moved into `_core` with its factor reused by
     the first `reset` (one O(n³) factorization less: half of ICULS1); `Result` views created
     once in `Solver.__init__`, objective and certificate flag computed in the compiled solve;
     `Options` validated once. Target: build ≤ 20 µs and wrapper ≤ 3 µs for n ≤ 50.
  2. *Carry the state across proximal passes*: no `finalize` for an intermediate pass, the
     gradient from `g += fk_new − fk_old` in O(n) (exact after a rebuild and at the last pass),
     `row_activity` kept, the exit verification with its extra solve only at the last pass. Up to
     40 % of QUADCMPC1/2; the last pass keeps every check (§7.5).
  3. *Fewer proximal passes*: QUADCMPC1 still needs 315. Candidates: extrapolation of the
     proximal centre on a fixed face (§6.6), a decreasing ρ schedule, warm reuse of `λ`. Judged
     by passes and by the stress set of M5.
  4. *Batched rebuild*: the K rows as one triangular solve with K right-hand sides and a blocked
     Cholesky of `XᵀX` with the same dependency test, a blocked Cholesky for `H[F,F]` (2.4×
     measured): rebuilds 3–4× faster, 10–30 % of the large MPC runs.
  5. *`refactor_every` from the cost ratio* of a rebuild and an update, with the drift measured
     (active-row restoration at `reset`: one solve on the new factor removes the accumulated
     drift of `Ā x − b`, measured 1e-15 at cond 1e2, 1.5e-11 at 1e5, 1.4e-10 at 1e8).
  6. *Start without Phase I* for a violated equality (M7 item 4.2): 35–70 % of the compiled
     work on GNAR, DOCSLS and LIPMWALK.
  7. Not worth doing: the dot-product kernels (`fastmath`, more accumulators), by measurement.
  8. Experiment: Euclidean zeroing for box-only passes vs re-solve (§4.3): **done and
     adopted** for passes without active rows (2026-12-14, `_core/path.py`, §4.3), and the same
     path with rows on faces with `K ≤ n_F/8` (2026-12-16, §4.3: 2–5× on few active rows, the
     paper's MPC benchmark at an eighth to a tenth of the worst-case iterations). Left: the cost model of
     `face.transition` (the rebuild threshold, which now decides the cost of the first outer
     iteration), and validation of the LIFO ordering.
- **Done when:** on the problems solved by both, the shifted geometric mean of the benchmark
  runtime is within 2× of the fastest active-set solver (DAQP, quadprog) on each dense test set,
  and QUADCMPC1 runs under 100 ms; the defaults are justified by the data in
  `benchmarks/results/`.
- **Measured (2026-12-16, `main` 6bd1d14, 2 vCPU VM; `benchmarks/vs_active_set.py`,
  `benchmarks/results/vs_active_set_20261216.txt`).** nppro at `tol = 1e-6` absolute, DAQP
  0.12.1 and quadprog 0.1.14 (qpsolvers 4.13) with their defaults, each problem in its own
  process, best of three calls (setup and solve, as the benchmark times them), solved = the three
  qpsolvers residuals below 1e-6. Ratio = nppro / other, shifted geometric mean with the
  benchmark's shift of 10 s (close to the ratio of the arithmetic means at these run times) and
  with 1 ms (close to the geometric mean), on the problems solved by both:

  | test set | solved nppro / DAQP / quadprog | vs DAQP (10 s / 1 ms) | vs quadprog (10 s / 1 ms) |
  |---|---|---|---|
  | Maros–Mészáros dense | 60 / 49 / 21 of 62 | 18.3× / 5.3× | 1.13× / 2.6× |
  | MPC | 64 / 62 / 60 of 64 | 1.98× / 4.3× | 12.2× / 12.2× |
  | free-for-all dense | 21 / 19 / 16 of 22 | 1.62× / 2.2× | 13.9× / 13.9× |

  Scored as the benchmark scores (every problem, unsolved at the limit), nppro is the fastest
  of the three on every set, because it solves the most. **Not met** on the problems solved by
  both, and QUADCMPC1 takes 237 ms (188 ms in the engine, 15 proximal passes, 62
  iterations). The gap has two separate causes:
  - *Fixed cost on small problems* (MPC, free-for-all: n ≤ 50, ratio 8–25× per problem). DAQP
    solves GNAR or LIPMWALK in 12–30 µs; nppro spends 25–30 µs building the `Problem`
    (validation), 45 µs in `Solver()` (116 µs before the workspace carve stopped calling
    `np.prod` per field, 2026-12-16), and 35–45 µs in `solve` (wrapper and compiled run). This is
    item 1 (lean Python layers), deferred to the C++ core.
  - *Rebuilds on degenerate LP-like problems* (Maros–Mészáros, per problem up to 187× DAQP:
    QBRANDY, QSCORPIO, QSTAIR, QBANDM). With the reasons counted (2026-12-16), **99 % of the
    rebuilds follow a failed `chol_downdate` in `fix_var`**: fixing a variable leaves the
    active rows dependent on the smaller face, and `transition` falls back to `reset`. The
    change limit fires 2–179 times per problem; `free_var` never fails. QSCSD1 4 000 of 4 179
    rebuilds, QSCFXM1 1 030 of 1 037, QBRANDY 955 of 960, QBANDM 332 of 334, QSCORPIO 321 of 325,
    QBORE3D 313 of 318, QE226 306 of 313, QSCAGR25 174 of 176. A rebuild costs 2–3 ms at
    these sizes, so they are most of the run time. Six problems also spend most of their
    iterations in a discarded first attempt (QSCORPIO 1 025 of 1 045, QBRANDY 2 667 of 2 848,
    QSTAIR 2 779 of 2 813, QSCFXM1, QSCSD1, CVXQP3_S).
  - *Local repair of the `fix_var` breakdown: tried, not adopted* (2026-12-16,
    `experiments/fix_var_repair/`). Two repairs were tried. One drops the row a rebuild
    would reject, chosen from the downdated pivots (O(n_F·K + K²)). The other rebuilds `R_S`
    alone from `X`. They remove 60–99 % of the rebuilds, but each loses two to four problems
    that ended `OPTIMAL` (QSCFXM1, QGROW7, QGROW15, QSCSD1). Which problems are lost changes
    between variants, and the gain where they solve is at most 2×. A rebuild also refreshes
    `U` and `X` and re-tests the dependent rows, and these problems are path sensitive.
  - Next: (i) the path on degenerate vertices, which takes 1 000–3 000 iterations where DAQP
    needs 6–130 ms in total (the lexicographic ratio test, the cause of the discarded
    attempts, M12 item 1); then the drop-row repair again; (ii) item 1 with the C++ core.
  - *(i) done in part: the virtual perturbation (2026-12-16, §6.4).* The discarded attempts
    were cycles under Bland's rule, through dependent active rows. Wolfe's virtual
    perturbation from the first stalled step: Maros–Mészáros geometric mean −21 %, total time
    29.2 → 14.6 s, restarts 10 → 2, the same problems solved; rebuilds on QSCORPIO 325 → 69,
    QSCFXM1 1 037 → 228. MPC +2 %, free-for-all +1 % (same session, best of N). Degenerate
    random QPs about 15 % slower (one activation per Newton solve). Left: the iteration counts
    themselves (QBANDM 1 785, QSCTAP1 2 262), a virtual projected path, and the drop-row
    repair, which can now be judged on a path that no longer restarts.

## M9 – Release and external benchmarks

**Status (2026-12-08): items 1–11 resolved (below). Item 5 after the release: the working-set
model, evidence against the direction and stalls judged by the objective (see item 5);
Maros–Mészáros dense 60/62 at 1e-6.** At the release: Test sets at 1e-6 after the work: Maros–Mészáros dense 57/62 (cycle detection and the
restart recovered QSCAGR25, QSCFXM1 and others; was 54), MPC 64/64 (0.85 ms geometric mean), free-for-all 21/22.
Solved by status: 57 `OPTIMAL`, 2 `SUBOPTIMAL`, 3 `NUMERICAL_ERROR`.

Pre-release review (2026-12-08). Measured on a clean `pip install` (2 vCPU VM), the
Python 3.13 suite, the edge-case probes and the test sets.

**Blockers for v0.1.0**

1. *First solve takes 92 s after installation* (numba compiles the core; 0.17 s once **Done:** one specialization per dtype for every entry point (the read-only `H0`, literal-typed constants, defaulted arguments, int32/int64 counters were the causes; numpy-scalar constants `TRUE`/`FALSE`/`plain_int`, §11.5); `tests/test_compile.py` checks it in a clean cache; `nppro.compile(dtypes)`. Cold compile of every path: 92 s + 25 s → 52 s.
   cached; the cache is 26 MB). Every new environment, CI job and container pays it.
   - The LP path compiles the whole core a second time (+25 s, twice the cache):
     the LP `H` (`EngineRun.H0`) is marked read-only, and numba types a read-only array differently, so
     `driver.minimize_with_restart` exists as `(array, readonly array)` and `(readonly array, readonly
     array)`. Fix: one array type for every `H` argument; a test asserts one
     specialization per dtype of each entry point.
   - `nppro.compile(dtypes=(np.float64,))`: compiles ahead, for Docker builds and CI
     caches; documented in the README with the expected time.
   - Measure where the compile time goes (`NUMBA_DEBUG_CACHE`, per-dispatcher timing)
     and cut specializations (C vs A layout slices, int32/int64 mixes).
   - Long term: the C++ core (§11.2, master plan E6) removes the warm-up.
2. *Python ≥ 3.15 only.* The code needs 3.12 (PEP 695 `type` aliases and generics); the **Done:** `requires-python >= 3.12`, suite passes on 3.12 and 3.15; CI matrix 3.12–3.15 × Linux/macOS/Windows.
   full suite passes unchanged on Python 3.13 (numba 0.68.1, numpy 2.5.5). Set
   `requires-python = ">=3.12"`, CI matrix 3.12–3.15 × Linux, macOS, Windows (today:
   Ubuntu + 3.15 only; numba's cache locations and file locking differ by OS).
3. *`OPTIMAL` that misses the tolerance.* When the data cannot resolve the requested **Done:** `Status.SUBOPTIMAL`.
   tolerance, the status is `OPTIMAL` and only `Result.dual_residual` shows the miss
   (ICULS1: 8e-3 at a request of 1e-6). Decide before the first release, since a new
   status later breaks users: `OPTIMAL` only within tolerance, else
   `SUBOPTIMAL` with the residuals; `Result.message` names the limiting term.
4. *Slow failures.* On degenerate problems the solver can run 40 000 iterations before **Done:** Brent cycle detection on (iterate, working set, discrete state), confirmed at the second return (`_core/cycle.py`); QSCAGR25 and QSCFXM1 now end `OPTIMAL` after the detected cycle and the driver's restart; Ctrl-C → `Status.INTERRUPTED` (`nppro/_interrupt.py`).
   `MAX_ITER` (QSCAGR25: 102 s at n = 500; QSCFXM1: 39 s), and Ctrl-C does not
   interrupt compiled code. (a) Exact cycle detection: a working set revisited with no
   decrease of the objective ends the run as `NUMERICAL_ERROR` ("cycling") instead of
   continuing to the iteration limit; (b) interruptibility: the clock check every
   `TIME_CHECK` iterations already enters object mode, so it can test a flag set by a
   SIGINT handler and return `INTERRUPTED`.
5. *Reliability regression since M7* (Maros–Mészáros 56 → 54 at 1e-6): watch the **Root cause found** (`experiments/dependent_rows/README.md`): in all five unsolved problems a row declared `DEPENDENT` leaves its bound unseen, because `y` of `DEPENDENT` rows is not tracked and the ratio test skips them; the κ² floor admits independent rows, and truly dependent rows move with the drift of the factor rows. A first fix (follow them in the ratio test, branch `dependent-rows`) removes the unseen violations but is neutral on the test set (57/62, +QBRANDY −QSCSD1) and loses QADLITTL at 1e-9: not merged. **Resolved after the release (60/62):** the working set is a property of the iterate (`ws` membership and side, `dep` measured per face, canonical rank-revealing insertion); a row measured dependent that the direction moves is checked against its coefficients over the factor rows and joins the factor if its motion is its own (`face.prove`); a step that does not lower the objective counts as a stall (`rules.step`). Open: QFORPLAN (degenerate cycle after the perturbations) and QSCSD1 (lost to the stall rule). Details in `experiments/dependent_rows/README.md`.
   `DEPENDENT` rows (M8 *Dependent rows*). The release should not solve fewer problems
   than the previous milestone.
6. *Release hygiene.* README still says "milestone M5" and "presolve follows in M6"; **Done** (README, CHANGELOG, Alpha, `dist/` removed, benchmark job blocking on `main` with 54/64/21).
   no `CHANGELOG.md`; classifier "Pre-Alpha" (→ "3 - Alpha"); work on branch
   `m7-acceleration`, not `main`; stale `dist/` artifacts of 2026-12-07; the
   benchmarks CI job is non-blocking with outdated `--min-solved` (set to 54/64/21).

**Should be in v0.1.0 (small)**

7. User guide (README section or docs site with pdoc): what `OPTIMAL` guarantees **Done:** `docs/user-guide.md`, `CITATION.cff`.
   (absolute/relative tolerances on the unscaled problem), the statuses, warm start and
   `update`, the lifetime of result views, `memory_footprint`, float32, `time_limit`
   granularity, presolve. `CITATION.cff` for the paper.
8. Sparse input: `scipy.sparse` `H`/`A` are accepted and densified silently; warn above **Done:** warning above 4·10⁶ elements, `ValueError` above 4·10⁸.
   a size (n² memory) or reject until M11, and say so in the docs.
9. Thread use: state that a `Solver` is not thread-safe; check `nogil=True` on the **Done:** `nogil=True` (two solvers in two threads take the wall time of one); the clock stays outside `nogil`.
   compiled entry points (object-mode clock reacquires the GIL) so that independent
   solvers run in parallel threads (MPC batches).
10. Public API: decide whether `nppro.testing` is public (it is importable and **Done:** `nppro.testing` is public and documented; `_core` and underscore modules private.
    documented in tests only); everything under `_core` private.
11. Empty problem (`n = 0`) raises; return `OPTIMAL` with empty arrays, as other solvers. **Done.**

**After the release**

- qpsolvers PR (branch `nppro-python-interface`) with the `eps_abs`/`eps_rel` mapping of
  M7 item 3: **open** (2026-12-09); then the qpbenchmark settings PR
  (`add-nppro-python-settings`) and result PRs for the three dense test sets.
- Implicit equalities missed by §6.7; float32 runs of the test sets.
- C++ translation after the prototype freeze (§11.2, master plan E5–E6), sparse problems (M11, master plan E3).

*Measured and not pursued (2026-12-08, after 0.1.1).* (a) The change limit of
`face.transition` (`(nF + K)/4` before a rebuild): divisors 1, 2, 8 change the time of the
19 slowest Maros–Mészáros problems by at most 2 % and move the solved set (8: −4 problems).
On QSTAIR the limit fires 4 times; the other rebuilds follow a failed `chol_downdate` in
`fix_var` (370 times: the active rows lose independence on the smaller face), which must
re-choose the factor rows in the canonical order. Cheaper rebuilds belong to M11.
(b) `A_j d` as one contiguous pass over the row (`dv[:n']`) instead of the gather over
the free positions: no measurable speed-up (geomean within 1 %), and the changed rounding
loses QSCFXM1.
*Open: worst case of warm starts (closed-loop benchmark, 2026-12-09).* In
`benchmarks/oscillating_masses.py` warm starts lower the mean iterations by 25–45 % but the
largest number of iterations of a warm-started step exceeds that of a cold start in 7 of 20
configurations (horizon 20, q = 1e3: 113 against 63; horizon 50: 216 against 122). For
embedded use the worst case sets the time budget: the old working set can be far from the new
one after a large disturbance, and every one of its wrong constraints is released by
proportioning on the way. **Analysed (2026-12-09), not solved:** see M12 item 2.
**Resolved by the projected path with rows (re-measured 2026-12-16, `main` 6bd1d14,
`Problem` with two-sided rows for both, 1000 steps, seed 0).** The largest warm step takes 9–23
iterations against 8–22 cold (before: 13–216 against 15–123); warm exceeds cold in 10 of 20
configurations, by at most 3 iterations (largest ratio 16/13). The mean warm iterations
(5.4–13.0) are now slightly above the cold ones (4.6–11.9), since the path shortened cold
solves more, but a warm step stays 2.5–4× faster in time (factor reuse: horizon 50, q = 1e3:
4.0 against 14.1 ms).

(c) A feasible start by one projection (the NPPro paper's eq. 7, 2026-12-09): the rows
`x₀` violates are held at the bound they miss and `x₀` moves to the nearest point that meets
them (identity metric, one factor of the active rows and `face.restore`); the Phase I LP runs
only if that point is not feasible. It removes most Phase I runs (MPC 33 → 19, free-for-all
15 → 2), but the total iterations stay exactly the same (MPC 453, free-for-all 227): the rows
the projection holds at their bounds are released again in the main run, which moves cheap
identity-metric iterations into expensive ones. Maros–Mészáros loses three problems (60 →
57). The paper applies it only when all constraints are linearly independent, which holds for
no MPC problem (every variable is boxed).

## M10 – Optional extensions

- Packed triangular storage for `R` and `R_S` (§11.4: about 20 % of the footprint).
- A C++ core behind a C ABI (§11.2; master plan E6, after the prototype is frozen at E5),
  for embedded use, no JIT warm-up and a cheaper call boundary; not for speed. Packed
  storage (first item) is implemented there, in the C++ workspace, not in numba.
- The speed-profile QP (2.16) with `c_f` bisection as an example.
- (Replaced by M11: sparse KKT with MINRES (3.18)–(3.19), an iterative and therefore
  inexact solve.)

## M11 – Sparse problems (§12)

**Closed (owner, 2026-12-26)** with steps 1 and 2 of §12.3: sparse data access and the sparse factor
of the prediction. The sparse face factor (`face_schur.py`, step 3) is not planned.

*Schedule (master plan E3, Q12).* The data-access layer (item 1) is part of the groundwork
(master plan E0). Items 2–5 are implemented in Python once the dense path is done (dense
convex and `discrete` v0), with limited ambition: medium sparse problems where a
Schur-complement active-set method works, not large sparse MPC against interior-point codes.
Performance is judged by counts (iterations, factor operations, fill-in), not seconds; the
sparse path is part of the specification frozen at master plan E5 and is translated to C++
with everything else (the C++ `LDLᵀ` is written in the library, in the style of QDLDL, with
no external dependency).

1. Data-access layer with dense and CSR implementations, dispatched on the type of the
   matrix (§12.2, step 1). Dense results bitwise unchanged.
2. Sparse `LDLᵀ` (elimination tree, symbolic then numeric, fixed pivot order) and an
   ordering at setup; static memory after the symbolic phase.
3. `face_schur`: the face operations as a Schur-complement update of a reference
   factorization, with the dense update kernels on the Schur complement.
4. Sparse scaling and presolve; `Problem` accepts `scipy.sparse` input.
5. Test sets: Maros–Mészáros sparse (138 problems) through qpbenchmark; the dense test
   sets must stay as they are.

## M12 – Algorithm flow on small random problems, and profiling

The large test sets say *that* a change helps or hurts, not *why*: a change of the release
rule moves QSCFXM1 from 93 to 31 880 iterations while it is active in 3 % of them, a path
change that cannot be judged there. Changes to the engine's rules come from phenomena
understood on small problems whose solution and difficulty are known, and are then checked on
the test sets, never tuned on them (no constants fitted to a problem class).

**Tools** (`experiments/flow`, branch `undone-release`): a generator of QPs built from their
KKT conditions (known `x*`, active set and multipliers), with one knob per phenomenon — dual
degeneracy (zero multipliers), dependent tight rows, inactive constraints with tiny slack,
conditioning, rank of `H` (semidefinite, LP), number of tight constraints, M-matrix versus
mixed coupling; starts from the origin, from a corner of the box and warm along drifting
sequences. The engine's trace (`NPPRO_TRACE=1`) marks every release with the constraints it
frees, every activation and every *undone* release; a parser turns a trace into event counts
per solve; `Result.restart_iterations` exposes the work of discarded attempts.

**Findings so far** (2026-12-09, 6 560 solves, all at the constructed optimum)

- Releasing several constraints at once is what the next step undoes: undone fraction 4 %
  for one constraint, 18 % for two, 48 % for three, 77 % for six or more. Zero-length steps are
  12 % of all steps; 43 % of proportioning releases are followed by at least one. The
  mechanism: after releasing ``R`` the step moves the released constraints by
  ``−S⁻¹ĝ_R`` (``S`` the reduced Hessian on ``R``): for one constraint the sign is that of its
  multiplier, for several ``S⁻¹`` mixes them.
- Bound multipliers taken at the current point rather than at the face minimizer are not the
  cause (correcting them changes nothing measurable).
- Conditioning costs through this path: iterations per tight constraint 2.9 (plain) against
  5.6 (cond 1e8) and 4.5 (semidefinite), with more zero-length steps and undone releases.
- The closed-loop worst case is the extreme of the same mechanism (about 25 coupled bounds
  released together, taken back 23 times in one step).

**Work items**

1. *Failure-mode generators.* None of the 6 560 solves restarted or cycled, unlike
   QSCFXM1, QSCSD1, QFORPLAN, QCAPRI, CVXQP3_S. Build families that reproduce them at
   n ≤ 30: degenerate near-LP vertices (semidefinite ``H`` of low rank, dependent tight rows,
   ties), and trace them to the event that starts the failure.
2. *Release rule with a merit (warm-start worst case).* **No longer needed for the closed
   loop** (2026-12-16): the projected path with rows removed the worst case it was meant for
   (M8, *Open: worst case of warm starts*). Kept as an option for degenerate faces where the
   path does not apply (`K > n_F/8`). Block releases while they reduce the
   number of wrongly signed constraints; after a block release is undone, single releases
   until the face is minimized — the safeguard of block principal pivoting for LCPs (Júdice
   and Pires), which item 1 of the findings justifies. The experimental "hold" rule
   (`NPPRO_HOLD=1`) is a first version: closed loop 113 → 50 and 142 → 64 worst warm
   iterations, Maros–Mészáros +QSTAIR but QSCFXM1 to the iteration limit. Accept only when
   neutral on the random families and the three test sets.
3. *Engine event counters in `Result`* (or a `Solver.stats()`): releases (block, single,
   at minimizer), zero-length steps, undone releases, perturbations, Bland steps, rebuilds,
   so that the analysis does not need the trace build.
4. *Profiling.* `NPPRO_PROFILE=1` times the engine parts; add a profiling run of the random
   families and the test sets that reports the share of each part against problem size and
   the cost per iteration (factor update, Newton solve, ratio test, residuals). Targets: the
   iteration cost model that decides between update and rebuild (§4.5), the shares the C++
   port must preserve, and the overhead of the Python boundary on small problems.
5. *Regression problems from the study.* Every phenomenon found becomes a small,
   deterministic test (the generator with a seed), so that a later rule change shows its
   effect in the test suite in seconds.

*Links to the master plan.* Item 1 (failure-mode generators) and items 4–5 (profiling and
regression problems) feed the node-solve study (master plan E1). Item 2 (release rule with a
merit) is scheduled in E0 and is extended there by a hot-or-cold budget for warm solves:
a warm solve gets an iteration budget derived from the cold cost and restarts from the
projection start when it exceeds it (`Result.restarts` and `minimize_with_restart` exist; the
trigger rule is reviewed first). Item 3 (event counters in `Result`) is scheduled in E0 because
the machine-independent cost model of the prototype stage needs them.

## M13 – Finish the convex solver (owner, 2026-12-16)

The convex layer is finished before the mixed-integer layer starts (master plan §7.1, change
of order). Guiding rule as in M7: exact rules, no constants tuned on the test sets; a change is
judged on small problems with a known cause first, then on the three test sets.

**Measured at the start** (`main` 00cfff1, 2 vCPU VM, `benchmarks/testsets.py`, absolute
tolerances, 60 s limit):

| Test set | solved at 1e-6 | solved at 1e-9 |
|---|---|---|
| Maros–Mészáros dense (62) | 60 | 47 (13 `SUBOPTIMAL`, 2 `MAX_ITER`) |
| MPC (64) | 64 | 64 |
| free-for-all dense (22) | 21 (ICULS1 `SUBOPTIMAL`) | 20 (ICULS0/1 `SUBOPTIMAL`) |

Of the 13 `SUBOPTIMAL` at 1e-9, 12 miss on the duality gap and QGROW15 on stationarity. DAQP
0.12.1 on the same problems does no better on ten, but reaches a smaller gap on PRIMALC8 (5e-10
against 4e-7), QSHARE2B (3e-10 against 4e-9) and QPCBOEI1 (3e-9 against 1.1e-8). Most
iterations at 1e-6: QSCTAP1 3 444, QBANDM 2 350, QSCFXM1 2 297, QSTAIR 1 778, QBRANDY 1 547.
QUADCMPC1 241 ms (target 100 ms).

**Work items, in order**

1. *QCAPRI and QFORPLAN* (`MAX_ITER` after about 25 000 iterations). Trace each to the event
   that starts the failure, reproduce it on a small problem (M12 item 1) and fix it by an
   exact rule.
   - *QFORPLAN, done (2026-12-17):* the proximal loop made 7 600 passes of a single full
     Newton step each, along a direction of zero curvature, 3–2 300 passes per blocking
     constraint. The loop now extrapolates to the blocking constraint (`prox.py`, module
     docstring): 45 passes, `SUBOPTIMAL` at the rounding floor of its duality gap (terms of
     5e14: `|λ_A|` 7e7 times bounds 7e6) at 1e-6 and 1e-9. Left: the first attempt still ends
     in a detected cycle after about 2 270 iterations and is restarted.
   - *QCAPRI, analysed:* one proximal pass of 25 000 iterations, a loop of 14 iterations that
     lowers the objective by 1e-9 relative each time. A variable with a large wrong-signed
     multiplier is released, a tied row blocks at length zero, the direction then moves the
     variable back, and fixing it makes 7 active rows dependent, which are then re-added one
     by one. QFORPLAN's discarded first attempt is the same loop (2 rows). The rank test calls
     the rows dependent while the rate of the variable is above the noise floor of the ratio
     test: the two tests disagree on the same near-dependency. Staying in the virtual
     perturbation after a real step that does not lower the objective solves QCAPRI at 1e-6
     but breaks QFORPLAN; not adopted. Neither is treating the variable as noise (it never
     blocks): the real steps then carry it 10–40 units past its bound.
   - *QCAPRI at 1e-6, done (2026-12-17):* the face of the loop was accepted as minimized with
     `φ = 2e-5`, above the threshold but below the rigorous rounding floor; each loop then
     took the Newton step that had been skipped. The engine now refines on the face while that
     halves `φ` and accepts the floor only when it no longer does (item 2): `SUBOPTIMAL` at the
     rounding floor of its gap (terms of 2e10) after 3 982 iterations. At 1e-9 QCAPRI still
     reaches the iteration limit.
   - *Insertion pivots, done (2026-12-17, 0.2.0; `docs/decisions/M13-csne-pivots.md`):*
     QCAPRI's remaining failure was false acceptances: exactly dependent rows (residual
     1e-46) whose difference pivot `‖z‖² − ‖t‖²` cancelled to 1–5e-12, just above `τ_dep²`.
     A block whose accepted pivot cancelled is now decided on explicit residuals (corrected
     seminormal equations); rejections stand. QCAPRI `OPTIMAL` at 1e-6 in 0.69 s;
     Maros–Mészáros at 1e-9 48 → 50 (QADLITTL, QSHARE1B, QSHARE2B). An orthogonal row factor
     (`W = [U|V]`, a dyadic QR keeping `Q`) gave the same accuracy but its `V` fills in
     (33–52 % against 1–4 % for `X`) and it was not adopted; its record is on the branch
     `feat/orthogonal-row-factor`. Left for item 1: QFORPLAN at 1e-9 (`NUMERICAL_ERROR`),
     the family's drifting measured-dependent rows and Phase I `κ` stop.
2. *Accuracy at 1e-9.* On PRIMALC8, QSHARE2B and QPCBOEI1, find whether the rounding floor
   (`rules.residual_floor`) is too pessimistic or the multipliers are inexact; then re-judge
   the other ten.
   - *PRIMALC8, done (2026-12-17):* the floor was too pessimistic. The fresh gradient gave
     `φ = 2.9e-12` against a worst-case floor of 4.2e-12, and the engine stopped there; one
     more Newton step on the face gives the stationarity 4e-13 and the gap 1e-10 that DAQP
     reaches. Rule: below the floor, refine while that halves `φ`. Maros–Mészáros at 1e-9:
     47 → 48; QGROW7 now ends `OPTIMAL` by nppro's measure but not by qpbenchmark's.
   - *QSHARE2B, QPCBOEI1:* unchanged. Their stationarity already meets 1e-9 (2e-10); the gap
     (4e-9, 1e-8) is that residual times `x`.
   - *Tried, not adopted:* the same rule for the engine's gap test (`free_gap`) gains QSHARE1B
     and QADLITTL at 1e-9 but loses QPCBOEI2 there, and QCAPRI and QFORPLAN at 1e-6 fall back
     to the iteration limit and a numerical error; for the stopping test of the proximal loop
     it only adds passes (QISRAEL 5 → 12). QCAPRI's path is sensitive to these details, so its
     fix by the φ rule is not yet robust: item 1 stays open for it.
   - *The rest of Maros–Mészáros at 1e-9 (2026-12-17, after 0.2.0):* of the 12 problems that
     qpbenchmark counts unsolved, 10 meet every measure within its rounding floor. Their
     residual is the duality gap (2e-9 to 6e-8), which both nppro's and qpbenchmark's formulas
     evaluate with an error near `eps·Σ|terms|` (terms of 1e6 to 1e8), so the two disagree
     (QGROW7: 1.5e-8 against 0; QSCAGR7: 0 against 7.5e-9). Evaluating the gap in
     complementarity form (`xᵀr + Σ λ·(bound − value)`, no cancellation) gives 4e-9 on QGROW7:
     the true gap is primal rounding (2e-10) times the multipliers, not measurement noise. Not
     resolvable at 1e-9 absolute; not pursued.
     QSCAGR25 was different: stationarity 1.2e-7 against a floor of 6.9e-8. The engine's
     rounding bound for `φ` (`γ·max|A|·‖λ‖₁`) was 1e3 times too large on its sparse rows with
     multipliers up to 1.5e5, and accepted a genuine slope as rounding. A componentwise bound
     (`rules.residual_floor_free`) fixes it: 2.2e-11, `OPTIMAL`.
     QFORPLAN at 1e-9 (`NUMERICAL_ERROR`, stationarity 3.7e5): the refinement below the
     floor ("refine while φ halves") took steps along rounding noise. At a degenerate point
     they went through the virtual ratio test, whose noise rates fixed variable 320; fixing it
     made two rows dependent, its multiplier came out wrong by 7e6, it was released, and the
     three iterations repeated until the cycle detector stopped the run. A refinement is now a
     polish: a real step even at a degenerate point, and when a constraint would block it,
     the residual is accepted instead. QFORPLAN ends `SUBOPTIMAL` within the rounding
     (stationarity 5.6e-9, floor 4.1e-6). Resetting the comparison of `φ` at every change of
     face instead made it worse (iteration limit). All 12 problems left unsolved at 1e-9 are
     now within the rounding of qpbenchmark's measures.
   - *Small reproductions (2026-12-17, `experiments/near_dependent`):* a family of small
     semidefinite near-LPs with tight rows `c₁A_i + c₂A_k + β·e_v + δ·noise`. Exact dependence
     is handled (200/200); near `τ_dep` most fail (δ = 1e-7: 104/200), while DAQP solves all.
     First mechanism fixed: a proven row the factor still rejects (`DEP_UNRESOLVED`) stalled
     the run until the cycle detector (δ = 1e-7: 160/200; test sets unchanged). Left: rows
     measured dependent that drift past their bounds, and Phase I ending at `κ ≈ 1e-7`.
   - *Drift past a bound (2026-12-26):* on the unscaled Klee–Minty cube (n = 18) a row measured
     dependent moved 21 % past its bound in one LP step, and the engine went on for 300
     iterations as if the point were feasible. Stopping such a row at its bound, without an
     exchange, was tried and rejected: the row cannot join the factor, the run ends, and the
     family above fell from 188 to 177 of 200 (prediction on; 177 to 115 without), the test
     sets unchanged. Adopted instead: a stopped solve checks its point and says in its message
     that it is infeasible (`driver._feasible`). The same check after an optimal run, with a
     restart, never fired on 4010 test solves; on the family it fired only for drifts between
     the solver's 1e-9 and the family's looser 1e-6 and lost 4 of 188 answers, so it is not
     used. The same day the drift of a stopped solve was removed: a dependent row that blocks
     is judged by the measured error of `A_q d`, not a worst-case level (`face.prove`), and a
     solve stopped by a limit goes back towards the last checked feasible point
     (`rules.pull_back`, no Newton solve). The family's counts did not change. Both
     come from the squared conditioning of the Schur complement; the candidate design is
     DAQP's exchange (a blocking constraint dependent on the working set replaces one it
     depends on, chosen by sign) instead of active rows without a multiplier.
3. *Iterations on degenerate near-LP problems*: a virtual projected path, then the drop-row
   repair of `fix_var` again (M8). Judged by iterations and rebuilds against DAQP.
   - *Sensitivity to the dependent subset (2026-12-17,
     `docs/decisions/M13-csne-pivots.md`):* which rows of a dependent set of tight rows join
     the factor, a choice decided at the level of rounding, sets the path length:
     QE226 819 or 1628 iterations, QPCBLEND 166 or 346, through the number of degenerate
     points (75 → 146). A tie tolerance in the pivoted choice moves QE226 to 1293 or 2251.
     Choosing by sign instead (no re-test of dependent rows: they re-enter by blocking, in
     the virtual perturbation's order) does not remove it: QE226 933 or 2230 with the two
     pivot formulas, CVXQP1_S and QCAPRI worse. The sensitivity lies in the degenerate
     path itself; judge item 3 by totals over the sets, not by single problems.
4. *Proximal passes* (M8 items 2–3), QUADCMPC1 first.
5. *Start without Phase I* (M8 item 6): 35–70 % of the compiled work on GNAR, DOCSLS and
   LIPMWALK; also used by the tree later (E1 S1b).
6. *Loose ends and the convex freeze*: implicit equalities (§6.7), float32 runs of the test
   sets, M8's target in counts for the Python stage and in seconds for the C++ build, review
   of the public API, the convex part of the E5 checklist.
   - *Metric access layer, done (2026-12-18):* every read of `H` by the core goes through
     `_core/metric.py` (products, one entry, row sums plain, gathered or absolute, a column
     added to a vector, the dyadic factor of `H[F,F] + ρI`), as `A` goes through `data.py`;
     the LP's empty `H` is `metric.rows(H) == 0`. Results are bitwise unchanged, and
     `tests/test_data.py` keeps the core from reading `H` directly. It prepares a second
     storage of the metric: a factor `C` with `H = CᵀC` (least squares, condensed MPC,
     factor-model portfolios), whose face factor is built row by row from `[C_F; √ρ I]` with
     positive weights only (no pivot breakdown) and works with `κ(C)` instead of `κ(C)²` when
     the data come as `C`.
   - *Least squares, done (2026-12-18; `docs/decisions/M13-least-squares.md`):* `solve_ls` and
     `Problem(C=…, d=…)`; the metric `metric.Factor` takes the gradient term `Cᵀ(Cx − d)`, the
     face factor (dyadic QR of `[C_F; √ρ I]`) and the pivot of a joining variable (a sum of
     squares) from `C`, solves directly up to `κ(C)² ε < 1/100`, and refines the optimum by
     corrected seminormal steps. Accurate to `κ(C)·ε` up to `κ(C) ≈ 10⁸`; the QP form fails
     from `10⁶`. Then (same day): tall fits reduced to their triangle (R-only QR), low-rank
     fits read through `C`, the factor path in `nppro.compile()`. Open: `κ(C) > 10⁸` (a QR
     with `Q`; the solver stays Q-less for now).
     2026-12-23: a tall fit is held as the dyadic QR of the core (`Cᵀ` stored, so a column is
     one row); `CᵀC` and `|C|ᵀ|C|` are no longer formed.
   - *The least-squares family, done (2026-12-23; `docs/decisions/M13-ls-family.md`):* one row
     factor (`_core/rows.py`) is the metric of a tall fit, of recursive least squares
     (`Solver.add_rows`, `remove_rows`) and of soft least squares (`lbC`, `ubC`,
     `_core/soft.py`), all under hard constraints and with the engine unchanged; `solve_svm` is
     a wrapper. Open: rows added to a soft problem; the face factor is rebuilt after every
     change of rows.

**Done when:** items 1–6 are closed or triaged with a measured reason; no test set solves fewer
problems than in the table above.

## M14 – More from the exact line search (owner, 2026-12-23)

1. ✅ **Block changes with many rows**: the working set is predicted by passes of the method of
   multipliers, minimized by the method's own projected search (`_core/predict.py`,
   [`docs/decisions/M14-block-changes.md`](decisions/M14-block-changes.md)).
2. ✅ **Exact (L1) penalties** of rows and variables, `wx` and `wA` (`_core/penalty.py`,
   [`docs/decisions/M14-penalties.md`](decisions/M14-penalties.md)).
3. ✅ **Derivatives of the solution** from the final face factor (`_core/sensitivity.py`,
   `Solver.gradient`, `Solver.derivative`).
4. ✅ **New matrices**: low-rank changes of `H` in the face factor (`face.change_metric`,
   `Solver.update_hessian`), and whole new `H` and `A` with a warm start (`Solver.update`).
