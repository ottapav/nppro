# Benchmarks

CI runs every benchmark once a week (`.github/workflows/benchmarks.yml`) and writes the tables and
figures here and in the [README](../README.md#performance). Here is what we measure, and how.

## Test sets

The dense test sets of [qpbenchmark](https://github.com/qpsolvers/qpbenchmark): Maros–Mészáros
(dense subset), MPC and Free-for-all (dense). Each problem is solved at absolute tolerances of 1e-6
and 1e-9 (`tol_rel = 0`) and judged by the measures of the benchmark: primal residual, dual
residual and duality gap.

They are regression tests. Every problem in `benchmarks/results/baseline.json` must stay solved
at its level, unless the miss is within the rounding error of the benchmark's own measures. A pull
request that changes the solver runs this check too.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/maros_meszaros_time-dark.svg">
  <img src="assets/maros_meszaros_time.svg" alt="Setup and solve time of every Maros–Mészáros problem at absolute tolerance 1e-9, against problem size">
</picture>

## Comparison with other solvers

The Maros–Mészáros problems at 1e-9 with 15 other solvers (Clarabel, CVXOPT, DAQP, ECOS, HiGHS, jaxopt
OSQP, KVXOPT, OSQP, PIQP, ProxQP, QPALM, qpax, quadprog, SCS and SIP), all on one CI machine, one
solve at a time. The curve of a solver is the fraction of the problems it solves within a factor τ
of the fastest solver's time on that problem (a performance profile); the five strongest others are
in colour. The others are called through qpsolvers with qpbenchmark's settings at this accuracy
(the two JAX solvers in 64-bit floats), and every solver is judged by the benchmark's measures as
above, with a time limit of 60 s (`benchmarks/compare.py`). NPPro counts as solving a problem
only with status `OPTIMAL`; the others count when they report success.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/maros_meszaros_profile-dark.svg">
  <img src="assets/maros_meszaros_profile.svg" alt="Performance profile of NPPro and 15 other solvers on the Maros–Mészáros problems at absolute tolerance 1e-9">
</picture>

On the MPC set the geometric mean time of a solve, setup included, is about 1 ms. The
unsolved problems and the open work are listed in the [roadmap](../ROADMAP.md).

## QPLIB and MIPLIB 2017

[QPLIB](https://qplib.zib.de) and [MIPLIB 2017](https://miplib.zib.de) are not made for a dense
convex solver. They show how far NPPro reaches, and where it does not (`benchmarks/libraries.py`).

- **Relaxation**: the problem without its integrality conditions. Solving it does not solve the
  problem, so it is counted apart, also for an instance that MIPLIB calls open.
- **Solved**: status `OPTIMAL`, no constraint violated by more than 1e-6, and the objective of HiGHS
  to a relative 1e-6 (without a result of HiGHS, a duality gap of 1e-6). With integrality: the
  optimum that MIPLIB publishes. A **wrong** answer would be counted as such, and fails the run.
- **Attempted**: QPLIB as far as the dense factors fit in 3 GB; MIPLIB up to 3000 variables and 3000
  constraints, with integrality up to 1000 variables.
- **With integrality**: `nppro.discrete.branch_and_bound`, a plain tree search without cuts,
  heuristics or presolve. NPPro is no MIP solver; this is the yardstick for one. An instance with an
  integer variable without finite bounds is refused and counts as an error.

<!-- libraries:start -->
**QPLIB** (all 453 instances)

| Instances | In the library | Attempted | Solved |
|---|---:|---:|---:|
| Convex, linear constraints, continuous: solved as stated | 19 | 9 | 2 |
| The same with integer variables: only the relaxation is solved | 17 | 13 | 12 |
| Nonconvex, or with quadratic constraints: not a problem for NPPro | 417 | 0 | 0 |

QPLIB does not say which instances are open; it gives the objective of the best point it knows. On the 2 continuous instances solved, NPPro's objective differs from it by at most 4e-10 (relative).

**MIPLIB 2017** (benchmark set, by the status that MIPLIB gives an instance)

| Status | In the library | Relaxation attempted | Relaxation solved | With integrality attempted | Solved to the known optimum |
|---|---:|---:|---:|---:|---:|
| easy | 234 | 51 | 51 | 26 | 1 |
| hard | 5 | 1 | 1 | 1 | 0 |
| open | 1 | 0 | 0 | 0 | 0 |
| **Total** | 240 | 52 | 52 | 27 | 1 |

- QPLIB, relaxations included: 14 of 22 attempted solved, 2.2 times the time of HiGHS on the 12 both solve. Not solved: numerical error: 4270; time limit: 9002, 8938, 8906, 8559, 8567, 8785, 8991; too large: 14. Time limit 180 s; 2026-12-26 at `9886c39` (nppro 1.2.0).
- MIPLIB relaxations: 52 of 52 attempted solved, 9.1 times the time of HiGHS on the 52 both solve. Not solved: none. Time limit 60 s; 2026-12-26 at `9886c39` (nppro 1.2.0).
- MIPLIB with integrality: 1 of 27 attempted solved. Not solved: error: gen-ip054, gen-ip002, enlight_hard, neos-3046615-murg; time limit: 22; too large: 25. Time limit 60 s; 2026-12-26 at `9886c39` (nppro 1.2.0).
<!-- libraries:end -->

## Many active rows

`benchmarks/block_changes.py` compares cold solves of random dense problems with and without the
prediction of the working set, and with other solvers. Results:
[projected-search.md](projected-search.md#measured) and the
[decision record](decisions/M14-block-changes.md#measured).

## Closed loop

`benchmarks/oscillating_masses.py` runs the paper's oscillating-masses MPC
(horizons 5 to 50, up to 450 variables and 300 rows, 1000 steps each) and warm-starts every
step through `Solver.update`. Warm-started NPPro has the lowest mean solve time from horizon 10
upward: at horizon 50, 6.3 ms against 17 ms for OSQP (at its looser default tolerance), 30 ms
for quadprog and 44 ms for DAQP, all through qpsolvers. No solver failed, and the exact
solvers agree on the objective to 1e-13 (`benchmarks/results/oscillating_masses_20261209.*`).
Since 0.1.3 the projected path takes every bound and row it meets in one Newton solve: the
largest warm-started step of the 20 configurations takes 9–23 iterations, against 8–22 for a
cold start (135–216 before), and a warm step stays 2.5–4× faster than a cold one because it
keeps the factor (ROADMAP M12).
