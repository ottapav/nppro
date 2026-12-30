# NPPro ecosystem — master plan

> **Status:** §0 is the plan in force, the rest is its record · **Revised:** 2026-12-30 (eighth revision: the goal
> is a transparent and reliable solver through simplicity, [§0](#0-the-plan-in-force-2026-12-30);
> seventh, 2026-12-26: owner decisions, sparse done
> and C++ before `discrete`; sixth, 2026-12-25: state and gaps after
> release 1.2.0; fifth revision, 2026-12-12: owner decisions on
> the core façade, C++ as the only production language and sparse in Python after the dense path;
> fourth revision: strengths of the method
> and how to exploit them, §2.4, centered on hot start; third revision: delivery strategy is
> *Python prototype first, then translation to C++*; second revision: reviewed for consistency,
> coherence, completeness and competitiveness, see [Appendix A](#appendix-a-review-log)) ·
> **Baseline:** `nppro` 0.1.2 (alpha), `main` at `cf23e3f`
>
> **Scope.** Three layers: `nppro.core` (all computational ingredients), `nppro.convex` (the solver as
> it is today) and `nppro.discrete` (mixed-integer QP and LP on top). Structure, connections,
> problem classes, competitive position, delivery strategy, roadmap with gates. Algorithms of the new
> layer are sketched as deep as needed to judge the structure and the risks; they are not fully
> specified.
>
> **Relation to `ROADMAP.md`.** That file stays the design record of today's solver (M0–M12). This
> file sits above it. Its milestones are called `E0…E7` so they do not collide with `M0…M12`;
> [Appendix B](#appendix-b-existing-roadmap-items-and-this-plan) maps the two. The roadmap's earlier plan
> (§11.2, M10) is superseded by the C++ decision of this document; `ROADMAP.md` has been aligned (header,
> D2, D13, §7.1, M8 priorities, M10, M11, M12, §11.2, §12.3).
>
> **Read as a record.** Written before 1.0, at the baseline above: "today", "exists" and the
> figures of §2 refer to that date. The current state is in `README.md`, `ROADMAP.md` and
> `CHANGELOG.md`. **[§0](#0-the-plan-in-force-2026-12-30) is newer than the rest and prevails
> where they differ.**

Legend: ✅ exists today · 🔧 planned, low risk · 🔬 research, with a go/no-go gate.

## Contents

0. [The plan in force](#0-the-plan-in-force-2026-12-30)
1. [Vision, scope, segments and delivery strategy](#1-vision-scope-segments-and-delivery-strategy)
2. [Starting point and competitive landscape](#2-starting-point-and-competitive-landscape)
3. [Ecosystem architecture](#3-ecosystem-architecture)
4. [Connections between the layers](#4-connections-between-the-layers)
5. [Problem classes](#5-problem-classes)
6. [Module plans](#6-module-plans)
7. [Roadmap, gates, pivots and the C++ translation](#7-roadmap-gates-pivots-and-the-c-translation)
8. [Quality bar, verification and benchmark method](#8-quality-bar-verification-and-benchmark-method)
9. [Risks](#9-risks)
10. [Open decisions](#10-open-decisions)
11. [References and provenance](#11-references-and-provenance)
- [Appendix A: review log](#appendix-a-review-log) · [Appendix B: existing roadmap items and this plan](#appendix-b-existing-roadmap-items-and-this-plan)

---

## 0. The plan in force (2026-12-30)

### 0.1 Goal: transparent and reliable, through simplicity

*Set by the owner on 2026-12-30. The rules, numbers and order below are the proposal for it.*

NPPro is to be a solver whose **answers can be trusted** and whose **steps can be explained**. Both
come from the same source: fewer rules, each with a reason. Speed follows; it is not the first goal.

| Promise | What it means | Today |
|---|---|---|
| **A status says what is true** | `OPTIMAL`: every residual, in the user's units, is within the tolerance the user set. `INFEASIBLE`, `UNBOUNDED`: a certificate that was checked | certificates: yes. `OPTIMAL`: a row may miss by 100 tolerances (`ENGINE_ROW_VIOLATION`, scaled). With nearly dependent rows 56 of 273 `OPTIMAL` results miss, the worst by 498; without them none of 904. `Result.primal_residual` shows it, the status does not |
| **A solve can be followed** | the result tells which stages ran, what each one did and which rescue was needed | `Result.events` counts some of it. The iteration log exists only in the Python reference, not in the C++ core that users run |
| **Every rule has a reason** | a proof or a measurement, written where the rule stands | the engine ends (`ROADMAP.md` §6.3), the prediction converges ([docs/convergence.md](docs/convergence.md), new). 77 settings; for 32 of the 56 tested, making them four to ten times larger or smaller changes no result and hardly the work (below) |

**The settings, measured** (2026-12-30, scratch build with run-time settings, dense float64). Each
of the 56 settings that a dense QP or LP reads was made four to ten times smaller and larger (counts
also off), 1 664 solves each: random, integer (degenerate), nearly dependent, badly scaled and
infeasible problems, small Maros–Mészáros problems, cold and warm, prediction on and off.

| Effect of the change | Settings |
|---|---|
| no solve changes at all | 19, among them five of the proximal loop, two of the three of the cycle detector, the limits of the scaling |
| no result changes, less than 2 % more or fewer Newton solves | 13, eight of them of the prediction |
| up to two results change, or more than 2 % of the solves | 12, nine of them of the prediction |
| three or more results change | 12: the tolerance, two of rounding (`ROUNDING`, `FACE_RESTORE`), two of scaling, `FACE_TAU_DEP`, the retry weight of the proximal loop, `ENGINE_ROW_VIOLATION`, `ENGINE_N_VIRTUAL`, `ENGINE_N_RESTORE`, `REFINE_TRIES`, `SETTLE_MOVES` |

So none of the 19 settings of the prediction decides about more than two results. A setting without
effect here may still guard a case that this set does not contain. It is a candidate, not yet a
verdict.

### 0.2 Rules

Fixed by the owner (2026-12-29): the method is primal; from a feasible start `x` stays feasible and the
objective never rises; multipliers are variables, not parameters; a change of the method brings no
new parameter.

1. **Right, or honest.** A missed tolerance is never called `OPTIMAL`.
2. **Remove before you add.** The number of settings only falls. A test holds it, as the coverage is held.
3. **A mechanism earns its place.** Switched off, it must cost results, or more than 5 % more Newton
   solves on a standing family. Otherwise it goes.
4. **Simplicity may cost a little speed, but no answers.** At most 10 % more Newton solves on average over
   the families, and in total no fewer problems solved.
5. **One way to do a thing.** One solver in C++; Python hands over the data and shows the result.
6. **Proof or measurement.** What a proof assumes, the code guarantees by construction where it can.

### 0.3 Order

One pull request per step, each of value on its own. Steps 1 to 6 come before new features.

| # | Step | Why | Done when |
|---|---|---|---|
| 1 | **Honest `OPTIMAL`.** The final check uses the tolerance of the user, for rows too; what misses is `SUBOPTIMAL` and says by how much. After the branch `near-dependent-rows`, which works on the same check | promise 1 | no `OPTIMAL` above its tolerance in the standing families; the message names the row |
| 2 | **The proof of the prediction** | was the oldest gap in this plan | done: [docs/convergence.md](docs/convergence.md) |
| 3 | **One rule for the passes.** After every pass `σ` ten times larger, `ρ` a hundred times smaller; the working set is handed to the engine when two passes agree on it; a pass that breaks down ends the prediction. No judging of "easy", "slow" or "settled" passes | what the proof assumes then holds by construction; 8 of its 19 settings go (`FAST_GROWTH`, `SLOW`, `LOWER`, `MAX_FAILS`, `EASY`, `VERY_EASY`, `RAISE`, `SETTLED`) | prototype measured, see below. Both cores, no status lost on the test sets |
| 4 | **Every setting on trial.** The sweep above becomes a script in `benchmarks/`; what has no effect there or on the large sets is removed or derived from `ε` and the size | rules 2 and 3 | each setting that stays has a test that fails without it; the count is locked |
| 5 | **A solve you can follow.** One line per stage in `Result`: start, passes, Phase I, engine, check, and every rescue (restart, refinement, restoration), with solves and residuals. The same from C++, Python and C | promise 2 | one worked example in the user guide; no rescue without a line |
| 6 | **One solver.** Python uses the complete solver of the C library (`cpp/src/solver.hpp`) through a thin binding. Its set-up code in Python goes | rule 5; it also takes a cold 5 × 5 solve from 155 to 9 µs | same bits as today; less Python code |
| 7 | **Warm starts: rows that a release frees in vain return together** | halves the Newton solves after a large change, without a parameter | prototype measured (126 000 solves); both cores |

*Prototype of step 3* (C++ only) against today, Newton solves, geometric means: 29 Maros–Mészáros problems
with 300 to 1 000 variables 1.07, the same as LPs 0.90; 44 smaller ones 1.06 and 0.98; random dense problems
with 100 to 400 variables 1.11 (QP) and 1.05 (LP); ten small random families 1.03 to 1.16, on average 1.10. No
status differs there, and the time is about equal. On 2 700 solves of hard families 1.03: nine with nearly
dependent rows go from `OPTIMAL` to `SUBOPTIMAL` and eleven the other way, and one objective differs by 1 %.
QGFRDXPN was left out: its passes are known to crawl.

**After that**, in this order: independent benchmark results and the closed-loop comparison; time on
a real board (E6 T7); the decision on `discrete` (E1, checkpoint 1 of §7.3).

**Parked**, to keep the solver small: a sparse face factor, eigenvalue problems, local solutions of
nonconvex QPs, new problem classes. Each needs a decision of the owner.

### 0.4 Where the parts stand

| Plan item | State |
|---|---|
| E0 groundwork | done (§7.1) |
| M13 finish `convex` | mostly done; what is open is in `ROADMAP.md` §8 |
| Since M13 | least-squares family (soft, robust and recursive fits, SVM), block changes by prediction, derivatives, new matrices with a warm start, exact L1 penalties (M14), nonlinear least squares |
| E1 node-solve study | primal route measured; go/pivot decision open |
| E3 sparse | done at its present scope (owner, 2026-12-26): sparse storage and data access, sparse Newton systems in the prediction (`core/ldl.py`). The face factor stays dense |
| E6 C++ translation | T0–T5 done for all of `convex` (2.0.0): the package runs on the C++ core, numba compiles the reference in the tests; a C library with footprints for Cortex-M ([docs/cpp-port.md](docs/cpp-port.md), [docs/c-interface.md](docs/c-interface.md)). Open: the tree (T6), the time on a real board (T7) |
| E2, E4, E5, E7 | not started. The interface is at 2.x with semantic versioning, so "1.0" of E7 is overtaken |

### 0.5 What else is missing

| Gap | Note |
|---|---|
| Independent benchmark results | own runs only (§2.1) |
| Warm-started closed-loop comparison, more than one problem family | the main claim of the method |
| Kernel benchmark against LAPACK (GEQRF, GEQP3, GELS; ill-conditioned matrices) | requested by the owner, not built |
| Nearly dependent rows | mostly solved on the branch `near-dependent-rows`; two rows closer than about 1e-8 on the face still end in `NUMERICAL_ERROR` |
| Large sparse problems | the dense face factor is the bottleneck above about 1000 variables, by decision (`docs/decisions/M11-sparse-factor.md`) |
| Feature combinations | rows can be added to least squares only, not to soft fits; presolve rejects penalties; penalties and soft or robust rows exclude each other; derivatives are missing for presolved and row-updated problems; `update_hessian` needs a dense `H` |
| Mixed-integer layer | reference tree only; 3.5–4.1 times the iterations per node of BnB-DAQP (E1) |
| CVXPY interface, batch solving | parked behind steps 1 to 6 |
| Ownership | `ROADMAP.md` D14 asks to confirm the ownership of the thesis algorithm with CTU. Releases are out and the repository records no confirmation (see also Q6) |

### 0.6 For the owner to decide

Q21 to Q24 in [§10](#10-open-decisions): the strict `OPTIMAL`, the price of a simplification, the pause for new
features, the name of the prediction.

*History.* The order of 2026-12-26 (solve logic into the compiled core, C++ before `discrete`) is carried
out up to its step 4; its step 5, E1, now follows the steps above.

---

## 1. Vision, scope, segments and delivery strategy

**Goal.** One family of exact solvers for small and medium quadratic problems that are solved many
times with related data, first convex, then mixed-integer. Every layer gives the guarantees of
today's solver: a verified KKT point with its multipliers, a certificate for every failure
status, static memory, deterministic results.

**Thesis.** The *working set* is the common currency.

| Layer | What the working set is there |
|---|---|
| `convex` | the warm-start state between solves (MPC, parametric sequences) |
| `discrete` | the state of a branch-and-bound node, cheap to store and to resume from |

### 1.1 Delivery strategy: prototype first, then C++

| Stage | Language | Purpose | Produces | Judged by |
|---|---|---|---|---|
| **P Prototype** (E0–E5) | Python with the numba core as it is today | confirm algorithms, API and problem classes; take the decisions of this plan cheaply | an executable specification, test sets, golden artifacts, decision notes | correctness (independent checkers), solved sets, **machine-independent cost metrics** (iterations, factor operations, flops) |
| **C Production** (E6–E7) | C++17 core with a C ABI; the Python package becomes a thin shell over it | speed on tiny problems, no JIT warm-up, embedded use, small footprint | library, wheels, embedded builds | time against competitors, footprint, worst-case time |

Consequences that run through the plan:

* The prototype is written **for translation** (rule R9, §3.3): pure functions over arrays, no
  allocation, explicit evaluation order, typed integers. What is not translatable does not go into
  `core`.
* The prototype is **not** optimized for tiny-problem speed. Wrapper overhead (10–14 µs), JIT warm-up
  and a Python tree loop are accepted in stage P; the questions they would distort are answered
  with counts, not with seconds (§7.1, E1).
* Final speed claims are made on the C++ build only (§8.2).
* **Prototype confirmed** is a gate (E5), not a feeling: after it the algorithms are frozen and
  changes follow a change record (§7.4).
* The Python/numba implementation does not disappear: it stays as the **reference implementation**
  (R8) that the C++ code is tested against.

### 1.2 Target segments

The plan is judged against these, in this order of priority.

| Segment | Who | What they need | Route |
|---|---|---|---|
| **S1** Python-side convex and hybrid-MPC work | control researchers and engineers: simulation, tuning, closed-loop studies | very fast repeated solves, simple API, reproducible results | prototype now (`convex` ✅, `discrete` E2); after E6 the same API over the C++ core |
| **S2** Embedded real-time | MPC on microcontrollers and controllers | small footprint, no allocation, no Python, worst-case time | **a goal, reached through the C++ core and its C ABI (E6)**; static memory ✅ already shapes the design. Not reachable in stage P |
| **S3** Exact and certified solving | verification, teaching, safety-relevant studies | certificates for every failure, independent checkers, determinism | ✅ for convex; extended to `discrete` (certified pruning, proof log) |
| **S4** General MIQP at scale | OR practitioners | cuts, heuristics, presolve, parallelism at the level of commercial codes | **not a target** |

**Positioning.** Where active-set methods win: dense or moderately sized problems, many solves,
a need for exact vertex-type answers, exact multipliers, certified infeasibility, predictable
memory and run time. The ecosystem aims at that sweet spot and extends it from convex to
mixed-integer problems. It does not try to beat interior-point or first-order codes on large sparse
problems, or commercial codes on general MIP.

**Non-goals.** Nonconvex and global optimization, except nonlinear least squares (Q19; removed from this plan on 2026-12-12; the layering
leaves room for a module above `convex` later, and a future name cannot be `nppro.global`, because
`global` is a Python keyword), conic programming (SOCP, SDP), general NLP and MINLP, large-scale
sparse MIP with the full cut and heuristic machinery of commercial codes, GPU solvers. A class is
added only if (a) its node or subproblem is a convex QP or an LP over box and affine constraints
and (b) consecutive subproblems are related, so that warm starts pay off.

---

## 2. Starting point and competitive landscape

Facts about the code are read from `README.md`, `ROADMAP.md`, `CHANGELOG.md`, `docs/user-guide.md`,
the trial kernel port (§7.4, T0) and the sources at the baseline commit. Facts about other solvers
come from the papers and pages listed in §11 and were read on 2026-12-12; the comparison is only
as good as those sources.

### 2.1 Assets that carry over

| # | Asset | Where it lives | Why the layers above want it |
|---|---|---|---|
| A1 | **One face factor** `W = [R \| X]` plus Schur factor, dyadic (`UᵀDU`, square-root free). Each working-set change is a rank-one update, O(n_F² + n_F k + k²) | `core/face.py`, `kernels.py` | A B&B child differs from its parent by one or a few constraints |
| A2 | **Warm start through `face.transition`**: applies the changes one by one if `c ≤ max(1, (n_F+K)/4)`, else rebuilds | `core/face.py` | The cost of moving between nodes is decided by one existing rule |
| A3 | **Exact vertex-type solutions with multipliers**; verified exit (exact gradient, KKT check, active rows restored onto their bounds). `Result` already reports `primal_residual`, `dual_residual`, `duality_gap` | `core/engine.py`, `api.py`, `result.py` | Multipliers are reduced costs and dual information; the verified gap is the base of a certified bound |
| A4 | **Certified `INFEASIBLE` / `UNBOUNDED`** (Farkas vector, recession ray), from work already done. The start pass already computes row activity bounds `L_j`, `U_j`. Inverted bounds (`lb > ub`) are detected in the O(n+m) start | `core/certificate.py`, `start.py` | Certified pruning of nodes; branching conflicts cost almost nothing; the activity bounds are the core of bound propagation |
| A5 | **Static memory**: about 5n² numbers, no allocation in `solve()`, closed-form `estimate_footprint` | `workspace.py` | Predictable footprint per B&B worker; the basis of the embedded story |
| A6 | **One engine** for QP, LP, Phase I and proximal passes; the only switch is the metric (`H + ρI` or identity). Variables and rows are one constraint family | `engine.py`, `rules.py` | Node solves use the same engine; new behavior enters as drivers, not mode flags |
| A7 | **Proportioning**: all wrong-sign constraints are released at once, not one per iteration | `rules.py` | Many constraints change at once when a big-M binary flips (hypothesis H1) |
| A8 | **Compiled core that releases the GIL**; independent solvers run in parallel threads | `core`, M9 item 9 | Parallel tree search in the prototype |
| A9 | **Verification infrastructure**: KKT oracle, planted-solution generators, Hypothesis state machines against a dense reference factor, qpbenchmark regression ratchet in CI, an engine trace (`NPPRO_TRACE=1`) | `tests/`, `nppro.testing`, `benchmarks/` | The same pattern extends to `discrete`, and the trace and reference factor are the seeds of the golden artifacts for the C++ translation |
| A10 | **Exact power-of-two scaling** | `core/scaling.py` | Integer bounds map through the scaling without rounding, so branching bounds stay exact |
| A11 | **Existing counters** in `Result`: `iterations`, `outer_iterations`, `phase1_iterations`, `restart_iterations`, `restarts`, `updates`, `refactorizations`; the `working_set` codes (0 free, −1, +1, 2 equality, 3 dependent) | `result.py` | The tree reports its work in the same units; these are the machine-independent metrics of stage P |
| A12 | **Translation-friendly shape**: `core` is plain functions over arrays, no Python objects, one specialization per dtype, numpy-scalar constants, documented division invariants (§11.3 of the roadmap) | D13, `tests/test_compile.py` | The code is already close to what a C++ port needs |
| A13 | **A precedent for bitwise-faithful porting**: a trial port of four factor kernels agreed with numba bitwise (same products, same summation order, no FMA contraction) and ran within 3 % of numba for n ≥ 600 | `ROADMAP.md` §11.2 | The method and arithmetic rules carry over to C++ |

Measured at the baseline (README): Maros–Mészáros dense 60/62 solved at 1e-6 (47 at 1e-9), MPC 64/64,
free-for-all 21/22; MPC geometric mean about 1 ms; closed-loop oscillating masses at horizon 50:
6.3 ms warm-started against 17 ms (OSQP), 30 ms (quadprog), 44 ms (DAQP). These are our own runs
on one problem family; the independent confirmation (qpsolvers and qpbenchmark pull requests) is
still open.

### 2.2 Liabilities that shape the plan

| # | Liability | Evidence | Consequence |
|---|---|---|---|
| L1 | **Primal method: needs a feasible iterate.** A bound change that cuts off the current point forces clipping and, with violated rows, a Phase I | Phase I ran on 33 of the 64 MPC problems and on 15 of the 22 free-for-all problems before the projection-start trial (ROADMAP M9 (c)) | Central risk of `discrete`, but **not fatal**: a primal active-set solver at the nodes of a hybrid-MPC tree has been reported competitive with Gurobi (BB-PRESAS, §2.3). Gate E1 |
| L2 | **Warm-start worst case.** Warm starts cut mean iterations by 25–45 % but the worst step exceeds the cold worst in 7 of 20 configurations (113 vs 63, 216 vs 122) | ROADMAP M9, M12 | Same mechanism as L1: block releases that the next step undoes (undone fraction 4 % for one constraint, 18 % for two, 48 % for three, 77 % for six or more) |
| L3 | **Dense only.** n = m = 1000 needs 33 MB (float64); beyond n ≈ 10⁴ a sparse path is needed | README, ROADMAP §11.4, M11 | `discrete` starts dense; the data-access layer must stay dense/CSR neutral |
| L4 | ~~`H` and `A` are fixed after construction~~ (2026-12-24: `update(H=…, A=…)`, `update_hessian`; `A` as a whole only, not single rows) | user guide | Fine for integer branching (only bounds change) |
| L5 | **Python boundary and JIT warm-up.** `Solver.solve` wrapper is 10–14 µs plus a 3–5 µs compiled call; cold compile of all paths about 52 s | ROADMAP M8/M9, §11.2 | **Prototype-only.** Removed by the C++ translation (E6). Until then time per node is not the metric; counts are (§7.1) |
| L6 | **Degenerate cycling**: handled by the virtual perturbation since 2026-12-16 (no working set repeats; restarts on Maros–Mészáros 10 → 2); two Maros–Mészáros problems (QCAPRI, QFORPLAN) and ICULS1 unsolved at 1e-6 | README | Degenerate B&B nodes will meet the same issue; ties are activated one per solve (cost on degenerate random QPs ~15 %) |
| L7 | **Semidefinite `H` triggers the proximal loop for every solve.** The weight `ρ` is fixed once at construction by a global definiteness test (`prox.choose_weights`, D12), not per face. Typical MIQPs have binaries (or big-M indicators) that do not appear in the objective, so `H` is singular on them. Passes cost at least 2 per solve (mean 1.9–2.0 on the stress set), many more for small curvature | `api.py`, ROADMAP §6.6, M8 | Node cost on the most common MIQP structure is a multiple of the strictly convex cost, even deeper in the tree where fixed binaries have left the face and `H[F,F]` is definite. See §6.2.2, study S2 |
| L8 | **First-run experience.** The first solve compiles for about a minute after an install; competitors ship instant wheels | README | Adoption cost for S1; **removed by the C++ core (E6)**, where numba leaves the runtime dependencies |
| L9 | **Path sensitivity under changed rounding.** The M8 changes altered rounding and degenerate near-LP problems took other paths (QBRANDY, QSCSD1, QFORPLAN family); `test_regression_set` and the benchmark ratchet exist for this reason | ROADMAP M8, CHANGELOG | A C++ port cannot be accepted by iteration-for-iteration equality on degenerate problems. Acceptance is by classes (§7.4) |

### 2.3 Competitive landscape

| Segment | Competitors | What is known (source in §11) | Where NPPro can plausibly win | Where it will not |
|---|---|---|---|---|
| Dense convex QP, repeated solves | DAQP (dual active set, MIT, C), qpOASES, PIQP, ProxQP, OSQP, Clarabel, qpmad | A 2025 review of real-time QP solvers finds dense active-set methods best for small dense QPs: DAQP about 0.029 ms median in Python on a small whole-body-control QP against 0.14 ms (PIQP), 0.38 ms (ProxQP), 0.76 ms (OSQP). **Reusing the solver object gave DAQP a 24.8× gain; its warm start only 1.22×** | Condensed and medium dense MPC with warm start (own closed-loop result 6.3 ms vs DAQP 44 ms at horizon 50, to be confirmed independently) | Large sparse problems: in the same review sparse MPC N=40 takes 3.4 ms (PIQP) against 107 ms (DAQP); a dense active-set solver will not change that |
| Hybrid-MPC MIQP, embedded | **BnB-DAQP** (C, MIT, STM32F411, 25.4 kB total footprint): dual active set, depth-first, lexicographic branching, early termination by dual bound; reported faster than Gurobi 9.5.2 on random MIQPs up to n = 200, m = 400 and on a cart-pole-with-wall MPC (n = 24, m = 96, 12 binaries) | Gurobi explores fewer nodes; BnB-DAQP wins on time at these sizes. Requires strictly convex `H`; binaries get `ε(δ − ½)²` added (a constant on binary points) | Time per node once the C++ build exists; better trees (branching rules, best-first with cheap jumps, bound propagation); certified pruning; semidefinite `H` handled natively | Footprint and microcontroller deployment before E6. **Footprint is not a given even then, see the estimate below** |
| Hybrid-MPC MIQP, structure-exploiting | BB-PRESAS (primal active set, block-sparse), BB-ASIPM (MERL, C): reported competitive with or 2–3× faster than Gurobi, and more than 10× faster than MOSEK, on hybrid MPC benchmarks with horizons 2–15; BB-ASIPM fastest up to two obstacles, Gurobi faster from three | Tree propagation across MPC steps, pseudocost reuse, tailored presolve (domain propagation, coefficient strengthening, probing, heuristic presolve) | **Proof of principle that a primal active-set node solver works.** Not necessarily publicly available; we cannot rely on benchmarking against them | Large-horizon block-sparse MPC without a sparse face (E3) |
| General MIQP | Gurobi, CPLEX, MOSEK, SCIP; HiGHS has no MIQP (maintainers, discussion #2919) | Mature cuts, heuristics, parallelism | Nothing in S4. Tiny dense instances with tight time budgets only | Everything else |
| Exact / certified | none of the above documents independent checkers for every status | — | Certificates, verified exits, deterministic runs (S3) | — |

**Footprint estimate for the embedded comparison (not a measurement).** The roadmap's closed form
(§5.1) for n = 24, m = 96, all 96 treated as general rows, float32 gives `n' = 25`, `p = 25` and
about 5 400 numbers, so about 22 kB of workspace, plus about 2 kB for a scaled copy of `H`, before
the code and before the node store. BnB-DAQP reports 25.4 kB for everything, code included. So the
dense workspace alone is of the same size as the competitor's total; whether S2 is competitive on
footprint depends on packed triangular storage (M10, about 20 %), caller-owned `H` and `A` without
scaled copies (§7.4), the number of rows that are really bounds, and code size. This is a risk
(K15), measured in E6, not a claim.

**Differentiation hypotheses.** Each is a claim we must test before making it.

| # | Hypothesis | Test (where) |
|---|---|---|
| H1 | Proportioning releases and activates many constraints per iteration; when a big-M binary flips, many rows change at once, so iterations per node are lower than for one-change-per-iteration methods | iterations per node against BnB-DAQP's solved linear systems on the same tree (E1 S0) |
| H2 | Warm start by `(x, ws)` plus `face.transition` makes jumps cheap enough for best-first or plunging search, which gives smaller trees than depth-first | node count and flop-model time, jump-cost model (E1 S3) |
| H3 | Semidefinite `H` can be handled at the nodes at acceptable cost with per-face `ρ` and binary regularization | E1 S2 |
| H4 | Every prune is certified and the whole run is reproducible and independently checkable (product feature, not performance) | tests (E2) |
| H5 | One front end for LP, QP, MILP, MIQP with the same options, status and result vocabulary (product feature) | API review |
| H6 | The C++ build with static memory reaches a footprint within 2× of BnB-DAQP's on the cart-pole example and a worst-case time within 1.5× on the DAQP suite | E6 |
| H7 | **Factor checkpoints make the second child hot.** Restoring a saved factor and applying one `fix_var` costs a small fraction of the rebuild that a depth-first sibling pays today; the share of nodes that start hot rises from about one half (first children only) to nearly all | E1 S4 (share of hot, checkpointed and rebuilt nodes; cost per node) |
| H8 | **Integer variables placed last in the factor make branching fixes cheap**, because `fix_var` deletes a column by rotations whose cost depends on its position | E1 S4 (timing of `fix_var` against position) |
| H9 | **Reduced-cost fixing from exact multipliers** fixes a measurable share of the binaries at the nodes and shrinks the face, with no extra solve | E1 S4, E2 (fixed binaries per node, node and time reduction) |

**What would make us lose.** BnB-DAQP plus a better branching rule covers S1 and S2 with a smaller
code base and a C library. The answer is H1–H3 and H7–H9 on measured trees, H4 as a feature, and H6
on the C++ build, or a decision to stop (§7.3).

### 2.4 Strengths of the method and where to exploit them

What is specific to NPPro, why it is a strength (evidence in the code or the roadmap), and where the
plan uses it. This section drives the priorities of E1 and E2. Statements marked *to test* are
reasoning, not measurements. What the problem classes share in the core, measured, and the ideas that
follow from it are in [docs/shared-core.md](docs/shared-core.md).

| # | Strength | Evidence | Where to exploit it | Plan reference |
|---|---|---|---|---|
| X1 | **Cost scales with the face size `n_F`, not with `n`.** Every variable that is fixed leaves the factor | `face.fix_var`, `transition` | Deep nodes get cheaper. Branching and propagation should aim at fixing many variables early; report `n_F` per depth. With semidefinite `H`, fixed binaries leave the face and `H[F,F]` often becomes definite (the per-face `ρ` case) | §6.2.2, §6.2.3, E1 S4 |
| X2 | **Every working-set change is a rank-one update**, rows included: an added row is one Schur update, a removed row one downdate | `face.py`, `kernels.py` | Cheap probes (change, solve, undo); lazy constraints and conflict rows as a later extension; bound tightening at nodes | §6.2.4, E4 |
| X3 | **The factor can be saved and restored.** It is plain arrays of size of the order `n²`, so a copy costs microseconds where a rebuild costs `n_F³/3` flops | `transition` rebuilds when more than `max(1, (n_F+K)/4)` constraints change | **Hot start for every node (§2.4.1)**: checkpoints at branching nodes make the second child as cheap as the first | H7, §6.2.3, E1 S4 |
| X4 | **Position-dependent update cost**: `free_var` appends a variable at the end of the factor, and `fix_var` deletes a column by rotations from its position onward | `face.free_var`, `face.fix_var`, `kernels.dyadic_delete` | Put the integer variables last (a permutation made once in `MIProblem`): branching fixes become trailing deletions. Whether the cost is proportional to the trailing part is an inference from the code, *to test* | H8, E1 S4 |
| X5 | **Exact multipliers at a verified exit** (vertex-type solutions, exact gradient, KKT check) | A3, `result.py` | **Reduced-cost fixing (§2.4.2)**: by convexity, a binary at its bound with multiplier `λᵢ` costs at least `λᵢ` to flip, so if `φ + λᵢ` exceeds the incumbent the binary is fixed. No extra solve, and the face shrinks (X1) | H9, §6.2.4 |
| X6 | **Certified infeasibility with a Farkas vector** from work already done | A4, `certificate.py` | Certified pruning now. *Later (to test):* the support of the Farkas vector names the rows and bounds that conflict, which is the raw material for conflict rows, as in SAT-based search | §4.6, E4 |
| X7 | **Primal feasibility of the iterates** (box exact, rows to the Harris tolerance); a truncated solve returns a feasible point | engine invariants, `Status.MAX_ITER` returns the best feasible iterate | Convex MPC at a deadline: a safe, suboptimal control (S2). For MIQP the property holds only at leaves with the integers fixed (fix-and-solve, diving), so claim it that narrowly | S2, E2 heuristics |
| X8 | **Proportioning: many releases and activations in one iteration** | A7, `rules.release_constraints` | A big-M flip changes many rows at once (H1). This is also why path-following (homotopy) is a poor fit: it changes one constraint per breakpoint (§2.4.4) | H1 |
| X9 | **Sequences where only `f` changes** (proximal passes, bound-tightening LPs, convex-concave iterations, parametric sweeps) need no Phase I and reuse everything | warm-start matrix §4.3, prox loop | A fast path for f-only sequences in `core` (skip the checks of the start pass, keep the factor and the scaling); order batches by working-set distance (§2.4.3) | §4.3, E0, E4 |
| X10 | **A warm state of `O(n + m)` bytes** (`x`, `ws`) | `Solver.update` keeps `x`, `ws`, factor | Nodes move between workers and across closed-loop steps; checkpoints a fallback | §4.1, §6.2.3 |
| X11 | **Exact power-of-two scaling** | `scaling.py`, A10 | Integer bounds map to scaled bounds without rounding | §4.1 |

#### 2.4.1 The hot-start ladder

"Hot" means the factor is reused, not only `x` and `ws`. Five levels, from cheapest:

| Level | Situation | Cost today | Plan |
|---|---|---|---|
| L0 | next solve of the same solver after `update()` (MPC step) | updates only (factor kept) | exists; worst case open (M12-2, hot-or-cold race §2.4.3) |
| L1 | **first child**, solved right after the parent | one `fix_var` plus a few updates | exists once the tree keeps the live factor |
| L2 | **second child** after the first child's subtree | the live factor is far from the parent's face: more than `max(1, (n_F+K)/4)` changes, so a rebuild `n_F³/3 + n_F²k + n_F k²` flops | **checkpoint** the parent's state when both children are open (H7) |
| L3 | jump to a node chosen by best-first or plunging | `face.transition` or a rebuild | stored checkpoint only if the pool allows, else the measured rebuild (S3) |
| L4 | next closed-loop step (D3) | as L0 plus shifted incumbent | root checkpoint kept between steps |

*Checkpoint contents:* the used part of the factor (`n_F × n_F` block of `W`, the columns of `X`, the
Schur factor `R_S`), the permutation and position vectors, `x`, `ws`, `g`, `y` and the multipliers. It
is **not** the scaled `H` and `A`, which are shared (§4.1). *E0 prototype:* `Solver.checkpoint`
copies the whole state buffers of the workspace (the data part included, so `rollback` also
restores the bounds), which is correct and allocation-free but of the order `5n²` numbers; copying
only the used part is an optimization that E1 S4 decides on. The size is of the order `n²` to `2n²`
numbers when the face is large and much smaller deep in the tree (*to measure*; not yet derived from
`workspace.py`).

*Pool:* preallocated before the search, sized `D_max × checkpoint size` with `D_max` given by the
number of integer variables and a user cap; static memory (R4) holds. Checkpoints are taken only at
nodes with two open children and released when the second child ends. When the pool is full, the
node falls back to a rebuild and says so in `stats`.

*Order of magnitude (estimate, not a measurement):* n = 100 in float64 is about 80 kB per
checkpoint, copied in microseconds against 0.3–0.7 ms for a rebuild (§6.2.3). At the DAQP cart-pole
size (n = 24, float32) a full-size checkpoint is a few kB, and with `D_max = 12` the pool would be
comparable to BnB-DAQP's whole 25.4 kB footprint, so on embedded builds the pool is optional and its
size is a footprint trade-off (K17).

#### 2.4.2 Reduced-cost fixing from exact multipliers (X5)

At a node with certified optimal value `φ` and verified multipliers, let constraint `c_k(x) ≥ 0` be
active with multiplier `μ_k ≥ 0`, so `∇f(x*) = Σ μ_k ∇c_k`. For a convex `f` and every feasible `x` of
the node, `f(x) ≥ φ + Σ μ_k c_k(x) ≥ φ + μ_i·c_i(x)`. For a binary at its lower bound, `c_i = x_i`, so
any point with `x_i = 1` has `f ≥ φ + μ_i`. If `φ + μ_i > incumbent − max(gap_abs, gap_rel·|incumbent|)`,
the binary is fixed at its bound. The curvature term `½(x − x*)ᵀH(x − x*)` strengthens it further
(optional). Derived here by hand; to be confirmed by a property test against fix-and-solve on small
instances, and the rounding floors of the bound (§4.5) must be subtracted. It costs `O(n)` per node
and shrinks the face for all descendants.

#### 2.4.3 Warm-ordered batches and the worst-case guard

* **Batches** that share `H` and `A`: the `2n` bound-tightening LPs, strong-branching probes, scenario
  and multi-parametric MPC. Solve them in an order that minimizes the working-set distance between
  neighbors (nearest-neighbor ordering over the previous working sets), keep the factor alive
  between them, and use checkpoints for probes that are undone.
* **Hot-or-cold race** for sequences (L2 of §2.2): a warm solve gets an iteration budget derived from
  the cold cost (for example a multiple of the recent cold iteration count), and a solve that
  exceeds it restarts from the projection start. `Result` already counts `restarts` and
  `restart_iterations`, and a `minimize_with_restart` driver exists; its trigger rule has not been
  read for this plan, so the budget policy extends it after review.

#### 2.4.4 Considered and set aside

| Idea | Why not now | What remains |
|---|---|---|
| **Homotopy (parametric path following) for branching steps.** Move the branching bound continuously from the parent's value to the new one and follow the optimal active-set path (as the online active-set strategy of qpOASES does); it avoids Phase I and gives a bound along the path | Path following changes one constraint per breakpoint, so it loses the block changes of proportioning (X8, H1). It needs a dual ratio test and a tie rule for simultaneous multiplier crossings, and does not apply with a proximal metric (`ρ > 0`). The expected gain is the avoided Phase I, which the projection start (M9 (c)) and M8 item 6 already address | The bound `φ + λᵢ·Δ` it yields is the reduced-cost bound of §2.4.2, available without any path. Revisit only if E1 S0 shows that Phase I nodes dominate the node cost |
| **Dual-form driver** (route 2 of §6.2.5) | Remains a study (E1 S1), not a commitment | — |

#### 2.4.5 Extension points toward nonconvex problems (not in scope)

Nonconvex and global optimization stay out of scope (§1.2). The layering leaves room, and some
pieces already exist, which is why a later module is plausible. All of the following is reasoning
for future planning, not a commitment:

* **Local solutions.** The factor reports `BREAKDOWN` when a new pivot is not positive
  (`free_var`, `ldl_inplace`), the signal an inertia-controlling active-set method needs; the
  proximal loop with `ρ` above the most negative curvature on the face is a descent method.
  A `ℓ∞` trust region is just bounds, so a change of the radius is a bound change.
* **Global solutions by spatial branching** would reuse the `discrete` tree, node store and
  checkpoints, since spatial branching is a bound change as well. The structural obstacle is that
  McCormick or `αBB` relaxations change coefficients (`A`, or the diagonal of `H`) with the bounds,
  while `H` and `A` are fixed after construction (L4). That would need a data update for single
  rows, which the data model should not rule out.

---

## 3. Ecosystem architecture

### 3.1 Layer map

```
          ┌────────────────────────────────────────────────────────────────────┐
          │  nppro.discrete                                                    │
          │  MIQP / MILP branch & bound: tree, preallocated node store,        │
          │  branching, bounding, presolve, heuristics, workers                │
          └─────────────────────────────────┬──────────────────────────────────┘
                                            │  node solves: bound changes, snapshots,
                                            │  certified bounds (cutoffs if the dual route wins)
          ┌─────────────────────────────────▼──────────────────────────────────┐
          │  nppro.convex                                                      │
          │  Solver · solve_qp · solve_lp · Options · presolve()               │
          │  start pass, Phase I, proximal loop, refinement, results           │
          └─────────────────────────────────┬──────────────────────────────────┘
                                            │
          ┌─────────────────────────────────▼──────────────────────────────────┐
          │  nppro.core                                                        │
          │  data model · data access (dense | CSR) · kernels                  │
          │  face factor (dense | Schur) · rules · engine                      │
          │  certificates · safe bounds · propagation · scaling · checkers     │
          └────────────────────────────────────────────────────────────────────┘

   Stage P: all layers in Python (numba core).  Stage C (E6): every layer has a C++ implementation
   behind a C ABI; the Python layers become thin shells over it; the numba code stays as the reference.
   nppro.testing (generators with known answers, oracles, golden artifacts) serves all layers.
```

### 3.2 What each layer owns

| Layer | Owns | Public audience |
|---|---|---|
| **`nppro.core`** | Everything computational that is not a problem class: workspace and static-memory formula, kernels, face factors, ratio test / activation / release rules, the engine, certificates, scaling, data-access layer (dense now, CSR with M11), safe bounds, bound propagation, KKT and certificate checkers. Shared types: `Problem`, `Result`, `Status` | *Builders*: people writing a new driver, face implementation, binding or module. Contract versioned and tested, but may change in 0.x minors |
| **`nppro.convex`** | The solver as it is today: `Solver`, `solve_qp`, `solve_lp`, `Options`, `presolve()`, start pass and Phase I, proximal loop, refinement, result mapping. Later: least-squares form | *Users*; semantic versioning from 1.0 |
| **`nppro.discrete`** | `MIProblem`, `solve_miqp`, `solve_milp`; the tree and its node store, branching rules, presolve and propagation, heuristics, workers, incumbent handling, gap and limits | *Users* |
| **`nppro.testing`** | Planted-solution generators per class, brute-force oracles for small discrete instances, the DAQP-style benchmark generators, golden-artifact writers, instance loaders | Tests, and users who test their own code |

### 3.3 Layering and translation rules

| # | Rule | Enforced by |
|---|---|---|
| R1 | Imports point downward only: `discrete` → `convex` → `core` | an architecture test (AST walk over imports) in CI |
| R2 | Upper layers use only the public contract of the layer below, never underscore modules | same test |
| R3 | **No mode flags in `engine`** (extends D9). New behavior enters as a new face implementation, a new data-access type, or a driver around `engine.iterate`; never as `if discrete:` | review + the one-specialization-per-dtype compile test |
| R4 | Static memory is a contract at every level: nothing allocates inside a node solve; the tree's node store is preallocated with a size known before the search (§6.2.3) | extended allocation test; in C++ an allocation guard (§7.4) |
| R5 | **Every claim has an independent checker**: KKT oracle and `certificate_residuals` today; an incumbent and integrality check for `discrete` | tests + `nppro.testing` |
| R6 | Determinism: same input, same result, including search order. Parallel runs offer a deterministic batch mode | tests |
| R7 | One public vocabulary: `Problem`, `Options`, `Result`, `Status` are extended, not forked | review |
| R8 | A component always has a slower or simpler reference implementation that the tests compare it against (as `ReferenceFace` does for the face factor). After E6 the Python/numba code is the reference for the C++ code | tests |
| R9 | **Written for translation.** Code in `core` and in the `discrete` node-solve path follows the rules of §7.4: pure functions over arrays and scalars; state in structs of arrays; no allocation, recursion, Python objects or exceptions inside; explicit evaluation order for sums (no library reductions); typed integer widths; no numba-only features without a C++ analogue; every function has a stated contract | review checklist, a cheap AST lint over `core` (whitelist of numpy calls), the specification in `ROADMAP.md` |

### 3.4 Namespace and packaging

* **The layers are folders** (since 1.3.1): `nppro/core`, `nppro/convex`, `nppro/discrete` and, beside
  it, `nppro/nonlinear`. Each runs
  without those above it, which `tests/test_architecture.py` checks by running it without them, so
  each can become a distribution of its own. `Problem`, `Result` and `Status` are in `convex`: the
  core does not need them. In 1.0 to 1.3.0 `core` and `convex` only re-exported other modules.
* **One distribution.** Stage P: `pip install nppro`, one wheel, numpy and numba as the only runtime
  dependencies. Stage C: `pip install nppro` ships a compiled C++ extension (wheels per platform,
  built with scikit-build-core or similar) and **no numba**; the C++ library and its C ABI are also
  usable without Python (CMake package). Splitting into several distributions only if release
  cadences diverge.
* **Existing imports keep working.** `from nppro import solve_qp, Solver, Problem, …` stays valid
  and re-exports from `convex` and `core`, in both stages.
* **C++ is the only production language** (roadmap §11.2, M10). The trial port of the kernels to
  another language was removed in 1.1.0; its code is at the tag `v1.0.0`.

### 3.5 Target source layout

```
src/nppro/
  __init__.py            re-exports today's public names
  core/                  ◄ kernels, engine and loops; the array types
    data.py              Problem, ProblemData (immutable, shareable), data access dense | CSR (M11)
    result.py            Result, Status
    workspace.py         State (per solver) and footprint formula
    kernels.py
    face.py              dense face factor [U | X]                              ✅
    face_schur.py        sparse face: reference LDLᵀ + dense Schur complement   🔧 M11
    rules.py  engine.py  start.py  prox.py  driver.py
    certificate.py       Farkas / ray / reducing certificates                   ✅
    bounds.py            safe lower bounds from a verified KKT point            🔧 E1
    propagate.py         bound propagation from row activity bounds             🔧 E0
    scaling.py  presolve_map.py  check.py (kkt_residuals, certificate_residuals)
  convex/                ◄ today's api.py: Solver, solve_qp, solve_lp, Options, presolve()
  discrete/              problem.py  options.py  result.py  api.py (solve_miqp, solve_milp)
                         tree.py        the B&B loop; the reference implementation (R8)
                         node_store.py  preallocated store with the semantics of §6.2.3
                         presolve.py  branching.py  heuristics.py  workers.py
  testing/               convex.py  discrete.py  oracles.py  golden.py
tests/golden/            versioned golden artifacts + format spec (§7.4)

cpp/                     (E6) the production core
  include/nppro/         C++17 headers: workspace, solver, tree; templated on float and double
  src/                   kernels, face, rules, engine, start, certificate, prox, scaling, driver, tree
  c_api/                 C ABI: nppro_workspace_size, nppro_init, nppro_set_data, nppro_set_bounds,
                         nppro_solve, nppro_result (+ snapshot, restore, tree entry points)
  bindings/python/       nanobind or pybind11 module behind the existing Python API
  tests/                 golden-artifact tests, kernel bitwise tests, test-set runner
  CMakeLists.txt
```

---

## 4. Connections between the layers

### 4.1 Contract between `convex`/`core` and `discrete`

Names are provisional. In stage P the contract is Python-level; the C++ level is designed now (so
the Python level maps onto it one to one) and implemented in E6.

**Python level (prototype contract, also the final user-facing API):**

```python
# exists today
solver.update(f=..., lb=..., ub=..., lbA=..., ubA=...)   # in place, keeps x, ws and the factor
solver.solve(x0=None)                                     # warm start from the previous x and ws
Result: status, x, objective, lam_x, lam_A, working_set, certificate, iterations, outer_iterations,
        phase1_iterations, restart_iterations, restarts, updates, refactorizations,
        primal_residual, dual_residual, duality_gap, solve_time, message

# new
solver.fork()                       # new Solver sharing immutable data (scaled H, A, scaling, presolve
                                    # map) with its own State; one per worker thread
solver.snapshot() -> NodeState      # NodeState(x, ws): O(n + m) bytes, no factor; restore sets x
solver.restore(node_state)          # next solve() reaches that face through face.transition
solver.checkpoint(slot)             # hot copy of the used factor, x, ws, g, y, multipliers into a
                                    # preallocated pool slot (§2.4.1); no allocation
solver.rollback(slot)               # back to that exact state: a copy, no updates, no rebuild
solver.set_bounds(idx, lb=None, ub=None)    # O(len(idx)): one branching decision, no full update
Result.lower_bound                  # certified bound from the verified gap and rounding floors;
                                    # None if the run did not reach a verified exit
Result.stats                        # adds event counters to the existing ones: releases, zero-length
                                    # steps, undone releases, perturbations (ROADMAP M12 item 3)

# only if the dual route wins in E1 (§6.2.5)
solver.solve(x0=None, *, cutoff=None)       # stop early once a certified lower bound ≥ cutoff
```

**C++ level (designed now, implemented in E6; extends the C ABI table of roadmap §11.2):**

```
size_t nppro_workspace_size(n, m, kind, dtype)       closed form, known before anything is allocated
nppro_init(buf, n, m, ...)                           caller-provided buffer; no heap inside the library
nppro_set_data(ws, H, f, A) / nppro_set_bounds(ws, idx, lb, ub)
nppro_snapshot(ws, ws_out, x_out) / nppro_restore(ws, ws_in, x_in)
nppro_checkpoint(ws, slot) / nppro_rollback(ws, slot)  hot copy of the used factor into a pool slot (§2.4.1)
int  nppro_solve(ws, params)                         one solve; start pass, Phase I, engine, exit
nppro_result(ws, out...) / nppro_bound(ws)           outputs; certified lower bound at the last exit
nppro_tree_*                                         tree entry points (E6, T6), static node store
```

Design consequences:

* **Split data from state.** `ProblemData` (scaled `H`, `A`, scaling, presolve map) is immutable and
  shared between forks and workers; `State` (the three buffers: `W`, `RS`, vectors) is per worker.
  *E0 finding:* `Solver.fork()` shares the scaled `H` (about one `n²`), the scalings and the
  presolve map, but still copies the scaled `A`, because the Phase I slot writes into the last
  column of `A` (`start.phase1_setup`; `phase1_restore` zeroes it again). Sharing `A` needs that
  column in a buffer of its own: a `core` change, listed as the open part of E0. In C++ the same
  split is a `const` data block and a caller-provided state buffer.
* **A stored node is `(x, ws)`, not a factor.** The factor is O(n²); `(x, ws)` is O(n + m).
  *E0 finding:* the start pass derives the working set from `x` (`start.box_start`, `row_start`:
  variables and rows within the tolerance of a bound become active), so restoring `x` restores the
  node; `ws` is stored for diagnostics and for the cost model, and `restore` sets only `x`. Moving
  to a nearby node costs a few updates, moving to a distant one costs one rebuild.
  `face.transition` already makes that choice. **Exception: the checkpoint pool** (§2.4.1) holds
  the factor of the few nodes with two open children on the current path, so the second child is a
  copy and one update instead of a rebuild.
* **Branching bounds stay exact.** Scaling uses powers of two (A10), so `⌊xᵢ⌋` in problem units maps
  to a scaled bound without rounding.

### 4.2 Contract of `core` toward builders

Stable surface (tested, versioned as "core API level", may change in 0.x minors): `Problem`,
`Result`, `Status`, `ProblemData`, `State`, the face protocol (`reset`, `solve`, `transition`,
`restore`, `invalidate`; see §7.4 and §12.2 of the roadmap), the data-access
functions, `engine.iterate`, certificate checks, `bounds.safe_bound`, `propagate.tighten`. Not in
the contract: kernels and every underscore module. **At E5 this surface becomes the specification
of the C++ translation** (§7.4), so it is also the list of things that must be frozen.

This is what lets a sparse face, a dual-form driver, a C++ port or an SQP front end replace a
layer without touching the others.

### 4.3 Warm-start matrix

| Consumer | What changes between two solves | What is reused | Phase I needed? |
|---|---|---|---|
| MPC loop (`convex`) ✅ | `f`, bounds (current state enters the bounds) | `x`, `ws`, factor | sometimes |
| Proximal passes inside one solve (`convex`) ✅ | `f` only | everything | never |
| Root bound tightening (`discrete`): `2n` LPs with objectives `±eᵢ` over the same polytope, to tighten big-M bounds | objective only | everything | never |
| B&B dive (`discrete`) | one variable bound | `x`, `ws`, factor | when the clipped point violates rows |
| Strong-branching probes (`discrete`) | one bound, then undone | `x`, `ws`, factor | when the clipped point violates rows |
| B&B jump to another node (`discrete`) | many bounds | `ws` only; transition or rebuild | likely |
| Closed-loop hybrid MPC (`discrete`, D3) | `f`, bounds, then a new tree | shifted incumbent as first cutoff, pseudocosts, root `ws` | sometimes |

The rows with "never" are the best case for a primal active-set method. The rows that need Phase I
are the reason for gate E1.

### 4.4 One node solve, end to end

```
tree loop (Python in stage P; C++ in stage C; same steps, same node-store semantics)
  pick node ──► restore(ws, x)                                core: set ws and x, O(n + m)
            ──► set_bounds(i, ub=floor(x_i))  (one child)     core data, O(1)
            ──► propagate bounds (optional)                   core.propagate, uses row activity bounds
            ──► solve()
                  · start pass: clip into the box, row activities, certificates
                  · Phase I only if rows are violated
                  · engine.iterate: face.transition, Newton steps, proportioning
                  · verified exit: exact gradient, KKT check, multipliers
            ◄── Result
  OPTIMAL                      → bound = certified lower bound, x feeds branching and heuristics
  INFEASIBLE + Farkas vector   → prune the node, certified (inverted bounds: immediate)
  bound ≥ incumbent − gap      → prune
  failure statuses             → node failure policy (§4.6)
  snapshot()                   → store the children
```

### 4.5 Shared services in `core`

| Service | Built on | Used by |
|---|---|---|
| **Bound propagation** (feasibility-based bound tightening): tighten variable bounds from the row activity bounds `L_j`, `U_j` that the start pass already computes | A4 | `discrete` (root and node presolve); also `convex` users who want tighter boxes |
| **Certified statuses** at every node | A4 | `discrete` (safe pruning) |
| **Safe lower bounds**: `objective − duality_gap − rounding floor`, where the gap is the verified one of the exit and the floor is the rounding error of its terms (`testsets.rounding_floors` already computes the analogue for the benchmarks). On bounded domains a first-order bound is available mid-solve | A3, exit check | `discrete` (pruning, reported gap) |
| **Presolve** of the structure of `A`, applied once per tree, not per node | `presolve()` | `discrete` |
| **Parallelism**: one `State` per worker, GIL-free solves in stage P | A8 | `discrete` |
| **Event counters** in `Result` | M12 item 3 | `convex` tuning, `discrete` degeneracy diagnosis, the cost model of E1 |

### 4.6 Tolerance and failure policy at nodes

Without this the tree can claim optimality it has not proved.

**Tolerances.**

| Quantity | Default | Note |
|---|---|---|
| node solve tolerances | those of `Options` (1e-9 float64) | the verified gap enters the bound, so a looser node tolerance costs bound quality, never soundness |
| integrality tolerance `int_tol` | 1e-6, in problem units | `xᵢ` is integral if `|xᵢ − round(xᵢ)| ≤ int_tol·max(1, |xᵢ|)`; incumbents are rounded and **re-verified** by a continuous solve with the integers fixed |
| `gap_abs`, `gap_rel` | 1e-9, 1e-6 | a node closes when `bound ≥ incumbent − max(gap_abs, gap_rel·|incumbent|)` |

**Node statuses → tree action.**

| Node result | Action |
|---|---|
| `OPTIMAL` | use the certified bound; branch if fractional; incumbent candidate if integral |
| `SUBOPTIMAL` | use the certified bound, which already contains the missed residual; count it in `stats` |
| `INFEASIBLE` with a valid certificate, or inverted bounds | prune |
| `UNBOUNDED` at a node | if all integer variables are bounded the ray moves only continuous variables: the problem is unbounded **iff** an integer-feasible point exists. The tree searches for one (integers fixed, continuous solve) before it reports `UNBOUNDED`; otherwise `INFEASIBLE` |
| `MAX_ITER`, `TIME_LIMIT`, `NUMERICAL_ERROR` | re-solve once from a fresh factor and the parent's `ws`; if it still fails the node stays *unresolved*: it is branched on if possible, never pruned, and counted in `unresolved_nodes` |

**Consequence for the final status.** `OPTIMAL` requires `unresolved_nodes = 0`. Otherwise the result
is `FEASIBLE` with the best bound and the count. Pruning never rests on an uncertified quantity.

---

## 5. Problem classes

### 5.1 When a problem is an NPPro problem

All of these should hold for the class to belong:

1. The subproblem is a convex QP or an LP over box and affine constraints.
2. Consecutive subproblems are related (same `H` and `A`, few changes), so the working set is
   worth keeping.
3. Exactness is worth something: vertex-type solutions, multipliers, certificates, or a verifiable
   bound.
4. Size: dense `n + m` up to about 10³ today; larger after M11.

Canonical forms:

```
Convex      min ½xᵀHx + fᵀx   s.t. lb ≤ x ≤ ub,  lbA ≤ Ax ≤ ubA                H ⪰ 0
Discrete    the same, plus  xᵢ ∈ ℤ  for i ∈ I   (binary: lbᵢ = 0, ubᵢ = 1)       H ⪰ 0
```

### 5.2 Convex (`nppro.convex`)

| ID | Class | Typical sources | Status |
|---|---|---|---|
| C1 | Strictly convex QP, box and affine constraints | MPC, control allocation, projections | ✅ |
| C2 | Semidefinite QP (proximal loop) | rank-deficient MPC, regularization-free fits | ✅ |
| C3 | LP | Phase I, bound tightening, relaxations, planning | ✅ |
| C4 | Parametric sequences with warm start | MPC, moving-horizon estimation, tracking | ✅; worst case open (M12) |
| C5 | Box-constrained QP, NNLS, bounded-variable least squares, SVM duals | signal processing, learning | ✅ (the M2 box-QP case of the engine); candidate for a tuned fast path and a showcase benchmark |
| C6 | Sparse QP and LP | medium-size MPC, finance, Maros–Mészáros sparse set (138 problems) | ✅ within limits: sparse data and a sparse prediction, a dense face factor (§0); translated to C++ with the rest (E6, Q12) |
| C7 | Least-squares form `‖Cx − d‖²` without forming `CᵀC` | estimation, regression | 🔧 optional; avoids squared conditioning |
| C9 | Nonlinear least squares `½‖r(x)‖²` under box and affine constraints, local minima (`nppro.nonlinear`, above `convex`) | curve fitting, calibration, estimation | ✅ since 2026-12-27, robust (Huber) since 2026-12-28; no nonlinear constraints |
| C8 | QP subproblems of SQP (the Hessian changes every call, often by low rank) | NLP solvers | 🔬 optional; needs Hessian updates in the factor |

### 5.3 Discrete (`nppro.discrete`)

| ID | Class | Typical sources | Node relaxation | Status |
|---|---|---|---|---|
| D1 | Convex MIQP, binaries and general integers. **Headline class** | hybrid MPC (mixed logical dynamical systems, contact and obstacle binaries), control allocation, small unit commitment | convex QP | 🔧 E2 |
| D2 | MILP. **Supporting class, not a headline.** The engine's LP mode is a primal vertex-following method; the dual simplex of mature MILP codes fits bound-change warm starts better, and HiGHS covers MILP well | small selection and planning subproblems; feasibility subproblems inside D1 | LP | 🔧 E2 (small scale) |
| D3 | Sequences of MIQPs | closed-loop hybrid MPC: shifted incumbent as first cutoff, tree propagation, pseudocost reuse, root `ws` reuse | convex QP | 🔧 E4 (design in E2) |
| D4 | Semi-continuous variables, cardinality and minimum-lot constraints (`x = 0` or `l ≤ x ≤ u`). **Known weak spot**: big-M relaxations are weak, and the strong perspective formulations are conic, hence out of scope | portfolio selection, best-subset regression (big-M) | convex QP | 🔧 E4 |
| D5 | Box integer least squares (closest vector) | MIMO detection, GNSS ambiguity resolution | box QP | 🔬 niche; mainly a stress family |
| D6 | SOS1, SOS2, indicator constraints | piecewise-linear models | convex QP | 📋 E4 or later |

Not in scope: nonconvex `H` with integers, general integer nonlinear programs, cut separation as a
general framework (v0 has no cuts; BnB-DAQP uses two simple pruning rules; objective and binary
feasibility cuts are candidates for E4).

### 5.4 Reference solvers and benchmark sets (to be pinned like the qpbenchmark commits today)

| Area | Compare against | Instances |
|---|---|---|
| convex ✅ | OSQP, quadprog, DAQP, qpOASES, PIQP, ProxQP, HiGHS (LP) | qpbenchmark Maros–Mészáros, MPC, free-for-all; closed-loop oscillating masses |
| discrete | **BnB-DAQP** (primary, open, MIT), Gurobi where a license exists, SCIP (check its license and MIQP route before relying on it) | the **DAQP suite**: random MIQPs with `n = 5·n_b`, `m = 10·n_b`, `n_b ≤ 40`, 50 instances per size; cart-pole-with-wall hybrid MPC (n = 24, m = 96, 12 binaries); plus our families: hybrid MPC with horizons up to 20, cardinality-constrained portfolios, the convex MIQP part of QPLIB, planted-optimum random MIQPs |

---

## 6. Module plans

### 6.1 `convex`

Continue the roadmap: M8 (speed), M11 (sparse), M12 (flow analysis). Within this plan only the items
that `discrete` and the translation depend on move to the front (E0): the warm-start worst case
(M12 item 2), event counters (M12 item 3), the complete data-access layer (roadmap §11.1 item 3),
the `ProblemData` / `State` split, `fork`, `snapshot`, `restore`, `set_bounds`.

**Where the convex layer is competitive and where it is not** (§2.3), and what that means:

| Gap | Priority | Plan |
|---|---|---|
| Python wrapper time on tiny problems (10–14 µs against 29 µs total for DAQP on a small QP in Python) | **deferred** | the C++ core removes the boundary (E6); a thin binding costs far less than the numba wrapper. M8 item 1 is not worth a large investment now |
| Independent evidence | high | qpsolvers and qpbenchmark pull requests (open), then result PRs |
| First-run compile time (L8) | accepted in stage P | removed by E6; `nppro.compile()` documented meanwhile |
| Large sparse problems | **limited ambition** | M11 targets medium sparse problems where a Schur-complement active set works; do not benchmark against interior-point codes on large MPC and do not claim it. Implemented in Python after the dense path (E3) and translated with everything else (E6, Q12) |
| Embedded deployment | goal (S2) | E6 |
| Solver-object reuse dominates | keep | the `Solver` workflow is the recommended usage; say so in the user guide |

### 6.2 `discrete`

#### 6.2.1 Public surface (provisional)

```python
from nppro.discrete import MIProblem, solve_miqp, solve_milp, MIOptions

prob = MIProblem(
    H, f, A=A, lb=lb, ub=ub, lbA=lbA, ubA=ubA, integer=mask
)  # mask: bool[n] or index list
res = solve_miqp(
    prob,
    MIOptions(
        gap_rel=1e-6,
        gap_abs=1e-9,
        int_tol=1e-6,
        node_limit=...,
        time_limit=...,
        threads=1,
        deterministic=True,
        regularize_binaries=True,
        node_memory=...,
    ),
)
res.status  # OPTIMAL, FEASIBLE (incumbent, gap open or unresolved nodes), INFEASIBLE,
# UNBOUNDED, NODE_LIMIT, TIME_LIMIT, INTERRUPTED, NUMERICAL_ERROR
res.x, res.objective, res.best_bound, res.gap
res.nodes, res.node_iterations, res.phase1_nodes, res.unresolved_nodes, res.stats
res.certificate  # the root certificate if INFEASIBLE or UNBOUNDED
```

`Status` gains `FEASIBLE` and `NODE_LIMIT` (R7: one enum). Rules: integer variables must have finite
bounds after propagation, or the problem is rejected with a clear error. `OPTIMAL` means: an
incumbent is feasible and integral within tolerance (checked independently), the tree is closed
within the gap, and no node is unresolved (§4.6). Optionally a proof log of the closing
certificates is recorded and re-checked (🔬, serves S3).

#### 6.2.2 Semidefinite `H` at the nodes (L7)

The common MIQP has binaries that do not appear in the objective, so `H` is singular on them. Three
measures, to be settled by study S2:

1. **Binary regularization.** Add `ε·(δ − ½)²` for every binary `δ` with a zero diagonal in `H`.
   Because `(δ − ½)² = ¼` at both 0 and 1, the objective of every integer-feasible point changes by
   the constant `ε/4` per binary, so the integer optimum is unchanged, while the relaxation becomes
   strictly convex in `δ` and its bound weakens by at most `ε/4` per binary. This is the device used by
   BnB-DAQP (their reason: the proximal alternative adds a layer of QP solves per relaxation and
   breaks early termination). `ε` and the reported objective offset are documented. Not available for
   general integers.
2. **Per-face `ρ`.** Today `ρ` is decided once, globally (L7). Deeper in the tree, fixed variables
   leave the face and `H[F,F]` may be definite, so the node could run with `ρ = 0` and a single
   pass. Needs the engine to test definiteness of the face it actually factors (the first `reset`
   already attempts the factorization and has the information). Design item in `core`.
3. **Fewer proximal passes** for the cases that remain (M8 item 3).

#### 6.2.3 Tree, node store and search

**Prototype tree.** `discrete/tree.py` is a Python B&B over the numba node solves. It is written
with the memory semantics of the final design, so that the C++ tree (E6, T6) is a mechanical
translation: a preallocated node store with a capacity known before the search, no allocation
inside a node solve (R4), explicit fallback when the store is full. A numba-compiled tree kernel is
**not** built: it would be throwaway work next to the C++ one, and the prototype's questions are
answered by counts (§7.1).

**Node store.** A node is a branching decision `(variable, side, value)` with a parent link, its
bound and its depth, about 24 bytes. An *open* node that may be resumed by a jump also needs a warm
state: the `ws` codes `int8[n + m]` and `x` `float64[n]`. For n = 200, m = 400 that is about 2.2 KB
per stored open node, so one million of them are 2.2 GB. Hence:

* depth-first keeps only the path (decisions, O(depth)), like BnB-DAQP's roughly `3·n_b` integers,
  plus the **checkpoint pool** of §2.4.1: one slot per node on the path that still has an open
  child, taken when the first child is entered and released when the second ends. The pool is
  preallocated (`D_max` slots, `checkpoint_slots` option; 0 disables it, as embedded builds may
  want); when it is full, the sibling falls back to `face.transition` or a rebuild, counted in
  `stats`;
* best-first and plunging store warm states only for nodes on the frontier, up to `node_memory`
  bytes, preallocated before the search; when full, the search falls back to depth-first from the
  current frontier and records it in `stats`;
* **column order.** `MIProblem` permutes the columns once so that the integer variables come last
  in the factor (H8, X4), and maps results back. The permutation is part of the problem data map,
  next to the scaling.

**Jump cost model.** A rebuild costs about `n_F³/3 + n_F²k + n_F k²` flops (roadmap §4.2); with the
measured 3–4 GFlop/s of the kernels (2.4× more in the blocked Cholesky), `n_F = k = 100` is about
0.3–0.7 ms, which is the size of a node solve itself. So jumps are not free: *plunging* (dive
depth-first from the best node, then jump) is the default and the best-first jump cost is measured in
S3, not assumed away (H2). Moving between nearby nodes costs updates only (`face.transition`).
In stage P the model converts counted factor operations into a projected time with the measured
kernel rates; the projection is checked against the C++ build at E6.

**Search.** Depth-first with plunging, child on the side nearest the parent's solution first.
**Branching.** Lexicographic (to reproduce BnB-DAQP trees, §8), then most fractional, pseudocosts,
reliability branching. Strong branching needs many child solves; with warm-started solves it may be
cheap here, which is to be tested, not assumed.
**Bounding and pruning.** As in §4.6; plus the two simple rules of BnB-DAQP (binary feasibility,
dominance by incumbent).
**Heuristics.** Diving and rounding; fix the integers and solve the continuous QP (also the
incumbent re-verification); inject a shifted previous solution as incumbent in sequences (D3).
**Parallel.** One `State` per worker thread over a shared `ProblemData`; in stage P the numba solves
release the GIL. Workers take fixed-size batches of nodes in a fixed order and synchronize between
batches in deterministic mode (R6); free-running workers otherwise. Embedded C++ builds are
single-threaded; threads are an optional module.

#### 6.2.4 Presolve and propagation, ranked by value over cost

Taken from the tailored-presolve literature for hybrid MPC (Quirynen and Di Cairano), adapted to
dense problems:

| Technique | Cost | Value | Phase |
|---|---|---|---|
| Bound propagation from row activity bounds (reuses the start pass) | low | high | E0/E2 |
| Redundant-row removal, empty and singleton rows (`presolve()` exists) | low | medium | E2 |
| Coefficient strengthening of big-M rows | low | high for weak relaxations | E2/E4 |
| Root bound tightening: `2n` warm-started LPs (`±eᵢ`) | medium | high, shrinks big-M | E4 |
| Probing on binaries (tentative fixings, iteration-limited) | medium | medium | E4 |
| Dual fixing | low | low–medium | E4 |
| Heuristic presolve (fix integers from a candidate, check feasibility) | low | gives early incumbents | E4 |
| **Reduced-cost fixing from exact multipliers** (§2.4.2): fix a binary at its bound when `φ + μᵢ` exceeds the incumbent; convex-valid for QPs, `O(n)` per node, shrinks the face | low | high (needs the certified `φ` and verified multipliers, minus the rounding floors) | E2, with a property test against fix-and-solve |

Block-sparse propagation exploits MPC structure and needs the sparse path (E3).

#### 6.2.5 The central risk: primal infeasibility after branching (L1)

After `xᵢ ≤ ⌊xᵢ*⌋` the parent's point violates the new bound.

| Situation | Behavior of the current solver |
|---|---|
| Box-only node problem | clip `xᵢ` into the new box: feasible, one `fix_var`. Cheap |
| Rows present | the clipped point violates rows: Phase I (normalized κ column), then the main run. Cost depends on the violation. M8 item 6 (start without Phase I for a violated equality) addresses the dominant case |
| Pure primal method | the iterate is an *upper* bound on the node's optimum; a lower bound exists only at convergence, so the incumbent cannot cut a node early |

Evidence against pessimism: BB-PRESAS, a primal active-set node solver, is reported competitive with
Gurobi on hybrid MPC (§2.3). Evidence for it: BnB-DAQP's early termination saves the tail of every
pruned node's solve. Three routes, decided by data (gate E1):

1. **Primal node solver.** Accept if the study shows low Phase I rates and cheap warm solves.
2. **Dual-form driver** 🔬. For strictly convex `H`, write the node QP as `min ½xᵀHx + fᵀx` over
   `l ≤ Cx ≤ u`, `C = [I; A]`. With multipliers `μ⁺, μ⁻ ≥ 0` for the two sides and `ν = μ⁺ − μ⁻`, the
   dual is
   `min ½νᵀMν + (CH⁻¹f)ᵀν + uᵀμ⁺ − lᵀμ⁻`, `M = CH⁻¹Cᵀ`, over `μ⁺, μ⁻ ≥ 0`
   (an equality row has a free `ν`; an infinite bound removes its multiplier). `M` is fixed for the
   whole tree; a branching decision changes only `l` and `u`, which sit in the *linear term*. The point
   `μ = 0` is always feasible and the parent's `μ` stays feasible, so there is no Phase I, and each
   iterate is a lower bound on the node (early cutoff). The existing box-QP path of `engine.iterate`
   runs it. **Costs and open questions:** the Hessian in `(μ⁺, μ⁻)` is `[[M, −M], [−M, M]]`, singular,
   so the proximal loop would run on the dual unless the pairing is handled inside the active-set rules
   as DAQP does; forming `M` costs O((n+m)²n) once and squares the conditioning; a semidefinite `H`
   needs regularization (§6.2.2); the dual dimension is `2(n+m)`.
3. **Projection start.** The trial of the paper's eq. (7) removed most Phase I runs but left the total
   iteration count unchanged (M9 (c)); fallback, not solution.

### 6.3 What `core` must still deliver for the plan to hold

Listed once so nothing is lost: `State` / `ProblemData` split; `fork`, `snapshot`, `restore`,
`checkpoint`, `rollback` (§2.4.1), `set_bounds`; a fast path for f-only sequences (X9); the
hot-or-cold budget for warm solves (§2.4.3); per-face definiteness (§6.2.2); `bounds.safe_bound`; `propagate.tighten`; M8 item 6
(start without Phase I); the failure-mode generators of M12 item 1, because degenerate nodes are where
trees stall; the translation-readiness rules R9 and the golden-artifact writers (§7.4).

---

## 7. Roadmap, gates, pivots and the C++ translation

*The order below is that of 2026-12-12; the one in force is in §0.3. Since 2026-12-26 the translation of `convex` comes
before `discrete`, so its E5 checklist covers `convex` only, and the sparse face is dropped (E3, T2).*

Order and gates, not a calendar. Effort sizes are rough: S days, M weeks, L months.

### 7.1 Phases

| Phase | Content | Size | Exit criteria |
|---|---|---|---|
| **E0 Groundwork in the current repo** (toward 0.2) | `nppro.core` façade and `nppro.convex` namespace with unchanged top-level imports; architecture test (R1, R2); `ProblemData` / `State` split; `fork`, `snapshot`, `restore`, `set_bounds`; `Result.stats` (M12-3); complete data-access layer (roadmap §11.1 item 3, also M11 step 1); `core.propagate`; warm-start worst-case safeguard (M12-2); **R9 translation-readiness rules, the AST lint and the first golden-artifact writers**; qpsolvers and qpbenchmark PRs (already planned) | M | Test sets unchanged (60/64/21 at 1e-6); allocation test and one-specialization-per-dtype test pass; dense results bitwise unchanged; import-graph test green; golden-artifact writers produce the face-operation and engine-trace corpora |
| **E1 Node-solve study and go/pivot decision** (stage P, Python) | Python reference B&B (`discrete/tree.py`, first version). **S0**: tree-walk benchmark on the DAQP suite and on hybrid-MPC, portfolio and planted families, replaying the *same tree* (lexicographic depth-first) as BnB-DAQP. **Metrics are machine-independent:** linear solves (iterations) per node, factor updates and rebuilds per node, Phase I node rate, worst case, and a **projected time** from the cost model of §6.2.3 (counted operations times measured kernel rates). **S1**: dual-form prototype on the box-QP path (`experiments/dual_form`). **S2**: semidefinite `H` at nodes: global `ρ` vs per-face `ρ` vs binary regularization. **S3**: jump cost and plunging vs depth-first. **S4: hot-start study** (§2.4): share of nodes started hot (first child), by checkpoint (second child) or by rebuild; transition cost per node; checkpoint size from `workspace.py` and the benefit against pool size (0, 4, 8, unlimited); `fix_var` time against column position and the effect of integers-last ordering; `n_F` per depth; fraction of binaries fixed by reduced-cost fixing and its effect on nodes and work. `core.bounds` first version. **T0 (optional, parallel): C++ kernel spike**, validates the cost model against real C++ kernel rates (§7.4). Result recorded in `docs/decisions/` | M | Decision note exists and states route (primal, dual, or hybrid), semidefinite policy, search policy, **hot-start policy (checkpoint pool size, column order, reduced-cost fixing on or off)** and the go/pivot outcome of §7.3 |
| **E2 `nppro.discrete` v0** (stage P) | `MIProblem`, `solve_miqp`, `solve_milp`; reference tree with the node-store semantics of §6.2.3; propagation, diving and fix-and-solve heuristics; **the checkpoint pool, integers-last column order and reduced-cost fixing as decided in E1**; certified pruning; node failure policy; deterministic threads; generators with known optimum, brute-force oracle and differential tests in `nppro.testing`; tree golden artifacts | L | Every result passes the independent incumbent and integrality check; agrees with brute force for n ≤ 20 binaries; **same tree as BnB-DAQP under the same rules (node counts equal up to ties)**; on the DAQP suite linear solves per instance, mean and worst case, within 1.5× of BnB-DAQP's (target 1×), projected time stated; unresolved nodes = 0 on all benchmark instances |
| **E3 Sparse (M11), in Python** — **closed 2026-12-26 at a smaller scope (§0): sparse data access and the sparse prediction, no sparse face** | *Original scope:* starts once the dense path is done (E2 gate: dense convex plus `discrete` v0). Complete sparse implementation in the prototype: CSR data access, the sparse face (reference sparse LDLᵀ of the free block plus the dense Schur complement), sparse start pass, propagation and bound tightening, `discrete` on CSR data. Written under rule R9 (no library sparse solvers inside `core`, so that it can be translated), and judged by correctness and by counts (iterations, factor operations, fill-in, work against `nnz`), not by seconds | L | Dense results bitwise unchanged; sparse and dense agree on the test sets and on a sample of the sparse Maros–Mészáros set; `discrete` runs on CSR data with no change in the tree; sparse golden artifacts written. Required for the E5 gate |
| **E4 `discrete` v1** (stage P) | Semi-continuous and cardinality constraints (D4), SOS and indicator constraints (D6), pseudocost and reliability branching, root bound tightening, probing, coefficient strengthening, heuristic presolve, solution and tree reuse across closed-loop steps (D3), optional proof log, optional simple cuts | L | Each feature neutral or better on the random families and the benchmark sets before it becomes a default |
| **E5 Prototype confirmation and specification freeze** (gate) | The checklist of §7.4: decisions implemented, dense and sparse paths both complete, baselines recorded, contracts written, golden corpus complete, public API reviewed, known issues triaged | S–M | Every item of the checklist met and signed off by the owner; after it, algorithm changes follow the change record |
| **E6 C++ translation** (stage C) | T0–T7 of §7.4: toolchain and kernel spike, kernels, face, rules/engine/start/certificate/prox/scaling, driver and C ABI, Python bindings with numba removed from the runtime, tree and discrete API, embedded build and benchmarks | L | The acceptance classes of §7.4; **time and footprint gates against BnB-DAQP (H6)**; first-solve warm-up gone; C ABI documented |
| **E7 1.0** | Semantic versioning of the `convex` and `discrete` user APIs over the C++ core; user guide per layer; published benchmark results; contract tests for `core`; C++ API documented | M | All gates above met; documentation complete |

**E0 status (done, merged with the plan).** Delivered: the `nppro.core` and `nppro.convex`
façades; the architecture test (R1, R2) with an exact allow-list of legacy importers of `core`;
`Solver.set_bounds`, `snapshot`, `restore`, `fork`, `reserve_checkpoints`, `checkpoint`,
`rollback`; `Result.stats` (releases, zero-length steps, degenerate points, virtual steps); the R9 lint
(numpy whitelist, no library reductions, no matrix product, no recursion); the data-access layer
(`core.data`: four row kernels replace the loops over a row of `A` in `rules`, `face` and
`certificate`, same summation order; a test pins the remaining direct accesses of `A`, 20 of
them, which E3 replaces, and block and one-at-a-time row insertion are tested to agree);
`core.propagate` (bound tightening from row activities, integer rounding, infeasibility
detection, soundness tested on planted problems); and three kinds of golden artifacts
(`tests/golden`): 7 problems with reference results, 4 recorded face-operation sequences
replayed bitwise (all six operations, `BREAKDOWN` and `DEPENDENT` paths), and the per-iteration
structure (`iteration, nF, K`) of each problem, replayed in a subprocess with the trace compiled
in (opt-in: `NPPRO_GOLDEN_TRACE=1`, about a minute per problem). Checked: results bitwise
unchanged against `main` on nine problems (solutions, multipliers, counters); the full suite
passes; the compile-once test (one specialization per dtype) passes, which needed explicit
`np.int64` row indices and a separate kernel for the literal-zero accumulation.

**Descoped from E0, with reasons.**
1. *Formal `ProblemData` / `State` split.* `fork` already shares `H` and the scalings and copies
   the rest, and the node operations work; the split would need the Phase I slot out of the
   `A` buffer (§4.1), touching `phase1_setup`/`phase1_restore` and every access of `A`. It moves
   to E1, after S4 shows how many forks a tree needs, and is done together with E3, which
   changes the access of `A` anyway.
2. *Warm-start worst-case safeguard (M12-2, hot-or-cold budget).* Measured instead of built
   (`benchmarks/warm_budget.py`, closed-loop MPC, 9 configurations, 80 steps each): the warm
   solve never needed more iterations than a cold one at its worst, except one iteration in one
   configuration, and the budget-then-cold policy only added work. No safeguard is implemented;
   the question stays open for the cart-pole sequences of M8, where the worst cases were seen,
   and is part of study S4.
3. *qpsolvers and qpbenchmark pull requests.* They go to other repositories and are not part of
   this repository's work; the qpsolvers pull request is open.

**E1 status (primal route measured; decision open).** Done: the reference tree
(`nppro.discrete.tree`, BnB-DAQP's rules, switchable start strategy and node rules, per-node
log), three generated families with a brute-force oracle (`nppro.discrete.miqp`), S0 on them,
S2 (regularization against the proximal weight) and S4 (hot start), `core.propagate` from E0
unused so far. Result, in counts (`docs/decisions/E1-node-solve.md`): the tree is **the same**
as BnB-DAQP's (664 / 401 / 1155 solved nodes against 664 / 401 / 1152), and the primal route
costs **3.5 to 4.1 times its iterations per node**, Phase I being 35 to 45 % of them; the three
hot-start devices (checkpoint pool, integers last, reduced-cost fixing) leave the counts
unchanged (H7 and H9 not supported, H8 supported weakly at n = 80). **Not done:** S1 (dual
route), S3 (best-first and jump cost), per-face ρ, the C++ kernel spike T0, the DAQP suite
itself, and the decision of §7.3, which needs S1: go only if the dual route or a Phase-I-free
restart reaches 3× or better, otherwise pivot. The note proposes both S1 and S1b first.

**Change of order (owner, 2026-12-16): finish `convex` before `discrete`.** E1 stops where it
is (primal route measured, go/pivot open) and E2 does not start until the convex layer is
finished as defined in roadmap M13: the two unsolved Maros–Mészáros problems, accuracy at 1e-9
where another solver shows it is reachable, iterations on degenerate near-LP problems,
proximal passes, a start without Phase I, and the convex part of the E5 checklist. The
M8/M12 items that Appendix B schedules for E1 move to M13. The node-study counts are re-run
when E1 resumes, since the projected path and the virtual perturbation changed the engine
after they were taken.

E3 starts after E2 (the dense path is done) and can run in parallel with E4; E5 needs both. T0 can start
any time after E0 as a spike; the main translation waits for E5.

### 7.2 Critical path and parallel tracks

```
stage P:  E0 ──► M13 (finish convex) ──► E1 ──► E2 ──► E4 ──► E5 (confirm and freeze)
            │                               └──(go/pivot)               │
            ├──► qpsolvers / qpbenchmark PRs (independent, start now)
            ├──► M8 / M12 items that E0–E1 need (Appendix B)
            ├──► E3 sparse in Python (after E2; parallel to E4)
            └──► T0 C++ kernel spike (optional, parallel to E1)
                                                  ▼
stage C:                                         E6 (T1 … T7) ──► E7 (1.0)
```

### 7.3 Go/pivot rules (initial proposals; adjust after the E1 data)

**Checkpoint 1, after E1 (stage P, machine-independent metrics).** On the DAQP suite with the same tree:

| Outcome | Decision |
|---|---|
| Best of primal / dual route reaches linear solves per node ≤ 1.5× BnB-DAQP's and projected time per node ≤ 1.5× | **Go**: build E2 |
| Between 1.5× and 3× | **Conditional go**: build E2 only if a node-count advantage is demonstrated (H2: better branching, best-first with cheap jumps, propagation) that pays for the per-node gap, otherwise pivot |
| Beyond 3× on both routes | **Pivot**: stop `discrete` as a speed product. Keep `discrete/tree.py` as a small exact, certified MIQP tool for S3 and put the effort in `convex` (independent benchmarks, sparse, embedded via C++). State this in the README |

**Checkpoint 2, after E6 T7 (stage C, real time and footprint).** C++ worst-case time on the DAQP
suite within 1.5× of BnB-DAQP and footprint on the cart-pole example within 2× (H6). If the time is
beyond 1.5× the cost model of checkpoint 1 is re-fitted and the per-node path optimized; if it is
beyond 3× with no node-count advantage, `discrete` is scoped to S3 as above. If only the footprint
fails, S2 claims are limited to larger problems and packed storage (M10) is prioritized.

Rationale for the numbers: the node-count advantage of a mature commercial code over BnB-DAQP at
these sizes is real (reported by its authors), so per-node cost within a small factor is the price of
entry; the exact thresholds are guesses and are to be revisited with the S0 data.

### 7.4 Translation strategy: prototype to C++

**Prototype confirmed (the E5 checklist).**

1. The decisions of E1 are implemented (route, semidefinite policy, search policy, hot-start
   policy), and the dense path (E2) and the sparse path (E3) are both complete, so the translation
   starts from one frozen specification and does not wait for a second prototype.
2. The test sets are at their recorded baselines (`benchmarks/results/baseline.json`) and the
   discrete benchmark ratchet exists; open issues (QCAPRI, QFORPLAN, ICULS1, QSCSD1) are triaged:
   fixed, or documented as known.
3. Every function of `core` has a written contract (pre- and postconditions, units, data layout,
   evaluation order of sums, invariants for divisions as in §11.3 of the roadmap).
4. The public contract of §4.2 is final; the Python API is reviewed.
5. The **golden-artifact corpus** is complete, versioned and format-documented (below).
6. The default options and constants (`τ_dep`, `N_stall`, `refactor_every`, proximal weights, …) are
   recorded as the specification values.

**After the freeze.** An algorithm change needs a change record that updates the specification
and the golden artifacts first, and is then made in the Python reference and in C++. Bug fixes found
during translation follow the same path. This is the price of translating a moving target
and is accepted deliberately (K13).

**Design for translation (rule R9), applied from E0.**

| Rule | Why |
|---|---|
| `core` functions are pure functions over arrays and scalars; `NamedTuple` state maps to a struct of pointers and sizes | one-to-one structure |
| No allocation, recursion, Python objects or exceptions inside compiled code; divisions safe by documented invariants | C++ has no `ZeroDivisionError`; the invariants of roadmap §11.3 carry over |
| Explicit loops with a fixed evaluation order for every sum (no `np.sum`, `np.dot` reductions inside `core`) | library reductions sum in an order the port cannot reproduce; bitwise kernel tests need the same order |
| Zero-based slices as loop form (as in M8) | vectorizes in numba and in C++ |
| Typed integer widths (`int8` codes, `int32` indices), typed scalar constants | no implicit promotion differences |
| No numba-only features (`prange`, object-mode calls) in the solve path. The clock and interrupt checks (every 16 iterations) go through a documented hook | maps to a callback or `std::chrono` |
| Row-major layout, explicit leading dimensions, packed versus full storage documented | the C++ workspace uses the same offsets |
| No randomness; perturbations deterministic (already) | reproducible traces |

**Golden artifacts** (`tests/golden/`, written by `tests/golden_*.py`, read by C++ without numpy):

| Artifact | Content | Used to test |
|---|---|---|
| Kernel vectors | inputs and outputs of each kernel in both precisions (JSON) | kernels, **bitwise** |
| Solve calls | the arguments and results of `refinement.minimize_refined` for each storage, precision and outcome, and of `penalty.minimize` (JSON) | the whole core, same path |
| Face operation sequences | seeded random sequences of `fix_var`, `free_var`, `add_row`, `remove_rows`, `reset`, with the observable `d`, `hd`, `lam` and return codes (the `ReferenceFace` data) | face, to a stated tolerance |
| End-to-end problems | the 148 benchmark problems (`tests/data/benchmarks`), converted to the neutral format, with expected status, objective, residuals and iteration bands | solver, outcome level |
| Tree traces | node sequences (id, bound, status, branching decision) for MIQPs under lexicographic rules | tree, equality up to ties |

**Acceptance classes (consequence of L9).** Iteration-for-iteration equality is demanded only where
it is meaningful.

| Class | What | Acceptance |
|---|---|---|
| A | kernels | bitwise equal (compiler flags below) |
| B | face operations | equal to a tight relative tolerance on `d`, `hd`, `lam`; identical return codes |
| C | engine on well-conditioned planted problems | identical iteration paths and working sets |
| D | test sets (Maros–Mészáros dense, MPC, free-for-all, closed loop) | solved set a superset of the Python baseline at 1e-6 and 1e-9 (misses within `rounding_floors` reported, not failed), same statuses, geometric-mean iterations within a stated band; individual degenerate problems may take other paths |
| E | tree traces with strictly convex `H` | same tree up to ties |
| F | performance | the gates of checkpoint 2 |

**C++ design decisions** (language and C ABI decided, Q13).

* C++17, templated on `float` and `double`; library with a C ABI. No exceptions, no RTTI, no heap
  allocation after initialization; the caller provides the workspace buffer sized by
  `nppro_workspace_size` (the closed form of roadmap §5.1). Statuses are return codes.
* No dependencies by default: no Eigen, no BLAS. Own kernels, vectorization-friendly loop forms
  with `restrict` pointers and the blocked Cholesky of M8; optional BLAS only if later measured useful.
* Arithmetic for bitwise parity: no fast-math, FMA contraction off (`-ffp-contract=off`), the same
  summation order as the Python kernels (the arithmetic rules of roadmap §11.2).
* Data may be referenced instead of copied where the exact power-of-two scaling allows scaling on
  access; this saves up to `n²` numbers (roadmap §11.4) and matters for the embedded footprint (K15).
  Decided in T4 by measurement: footprint against simplicity.
* Build with CMake; Python extension via nanobind or pybind11 with scikit-build-core; wheels for
  Linux, macOS and Windows, Python 3.12–3.15 as today; a cross-compile job with `arm-none-eabi-gcc`
  for the footprint and code-size measurement.
* CI adds: ASan and UBSan runs, `clang-tidy`, an **allocation guard** (a test build that traps
  `operator new` and `malloc` inside `nppro_solve`, the C++ counterpart of the allocation test), and
  the golden-artifact tests.

**Translation order (E6), bottom-up along the import direction of the roadmap (§3).**

| Step | Content | Gate |
|---|---|---|
| **T0** (optional spike, any time after E0) | `experiments/cpp_kernels`: C++ ports of the four kernels of the trial port (tag `v1.0.0`) with the same arithmetic, its comparison harness, bitwise comparison and timing; validates toolchain, flags and the cost model of §6.2.3 | bitwise equal; kernel rates recorded |
| **T1** | all kernels (`kernels.py`) | class A |
| **T2** | dense face factor and its reference oracle (C++ reference face for tests); the sparse face (sparse LDLᵀ plus dense Schur complement) follows once the dense one passes | class B (the sparse face is dropped, §0.3; `ldl.py` is ported here instead) |
| **T3** | `rules`, `engine`, `start`, `certificate`, `prox`, `scaling`, `presolve_map` | class C on planted problems |
| **T4** | `driver`, workspace sizing, data-versus-reference decision, CSR data access, `Solver` equivalent and C ABI | class D on the three dense test sets, then on the sparse sets |
| **T5** | Python bindings behind the existing API; numba removed from runtime dependencies; wheels | the Python test suite passes unchanged against the C++ backend; first-solve warm-up gone |
| **T6** | tree and node store, `discrete` API in C++ | class E |
| **T7** | embedded build, footprint and worst-case time, benchmarks against BnB-DAQP | class F, checkpoint 2 |

Sparse (M11) is translated like everything else: the Python sparse path of E3 is part of the frozen
specification, its golden artifacts (sparse face operation sequences, sparse end-to-end problems) are
read by the C++ tests, and the sparse face and CSR access are ported in T2 and T4 after their dense
counterparts. The C++ sparse factorization is written in the library itself (a simple LDLᵀ in the
style of QDLDL, no external dependency, Q13), and its acceptance adds one check: sparse and dense
results agree on the shared test sets.

---

## 8. Quality bar, verification and benchmark method

### 8.1 Per-layer verification

Each layer ships the same four things, which is how convex reached its current reliability:

| Piece | Convex ✅ | Discrete |
|---|---|---|
| Independent checker | `kkt_residuals`, `certificate_residuals` | incumbent feasibility and integrality, node-closure certificates, optional proof log |
| Generators with known answer | planted QP, LP, infeasible, unbounded (`nppro.testing`) | planted integer optimum, hybrid-MPC families, the DAQP-suite generators, cardinality-constrained portfolios |
| Cross-check for small sizes | reference factor, HiGHS, quadprog | brute-force enumeration for n ≤ 20 binaries; the reference tree (R8) |
| Regression ratchet in CI | qpbenchmark sets, `baseline.json` | solved-and-proved-optimal set and node counts |

**Differential testing against BnB-DAQP.** With a strictly convex `H` the optimum of every node
relaxation is unique, so with the same lexicographic branching, the same child order and the same
tolerances the two solvers must visit the *same tree* up to ties. A different node count is a
bug in one of them. This is the strongest correctness test available and a clean basis for
comparing work per node (E1 S0) and, after E6, time per node.

**Differential testing Python against C++.** After E6 the same golden artifacts, the test sets and
random problem generators run against both backends in CI (acceptance classes A–F of §7.4).

Also for every layer: Hypothesis property tests, float32 and float64 where meaningful, the
allocation test (R4), and a benchmark job that fails when a solved instance is lost.

### 8.2 Benchmark method (so results can be believed)

* **Stage P reports work, stage C reports time.** In stage P the tables show nodes, linear solves,
  factor updates and rebuilds, Phase I nodes, unresolved nodes, and the projected time of the cost
  model, labeled as a projection. Wall-clock comparisons with C and C++ competitors are published
  only for the C++ build.
* **Same inputs, same budget.** Pinned instance sets and generator seeds; equal tolerances
  (`gap_rel`, `int_tol`, QP tolerances); equal time limits; hardware and thread counts reported; the
  competitor's own default settings plus a documented tuned setting.
* **Report the tree, not only the time.** Time to first incumbent, time to proof; compare work per
  node on identical trees separately from node counts across different branching rules.
* **Report distributions.** Mean, worst case (the number that matters for real time) and
  performance profiles; shifted geometric means as for the convex sets; no cherry-picked families.
* **Include losses.** Families where Gurobi or BnB-DAQP win (for instance many obstacles in
  hybrid-MPC, where the cited work finds Gurobi faster) are part of the published tables.
* **Closed-loop tests** for sequences (D3), not only single instances.
* **Footprint and code size** are reported for embedded builds (data bytes from
  `nppro_workspace_size`, code bytes from the cross-compiled binary).

---

## 9. Risks

| # | Risk | Effect | Mitigation / gate |
|---|---|---|---|
| K1 | Primal infeasibility after branching (L1) | B&B slower than dual-based competitors | E1 study, dual-form driver as option, go/pivot rule |
| K2 | Warm-start worst case (L2, M12) | unpredictable node times | M12-2 safeguard in E0; counters in `Result.stats` |
| K3 | Decisions in stage P rest on counts and a cost model that may not predict C++ time | wrong go/pivot call | T0 spike validates the model early; checkpoint 2 re-fits it; thresholds have margins |
| K4 | JIT warm-up and wrapper overhead stay in stage P (L5, L8) | worse first-run experience for early users | accepted and documented; `nppro.compile()`; removed by E6 |
| K5 | Semidefinite `H` makes every node cost several passes (L7) | loses the performance race on the most common MIQP structure | binary regularization, per-face `ρ`, study S2 |
| K6 | Big-M conditioning: large `M` next to unit coefficients | dependent-row misjudgment, drift (cf. the κ-column normalization in M7) | exact scaling helps; coefficient strengthening; conditioning families in the generators |
| K7 | Public contract too wide | API freeze at 1.0 becomes costly | narrow `core` surface; builders' API stays 0.x-flexible until E5 |
| K8 | BnB-DAQP plus better branching covers S1/S2 with a C library | unclear benefit | hypotheses H1–H3 tested in E1, H6 in E6; go/pivot rules |
| K9 | Dense-only limits applicability (L3) | small-n niche | M11 with limited ambition; the hybrid-MPC niche is small and medium anyway |
| K10 | Degenerate nodes (L6) | cycling or slow nodes in trees | M12 failure-mode generators; the virtual perturbation already in the engine; node failure policy (§4.6) |
| K11 | Node-store memory growth in best-first search | out of memory, breaks static memory (R4) | preallocated store with a cap and a depth-first fallback (§6.2.3) |
| K12 | Claiming performance not yet measured | credibility | claims policy: nothing in README or docs that §8.2 has not backed |
| K13 | **Translation drift:** the Python reference keeps changing while C++ is written, or a late algorithm change invalidates the port | duplicated work, divergent behavior | the E5 gate and change record (§7.4); golden artifacts as the single source of truth; no algorithm work in E6 except through the record |
| K14 | **Rounding differences between numba and C++** change paths on degenerate problems (L9) | spurious regressions, or a hidden loss of reliability | acceptance by classes A–F, flags for bitwise kernels, test-set ratchet with `rounding_floors`, comparison of statuses rather than iteration counts on degenerate problems |
| K15 | **Embedded footprint not competitive** (§2.3 estimate: dense workspace alone about the size of BnB-DAQP's total) | S2 claim fails | packed storage (M10), caller-owned data without scaled copies, float32, report code size, honest S2 scope by problem size; checkpoint 2 |
| K16 | Scope creep back to nonconvex problems or general MIP | dilutes the work | a new class needs the two tests of §5.1 and a layer above `convex`; §2.4.5 records the extension points and nothing more |
| K17 | **Hot-start gains smaller than reasoned, or the checkpoint pool does not fit the embedded footprint** (§2.4.1: at the cart-pole size a full pool is comparable to BnB-DAQP's whole footprint) | H7–H9 fail, or S2 loses on footprint | measure in E1 S4 before building; copy only the used part; pool size is an option (0 allowed) with the rebuild fallback; report the footprint with and without the pool; reduced-cost fixing and column order cost no memory |
| K18 | **Sparse path grows the prototype and the translation scope**: a sparse factorization written without library solvers, and a second face implementation to port and to keep in sync | later freeze (E5 waits for E3), more golden artifacts, more translation work | E3 starts only after the dense path is done; reference LDLᵀ kept simple; the contract and the dense/CSR neutral data access are fixed in E0, so E3 adds code and does not reopen interfaces; sparse sets are a separate acceptance step (§7.4) |

---

## 10. Open decisions

| # | Question | Recommendation |
|---|---|---|
| Q1 | `nppro.core`: façade first or rename `core` now | Decided (owner, 2026-12-12): façade first; move after the contract survives E1–E2. **Done in 1.3.1:** `_core` is `core`, the solver is `convex` |
| Q2 | One distribution or several | one; stage C ships a compiled extension without numba, plus a CMake-usable C++ library |
| Q3 | Dual-form driver inside `core` or as an experiment | experiment in E1; into `core` only if the gate says so |
| Q4 | Tree loop in Python or compiled | **Python in stage P** (reference tree, R8), C++ in stage C (T6). **No numba tree kernel.** Settled by the delivery strategy; reverses the second revision |
| Q5 | Public `core` contract: which names | start with the list in §4.2, shrink rather than grow; it is also the translation specification |
| Q6 | Licensing of `discrete` and of the C++ core | MIT as now (decision D14). The roadmap notes that ownership of the thesis algorithm was to be confirmed with CTU; settle that before commercial-facing modules and the C++ library appear. Reimplement from papers; do not copy code from BnB-DAQP, even though it is MIT |
| Q7 | Unbounded integer variables | reject unless propagation bounds them (§6.2.1) |
| Q8 | Is embedded real-time (S2) a goal? | **Yes, through the C++ core (E6).** Closed by the delivery decision. Open consequence: K15, the footprint |
| Q9 | MILP: headline or supporting | supporting (D2); do not benchmark against HiGHS or commercial MILP codes |
| Q10 | Integration channels | convex: qpsolvers (open PR), qpbenchmark. Discrete: investigate which modeling layers (for example CVXPY) offer a custom MIQP solver hook before promising any; none is assumed |
| Q11 | Semidefinite policy default | binary regularization on by default for binaries, per-face `ρ` in `core`; decided by S2 |
| Q12 | Where and when the sparse path is implemented | **Decided (owner, 2026-12-12): in Python, once the dense path is done (E3), then translated to C++ with everything else (E6).** Sparse performance work in numba is limited to what correctness and counts need; speed claims for sparse are made on the C++ build. **Closed 2026-12-26** without a sparse face factor (§0) |
| Q13 | C++ standard, dependencies, ABI | **Decided (owner, 2026-12-27): C++17 with a C ABI.** No exceptions or RTTI, no heap after init, no dependencies by default, C ABI for bindings and embedded use (§7.4) |
| Q14 | Fate of the numba core after E6 | **Done in 2.0.0:** the reference implementation in the test suite (R8), not a runtime dependency and no fallback |
| Q15 | Python binding technology | **Decided in T5:** nanobind (stable ABI, one binary for all Pythons) |
| Q16 | Optional T0 kernel spike before E5 | recommended: cheap, and it validates the cost model that checkpoint 1 relies on |
| Q17 | Checkpoint pool: on by default, and its size | on by default in the Python tree with `D_max` capped by memory; 0 for embedded builds unless E1 S4 and T7 show it fits; settled by E1 S4 |
| Q18 | Is path-following (homotopy) pursued | no (§2.4.4); revisit only if Phase I nodes dominate the node cost in E1 S0 |
| Q19 | Nonconvex extension | **Nonlinear least squares is in (owner, 2026-12-27):** its step is a constrained fit, consecutive steps are related, and it touches nothing below `convex`. The rest is out of scope; keep §2.4.5 as the record and keep the data model open to single-row updates |
| Q20 | Translate the convex solver to C++ before `discrete` | **Decided (owner, 2026-12-26): yes.** `convex` is released and stable; sparse is closed at its present scope |
| Q21 | May `OPTIMAL` come with a row that misses the tolerance? (step 1 of §0.3) | no: `SUBOPTIMAL`, with the row and the size of the miss. Some solves of nearly dependent rows that are `OPTIMAL` today change their status |
| Q22 | What may a simplification cost? (rule 4 of §0.2) | at most 10 % more Newton solves on average over the families, and in total no fewer problems solved |
| Q23 | Do new features, and the decision on `discrete`, wait for steps 1 to 6 of §0.3? | yes |
| Q24 | The name of the prediction | "multiplier phase": it computes multipliers, it does not guess. With step 3, which touches the same code |

---

## 11. References and provenance

**Provenance.** Facts about the current code are taken from `README.md`, `ROADMAP.md`,
`CHANGELOG.md`, `docs/user-guide.md`, the README of the trial kernel port, `pyproject.toml`,
`src/nppro/convex/api.py`, `src/nppro/convex/result.py` and the module list of the repository at `cf23e3f`.
Nothing was run: no tests, no benchmarks. Designs, thresholds and effort sizes for `discrete`, for the
new `core` services and for the C++ translation are proposals. The delivery strategy (Python
prototype first, then C++) is the owner's decision of 2026-12-12. The footprint figure of §2.3 is
computed from the roadmap's closed form, not measured.

**Read on 2026-12-12 (stored copies of the pages; figures as the sources report them):**

* D. Arnström, A. Bemporad, D. Axehill, *BnB-DAQP: A Mixed-Integer QP Solver for Embedded
  Applications*, arXiv:2211.12902. Algorithm, benchmarks, 25.4 kB footprint, comparison with Gurobi
  9.5.2, limits (strict convexity, binary regularization).
* DAQP repository, `github.com/darnstrom/daqp`: problem form, MIT license, C with Julia, MATLAB and
  Python interfaces.
* M. Hespanhol, R. Quirynen, S. Di Cairano, *A Structure Exploiting Branch-and-Bound Algorithm for
  Mixed-Integer Model Predictive Control*, arXiv:1903.09117 (ECC 2019). BB-PRESAS, tree propagation,
  comparison with Gurobi and MOSEK.
* R. Quirynen, S. Di Cairano, *Tailored Presolve Techniques in Branch-and-Bound Method for Fast
  Mixed-Integer Optimal Control Applications*, arXiv:2211.12700. BB-ASIPM and the presolve
  techniques of §6.2.4.
* *Real-Time QP Solvers: A Concise Review and Practical Guide Towards Legged Robots*,
  arXiv:2510.21773. Solver landscape, solver-object reuse versus warm start, dense versus sparse MPC
  timings.
* HiGHS discussion #2919, *Does HiGHS support convex MIQP*: answer that it does not and that it is
  not planned.

**Not confirmed:** the license and the quadratic-problem route of SCIP 10 (the release paper's
abstract does not say). Check before naming SCIP as a reference solver or reusing anything from it.

**Named from memory; verify before quoting in the documentation.**

* P. Otta, O. Šantin, V. Havlena, NPPro, *Optimization Methods and Software* 40(3), 2025
  (doi:10.1080/10556788.2024.2436180).
* P. Gill, W. Murray, M. Saunders, M. Wright, Schur-complement active-set methods (1990); already
  used in `ROADMAP.md` §12.
* J. Júdice, F. Pires, block principal pivoting for linear complementarity problems; already used
  in `ROADMAP.md` M12.
* F. Furini et al., QPLIB, a library of quadratic programming instances, *Mathematical Programming
  Computation* 11, 2019.
* A. Neumaier, O. Shcherbina, safe bounds in linear and mixed-integer linear programming,
  *Mathematical Programming* 99, 2004.
* G. Stellato et al., embedded mixed-integer quadratic optimization with OSQP, ECC 2018 (authors and
  details to be checked).

---

## Appendix A: review log

Method. The first draft was read against four criteria and against the repository and the cited
literature. **Consistent:** no contradictions between sections, identifiers and numbers.
**Coherent:** every part serves the thesis and dependencies are explicit. **Complete:** enough to
decide and to execute. **Competitive:** positioned against real alternatives, with evidence.

### Second revision (review)

| # | Criterion | Finding in the first draft | Resolution |
|---|---|---|---|
| F1 | competitive | no competitor analysis; "within 2× of DAQP" had no basis | §2.3 landscape, hypotheses H1–H6, claims policy (K12) |
| F2 | competitive | gate measured warm vs cold, not against the competitor, and in the wrong unit | E1 gates compare same-tree linear solves and projected time per node with BnB-DAQP; go/pivot rule (§7.3) |
| F3 | coherence | a Python tree loop looked inconsistent with per-node timings of µs | first answered with a compiled numba tree kernel; **superseded by F22** (the delivery strategy makes the prototype count-based and puts the compiled tree in C++) |
| F4 | completeness | semidefinite `H` at nodes not treated; verified in `api.py` that `ρ` is global | L7, §6.2.2, study S2, risk K5 |
| F5 | correctness | dual-form formula omitted the two-sided structure and the singular dual Hessian | corrected in §6.2.5 with its costs |
| F6 | consistency | `cutoff` and `lower_bound` listed as available although a primal solver has no early bound | `lower_bound` from the verified gap only; `cutoff` conditional on the dual route (§4.1) |
| F7 | completeness | no tolerance policy, no node failure policy, no semantics for an unbounded relaxation | §4.6; `OPTIMAL` requires no unresolved nodes |
| F8 | completeness | node-store memory and jump cost unquantified | §6.2.3 with a worked estimate and a depth-first fallback (K11) |
| F9 | completeness | presolve techniques unranked and uncited | §6.2.4 from the tailored-presolve literature |
| F10 | completeness | closed-loop reuse (tree propagation, pseudocosts) thin | D3, §4.3, E4 |
| F11 | coherence | MILP claimed with a primal LP engine that is not competitive for it | D2 repositioned as supporting (Q9) |
| F12 | completeness | no target segments; embedded ambition implicit although impossible with numba alone | §1.2; closed by the C++ decision (Q8) |
| F13 | competitive | convex layer's gaps against PIQP, ProxQP, DAQP not stated | §2.3, §6.1 table with priorities and limited ambition for sparse |
| F14 | consistency | `Result.stats` presented as new although most counters exist | §4.1 and A11 list what exists and what is added |
| F15 | completeness | benchmark method missing | §8.2 |
| F16 | completeness | adoption and integration channels missing | §6.1, Q10, claims policy |
| F17 | coherence | no dependency map to the existing roadmap items | §7.2, Appendix B |
| F18 | completeness | no kill or pivot criteria | §7.3 |
| F19 | consistency | E3 (sparse) priority against E2 unexplained | §7.1 note: sparse below E1 and E2 |
| F20 | completeness | no differential test against the main competitor | §8.1: identical trees under identical rules |
| F21 | consistency | `Result` fields and working-set codes quoted loosely | corrected from `result.py` |

### Third revision (delivery strategy: Python prototype, then C++)

| # | Criterion | Finding | Resolution |
|---|---|---|---|
| F22 | coherence | a numba tree kernel would be throwaway work next to the C++ tree; time per node in the prototype is distorted by the wrapper and JIT | no numba tree; stage P judged by machine-independent counts and a projected time; final time claims on the C++ build (§1.1, §7.1, §8.2, Q4) |
| F23 | consistency | another language named in the roadmap (§11.2, M10), the plan and the experiments | replaced by C++ throughout; roadmap to be updated |
| F24 | completeness | no definition of "prototype confirmed" and no rule for a moving target | E5 gate with a checklist, freeze and change record (§7.4, K13) |
| F25 | completeness | no translation method | §7.4: R9 design-for-translation rules, golden artifacts, translation order T0–T7, C++ design decisions, CI additions |
| F26 | correctness | acceptance of a port by identical iterations would fail on degenerate problems (path sensitivity, L9) | acceptance classes A–F (§7.4), K14 |
| F27 | completeness | embedded competitiveness assumed; footprint never estimated | §2.3 estimate from the roadmap formula: about 22 kB of workspace in float32 for the DAQP cart-pole size before code, against BnB-DAQP's 25.4 kB total; H6, K15, checkpoint 2 |
| F28 | consistency | `Q8` (embedded) left open although it changed the schedule | closed: S2 is a goal through C++ (§1.2) |
| F29 | priority | M8 item 1 (lean Python layers) had been put in E0 | deferred: the C++ boundary replaces it (§6.1, Appendix B) |
| F30 | completeness | production sparse path location undecided | Q12: C++ after T4, contract validated by a prototype in E3 (superseded by F40) |
| F31 | completeness | verification of the port and of the translation CI missing | §8.1 Python-vs-C++ differential testing; §7.4 sanitizers, allocation guard, cross-compile job |

### Fourth revision (strengths of the method)

| # | Criterion | Finding | Resolution |
|---|---|---|---|
| F32 | competitive | the plan listed assets (§2.1) but did not say which ones to exploit first, so priorities were implicit | §2.4: strengths X1–X11, each tied to evidence in the code and to a plan reference |
| F33 | completeness | depth-first search only warms the first child; the second child pays a rebuild (`transition` rule), which the jump-cost model of §6.2.3 did not separate from best-first jumps | hot-start ladder L0–L4, factor checkpoints and pool (§2.4.1, §6.2.3, §4.1 `checkpoint`/`rollback`), H7, study S4, K17 |
| F34 | completeness | reduced-cost fixing was listed as "later" with an open design question | convexity-based derivation (§2.4.2), moved to E2, H9, property test |
| F35 | consistency | cost of branching fixes ignored the position dependence of `fix_var` and `free_var` | integers-last column order (X4, H8), tested in S4 |
| F36 | coherence | a parametric path-following driver was considered as a way around Phase I | recorded and set aside with reasons (§2.4.4, Q18): it loses the block changes that are the method's edge |
| F37 | scope | nonconvex ideas arose after that scope was removed | extension points only (§2.4.5, Q19, K16), no scope change |

### Fifth revision (owner decisions)

| # | Criterion | Finding | Resolution |
|---|---|---|---|
| F38 | consistency | the other language was still mentioned as a direction | retired: C++ is the only production language; the trial port stays as a method precedent only (§3.4, A13) |
| F39 | completeness | the `core` rename was open (Q1) | decided: façade first, move after E1–E2 (§3.4, Q1) |
| F40 | coherence | sparse was split between a Python contract check and a separate C++ implementation | decided: complete sparse path in Python after the dense path (E3, required for the E5 gate), translated with everything else (T2, T4); golden artifacts and acceptance extended to sparse (§7.1, §7.4, Q12, K18) |

### Eighth revision (2026-12-30: one goal)

| # | Criterion | Finding | Resolution |
|---|---|---|---|
| F41 | coherence | features and speed drove the order; no goal decided between them | the goal of the owner: transparent and reliable through simplicity (§0.1), with rules (§0.2) |
| F42 | completeness | the number of settings had grown to 77, and nobody had measured which matter | swept: 12 of the 56 that a dense QP or LP reads change three results or more (§0.1); steps 3 and 4 |
| F43 | correctness | `OPTIMAL` promises residuals within the tolerance, the exit check allows a row 100 of them | step 1, Q21 |
| F44 | completeness | no convergence argument for the prediction | [docs/convergence.md](docs/convergence.md) |

Checks that passed unchanged: layering rules R1–R8 against the source layout; identifiers `E0…E7`,
`L1…L9`, `K1…K18`, `Q1…Q19`, `H1…H9`, `X1…X11`, `F1…F40` unique and cross-referenced; the roadmap
facts quoted in §2.2.

## Appendix B: existing roadmap items and this plan

| Roadmap item | Needed by | Phase | Note |
|---|---|---|---|
| M8 item 1 lean Python layers | per-node overhead | **deferred** | superseded by the C++ boundary (E6); only cheap wins now |
| M8 item 2 carry state across proximal passes | semidefinite nodes (L7) | E0/E1 | also lowers `convex` cost on semidefinite MPC |
| M8 item 3 fewer proximal passes | semidefinite nodes | **M13** (2026-12-16) | QUADCMPC1 first |
| M8 item 4 batched rebuild | jump cost | E1 (S3) | rebuilds 3–4× faster |
| M8 item 5 `refactor_every` from cost ratio | node loops | E1 | |
| M8 item 6 start without Phase I for a violated equality | Phase I rate (L1) | **M13** (2026-12-16) | before E1 resumes |
| M8 dependent rows | reliability on degenerate nodes | done as 60/62 after release; open: QFORPLAN, QSCSD1 | triage at E5 |
| M9 after release: qpsolvers and qpbenchmark PRs | independent evidence (§2.3) | start now, parallel | |
| M10 packed storage | embedded footprint (K15) | T4/T7 | implemented in C++ |
| M10 / §11.2 compiled core | no warm-up, C ABI, embedded | **replaced by C++ (E6)** | roadmap §11.2 and M10 rewritten |
| M11 sparse | medium sparse convex, block-sparse propagation | E3 (Python, after the dense path), translated in E6 (T2, T4) | limited ambition |
| M12 item 1 failure-mode generators | degenerate nodes | **M13** (2026-12-16) | QCAPRI, QFORPLAN first |
| M12 item 2 release rule with a merit | warm-start worst case (L2) | E0 | plus the hot-or-cold budget of §2.4.3, extending `minimize_with_restart` |
| M12 item 3 event counters in `Result` | tree diagnostics, cost model | E0 | |
| M12 items 4–5 profiling, regression problems | per-node cost model | E1 | |
| trial kernel port | bitwise-port method | repeated in C++ (T0) | removed in 1.1.0; same arithmetic rules |
