# NPPro – Python implementation roadmap

Python implementation of **NPPro** (Newton Projection with Proportioning), an
active-set solver for convex QP and LP with box and affine constraints,
following
P. Otta, O. Šantin and V. Havlena, *NPPro: a Newton projection with proportioning solver for
quadratic programming with affine constraints*, Optimization Methods and Software 40(3), 525–556 (2025),
[doi:10.1080/10556788.2024.2436180](https://doi.org/10.1080/10556788.2024.2436180).

**Reference.** The paper is the primary reference. Equation and algorithm numbers written
(3.x) or "Alg. n" in this document are those of the longer thesis version of the method
(P. Otta, *Multiple-Domain Optimal Control*, PhD thesis, CTU Prague, 2023, Chapter 3);
they have not yet been mapped to the paper's numbering.

```
minimize    ½ xᵀ H x + fᵀ x                      (eq. 3.1)
subject to  lb  ≤  x  ≤ ub       box constraints   (n)
            lbA ≤ A x ≤ ubA      affine constraints (m)
```

QP: `H ⪰ 0` (positive definite directly, semidefinite through the proximal loop of §6.6). LP: `H = 0`. Missing bounds are `±inf`. Equalities are written
as `lb == ub`.

Contents: 1 Requirements · 2 Design decisions · 3 Architecture ·
4 Face factor (method–update synergy) · 5 Static memory ·
6 Algorithm specification · 7 Implementation details · 8 Milestones ·
9 Testing and benchmarking · 10 Errata of the reference

**Scope of this file and the ecosystem plan.** This file is the design record of the
dense convex solver (`nppro.convex`, M0–M13). The direction beyond it (`nppro.core` as a
shared layer, `nppro.discrete` for mixed-integer problems, the delivery strategy, the phases
E0–E7 and their gates) is in [`MASTER_PLAN.md`](MASTER_PLAN.md); its Appendix B maps the
milestones here to those phases. Where the two differ on direction, the master plan decides
and this file is updated. Two decisions of the master plan change statements below: the
production core is **C++** (§11.2, M10), and it is
written **after** the Python prototype (dense convex, `discrete`, sparse) is confirmed and
frozen, so algorithm work (M8, M11, M12) stays in Python until then.

---

## 1. Quality requirements

| Requirement | How it is designed in | How it is checked |
|---|---|---|
| **Efficient** | One face factor serves every step of the method (§4); each active-set change is an O(n²) or cheaper update; JIT-compiled kernels work in place on the workspace | Benchmarks from M2 on (time, iterations, updates vs refactorizations) against quadprog, HiGHS and OSQP |
| **Static memory** | All arrays are allocated once in `Solver` setup, sized by a closed-form footprint (§5); `solve()` allocates no arrays | A test counts runtime allocations inside a compiled loop of operations (independent of the amount of work) and bounds the Python-side peak with `tracemalloc` |
| **Reliable** | Never raises on numerical trouble: returns a `Status` and the best feasible iterate. Deterministic. Finite iteration cap. Dependent-row detection. Refactorization on drift. Stall fallback | Every `OPTIMAL` result in tests passes the KKT oracle; the dense qpbenchmark test sets with the benchmark's own absolute measures (M7); Hypothesis property tests; the update path is checked against a reference factor; coverage ≥ 90 % |
| **Easy to use** | `solve_qp` / `solve_lp` one-liners; separate `presolve()` whose result goes straight into the solver; `Solver` for repeated (MPC) solves with warm start; documented multiplier signs; `qpsolvers` backend | Doctests; typed public API |
| **Modular, maintainable, testable** | Layers with one-directional imports. One engine routine for QP, LP and Phase I. One factor class with five operations. Small kernel set reused by all operations | Unit tests per layer; `ruff` + `mypy --strict` in CI |

## 2. Design decisions

| ID | Decision | Reason |
|---|---|---|
| D1 | Python ≥ 3.12. Runtime dependencies: **numpy + numba**. scipy is for tests only | scipy's BLAS wrappers copy any strided view, measured at 720 KB per call for n_F = 300, which breaks static memory. Numba kernels work in place on views of the workspace: 0 bytes allocated, 0.36 ms vs 1.9 ms for scipy at n_F = 800 |
| D2 | Dense first; sparse follows in Python once the dense path is done (M11, master plan E3). Iterative KKT solves (MINRES) are not pursued | The thesis targets n, m ≤ 1000, dense |
| D3 | **One face factor `W = [U | X]` plus `R_S`** (dyadic) serves the Newton step, the projection, the multipliers and the LP mode (§4) | Synergy between the method and the updates: one storage, one kernel set, no factor ever out of date |
| D4 | **Euclidean projected path while few rows are active, H-metric projection otherwise.** On a QP face whose projection holds at most `n_F/8` rows (32 at most) and whose active rows are all in the factor, the step follows the paper's projected path (Alg. 1): every bound and row it meets is activated, many per Newton solve (`_core/path.py`, §4.3; box QPs since 2026-12-14, faces with rows since 2026-12-16). Otherwise, and for LP and Phase I, the step stops at the first breakpoint and the direction is re-solved on the new face with the updated factor | The Euclidean projection makes a bound O(1) and a row O(n_F² + m n_F); the cost model and the measurements put the break-even with the re-solve near `K/n_F ≈ 0.15`. The H-metric re-solve gives exactly the Newton direction of the new face, the multipliers and `Hd` with no extra mat-vec, and needs no second factor |
| D5 | Multiplier convention: `Hx + f + lam_x + Aᵀlam_A = 0`; `≥ 0` at an upper bound, `≤ 0` at a lower bound | Same as OSQP. Thesis µ maps as `lam = µ_upper − µ_lower` |
| D6 | Unified constraint index and an `int8` working-set array: variables `0…n'−1`, affine row `j` at `n'+j` (§5.1) | Vectorized breakpoints and release logic |
| D7 | Tolerance defaults depend on dtype (float64 `1e-9`, float32 `1e-4`) and are scaled by the data | 1e-9 can't be reached in float32 |
| D8 | Correct first: a dense **reference factor** (numpy, refactorizes on every operation) offers the same operations as the face factor (§7.4) and serves as its test oracle | The update path can be checked operation by operation |
| D9 | **One engine routine, no strategy classes, no mode switches.** `engine.iterate()` solves the user QP, the user LP and the Phase I LP. The only difference is the face metric (`H + ρI`, or identity when `H is None`). Both the step cap (`1` vs `∞`) and the release size (all vs one) are derived from it, not set by options | LP *is* the engine. Phase I is just one more call to it, so a phase layer or mode flag would duplicate it |
| D10 | Public surface: `Problem`, `Options`, `Result`, `Status`, `solve_qp`, `solve_lp`, `solve_ls`, `Solver`, `CsrMatrix`, `SparseInputWarning`, `compile`, `presolve`, `PresolvedProblem`, `PresolveOptions`, `kkt_residuals`, `certificate_residuals`, `testing`. Everything else lives in `nppro._core` | Internals stay free to change |
| D11 | **Presolve is a separate, explicit step.** `nppro.presolve()` returns a `PresolvedProblem` that the solver accepts in place of a `Problem`. The solver never presolves. At solve time only an O(n+m), allocation-free data map runs (new bounds in, multipliers out) | Presolve cost stays out of the solve call. It can run once at setup, or offline before deployment |
| D12 | **Convexity checked once, semidefinite `H` through a proximal loop.** `Solver` setup tries a Cholesky of `H − δ·max|H|·I` in the workspace (δ = 1e-11, float32 1e-5): success means `H` is solved directly (`ρ = 0`, one pass). Otherwise a Cholesky of `H + ρI` decides: success means semidefinite (proximal loop, §6.6), failure raises `ValueError` (not convex). `ρ = prox_rho·max|H|`; a given `prox_rho` asks for `H − ρ/100·I` instead | `H + ρI ≻ 0` holds on every face, so `reset`/`free_var` never meet an indefinite block. The proximal loop reuses the warm-start path and changes only `f`, so a semidefinite `H` costs no new engine code and no new factor. Until 2026-12-23 the direct margin was `ρ/100`: badly scaled but positive definite problems then went through hundreds of proximal passes (§6.6). A direct solve that ends in a numerical error restarts in the proximal loop |
| D13 | **Compiled core, Python shell.** Everything in `_core` is a plain `@njit` function over arrays (state is a `NamedTuple` of arrays). Python classes only own the arrays and make one compiled call per `solve()` | No per-iteration Python overhead, which dominates for the small n of MPC. The same code runs as plain Python with `NUMBA_DISABLE_JIT=1` for debugging and coverage. Valid for the prototype stage; after the freeze the production core is C++ (§11.2) and this code remains the reference implementation |
| D14 | **MIT license.** Runtime dependencies (numpy, numba) are permissive; copyleft packages (quadprog GPL-2.0, qpsolvers LGPL-3.0) are test and benchmark dependencies only and are never imported by the library | Maximum reuse in MPC and embedded settings. The original NPPro is listed as commercial in qpsolvers, so ownership of the thesis algorithm is to be confirmed with CTU before the first release |
| D15 | **Certified statuses and cheap facial reduction.** `INFEASIBLE` and `UNBOUNDED` are returned only with a certificate that passed an O(nm) check (Farkas vector or recession ray), otherwise `NUMERICAL_ERROR`. Implicit equalities proved by a reducing certificate become `FIXED` before the engine runs. All certificates come from work already done (the start pass over `A`, the Phase I multipliers, the unbounded step); no extra LP is solved (§6.7) | A wrong `INFEASIBLE` or `UNBOUNDED` is worse than an honest failure, and the check costs one mat-vec. Implicit equalities are active at every feasible point, so treating them as inequalities only produces zero-length release/re-block cycles (E13 class) and unbounded multiplier sets |

## 3. Architecture

The module-by-module layout is generated from the docstrings into the *Package layout* block of
the [development page](docs/development.md), so it is not repeated here. In short: `api.py` (`Solver`, the one-shot
functions) sits on `_core/`, where `driver.py` runs the start and Phase I (`start.py`), the
proximal loop (`prox.py`) and the restarts around `engine.iterate`; the engine uses `rules.py`,
`face.py` and `path.py`, which work on the buffers of `workspace.py` through `kernels.py`,
`metric.py` and `data.py`. `presolve.py`, `certificates.py` and `kkt.py` stand outside the core.

### Public API and pipeline

```python
import nppro

# once – at setup or offline (O(nnz), allocates)
pre = nppro.presolve(problem, nppro.PresolveOptions())
pre.status, pre.stats  # e.g. INFEASIBLE found statically; rows removed
pre.save("mpc_problem.npz")  # optional: ship the presolved problem

# setup – allocates the workspace for the reduced sizes
solver = nppro.Solver(pre, nppro.Options())  # or Solver(problem): no presolve
res = solver.solve()  # result in ORIGINAL variables
res = solver.update(f=f_k, lb=lb_k, ubA=ubA_k).solve()  # original-space data

# one-shot convenience (setup and solve together; presolve is opt-in)
res = nppro.solve_qp(H, f, A=A, lb=lb, ub=ub, lbA=lbA, ubA=ubA, presolve=False)
```

What runs where:

```
nppro.presolve()   [once]        structural analysis of A  → PresolvedProblem
Solver(...)        [setup]       Workspace, scaling, convexity check
solve()            [every call]  map data (O(n+m)) → feasible_start → proximal loop of engine.iterate
                                 → postsolve map (O(n+m))
                                        │                 ▲
                                        └── engine.iterate ───┘  (Phase I LP, only if needed)
```

Import direction: `api → driver → prox → start → engine → rules, face, path → kernels`;
`start` and `prox` also use `certificate`.
`api` uses `presolve` only to read a `PresolvedProblem`'s map. `presolve`
depends on `problem` alone, not on the solver. `workspace` is shared by the
core. `rules` and `face` are independent of each other, and neither knows the
loop.

Working set (`ws: int8[n+m]`): `FREE = 0`, `LOWER = −1`, `UPPER = +1`,
`FIXED = 2` (equality, never released), `DEPENDENT = 3` (active, but its row
lies in the span of the factor rows; multiplier 0).

## 4. Face factor – the synergy between the method and the updates

### 4.1 Definition

The face is defined by the free variables `F` (n_F of them) and the active
affine rows `W_A` (k of them), with `H̄ = H[F,F]` and `Ā = A[W_A, F]`.

```
W   = [ U | X ]   U: n_F × n_F unit upper triangular, weights D on its diagonal, UᵀDU = H̄
                  X: n_F × k,  UᵀD X = Āᵀ          (X = D⁻¹U⁻ᵀĀᵀ)
R_S = U_S, D_S    k × k, U_SᵀD_SU_S = XᵀDX = Ā H̄⁻¹ Āᵀ   (Schur complement)
```

**Dyadic factors (2026-12-09).** The factors are square-root free: a matrix is the dyadic
sum `Σ dᵢ uᵢᵀuᵢ` of the rows of its factor, and every update is a chain of dyadic rotations
(V. Peterka's dyadic reduction; the NPPro paper's appendix A, algorithm 4 without
recursion) that keeps the sum, so `UᵀDU = H̄` and `UᵀD X = Āᵀ` hold through all updates. The
Cholesky factors of the same matrices are `R = D^½U`, `D^½X` and `D_S^½U_S`; the formulas
below written with `R` are those of the Cholesky form, which the code no longer forms.
Measured before the switch (`experiments/dyadic/stability.py`, face factors kept through 300
random fixes and frees): the dyadic factor's reconstruction and solve errors are equal to or
smaller than those of Cholesky + Givens at every condition number from 1e2 to 1e14 in
float64 (e.g. solve error 5.4e-4 against 6.7e-4 at 1e14), and up to half in float32
(reconstruction 1.2e-7 against 2.3e-7). The weights of the Schur factor's downdate are ratios
of sums of positive terms (Gill, Golub, Murray and Saunders 1974, method C2), so rounding
cannot make one negative.

`R` and `X` share rows: row `r` of `W` belongs to the free variable at factor
position `r` (`perm[r]`). Every row operation on the Hessian factor therefore
carries the constraint factor along at no extra bookkeeping. This is the
structural link the thesis exploits with its "reduction / augmentation" and
"row update / downdate" (Sec. 3.2). Here they are one operation, not two.

### 4.2 Operations

| Operation | Method event | What happens | Cost |
|---|---|---|---|
| `solve(g_F)` | Newton direction, projected direction, multipliers | `w = R⁻ᵀ(−g_F)`; `R_SᵀR_S λ = Xᵀw`; `d = R⁻¹(w − Xλ)`; `(Hd)_F = −g_F − Āᵀλ` | O(n_F² + n_F k + k²) |
| `fix_var(i)` | box constraint becomes active (step) | Delete column `p = pos[i]` of `U` (the columns to its right shift left in **all** rows). Dyadic rotations on rows `p…n_F−1` of `W` restore the form of `U` and transform `X` with them. The dropped last row `x_drop` of `X`, with its weight `g`, gives the downdate `R_S ← downdate(R_S, g, x_drop)`; if that fails the remaining rows became dependent (`BREAKDOWN`) | O(n_F² + (n_F−p)·k + k²) |
| `free_var(i)` | box constraint released (proportioning) | Append at position n_F: `y = U⁻ᵀH[F,i]`, weight `g = H_ii − yᵀD⁻¹y`, new column `D⁻¹y` of `U`, new `X` row `x = (A[W_A,i] − Xᵀy)/g`, then `R_S ← update(R_S, g, x)` | O(n_F² + n_F k + k²) |
| `add_row(j)` | affine constraint becomes active (step) | `z = R⁻ᵀ A[j,F]` becomes a new column of `X`; `R_S` is bordered: `R_Sᵀt = Xᵀz`, `ρ² = zᵀz − tᵀt`. If `ρ² ≤ θ²·zᵀz` the row is **dependent** (threshold `θ²` in §7.5): the factor stays unchanged and the caller marks it `DEPENDENT` | O(n_F² + n_F k + k²) |
| `remove_rows()` | affine constraints released | For each released row (decreasing position): delete its column of `R_S`, dyadic rotations restore `R_S`; the columns of `X` are compacted in one pass | O(n_F k + k²) per row |
| `reset(ws)` | start, refactorization | In-place `UᵀDU` of `H[F,F] + ρI` into `W`, then the active rows are added one by one in index order (`X = R⁻ᵀĀᵀ`, `R_S` bordered), which also finds dependent rows | O(n_F³/3 + n_F² k + n_F k² ) |

**Identity metric (LP mode, Phase I).** With `H = 0`, the factor runs with
`R ≡ I` (not stored): `X = Āᵀ`, `fix_var` just drops row `p` of `X`,
`free_var` appends a row, and `newton_direction` returns the projected steepest descent.
This is the thesis' Euclidean Gram factor `ĀĀᵀ` with its row
updates/downdates (Alg. 3), reached through the same code paths with a flag
that skips the `R` work.

### 4.3 Why one factor is enough (review of the inner/outer clash)

The thesis writes **R̄₀** for two different matrices: `ĀH̄⁻¹Āᵀ` in Alg. 2
(Newton) and `ĀĀᵀ` in Alg. 3 (Euclidean projection). Taken literally, the
method needs two constraint factors with different update rules: the
Euclidean one updated in the inner loop, the Newton one rebuilt in the outer
loop. The cheap `Hd` update (3.31) also stops working once an affine row is
active.

With **H-metric projection** (D4), both loops use the same factor:

- After a step hits constraints, the Newton direction of the new face from the
  current point is the H-metric projection of the remaining Newton step. So
  the "projected direction" is one `newton_direction` with the factor that `fix_var`/
  `add_row` has just updated. These updates are needed for the next Newton
  step in any case, so nothing is computed twice.
- `newton_direction` returns `λ`, so the multipliers (Alg. 5 line 9) come for free. At
  the face minimizer they are exact, and they are constant along the face.
  No least-squares solve is needed.
- `newton_direction` also returns `(Hd)_F = −g_F − Āᵀλ`, so no `H·d` mat-vec is needed
  and the (3.31) problem disappears.
- The exact step on a Newton direction is always `γ = 1`, so (3.26) is not
  needed on the QP path. It survives only in the optional Euclidean variant.
- The inner/outer split collapses into one loop: every iteration does one
  `newton_direction`, then either a step with activations or a proportioning release
  (§6.3).

**Trade-off, and what the experiment showed (M8 item 8, 2026-12-14).** In a box-only
pass, the thesis' Euclidean projection (zero `d_i`, O(n_F)) is cheaper than a re-solve
(O(n_F²)). The first version of this section argued that the factor must absorb each
`fix_var` before the next Newton step anyway. That holds only if the search stops at every
bound. The thesis' projected line search does not: it follows the whole piecewise linear path
of the Newton direction to its first local minimizer, fixes every bound it passes in one
block, and the factor absorbs them once (`face.transition`: rank-one updates, or one rebuild
when more than a quarter of the face changed). The H-metric re-solve at every bound made a
cold box QP take about one iteration per bound that ends up active (364 iterations for
n = 400 at 86 % active), each an O(n_F²) solve plus an O(n_F²) update, while the thesis
expects about 20 outer iterations at most.

Since then (`_core/path.py`) a pass with no active affine row (`m = 0`, QP metric) uses the
Euclidean zeroing. One solve per outer iteration, then O(#fixed) per breakpoint for the slope
and curvature of the path, and one O(n·n_F) update of `x` and `g` from the displacement.
Passes with rows and the LP metric kept the ratio test and the
H-metric re-solve at that date. Measured on random dense box QPs (cond 100, 18–93 % active bounds, n = 50
to 400, minimum of repeated runs): 7–14 iterations instead of 13–394, a cold solve 1.4–12.6×
faster (n = 400, 86 % active: 28.0 → 2.2 ms), a warm solve (a few iterations) unchanged.
There is no option for the old route; the 400 random problems of the parity check return
the same objective and status.

**One path with affine rows – analysis (2026-12-15).** The thesis' path with rows (Euclidean
projection onto the null space of every constraint it meets) is implemented as a numpy
reference, `nppro.testing.pathref`, with two backends on one control flow: `dense` (recompute at
every breakpoint, the oracle) and `updated` (rank-one updates of the projection data). After
any number of events the direction is `d = d_S + Āᵀμ`, `(ĀĀᵀ)μ = −Ā d_S`: in plain linear
algebra, the smallest correction in the row space of `Ā` that restores `Ā d = 0`, from the
normal equations. `tests/test_pathref.py`: both backends take the same events, steps and stops,
the maintained arrays match a recomputation, and whole solves reach the engine's optimum in far
fewer outer iterations (13–29 on average per family against 32–279 engine iterations).

Cost, with the factor operations of §4.2 (`benchmarks/path_rows_study.py`; MAC **counts** from
those formulas, not times; nothing is formed as a matrix; real solves of random dense QPs, `H`
condition 100, start at `x = 0`). Three routes: **A** one event per iteration (the engine today
with rows); **D** the Euclidean path through variable events, a row hit ends the path (needs the
Gram factor `ĀĀᵀ` in identity metric, and the stored arrays `N = H̃Āᵀ` and `Z = AĀᵀ`); **E** the
events of A in the augmented KKT system (frozen bounds as extra rows of the one Schur factor,
no face update inside a run).

| shape (n, m) | K/n_F | A / D | A / E |
|---|---|---|---|
| box, m = 0 (n = 100–400) | 0 | 3.4–3.9 | 0.73–0.76 |
| 200×2, 300×5 | 0.01–0.02 | 2.0 | 1.1 |
| 200×20 | 0.07 | 1.7 | 1.1 |
| 300×60 | 0.14 | 1.3 | 1.1 |
| 200×40 (tight rows) | 0.18 | 1.0 | 1.2 |
| 40×20 | 0.24 | 0.9 | 1.1 |
| 300×150, 200×100 | 0.34–0.36 | 0.7 | 1.1–1.2 |
| 150×100 | 0.41 | 0.65 | 1.1 |

(Entries above 1 mean the route is cheaper than A. The box row compares with the old
one-bound-per-iteration route; A in the other rows is scaled to the engine's iteration count.)

- **Bounds need the Euclidean zeroing.** E keeps the paper's single factor and gains a small
  constant with rows, but loses on bound-heavy problems (its Schur factor grows with every
  frozen bound), and it cannot give the box gain. A frozen bound is O(1) only when the
  projection is Euclidean (`d_j := 0`).
- **With rows, D pays off only for few active rows.** Break-even near `K/n_F ≈ 0.15`; above it the
  stored arrays and the per-segment `n_F K` products cost more than the factor updates they
  replace. A row that ends the path costs about a legacy iteration, so many rows degenerate D
  to A plus overhead.
- **After the path, the factorization dominates.** In D the first `n³/3` factorization is 52 % of
  the cost for a few rows and 87 % for a box QP, with 35–38 % more in rebuilds for a few rows;
  solves and path together are about 10 %. Factoring only the final free set instead of all `n`
  (an oracle bound, i.e. a perfect prediction of the active set before the first factorization)
  would make D about 3.8× cheaper than A for a few rows (2.0× now) and more than 15× for a box QP.
  That, not more path work, is the next lever.
- **One routine.** K = 0 is the box path with empty arrays, LP is the diagonal metric `H̃ = ρI`
  (every product trivial), and a path of length 1 is exactly one iteration of A. The path length is a parameter and `K/n_F` a policy, not a second implementation.
- **Numerics.** The Gram matrix is never formed: its UDU factor is the engine's identity-metric
  factor (`X = Āᵀ`, `R_S`), kept by rank-one updates like the Schur factor. The stored arrays
  `N`, `Z` are products, like `X`, and need `n_F K + m K` workspace.

Not covered: equality rows, a start that is not `x = 0`, LP and Phase I, semidefinite `H`, rows
that become dependent along the path, screening of the rows that cannot block, sparse data.
The model constants (`fix_var` at 0.7 `n_F²`, the vector operations) are estimates, so ratios
near 1 are not decisive. A numba kernel with timings is the gate for building any of it.

**The path with rows – built (2026-12-16).** The cost model above ran D with a row ending the
path; the paper's Alg. 1 continues through rows (lines 4, 8). Costed the same way (pathref with
`rows_end_path=False`, the arrays `N`, `Z` and the Gram factor built at the first event of each
path instead of kept across iterations), continuing through rows is better than D for few rows
(A/D′ 2.3–2.4 against 2.0 at `K/n_F ≤ 0.02`, 1.8 against 1.7 at 0.07) and worse beyond 0.14: a row
that joins costs a column `H̃a_j` (`n_F²`), as much as the H-metric `add_row` it replaces, and the
Euclidean path collects rows that are released later. So the engine follows the paper's path,
with a cap on the rows of the projection, and keeps no state between iterations:

- **One routine, two states** (`path.search`). While the projection holds no row the path is
  *lazy*, the box path of 2026-12-14 (`path._lazy`; plus `O(m)` per bound for the row rates
  when `m > 0`). The first event that needs the projection (any event on a face with rows, or a
  row met) makes the state *explicit* (`path._materialize`): displacement, `H̃d` and gradient on
  the moving variables, then the Gram factor of `ĀĀᵀ` (bordered when a row joins, downdated
  when a variable freezes; dyadic, like `R_S`), `N = H̃Āᵀ` and `Z = AĀᵀ`.
- **Exact corrections.** `Δμ` comes from the exact residual `Ā d` at every event, so `Ā d = 0`
  does not drift along the path; `N` and `Z` only carry `H̃d` and the rates along.
- **Deferred columns.** The new direction and its slope need only the Gram factor; the columns
  of `N` and `Z` (the `n_F²` and `m n_F` parts) are built only if the slope is negative and the
  path goes on. On the MPC sets most paths with rows stop after one event.
- **Gate and cap** (`path.applies`, `path.row_cap`): a QP face, every active
  row in the factor, and `K ≤ max(1, n_F/8)` (32 at most, the row-block scratch `zb`, `sb`
  holds `N` and the Gram factor). A row met when the projection is full, a row dependent in the
  Euclidean metric, or a downdate breakdown ends the path at that constraint, which is
  activated; the face update decides, as after a ratio-test step. Rows tied at an event are
  activated together, as `rules.activate` does.
- **No new workspace fields.** The path's other buffers are the uncarved tails of `fbuf` and
  `ibuf` (`path.views`, `path.explicit_views`): a field costs every allocation about 3.5 µs and
  every call from Python its unboxing. The helpers inside the loop take arrays, not the
  workspace (a call that numba does not inline passes every array of its arguments: about
  0.6 µs for the workspace, which made a row event cost more than its arithmetic).
- **Checks.** `tests/test_path.py` compares single paths with `pathref.dense_path` (same
  constraints activated, same end point, `g` and `y` consistent), on faces with 0–5 active rows
  and 0–20 rows; whole solves reach planted solutions in float64 and float32; the invariant
  checks (`NPPRO_CHECK=1`) pass on every iteration of the path and QP tests.

Measured (cold `setup + solve`, minimum of repeated runs, the same problems on `main` and on the
branch; objectives equal to 1e-15):

| problems | iterations main → new | time main → new |
|---|---|---|
| random dense, n = 200–400, 2–5 rows | 113–233 → 12–14 | 3.8–5.2× faster |
| random dense, n = 200–400, 20 rows | 128–246 → 13–30 | 2.1–3.0× faster |
| random dense, `K/n_F` 0.14–0.24 | 32–213 → 25–122 | 1.1–1.4× faster |
| random dense, `K/n_F` ≥ 0.34 | 162–279 → 139–242 | 1.0–1.05× |
| box QP, n = 50–400 | unchanged | equal within the noise of the measurement (±4 %) |
| oscillating masses (paper, Q = I / 10³·I, warm, N = 50) | max 135 / 216 → 16 / 22 | mean 8.7 → 3.8 ms / 12.5 → 5.1 ms |
| oscillating masses, cold, N = 5–50 | mean 9–68 → 5–15 | 1.2–1.5× faster |
| Maros–Mészáros dense (48 timed, solved by both) | 3233 → 3087 | geomean 0.99×, DUAL1 1.4×, PRIMAL1 1.2× faster |
| MPC (64), free-for-all dense (20) | unchanged | geomean +1.1 %, +1.7 % (fixed cost on problems of 0.2–0.4 ms; worst WHLIPBAL0 +12 %) |

Solved counts are unchanged (MPC 64/64, free-for-all 20/22, Maros–Mészáros dense 52/62 at 1e-6).
Left: a better gate for faces where the path meets one row and stops (WHLIPBAL), and the
prediction of the face before the first factorization (above), which the lazy path along `−g`
(a Cauchy point, Nocedal–Wright 16.7) could provide.

### 4.4 Kernel set (reused by every operation)

| Kernel | Used by |
|---|---|
| `trsv_unit(M, n, b)` / `trsv_unit_t(M, n, b)` / `ldl_solve(M, n, b)` – in place; `M` is `U` (a block of `W`) or `R_S` | `newton_direction`, `free_var`, row insertion, `R_S` solves |
| `dyadic_delete(M, p, n, X, xc0, xc1) → g` – delete column `p` and restore the form by dyadic rotations of rows `r, r+1`, applying them to a second block; returns the weight of the dropped row | `fix_var` (U and X together), `remove_rows` (R_S) |
| `ldl_update(RS, K, v, g)` / `ldl_downdate(RS, K, x, g, q, σ, tol²) → int` (dyadic rotations; method C2 of Gill, Golub, Murray and Saunders, the dyadic form of LINPACK `dchdd`, breakdown flag) | `free_var`, `fix_var` |
| `ldl_inplace(H, perm, nF, ρ, W) → int` | `reset` |
| `gemv_xt` / `gemv_x` – `Xᵀw` and `Xλ` on the `X` block of `W` | `newton_direction`, row insertion, `free_var` |
| `dependent_tol2(RS, K, τ, eps)`, `machine_eps(a)` – dependence threshold, machine epsilon | `add_row`, `fix_var` |

All kernels use `@njit(cache=True)`, take buffers plus active sizes, and never
allocate. The float32 and float64 specializations compile once per dtype.

### 4.5 Factor ordering and refactorization policy

- **LIFO positions:** `free_var` appends at the end. Recently freed variables
  are the most likely to be fixed again, and deleting near the end is cheap.
- **Refactor** (`reset` into the same buffers) after `Options.refactor_every`
  updates, when a downdate breaks down, or when the final optimality check
  fails (§6.3). That check computes the true KKT residual with `H` before
  `OPTIMAL` is returned. It certifies the result and detects factor drift in
  one mat-vec, so no separate periodic drift check is needed.
- **`face.transition(ws)`** moves the factor from its current face to a target
  working set, either through the five operations or by `reset`, whichever
  the cost model says is cheaper. Proportioning releases of many constraints
  and warm starts after `update()` both go through this one function.

## 5. Static memory

### 5.1 Footprint (known before solving)

Let `n' = n + 1` (one extra slot for the Phase I slack κ) and `p = min(m, n')`
(an upper bound on the independent active affine rows). With item size `s`
(8 or 4 bytes):

| Buffer | Shape | Purpose |
|---|---|---|
| `f, lb, ub` | `3 × n'` | objective and box data owned by the solver (`update()` overwrites them in place) |
| `lbA, ubA` | `2 × m` | affine bounds, same ownership |
| `A_ext` | `m × n'` | reduced `A` plus the column `r` for κ (zero outside Phase I) |
| `W` | `n' × (n' + p)` | face factor `[U | X]` |
| `RS` | `p × p` | Schur factor |
| `x, g, d, hd, w, tmp` | `6 × n'` | iterate, gradient, direction, `Hd`, solve work |
| `xk, fk` | `2 × n'` | proximal centre and shifted objective `f − ρ·xk` (§6.6); `fk` also holds `e_κ` in Phase I |
| `y, dy, r` | `3 × m` | `Ax`, `A d`, Phase I direction `r` |
| `lam, t, u, v` | `4 × p` | multipliers on factor rows; scratch for the rank-one up/downdates |
| `lam_x, lam_A` | `n + m` | output multipliers |
| `cert` | `n' + m` | certificate in the unified index (§6.7): Farkas or reducing multipliers `(z, y)`, or a ray `(d, A d)` |
| `ws` | `n' + m` (int8) | working set |
| `perm, pos, rows, rpos` | `2n' + p + m` (int32) | factor position ↔ variable, X column ↔ row |
| tail of `fbuf`, `ibuf` | `m c + 2m + 2n' + 4c` floats, `c` int32 (`c = min(32, p)`) | projected path (§4.3): `Z = AĀᵀ`, row thresholds, a column of `A`, two vectors, `Δμ` and downdate scratch, rows of the projection; no field (`path.views`) |

```
bytes ≈ s·(m n' + n'(n'+p) + p² + 12n' + 7m + 4p + n) + (n'+m) + 4(2n'+p+m)
```

The table lists the main buffers; `workspace._counts` is the exact count (the row-block scratch
`zb, tb, sb` and the path tail included). For n = m = 1000: 33 MB in float64, 17 MB in float32
(the path tail is 0.3 MB of it). `H` is the one array
that the workspace does not hold: `Solver` keeps its scaled copy. The terms
not counted here are the fixed-size counter and timer arrays. `Workspace.nbytes(n, m,
dtype)` returns this before anything is allocated (a test checks it equals the sum of the actual array sizes), and
`Solver.memory_footprint` reports it after setup.

### 5.2 Rules

- `Solver.__init__` allocates the `Workspace` for the sizes of the problem it
  receives (the reduced sizes for a `PresolvedProblem`). It does not presolve;
  the first solve of a process compiles the kernels or loads them from the cache. `solve()` and `update()` allocate no arrays.
- `Result` arrays are read-only views of the solver's output buffers. They
  are valid until the next `solve()`; `Result.copy()` keeps them. The one-shot
  functions return copies.
- Presolve reductions depend on the structure of `A` only (M6), so
  `update(f=…, lb=…, ubA=…)` never changes buffer sizes. Fixed variables are
  handled as `FIXED` working-set entries, not eliminated.
- **The engine always works on `n' = n + 1` variables.** κ is the last one.
  In Phase I it is free in `[0, 1]`, with column `r` in `A_ext`. In the
  second run it is `FIXED` at 0 and its column is zero. `H` is never indexed
  at κ, because κ is never free when the metric is `H`. So there is no slot
  arithmetic and no implicit column: the kernels see a plain matrix.
- Warm start: `update()` never touches `H` or `A`, so the previous final face
  factor stays valid. The next solve starts with `face.transition(ws)` from
  it, which in MPC usually costs a few updates instead of a factorization.
- Kernels are verified allocation-free in tests (NRT allocation counter and `tracemalloc`, see §9).

## 6. Algorithm specification

### 6.1 Notation

`g = Hx + f`, `y = Ax`, `F`, `W_A`, `k`, `n_F` as in §4.1. `s = max(1,
‖f‖∞, ‖g‖∞)` scales the tolerances.

### 6.2 Multipliers and residuals (3.32)

From `newton_direction`: `λ_A[W_A] = λ`, `λ_A[j] = 0` otherwise. For fixed variables,
`λ_x[i] = −(g + Aᵀλ_A)[i]`, `i ∉ F`. Free residual: `φ = g_F + Āᵀλ =
−(Hd)_F` (QP) or `−d_F` (LP). Chopped residual `β`: the wrong-sign parts of
`λ_x` and `λ_A` (`< 0` at UPPER, `> 0` at LOWER; 0 for FIXED and DEPENDENT).
The thesis' `φ_y` is identically zero, so both proportionality tests use
`‖φ‖`.

### 6.3 `engine.iterate` (Alg. 4 + Alg. 5, unified)

Signature: `engine.iterate(H, w, ρ, p, max_iter, fresh, final) → status`, where `H` is the `n × n` matrix (an empty
one selects the identity metric), `w` is the `Workspace` (bounds, `x`, `g`, `ws`, `cnt`, face
buffers) and `p` the `Params` named tuple of scalars (`τ_dep`, `tol_primal`, `tol_dual`,
`tol_rel`, `γx`, `γy`, `refactor_every`, `deadline`; M7). The metric is `H + ρI` (`ρ = 0` for a
positive definite `H`). `x` must be feasible.
The engine does not know whether it is running Phase I, an LP or a QP.

```
face.transition(ws);  g ← (H + ρI)x + f;  y ← A_ext x
γ_max, max_release ← (1, ∞) if face.metric is H else (∞, 1)
for it in 1 … max_iter:
    if the last step was a full step without blocking:       # at face minimizer
        d ← 0; reuse λ                                       # λ is constant on a face
    else:
        d_F, λ, Hd_F ← face.newton_direction(g_F)                       # §4.2 (LP: identity metric)
    λ_x, λ_A, φ, β ← multipliers(...)                        # §6.2
    if ‖φ‖∞ ≤ tol_d·s and ‖β‖∞ ≤ tol_d·s:
        if kkt_check(H, x, λ) passes:  return OPTIMAL          # one mat-vec, §4.5
        face.reset(ws); continue                             # drift: refactor
    if release.test(φ, β):                                   # (3.35), §6.4
        face.transition(ws after release.select(β, max_release))
        continue
    dy ← A[:,F] d_F
    α, blocking ← breakpoints over FREE box and inactive affine (3.22)
    step ← min(γ_max, α);  if step = ∞: return UNBOUNDED
    x += step·d;  y += step·dy;  g_F += step·Hd_F;  g_¬F += step·H[¬F,F] d_F   (QP)
    if step = α:                                             # blocked
        for c in blocking (ties within τ_tie): snap; face.fix_var / face.add_row
return MAX_ITER
```

**Pass structure.** Every pass of the loop does exactly one of three things:
exit as optimal, release (proportioning), or take a Newton step capped at the
first breakpoint, after which the blockers join `ws`. The engine only edits
`ws`; `transition` runs at the top of the next pass.

- `g` is updated incrementally with `Hd` and recomputed exactly at `reset`,
  before `OPTIMAL` is returned (so the exit test uses an exact gradient) and
  when the drift check fails. `y` is kept for the *inactive* rows only
  (`y += step·dy`); active rows sit at their bound by construction. It is
  recomputed exactly at `reset` and before `OPTIMAL`.
- The reduced gradient `ĝ = g + Āᵀλ` (`rules.reduced_gradient`, O(nK), a plain
  copy of `g` when `K = 0`) gives `φ` on free variables and `λx = −ĝ` on fixed
  ones. `λ_A` comes from the face solve. A full Newton step lands on the face
  minimizer: the engine then skips the solve, takes `λ` from the last one and
  sets `φ = 0` by definition. (Testing `φ` on the incrementally updated
  gradient would be circular, because `hd = −g_F − Āᵀλ` makes it zero up to
  rounding. The exit check on an exact gradient is the real verification.)
- Variables and rows are one family of constraints in the unified index `k` (§6.7): each
  has a value `val = [x | y]`, bounds `lo, hi`, a direction `dv = [d | A d]`
  (`rules.directions`), a code in `ws` and a multiplier `mu = [−ĝ | λ]`
  (`rules.reduced_gradient`). A constraint of the face does not move: a fixed variable
  and a factor row get `dv = 0`, and a factor row's `y` stays at the bound it was
  activated at, as a fixed variable's `x` does; when a released row leaves the factor its
  `y` is recomputed exactly (`face._left`). One ratio test (`rules.ratio_test`) runs over
  all moving constraints, Harris-relaxed by `tol_primal` for rows and exact for the box
  (relaxation 0, so `x` never leaves its box); pass 2 picks the largest `|dv|` among the
  candidates. One `rules.activate` then snaps and activates everything within
  `tol_primal` of its bound, and one `rules.release` (over a range of `k`) and
  `rules.chopped_residual` serve both families.
- Exit (M7): `φ, β_x, β_A ≤ tol_dual + tol_rel·s` (`s = max(‖f‖∞, ‖g‖∞)`), the part of the
  duality gap that `φ` makes, `|x_Fᵀφ|`, below `tol_dual + tol_rel·max(|fᵀx|, |xᵀHx|)` plus
  its rounding floor `16·eps·Σ_F|x_i g_i|` (`rules.free_gap`; a small `φ` is not enough when
  `x` is large), the active rows restored onto their bounds (`face.restore`: one solve with
  the factor, the correction of least `H̄`-norm; at most twice per run), `g` exact, and the
  exact row violation (relative, `ROW_VIOLATION = 100` tolerances) acceptable, else
  `NUMERICAL_ERROR`. A run on perturbed bounds (§6.4) first restores the true ones.
- **Progress invariant (M7).** A full Newton step on an unchanged face must end the run at
  the next verification. After `N_SAME_FACE = 4` of them the face solve has reached its
  accuracy: if `φ` is below the noise level of the face (`face.noise_level` times the size of
  `g`, the tolerance was below what the working precision resolves) the gap and `φ` tests are
  waived and the point is accepted, with its true residuals reported by the API; otherwise
  `NUMERICAL_ERROR`. Before M7 such a run took the same step until the budget (DPKLO1: 4400
  iterations without one factor update).
- **Wall-clock limit (M7).** With `deadline` finite, the clock (`_jit.clock`, object mode,
  0.3 µs) is read every `TIME_CHECK = 16` iterations; status `TIME_LIMIT`.
- **Trace.** `NPPRO_TRACE=1` compiles a log of every iteration in (and turns the on-disk
  cache off); the JIT-off run takes the same path up to rounding and can be patched from
  Python.

Mapping to the thesis: a run of consecutive "blocked" iterations is the
projected line search (Alg. 4), with H-metric projection. A release is
proportioning (Alg. 5 lines 17–27). Each iteration costs one `newton_direction` plus O(1)
factor operations. `Result.iterations` counts solves; `Result.updates` and
`Result.refactorizations` count factor work.

**Termination.** Each iteration either strictly decreases the objective, or
adds to the working set (at most n + m times in a row), or releases with a
wrong-sign multiplier. Degenerate cycling is handled by §6.4 and the stall
rule.

### 6.4 Release rule (one function in `rules.py`)

- **Test (3.35):** release box constraints if `Γx‖φ‖ < ‖β_x‖`, and
  affine rows if `Γy‖φ‖ < ‖β_A‖`. As implemented, with `thresh` the scaled
  dual tolerance: `β > thresh and (φ ≤ thresh or (Γx·φ < β and not last_zero))`.
  The `last_zero` guard is an error of the plain thesis rule (E13).
- **Selection (3.36):** take the constraints with `β ≠ 0`, ordered by
  `|β|`, and release at most `max_release` of them. This is all of them in
  the H metric (the thesis rule) and one in the identity metric, because
  `φ = 0` at an LP vertex and releasing everything would break the
  vertex-to-vertex progress. M4 checks the LP rule against HiGHS objective
  values (stress runs, §8 M4); iteration counts against HiGHS are for M8.
- **Anti-cycling: the virtual perturbation (2026-12-16; replaced bound perturbation and Bland's
  rule, see the end of this section).** At the first step that does not lower the objective
  (`N_VIRTUAL = 1`; a zero-length step, or one of rounding length: the stall counter counts
  steps without progress, `rules.made_progress`), the engine treats the point as degenerate.
  `rules.enter_virtual` gives every constraint tied at it a *virtual slack*, distinct and in
  `[1, 2)`, and records its side. Tied are the inactive constraints at a bound (within
  `tol_primal`) and the dependent active rows, which leave the working set: a working set that
  holds them is not a basis of the point, and their multipliers are undefined. Rows measured
  dependent after they blocked a step (`DEP_MEASURED`) stay active; their rate is the error of
  the direction. The real point and bounds do not move (Wolfe 1963; in effect the
  lexicographic rule of Dantzig, Orden and Wolfe 1955). While the mode lasts:
  - a tied constraint the direction moves toward its bound blocks at real length 0, at the
    smallest `slack/rate` (`rules.virtual_ratio`); the slacks of all tied constraints advance
    by that virtual step and the blocker is activated (`rules.virtual_step`). A row activated
    there is `DEP_BLOCKED`, so a dependent one is tried under the evidenced floor and, if still
    dependent, becomes `DEP_MEASURED` instead of being tied again;
  - constraints released at a face minimizer (one at a time, the largest violation; no
    proportioning) and rows that became dependent are tied on the next level, with slacks
    `LEVEL = 1e-6` times the smallest current one (`rules.join_virtual`; Wolfe's recursion, the
    `ε²` of the lexicographic rule);
  - rates below `NOISE_RATE·eps` times the largest `|dv|` are rounding noise of the direction:
    they neither block nor tie, in the virtual and the real ratio test and in the tie
    activation (`rules.rate_floor`; the values still follow the step, so nothing drifts);
  - the projected path is not taken.

  The mode ends with a real step of positive length (no tied constraint blocks) or at an
  optimal face. Every virtual step lowers the objective of the local problem (the linear
  term `gᵀz` over the cone of the tied constraints), so no working set repeats; the cycle
  detector stays as a safety net against rounding. Nothing is restored afterwards.
  Measured against the old rules (2026-12-16, same machine, CI protocol): Maros–Mészáros at
  1e-6 the same 60/62 solved, the geometric mean time −21 %, the total 29.2 → 14.6 s,
  restarts 10 → 2 (QFORPLAN, unsolved before too, and VALUES); QSCSD1 3.7 s → 0.36 s,
  QBORE3D 628 → 134 ms, QSCORPIO 1.7 → 0.61 s, CVXQP3_S 42 → 7 ms; at 1e-9 also 47/62 (QPCBOEI2
  in, QISRAEL out: both below their rounding floor, `tests/test_regression_set.py`). MPC and
  free-for-all within ±6 % (noise at 1 ms), the oscillating-masses closed loop unchanged.
  Cost: degenerate random QPs (`random_qp(60, 60, active_fraction=0.9)`) take 16–34 % more
  iterations and ~15 % more time: the old zero-length step activated all ties at once, the
  mode activates one per Newton solve. Entering at the second stall (`N_VIRTUAL = 2`) removes
  that cost but loses QGROW7 and QGROW15 at 1e-6; releasing blocks in the mode changes
  nothing. Next: a *virtual projected path* (the path of §4.3 with the virtual slacks as
  breakpoints), which would activate the tied constraints of one direction in one solve.
- **Vertex rule.** If every free direction is spanned by active rows
  (`NF == K`, null space of dimension 0), `φ` is set to 0. The residual of an empty
  null space is rounding noise, and a direction built from it at a vertex ended in
  `NUMERICAL_ERROR` before the rule.
- **Dependent rows in LP.** Long LP steps let rows that are in the span of the
  active ones (`DEPENDENT`) drift, because nothing in the ratio test sees them. Two
  defences: a tighter `τ_dep` (§7.5), and an exit check that accepts a row violation
  of at most `100·tol_primal` (`settings.ENGINE_ROW_VIOLATION`; the rounding error of `y` is
  additive). A failed check restarts the solve from the current point (at most twice) with a
  fresh factor (`driver.minimize_with_restart`) before `NUMERICAL_ERROR` is returned.
- **`DEPENDENT` rows stay active (M7).** A row in the span of the factor rows on the face is
  kept active (`ws = DEPENDENT`): every direction of the face leaves it at its bound. When the
  face grows (a variable freed, a row removed), `face.transition` re-tests the `DEPENDENT` rows
  and puts back into the factor, with the code of the bound they sit at, as many as the
  growth can make independent (one per change; `face.reset` re-tests all). Before M7 every
  release returned them to inactive, and the ratio test re-added them at length zero: on
  equality-heavy problems each release cost a rebuild and Phase I crawled (CVXQP1_S: 3200
  Phase I iterations, 912 rebuilds; now 53 and 3).
- **Replaced (2026-12-16): bound perturbation and Bland's rule (M7).** At a stall (20
  zero-length or progress-free steps) the bounds of the inactive constraints were moved
  outward by `100·tol_primal·max(1, |b|)·(1 + frac(0.618·(k + salt)))`, restored when optimal
  on them, at most 3 times per run, then Bland's rule (lowest-index release and blocker, one
  activation per step; for an LP `activate_tied` at the stall). Two ties survived it: constraints
  released inside the perturbed problem sat on their perturbed bounds again, and dependent
  active rows were never perturbed; on QBRANDY, QSCORPIO and CVXQP3_S the first attempt cycled
  under Bland's rule (a working set with dependent rows is not a basis) and the solve
  restarted.

### 6.5 `feasible_start` (Phase I, 3.6–3.8)

The thesis' four cases reduce to one formula plus one engine call:

```
x_c ← clip(x₀, lb, ub)                     # cases "no constraints" and "box only"
one pass over A: y ← A x_c and the activity bounds of each row (§6.7)
    row range missed  → INFEASIBLE (one-row Farkas certificate)
    forcing row       → row and its variables FIXED (reducing certificate)
r   ← clip(y, lbA, ubA) − y                # violation; only above tol·max(1, |b|) enters κ's column
if r = 0:  return x_c, ws(x_c)             # feasible (also the warm-start case)
A_ext[:, κ] ← r;  x ← (x_c, 1);  ws ← ws(x_c) ∪ {κ: UPPER}
run(H=None, f=e_κ, work)                    # LP (3.8), same workspace
c ← (lam_x[:n], lam_A)                      # Phase I multipliers: z + Aᵀy = 0 exactly
if κ* > tol_p:  return INFEASIBLE if certificate.farkas(c) else NUMERICAL_ERROR
A_ext[:, κ] ← 0;  ws[κ] ← FIXED (κ = 0)     # the working set seeds the second run
```

Phase I is one call of `engine.iterate` with the empty metric (`H` of shape `(0, 0)`), on `fk = e_κ`.
A violation of rounding size is left out of κ's column: otherwise a speck makes κ
the only thing the LP can move, and Phase I stalls at κ ≈ 1 on problems with forcing rows.
**The κ column is normalized (M7):** `r / ‖r‖∞`, with κ starting at `‖r‖∞`. A raw violation
of 1e4 next to unit entries made the Schur factor so ill-conditioned that its rank test,
whose floor grows with that conditioning, declared clearly independent rows dependent; those
then drifted by hundreds on long LP steps (QPCBOEI2, QSCAGR7).

The linear-system case (3.7) is dropped: it is an optimization of the same
result, and it would be a second code path. The review of 2026-12-07 found Phase I behind
most benchmark failures, but the causes were the dependent-row churn, the κ column and
scaling (M7), not the LP itself; the equality-first start stays a speed item (M8).

### 6.6 Proximal loop for semidefinite `H` (`prox.minimize_proximal`)

For `H ⪰ 0` the loop solves a sequence of strictly convex QPs

```
minimize ½ xᵀ(H + ρI)x + (f − ρ·x_k)ᵀx      (same constraints)
```

whose solutions converge to a solution of the original problem.

```
feasible start (once: the feasible set does not depend on f)
x_k ← x
loop:
    fk ← f − ρ·x_k                         # O(n), in place
    status ← engine.iterate(H, ρ, fk)          # warm: same factor, transition is a no-op
    if status ≠ OPTIMAL: return status
    Δ ← x − x_k
    if ρ‖Δ‖∞ ≤ tol_dual·max(1, ‖f‖∞, ‖g‖∞):  break          # = original dual residual
    if certificate.ray_ok(Δ/‖Δ‖∞):  return UNBOUNDED          # §6.7, every pass
    x_k ← x
multipliers ← those of the original problem (gradient H x + f)
```

- **One path for every QP.** With `ρ = 0` (a positive definite `H`, or an LP), `prox.minimize_proximal` is one
  call of `engine.iterate`, so `Result.outer_iterations == 1`.
- **Exact stopping test.** At the subproblem optimum,
  `Hx + f + lam_x + Aᵀlam_A = −ρ(x − x_k)`. So `ρ‖Δ‖` *is* the dual residual
  of the original problem. The face multipliers of the last pass are the original `lam_A`, and
  `lam_x` is recomputed from the gradient `Hx + f` at the end.
- **Synergy.** While `ρ` is unchanged, `H + ρI` is the same in every pass, so the face factor
  stays valid and each pass starts from the previous `x` and `ws`. Only `fk`
  changes. This is the `update(f=…)` warm start of MPC, applied inside one
  solve. The engine's gradient is the gradient of the shifted problem, `(H + ρI)x + fk`.
- **ρ** is `prox_rho·max|H|`. The default weights and their restarts are listed under
  *Direct solve and shrinking weight* below. The first weights (M8: `1e-6`, then `1e-4` on a
  restart; float32 `1e-3`, then `1e-2`) were chosen from `benchmarks/prox_rho.py` (1 500 float64 and 600 float32 random semidefinite QPs,
  rank 0 to n−1, with a planted optimal value; `benchmarks/results/prox_rho_20261207.json`):

  | `prox_rho` | failures / 1 500 (f64) | mean passes | max passes |
  |---|---|---|---|
  | 1e-8 | 315 (266 numerical errors) | 1.8 | 2 |
  | 1e-6 | 15 numerical errors | 1.9 | 4 |
  | 1e-5 | 2 numerical errors | 2.0 | 12 |
  | 3e-5 … 3e-4 | 0 | 2.3 … 3.4 | 29 … 258 |
  | 1e-3 | 2 (iteration limit) | 4.3 | 123 |
  | 1e-2 | 10 (iteration limit) | 9.8 | 507 |

  Below the plateau the conditioning `‖H‖/ρ` of the face factor breaks the row feasibility of
  the steps (`NUMERICAL_ERROR` at the exit check); above it, convergence takes more passes. In
  float32 the plateau starts at `1e-2` (0 failures; `3e-3` has 4, `1e-3` has 30). A single
  weight therefore had to be the plateau value, and M8 showed what that costs on real data.
- **Two-stage weight (M8).** The number of passes grows like `1/ρ`: a proximal pass contracts
  the error along an eigen-direction of reduced curvature `λ` by `ρ/(λ+ρ)`. On the rank-deficient
  MPC problems of the free-for-all test set (`QUADCMPC1/2/4`, n = 768/576/384, rank `P` = n/2.4)
  the plateau value `1e-4` needs 93 533 / 77 143 / 3 676 iterations (135 s / 65 s / 1.3 s);
  `1e-6` needs 1 071 / 862 / 95 (2.2 s / 1.0 s / 0.12 s); `1e-7` needs 280 / 191 / 82. On the
  random stress set the small weight alone fails 9 of 800 (numerical errors), and `1e-7` 44.
  The solver therefore starts small and, on a numerical error, restarts once from the last
  iterate with the plateau weight (`driver.minimize_with_restart` already restarted once; it now changes `ρ`
  on the way). Stress result: 0 failures in 1 500 (float64) and 600 (float32), mean passes
  1.9 and 1.85 (single weight: 2.8 and 2.4). The convexity and positive-definiteness tests
  of D12 use the larger weight, so the classification of `H` does not depend on the
  first attempt.
- **Direct solve and shrinking weight (2026-12-23).** A rescaled, strictly convex problem
  (MPC `WHLIPBAL`, n = 50) fell below the margin `ρ/100` and took 900–5 500 iterations
  instead of 3–6: along curvatures `λ ≪ ρ` the passes barely move, and the extrapolation
  covers only one direction at a time. Three changes, only with the default weights:
  1. direct solve whenever `H − δ·max|H|·I` factors (δ = 1e-11, float32 1e-5);
  2. a pass that leaves more than a tenth of the last residual `ρ‖Δ‖` divides `ρ` by ten
     (`prox._reweight`, a factor rebuild), down to `1e-4` of the first weight; a numerical
     error at a shrunk weight takes it back up. Not in float32, where it solved fewer problems;
  3. up to two restarts: a direct solve restarts at `1e-6`, then `1e-4`; a semidefinite one
     at `1e-4`, then `1e-2` (float32: `1e-3`, `1e-2`, then `1e-1`).

  On 143 test-set problems (n ≤ 700, `tol = 1e-6`), solved as given / rescaled by random
  `10^±3` diagonals: 142/123 before, 143/137 after, none lost; 3× fewer iterations on the
  rescaled ones. float32 (131 problems, n ≤ 400): 113/110 → 117/116.
  Tried and not adopted: starting 100× smaller (lost 4), Nesterov and Anderson acceleration
  of the passes (small gains: the active set keeps changing), and the augmented Lagrangian
  method alone (too sensitive to its penalty; as a source of starting points it is still open).
- **Unbounded detection.** A semidefinite QP can be unbounded. Then the passes
  drift along a ray and `Δ` becomes one. Instead of waiting for two equal `Δ`, every pass
  tests the normalized `Δ` with `certificate.ray_ok` (`HΔ ≈ 0`, `fᵀΔ < 0`, no move toward a
  finite bound; `O(n² + nm)`). The test is sound whenever it passes, so it cannot
  misreport a bounded problem, and it needs no extra buffer.
- **Budget.** All passes share `max_iter`, whose default is four times the one of a
  positive definite problem (`4·(5(n+m)+50)`), because a pass costs two or three iterations
  even when nothing changes. `Result.outer_iterations` counts the passes.
- **Degeneracy.** A semidefinite QP behaves like an LP on faces where `H` is small, and its
  Newton steps cycle at degenerate vertices as an LP's do. The virtual perturbation of §6.4
  handles every QP and LP alike, from the first stalled step (until 2026-12-16 Bland's rule
  applied after 20 stalled passes, only for `ρ > 0` and LPs).
- **Tolerance on convexity.** The setup test accepts eigenvalues of `H` down
  to `−ρ`. Within this band the problem is treated as semidefinite, and the
  documentation says so.
- **Known limit.** Where the reduced Hessian of a face has an eigenvalue `λ ≪ ρ`, the passes
  contract with rate `ρ/(ρ+λ)` and need many of them (the 89-pass and 164-pass cases of the
  stress set; the latter hits the budget). Acceleration of the fixed-face passes is an M8 item.

### 6.7 Certificates and cheap facial reduction (`certificate.py`)

**One object, three uses.** A multiplier-type vector `c = (z, y)` in the
unified index (`z` on variables, `y` on rows, signs as in D5: `≥ 0` at an
upper bound, `≤ 0` at a lower one) is judged by two numbers, computed in one
pass over `A`:

```
residual  ‖z + Aᵀy‖∞
support   σ(c) = Σᵢ (ubᵢ zᵢ⁺ − lbᵢ zᵢ⁻) + Σⱼ (ubAⱼ yⱼ⁺ − lbAⱼ yⱼ⁻)   (+∞ if weight sits on an infinite side)
```

For every feasible `x`, `zᵀx + yᵀAx ≤ σ(c)`, and the left side is
`(z + Aᵀy)ᵀx = 0` when the residual vanishes. Hence:

| Check | Condition (residual ≈ 0 in every case) | Meaning |
|---|---|---|
| `farkas(c)` | `σ(c) < 0` | no feasible `x`: certifies `INFEASIBLE` |
| `reducing(c)` | `σ(c) = 0`, `c ≠ 0` | every constraint in `supp(c)` is tight at every feasible point: an implicit equality (one step of facial reduction) |
| `ray(d)` | `‖Hd‖ ≈ 0`, `fᵀd < 0`, and `dᵢ < 0` only where `lbᵢ = −∞`, `dᵢ > 0` only where `ubᵢ = +∞`, likewise for `(Ad)ⱼ` | `x + t·d` stays feasible and the objective falls without bound: certifies `UNBOUNDED` |

Tolerances are relative: the residual against `tol_primal·max(1, ‖A‖∞‖c‖∞)`,
`σ` against `tol_primal` times the sum of the magnitudes of its terms, and
`‖Hd‖`, `fᵀd` against `tol_dual·s·‖d‖∞`. A ray is stored as `(d, Ad)` in the
same index, so `cert` holds every kind.

**Sources: work already done, never an extra LP.**

| Source | Certificate | Extra cost |
|---|---|---|
| Activity bounds `Lⱼ = Σᵢ min(aⱼᵢlbᵢ, aⱼᵢubᵢ)`, `Uⱼ` likewise, in the start pass that computes `y = Ax` | `Uⱼ < lbAⱼ`: Farkas with `y = −eⱼ`, `z = aⱼ`. `Uⱼ = lbAⱼ`: reducing, a *forcing row*: the row and every variable in it (at the bound that attains `Uⱼ`) are implicit equalities. Mirror cases with `Lⱼ` and `ubAⱼ` | two scalars per row in an existing loop |
| Phase I ending with `κ* > tol_primal` | its multipliers `(lam_x[:n], lam_A)`: the κ column of the stationarity carries the objective, so `z + Aᵀy = 0` exactly and `σ = −κ* − z_κ⁺ < 0` by LP duality. A multiplier that violates its sign is first repaired (`certificate.repair`) | one check |
| LP step without a breakpoint (M4) | `(d, Ad)` from the face solve | one check |
| Proximal drift (M5) | normalized `Δ` | one check per pass |

**Correction (M4).** The first version of this section also took a reducing
certificate from the Phase I multipliers when `κ* = 0`. They do not give one: with
`κ* = 0` the multipliers belong to the Phase I LP, whose last working set says
nothing about which constraints of the original problem are tight at *every*
feasible point. The code was removed. Reducing certificates come from forcing
rows only.

**Using a reducing certificate.**

- The constraints in `supp(c)` become `FIXED` in `ws` before the engine runs,
  exactly like explicit equalities. The engine and the face get no new code
  path. A forcing row whose variables are all fixed is then `DEPENDENT` (its
  restriction to `F` is zero), so it costs nothing.
- Certificates add up: `σ` is sublinear, and `σ ≥ 0` whenever the problem is
  feasible, so the sum of reducing certificates is again one. All of them
  accumulate in the single `cert` buffer.
- **Multiplier repair** (O(n+m), after the run). An implicit equality's
  multiplier may come out with the "wrong" sign. Adding `t·c` changes neither
  stationarity (`z + Aᵀy = 0`) nor complementarity (`supp(c)` is tight), and
  `c` has the right signs on its support. So the smallest `t ≥ 0` that fixes
  every sign on `supp(c)` gives multipliers that pass the KKT oracle of the
  *original* problem.
- Only checked certificates are used. A missed implicit equality leaves the
  M3 behaviour; a wrong one cannot get past the check.

**Certified statuses.** `INFEASIBLE` (apart from `lb > ub`, `lbA > ubA`) and
`UNBOUNDED` are returned only when their certificate passes. Otherwise the
status is `NUMERICAL_ERROR`, and the message names the failed check.
`Result.certificate` (length `n + m`) holds the Farkas vector, the ray
`(d, Ad)`, or for `OPTIMAL` the accumulated reducing certificate (zero if
none). `nppro.certificate_residuals(problem, result)` recomputes the check in
float64 for users and tests. The checker accepts an `INFEASIBLE` result only with a valid Farkas vector
(or with inverted bounds, which are their own proof); an empty or zero certificate is not a proof.

**Scope.** This is facial reduction from by-products only. Full facial
reduction (auxiliary LPs repeated until the minimal face) is not planned; M8
checks on Maros–Mészáros whether any remaining failure is caused by an
implicit equality the cheap tests miss. Parallel rows with coinciding bounds,
another common source, are presolve's job (M6).

## 7. Implementation details

### 7.1 Compiled core, Python shell (D13)

*Translation readiness (master plan R9).* Everything below holds, and in addition `_core` is written so that a
C++ port is a mechanical translation (§11.2): explicit loops with a fixed summation order,
typed scalars and integers, no allocation, no numba-only features in the solve path.

`_core` contains only `@njit(cache=True)` functions over arrays; no jitclass
and no Python objects inside. `engine.iterate` is one compiled call per `solve()`,
so the loop has no interpreter overhead. State travels as `NamedTuple`s of
arrays, which numba accepts and plain Python treats as ordinary tuples. With
`NUMBA_DISABLE_JIT=1` the same code runs as Python, which makes debugging and
line coverage possible. Python classes (`Workspace`, `Solver`) own the arrays,
validate data and translate results.

*Cache freshness.* numba's `cache=True` keys a cached function on its own source
file only, so after an edit of a callee in another module a caller would run stale
machine code. `_jit._drop_stale_cache` keeps a SHA-256 digest of all `_core` sources
next to the cache and empties the cache at import when it differs (M8 review: stale
code silently produced the results of the previous version during development).

*The cost of a call (measured 2026-12-16).* A compiled call that LLVM does not inline passes
every array of its arguments with a reference count each, about 10 ns per array: the 50 arrays
of the workspace make such a call cost about 0.5 µs (3 arrays: 60 ns; numba's reference-count
pruning is already at its strongest setting and cannot remove them). The engine makes 6–8 of
these per iteration (`face.transition`, `newton_direction`, `noise_level`, the release, the
step), about 4 µs: visible on problems that solve in 0.2 ms, negligible from n ≈ 100. The
rules that follow from it:

- **Small per-iteration functions stay small, with one call site.** LLVM inlines them on its
  own (`reduced_gradient`, the residuals, `set_code`), but a second call site or a larger body
  makes it keep the call: routing `reduced_gradient` through a data kernel, or calling it from
  two branches, cost 2–4 % on the MPC test set.
- **`jit_inline` (numba IR inlining) is for functions that exist for structure**, called once
  (`engine._step`, `rules._snap_active`). It is not a free substitute for LLVM's inlining:
  inlining the residual stage of `iterate` that way cost 5–8 % on small problems, and forcing
  it on the residual functions made it worse.
- **Inner loops call helpers with arrays, never the workspace**, and skip a call that has no
  work (`path.py`: a row event cost 0.6 µs per row with the workspace, 0.1 µs with arrays; the
  row scan of a box QP is not called at all).
- **No new workspace fields for scratch**: every field costs each allocation (about 3.5 µs to
  carve) and each call from Python (its unboxing). The path's buffers are the uncarved tails
  of `fbuf` and `ibuf`.

*Long functions are split along their stages* (2026-12-16), by these rules: the numeric stages
take arrays (`face._add_rows`: `_block_y`, `_block_s`, `_block_schur`, `_block_pivot`,
`_block_write`; `face.newton_direction`: `_forward`, `_project`, `_backward`), a stage called
once per path or iteration may take the workspace when it does `O(n²)` work or more
(`path._explicit`), and the working-set bookkeeping stays in the driver. Each split was checked
bitwise (golden corpus, test-set iterations, the node logs of the branch-and-bound) and timed
against its parent (neutral within ±2 %). `engine.iterate` keeps its residual and exit stages
inline: extracting the residual stage cost 5–8 %.

A change on the hot path is measured against its parent with the in-process timing of the
test sets (minimum of repeated setup + solve, both measured in one session: runs an hour apart
drift by 1–2 %).

*Division by zero.* Compiled code keeps numba's default `error_model="python"`: a
division by zero raises `ZeroDivisionError`, in compiled code and with the JIT off
alike, instead of a silent `inf`/`nan` (`"numpy"` measured no faster). Divisions are
safe by invariants, not by local guards; §11.3 lists them.

### 7.2 State

```python
class Workspace(NamedTuple):       # Workspace.allocate(n, m, dtype); n' = n+1, p = min(m, n')
    f, lb, ub: (n',)               # κ slot: lb = 0, ub = 1 in Phase I
    lbA, ubA: (m,)
    A: (m, n')                     # reduced A plus the κ column
    x, g, d, hd, w, tmp: (n',)     y, dy, r: (m,)
    xk, fk: (n',)                  # proximal centre, shifted objective
    W: (n', n'+p)                  # U = W[:nF, :nF],  X = W[:nF, n':n'+K]
    RS: (p, p)                     lam, t, u, v: (p,)
    perm: int32 (n',)              # factor position → variable
    pos:  int32 (n',)              # variable → factor position, −1 if not free
    rows: int32 (p,)               # X column → affine row
    rpos: int32 (m,)               # affine row → X column, −1 if not in the factor
    ws: int8 (n'+m)
    cnt: int64 (N_COUNTERS,)       # NF, K, ITER and the other counters of workspace.py
    lam_x: (n,)                    lam_A: (m,)
```

`d, hd, w, tmp, lam, t, u, v` are indexed by factor position, not by variable.
`H` (n × n, read-only, or a 0 × 0 array in the LP metric) is passed as a
separate argument. `X` starts at the fixed column `n'`, so growing `R` never
collides with it. `nF = cnt[NF]` and `K = cnt[K]` are the active sizes. All
other quantities are slices of these arrays, so no step allocates.

### 7.3 Kernels (§4.4) – signatures

All arrays are views, all sizes are passed in, and nothing is allocated.

| Kernel | Effect |
|---|---|
| `trsv_unit(M, n, b)` | `b ← U⁻¹ b` (dot form, along rows; unit diagonal, `D` not read) |
| `trsv_unit_t(M, n, b)` | `b ← U⁻ᵀ b` (axpy form: after `b_i` is final, subtract `M[i, i+1:]·b_i` from the rest, so it also streams along rows) |
| `ldl_solve(M, n, b)` | `b ← (UᵀDU)⁻¹ b` |
| `gemv_xt(W, nF, K, w, out)` / `gemv_x(W, nF, K, lam, out)` | `out = Xᵀw` / `out = Xλ` |
| `ldl_inplace(H, perm, nF, ρ, W) → int` | `U, D ← H[F,F] + ρI = UᵀDU`; returns `0` or the failing pivot + 1 |
| `dyadic_delete(M, p, n, X, xc0, xc1) → g` | delete column `p` of `M[:n,:n]` in **all** rows and restore the form by dyadic rotations, rotating `X[:, xc0:xc1]` along; returns the weight of the dropped row |
| `ldl_update(RS, K, v, g)` | rank-one update `+ g vvᵀ` (destroys `v`) |
| `ldl_downdate(RS, K, x, g, q, σ, tol²) → int` | rank-one downdate `− g xxᵀ`; returns `1` and leaves `RS` unchanged if `1 − g xᵀS⁻¹x ≤ tol²` |

### 7.4 Face operations – contracts

Functions in `face.py`. `H` is passed first (a `0 × 0` array selects the identity
metric), then `A`, then the workspace `w`. Return codes: `OK = 0`,
`DEPENDENT = 1`, `BREAKDOWN = 2`, `INVALID = 3` (the request does not match the
factor state, or κ is free with the `H` metric). A `BREAKDOWN` makes the engine
call `reset`; if `reset` fails as well (the `UᵀDU` of `H[F,F] + ρI` breaks, which can
only happen through rounding), the run ends with `NUMERICAL_ERROR`.

The four update operations change the factor only. The working set `ws` is the
single source of truth for the wanted face: only `reset` and `transition` read
it, and they write `DEPENDENT` into it. The engine updates `ws` itself.

| Function | Reads | Writes |
|---|---|---|
| `reset(H, A, w, ρ, τ) → code` | `ws` | `W`, `RS`, `perm`, `pos`, `rows`, `rpos`, `cnt`; `DEPENDENT` marks in `ws` |
| `newton_direction(H, A, w)` | `g` (by variable), `W`, `RS` | `d`, `hd`, `lam` (by factor position) |
| `fix_var(H, w, i, τ) → code` | `pos[i]` | `W`, `RS`, `perm`, `pos`, `cnt`; `BREAKDOWN` if rows became dependent |
| `free_var(H, A, w, i, ρ) → code` | `H[F,i]`, `A[rows,i]` | same, appended at position `nF`; `BREAKDOWN` on a non-positive pivot (factor unchanged) |
| row insertion (`_add_rows`, inside `transition`) | `A[j,F]` | `W` (new X column), `RS`, `rows`, `rpos`, `cnt`; `DEPENDENT` leaves them unchanged |
| `remove_rows(w) → count` | `ws` of the factor rows | `W`, `RS`, `rows`, `rpos`, `cnt`; `y` of each released row recomputed |
| `transition(H, A, w, ρ, τ) → code` | `ws` and the factor's own face | the factor for the face in `ws` |

Functions that read `H` also take the scalar `ρ` and use `H + ρI`: it
adds `ρ` to the diagonal in `ldl_inplace` and to `H_ii` in `free_var`, so no
shifted copy of `H` exists. `H.shape[0] == 0` selects the identity metric: `R ≡ I` is not stored and
the `R`-related steps are skipped. This is the only metric switch.

`transition` counts the changes `c` between the factor's face and `ws`. It
applies them one by one when `c ≤ max(1, (nF + K)/4)`, and calls `reset`
otherwise (the initial rule, tuned in M8). Changes are applied in the order rows out, variables fixed,
variables freed, rows in, so dependency is judged on the final face. Every
change is a single call to the matching operation above, and `newton_direction` is never
re-run inside it.

**Reference oracle.** `ReferenceFace(H, A, ρ, τ)` offers the same operations on dense
numpy arrays: it stores only the face and solves the KKT system from scratch on every `newton_direction`.
The tests drive both with one random operation sequence and compare what the
engine can observe, namely `d`, `hd`, `lam` and the return codes, not the
internal storage. Dependence decisions that fall in a gray zone (too large to
be rounding noise, too small to be clearly independent) are flagged by the
oracle, and the tests discard those cases: either answer is acceptable there.

### 7.5 Engine details

- **Numerical constants** (initial values, tuned in M8):

  | Constant | float64 | float32 | Use |
  |---|---|---|---|
  | `tol_primal`, `tol_dual` | 1e-9 | 1e-4 | feasibility, optimality (scaled by `s`, §6.1) |
  | `τ_dep` | 1e-6 | 3e-3 | dependence test (see below); the M3 values 1e-4 / 3e-2 let LP rows drift (§6.4) |
  | `τ_tie` | `16·eps·max(1, ‖x‖∞)` | same | ties between blocking constraints |
  | `N_VIRTUAL` | 1 | 1 | steps without progress before the virtual perturbation (§6.4) |
  | `LEVEL` | 1e-6 | 1e-6 | slacks of a tie inside the virtual problem, relative to the smallest (§6.4) |
  | `NOISE_RATE` | 1024 | 1024 | rates within `NOISE_RATE·eps·max|dv|` are noise under the virtual perturbation |
  | `refactor_every` | 100 | 100 | updates between refactorizations (§4.5) |

- **Dependence test.** A row is dependent if `ρ² ≤ θ²·zᵀz` (`add_row`), or if
  `1 − ‖R_S⁻ᵀx‖² ≤ θ²` (`fix_var`), with `θ² = max(τ_dep², 16·eps·κ²)` and
  `κ = max R_S,ii / min R_S,ii`. The Schur complement squares the
  conditioning of the active rows, and a rank-one downdate loses digits when
  `R_S` shrinks. A fixed `τ_dep` alone let rounding noise pass for independence
  (found by the state-machine test), so the threshold grows with the estimated
  conditioning. A missed dependency is caught later by the final KKT check and
  the refactorization (§4.5), where `reset` re-tests rows on fresh numbers.
- **Active set from a point:** `x_i ≤ lb_i + tol_primal·max(1, |lb_i|)` gives
  `LOWER`, the same for `UPPER`, and `lb = ub` gives `FIXED`. Affine rows use
  the same rule with `y_j`.
- **Ratio test (as built in M3):** rows whose `|dy|` is below the rounding of the
  product (`16·eps` times the size of its terms) do not move and are skipped. (Until 2026-12-25 below
  `face.noise_level`, which hid real motion on ill-conditioned faces; it now serves
  `face.prove` only.) That level is
  `16·eps·max(1, κ_R², κ_S²)` with `κ_R`, `κ_S` the diagonal ratios of `R` and
  `R_S` (measured noise of `A_j d` on active rows: median 1e-2 of it, 99.9 % of
  rows below it for cond ≤ 1e8). One two-pass Harris test over variables and rows (since
  M9; before, the box had its own exact test): pass 1 finds the largest step that stays
  within the bounds relaxed by `tol_primal` (rows) or 0 (variables), and pass 2 picks the
  candidate with the largest `|dv_k|` below it. Both passes compute breakpoints with the
  same function (`rules._breakpoint`): in float32 an expression that differs only by a
  float64 constant rounds differently, and pass 2 could then find no candidate. The step is
  clamped to `≥ 0`.
- **Gradient:** `g` is updated incrementally (§6.3) and recomputed as `Hx + f`
  after every `reset` and before the final KKT check, so factor drift and
  gradient drift are handled by the same refresh.
- **Output multipliers** are computed once at exit into `lam_x`, `lam_A`
  (§6.2). Inside the loop only the factor-row `lam` exists.
- **Counters** (`cnt`) feed `Result.iterations`, `.updates` and
  `.refactorizations` with no extra bookkeeping.

### 7.6 `Solver` lifecycle

| Call | What happens | Allocates |
|---|---|---|
| `Solver(problem or presolved, options)` | validate; scaling `D, E, c` (§7.9); allocate `Workspace`; scaled copies `H̃ = c·DHD` (always a copy, so the caller's array may change), `f̃`, `Ã → A_ext[:, :n]`, scaled bounds; two Cholesky attempts on `H̃` as the convexity check that sets `ρ` (D12), using `W` as scratch | yes, once |
| `update(f=, lb=, ub=, lbA=, ubA=, d=)` | shape and finiteness check, copy into the owned buffers and scale (through the presolve data map, if any; `d` for least squares); keeps `x`, `ws` and the factor | no arrays (numpy temporaries of the inputs) |
| `add_rows(C, d, forget=)`, `remove_rows(C, d)` | rows rotated into or out of the row factor (`_core/rows.py`), new metric and proximal weights; keeps `x` and `ws`, the face factor is rebuilt | the metric |
| `solve(x0=None)` | `x0 / D` (default: the previous `x`); `driver.minimize_with_restart`; for `OPTIMAL` the residuals in the units of the problem (`measure.residuals`) and, if they miss the tolerances, refinement re-solves (§7.9); unscale `x`, multipliers, certificate | no |
| `memory_footprint` | `Solver.estimate_footprint(n, m, dtype, qp=, m_reduced=)`: workspace, `H̃`, `D`, `E`, output buffers, presolve state | no |

### 7.7 Failure handling

Invalid input raises `ValueError` (non-finite data, wrong shapes, `H` not
convex: an eigenvalue below `−ρ`, with `ρ` the larger default weight or `prox_rho`, times `max|H|`). Everything numerical returns a `Status`.

| Situation | Result |
|---|---|
| Inverted bounds (`lb > ub` or `lbA > ubA`) | `INFEASIBLE`, found in the O(n+m) start |
| A row's activity range misses its bounds | `INFEASIBLE`, one-row Farkas certificate from the start pass (§6.7) |
| Phase I ends with `κ* > tol_primal` | `INFEASIBLE` if its multipliers pass `farkas` (§6.7) |
| LP step is infinite | `UNBOUNDED` if `(d, Ad)` passes `ray` (a QP step is capped at 1, so a QP never reaches this) |
| Semidefinite QP drifts along a ray | `UNBOUNDED` if the normalized `Δ` passes `ray_ok` (§6.6) |
| A certificate fails its check | `NUMERICAL_ERROR`; the message names the check |
| `NUMERICAL_ERROR` after a long LP (a `DEPENDENT` row drifted: the exit check of §6.4 fails) | a restart from the current point with a fresh factor and a larger proximal weight (at most two), then `NUMERICAL_ERROR`. The counters in `Result` are those of the last pass |
| `max_iter` reached | `MAX_ITER`, with the last iterate. Steps keep feasibility up to rounding, which very long steps on an ill-conditioned face can lift above the tolerance: the engine keeps the last point verified feasible (every 16 iterations, one product with `A`), and a stopped run goes back on the segment to it, without a Newton solve (`rules.pull_back`). A limit in Phase I has no feasible point to return; the message says so |
| `time_limit` reached | `TIME_LIMIT`, with the last iterate (the clock is read every 16 iterations) |
| The tolerance is below the rounding floor of the problem | `OPTIMAL` at the floor (§6.3, progress invariant); `Result` reports the true residuals |
| Downdate breakdown | `reset` once, then continue |
| `reset` fails, or a stalled iteration with `β = 0` | `NUMERICAL_ERROR` with the last feasible iterate |

### 7.8 Delivery workflow

- One branch and one pull request per milestone (`mN-<name>`). The PR
  description copies the milestone's *Done when* list. CI runs ruff, ruff
  format, mypy `--strict` and both pytest runs (§9). A PR that changes `src/` or
  the dependencies also runs the test sets against `benchmarks/results/baseline.json`
  (`.github/workflows/benchmarks.yml`, about 25 minutes): a problem of the baseline that is no
  longer solved fails it. Once a week the same workflow runs every benchmark on `main`, ratchets
  the baseline and commits the tables and figures; a merge runs none.
- Conventional commit messages. `CHANGELOG.md` is updated in every PR.
- The *Package layout* block of `docs/development.md` is generated from the first lines of the module
  docstrings (`python tools/package_layout.py --update`); `tests/test_docs.py` fails when it is
  stale, and when the README or `docs/` name a repository path that does not exist.
- Tags: `v0.1.0` after M4 (QP and LP behind the public API), `v0.2.0` after M6
  (semidefinite QP and separate presolve), `v1.0.0` after M8 (benchmarked and robust).
- Releases: the version lives in `src/nppro/__init__.py` (hatch reads it). Publishing a GitHub
  release runs `.github/workflows/workflow.yml`, which builds and uploads to PyPI through trusted
  publishing (configure the publisher on PyPI once; no token is stored). CI builds the wheel and
  installs it in a clean environment on every push.

### 7.9 Scaling, tolerances and the residuals of the problem (M7)

- **Scaling** (`_core/scaling.py`, `Options.scaling=True`): Ruiz equilibration of the KKT
  matrix `[H Aᵀ; A 0]` (at most 15 iterations, until every row and column norm is within 10 %
  of one) gives `D` (variables) and `E` (rows); `c` scales the cost to unit size. All three are
  powers of two, so scaling and unscaling are exact. The solver works on `x̃ = x/D` with
  `H̃ = c·DHD`, `f̃ = c·Df`, `Ã = EAD`, `lb̃ = lb/D`, `lbÃ = E·lbA`; it returns `x = D x̃`,
  `lam_x = λ̃_x/(cD)`, `lam_A = E λ̃_A/c`, rays `(D d̃, Ãd̃/E)` and dual certificates like the
  multipliers. The convexity band (`−ρ`) refers to `H̃`. Scaling fixed QISRAEL, QSHARE2B and,
  with the κ normalization of §6.5, QPCBOEI2 and QSCAGR7; it also cut QUADCMPC4 from 95
  iterations in 17 proximal passes to 18 in 5.
- **Tolerances.** `tol_primal` is relative to `max(1, |bound|)`; the solver's internal
  decisions never use more than the dtype default (a looser user value only loosens the final
  checks). `tol_dual` is absolute and `tol_rel` (default: `tol_dual`) relative: a dual quantity
  passes at `tol_dual + tol_rel·scale`. `tol_rel=0` gives the absolute measures of benchmarks.
  The engine's absolute threshold is `tol_dual · min(1, c·min D)`, since a scaled
  stationarity residual `r̃_i` is `r̃_i/(c D_i)` in the units of the problem.
- **Residuals of the problem** (`_core/measure.py`): primal violation, `‖Hx + f + lam_x +
  Aᵀlam_A‖∞` and the duality gap `|xᵀHx + fᵀx + Σ bound·multiplier|`, computed from the
  workspace without allocating, reported by `Result.primal_residual`, `dual_residual`,
  `duality_gap`; the KKT oracle (`kkt_residuals`) also reports the gap.
- **Refinement** (`refinement.minimize_refined`): an `OPTIMAL` result whose residuals miss the tolerances is
  re-solved from its point and working set with the dual tolerances divided by four times the
  miss (at least ten), at most twice, only while each attempt halves the miss, with the full
  iteration budget (a cycling one is stopped by the cycle detection); a refinement that does
  not end optimal is undone by one more solve with the original tolerances. The counters of
  `Result` add up all solves.

## 8. Implementation milestones

Milestones M0–M10 are delivery steps. The algorithm's own Phase I (feasible
start) and Phase II (optimization) are different things and keep their names.
Dependencies: `M0 → M1 → M2 → M3 → M4 → M5 → M6`, then `M6 → M7 → M8 → M9`: reliability
on the benchmark test sets before speed, both before the release. M10 is optional.
Since 2026-12-16 M13 (finish the convex solver) comes before the mixed-integer work of the
master plan (E1 go/pivot, E2).

### M0 – Foundations ✅ (`17a0a67`)

`Problem`, `Options`, `Result`/`Status`, KKT oracle, planted QP/LP
generators, 41 tests, CI.

### M1 – Workspace, kernels, face factor ✅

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

### M2 – Box-QP engine and first public API ✅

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

### M3 – Affine constraints ✅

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

### M4 – LP mode, Phase I, `Solver` ✅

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

### M5 – Semidefinite QP (proximal loop) ✅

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

### M6 – Presolve as a separate step (Sec. 3.1) ✅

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

### Review and benchmark status (2026-12-07)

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

### M7 – Reliability: solve the test sets ✅ (except the items marked open)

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

### M8 – Speed as the benchmark measures it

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

### M9 – Release and external benchmarks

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

### M10 – Optional extensions

- Packed triangular storage for `R` and `R_S` (§11.4: about 20 % of the footprint).
- A C++ core behind a C ABI (§11.2; master plan E6, after the prototype is frozen at E5),
  for embedded use, no JIT warm-up and a cheaper call boundary; not for speed. Packed
  storage (first item) is implemented there, in the C++ workspace, not in numba.
- The speed-profile QP (2.16) with `c_f` bisection as an example.
- (Replaced by M11: sparse KKT with MINRES (3.18)–(3.19), an iterative and therefore
  inexact solve.)

### M11 – Sparse problems (§12)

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

### M12 – Algorithm flow on small random problems, and profiling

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

### M13 – Finish the convex solver (owner, 2026-12-16)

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

### M14 – More from the exact line search (owner, 2026-12-23)

1. ✅ **Block changes with many rows**: the working set is predicted by passes of the method of
   multipliers, minimized by the method's own projected search (`_core/predict.py`,
   [`docs/decisions/M14-block-changes.md`](docs/decisions/M14-block-changes.md)).
2. ✅ **Exact (L1) penalties** of rows and variables, `wx` and `wA` (`_core/penalty.py`,
   [`docs/decisions/M14-penalties.md`](docs/decisions/M14-penalties.md)).
3. ✅ **Derivatives of the solution** from the final face factor (`_core/sensitivity.py`,
   `Solver.gradient`, `Solver.derivative`).
4. ✅ **New matrices**: low-rank changes of `H` in the face factor (`face.change_metric`,
   `Solver.update_hessian`), and whole new `H` and `A` with a warm start (`Solver.update`).

## 9. Testing and benchmarking

- **Oracle:** every `OPTIMAL` result passes `kkt_residuals`. QP solutions must
  also match the planted `x*`. Every `INFEASIBLE` and `UNBOUNDED` result
  passes `certificate_residuals` (from M4).
- **Factor equivalence:** the face operations vs `ReferenceFace` after every
  operation (Hypothesis state machine).
- **Static memory:** the number of runtime allocations inside a compiled
  driver loop is the same for 1, 10 and 50 repetitions (crossing from Python
  costs a fixed number of small argument headers per call), and the
  `tracemalloc` peak of the Python side is below 64 KB and does not grow with
  n (n = 20 vs 200). The engine tests repeat this for `solve()` from M2 on.
- **Property tests:** sizes, conditioning, degeneracy, equality share,
  infinite-bound share, dtype.
- **Two CI runs:** compiled (behaviour, allocation, speed) and
  `NUMBA_DISABLE_JIT=1` (line coverage, since coverage cannot see inside
  compiled code).
- **Regression set** of real problems in `tests/data/benchmarks/` (M7): the small failing
  and borderline problems of the qpbenchmark test sets, checked with the benchmark's absolute
  residuals and duality gap.
- **Benchmarks:** JSON with time, iterations, updates, refactorizations and
  residual, per phase; `benchmarks/testsets.py` for the qpbenchmark test sets (solved counts at
  1e-6 and 1e-9, process isolation, time limit), as a CI job that fails on a lost problem (§7.8).

## 10. Errata and ambiguities of the reference (thesis numbering)

The differences from the paper draft (rev. 3, 2023), in its numbering, are collected in
[`docs/paper-differences.md`](docs/paper-differences.md): what is missing here, what is fixed
and what is extended.

| # | Location | Issue | Resolution |
|---|---|---|---|
| E1 | (3.26) | Minus sign missing in the exact step | `γ = −dᵀg/dᵀHd`. Only the optional Euclidean variant needs it; Newton steps have `γ = 1` |
| E2 | Alg. 5 line 6 | Condition `0 = d·g` is inverted | Unified loop (§6.3): a release happens only through the proportioning test |
| E3 | Alg. 5 line 9 | `Z_xᵀAᵀλ = −Z_xᵀg` is overdetermined | `λ` comes from the face solve, exact and constant on the face (§4.3) |
| E4 | (3.32), (3.35b) | `φ_y ≡ 0` | Both tests use `‖φ‖` (§6.2) |
| E5 | Alg. 2 vs Alg. 3 | **R̄₀ denotes two different factors**, which clash between the inner and outer loop | A single face factor with H-metric projection (§4) |
| E6 | (3.31) | The `Hd` update is valid only for box-only steps | `(Hd)_F = −g_F − Āᵀλ` comes out of `solve` |
| E7 | Phase II with H = 0 | Not specified | Same `engine.iterate`; the identity metric implies step cap ∞ and single release; degeneracy is handled by the virtual perturbation (§6.4) |
| E8 | Phase II | Dependent active rows are not discussed | `DEPENDENT` state, detected in `add_row` and at downdate breakdown |
| E9 | (3.36) | Releasing everything can cycle | Virtual perturbation and cycle detection (§6.4) |
| E10 | Sec. 3.1 | Postsolve for implied bounds and fixed-variable elimination conflicts with static memory | Detection only; fixed variables stay in `ws` as `FIXED` |
| E11 | Sec. 3.2 (row downdate) | Deleting a column of `R` shifts the entries of *all* rows, not only those below it | `dyadic_delete` (§7.3) |
| E12 | Sec. 3.2 | No numerical test for dependent rows | Conditioning-aware threshold (§7.5) |
| E13 | (3.35), Alg. 5 | The proportioning rule cycles at degenerate points: after a multi-release the Newton direction can push a just-released variable outward; it is blocked at α = 0, re-fixed, and the Γ-test releases it again (25 of 300 random cases hit `MAX_ITER`) | `last_zero` guard: no Γ-release directly after a zero-length blocked step; the stall counter then falls back to single release |

## 11. Engineering review (2026-12-08)

### 11.1 Findings

Fixed in `0c175c2` and after:

- *Stale compiled code* (critical for development, invisible to users of a release):
  numba's cache keys a function on its own file, so an edit of a callee left callers
  on old machine code; during M8 this silently reproduced results of the previous
  version. `_jit._drop_stale_cache` now empties the cache when any `_core` source changes.
- *Memory not accounted:* the solver kept a reference to the caller's `H` (unused since
  the objective comes from `g`), pinning n² bytes that `memory_footprint` did not report,
  and a copy of `f`. Both removed; a test checks that no caller array is referenced.
- *Inexact scaling when a limit binds:* `COST_LIMITS` were `(1e-6, 1e6)`, and `_pow2`
  clips to the limit, so a cost scale beyond 10⁶ (ICULS1, ‖H‖ = 3e14 before Ruiz moves
  it to `c`) gave `c = 1e-6`, not a power of two: every scaled entry of `f` and `H` was
  rounded, against the design (§7.9). Now `(2⁻²⁰, 2²⁰)`; a test checks that every limit
  is a power of two.
- *Cycling at a degenerate point:* §M8 results, cause (1).
- *Duplication:* six hand-written matrix–vector loops (gradient, row activity,
  multipliers, two residuals, ray activity) are now `kernels.gemv` / `gemv_t_add`;
  `gemv_x` reuses `gemv`; the transposed products run row-wise instead of striding down
  the columns of a row-major array; the dependency threshold is one function used by
  both row-insertion paths.
- *Vectorization:* §M8 results.

Open, in order of importance:

1. *Rows declared dependent are not watched* (reliability; M8 *Dependent rows*). The
   failure ends as `NUMERICAL_ERROR` and a retry, never as a wrong `OPTIMAL`: the exit
   check recomputes `A x` exactly.
2. *`OPTIMAL` at the rounding floor:* when the requested tolerance is below what the
   data resolve (ICULS1: ‖H‖ = 3e14, dual residual 8e-3), the status is `OPTIMAL` and only
   `Result.dual_residual` shows the miss. A separate status (`SUBOPTIMAL`) or a
   flag would make it explicit; a decision for the API (M9).
3. *Remaining products outside the data-access layer:* `rules.directions` (over the free
   set), `face.restore`, `certificate.ray_ok` and the Farkas residual need the sum of
   absolute terms as well (rounding bounds). One more kernel, `gemv_abs`, covers them;
   needed for §12 anyway.
4. *Two row-insertion paths:* `_add_row` (single rows in `transition`) and `_add_rows`
   (blocks: rebuild, retest) compute the same quantities; a test should assert that they
   agree on random faces (today only the regression set covers it).
5. *Allocation at construction:* `scaling._compute` allocates two scratch vectors in
   compiled code (construction time, not the solve; the workspace does not exist yet).

### 11.2 C++ core

*Status (2026-12-12).* The production core is C++, written after the Python prototype is
confirmed. The delivery strategy, phases and gates are in `MASTER_PLAN.md` (§1.1, §7.4,
E5 freeze, E6 translation T0–T7); this section keeps the measurements and the interface that
the translation starts from.

Measured with a trial port of four kernels to a second compiled language (removed in 1.1.0;
the code is at the tag `v1.0.0`): ports of Cholesky, Givens sweep, triangular solve and `X λ`
with the same arithmetic (same products, same summation order, no contraction into fused
multiply-add) agree with numba bitwise. Before the loop rewrite the port was 1.5–3× faster;
after it (zero-based slices, §M8) the two are within 3 % for n ≥ 600 and within 10–25 % at
n = 50–200. A port therefore buys no speed in the kernels. What it buys:

- no JIT warm-up (the first solve compiles for about a minute; the cache hides it after);
- a C ABI: the solver usable from C/C++, MATLAB, Julia, and embedded MPC targets, where
  the static-memory design already fits (no heap after initialization, caller-provided
  buffer);
- a cheaper call boundary: passing the `Workspace` of some 50 arrays costs 3–5 µs per compiled
  call from Python, 15–25 % of the smallest solves; an opaque handle costs ~0.1 µs.

Costs: a second implementation to keep in sync during the transition (hence the freeze at
master plan E5 and its change record), wheels per platform (scikit-build-core or similar,
cibuildwheel), line coverage of the C++ core by the golden-artifact and test-set runs
(gcov or llvm-cov under CTest), sanitizer runs (ASan, UBSan) and an allocation guard.

*Rules for the prototype (master plan R9).* From now on `_core` is written for translation:
pure functions over arrays and scalars, no allocation, recursion, Python objects or
exceptions inside, an explicit evaluation order for every sum (no library reductions),
typed integer widths, no numba-only features in the solve path, row-major layout with
explicit leading dimensions, no randomness.

*Acceptance of the port (master plan §7.4, classes A–F).* Kernels bitwise equal (no
fast-math, `-ffp-contract=off`); face operations equal to a tight tolerance; the engine
identical on well-conditioned planted problems; on the test sets a superset of the
solved set at 1e-6 and 1e-9 with the same statuses and iteration counts within a band, but
**not** iteration-for-iteration equality on degenerate problems, because the M8 changes
already showed that a change of rounding alters the path there (QBRANDY, QSCSD1, QFORPLAN
family). The numba code stays as the reference implementation.

*Interface.* The boundary is the `_core` package as it stands: everything under it
works on preallocated arrays and scalars only, and Python never reaches inside a
solve. The C ABI follows from it:

| call | arguments | Python today |
|---|---|---|
| `nppro_workspace_size(n, m, kind, dtype)` | sizes, dense/sparse | `Workspace.nbytes`, `Solver.estimate_footprint` |
| `nppro_init(buf, n, m, ...)` | caller's buffer | `Workspace.allocate` |
| `nppro_set_data(ws, H, f, A)` | arrays (copied, scaled) | `Solver.__init__` (scaling, definiteness) |
| `nppro_set_bounds(ws, lb, ub, lbA, ubA)` | arrays | `Solver.update` |
| `nppro_solve(ws, params, x0?)` | `Params` struct | `refinement.minimize_refined` |
| `nppro_result(ws, out...)` | output arrays | `measure.Output`, `refinement.Report` |
| `nppro_snapshot` / `nppro_restore` | `x` and working set | planned (master plan §4.1) |
| `nppro_checkpoint` / `nppro_rollback` | pool slot with the used factor | planned (master plan §2.4.1) |
| `nppro_tree_*` | node store and search | `nppro.discrete` (master plan T6) |

`Problem` validation, `Options`, `Result`, presolve and `kkt_residuals` stay in Python.
Refinement is below the boundary, part of the solve. The structs, the rules of the arithmetic
and the state of every part are in [docs/cpp-port.md](docs/cpp-port.md). Decision: keep numba
and Python as the implementation while the algorithms still change (M8 dependent rows, M11,
M12, `nppro.discrete`); translate when the master plan's E5 gate is met, bottom-up along the
import direction of §3 (kernels, face, rules and engine, driver and C ABI, bindings, tree).

### 11.3 Division by zero

Every division in `_core` is safe by an invariant, checked where the invariant is made:

| divisor | invariant | established by |
|---|---|---|
| weights `D`, `D_S` (diagonals of `W`, `R_S`) | > 0 | pivot tests of `ldl_inplace`, `free_var`, `_add_rows`; dyadic rotations keep them positive (`h_i = g_i a² + g_j` with `g_j > 0`, `h_j = g_i g_j / h_i`) |
| `ldl_downdate` `σ_k`, `σ_{k+1}` | > 0 | sums of positive terms from `α²/g > 0`, the singularity test before them |
| scaling `D`, `E`, `c` | powers of two in `[2⁻⁴⁰, 2⁴⁰]` (`SCALE_LIMITS`) and `[2⁻²⁰, 2²⁰]` (`COST_LIMITS`) | `scaling._pow2` (argument > 0: zero norms keep factor 1) |
| ratio-test slopes `dv_k` (`d_i`, `A_j d`) | ≠ 0 (`|A_j d|` above the noise level) | `rules.directions`, `rules.ratio_test` |
| tolerances in `refinement.misses` | > 0 | `Options.__post_init__` |
| `gamma(k, eps)` | `k·eps < 1` | holds for k < 4.5e15 (float64), 8.4e6 (float32): any dense problem that fits in memory |

Python-side divisions (presolve, certificates, KKT residuals) guard with `max(·, 1)`,
`max(·, 1e-300)` or `np.where`. Overflow to `inf` in a ratio test is harmless (it
compares as no breakpoint). numba's `error_model="python"` turns a broken invariant into
an exception rather than `nan` (§7.1).

### 11.4 Memory

`Solver.estimate_footprint(n, m)` (bytes, float64):

| n | m | solver | of which data (`H̃`, `Ã`) | ratio to the data |
|---:|---:|---:|---:|---:|
| 100 | 50 | 0.3 MB | 0.1 MB | — (vectors dominate) |
| 1000 | 10 | 16.6 MB | 8.1 MB | 2.0 |
| 1000 | 1000 | 40.9 MB | 16.0 MB | 2.6 |
| 500 | 2000 | 16.6 MB | 10.0 MB | 1.7 |
| 5000 | 5000 | 1004 MB | 400 MB | 2.5 |

For n = m the solver holds about 5n² numbers: the scaled copies of `H` and `A` (2n²),
`W = [U | X]` (2n²: n×(n + p)) and `R_S` (n²). Every one is needed by the method; what is
not used is the lower triangles of `R` and `R_S`, about n² of the 5n² (20 %), recoverable
with packed storage (M10) at the price of index arithmetic in every kernel. A second
exact saving: since `D` and `c` are powers of two, `c·D_i H_ij D_j` is exact and could be
formed on access instead of stored (n² less), if the solver may keep a reference to the
caller's `H` (it may not today: the caller can change it). The footprint is reasonable
for a dense solver; beyond n ≈ 10⁴ the answer is §12, not a leaner dense layout.

### 11.5 Naming conventions (2026-12-08)

Applied across the package before the first release; new code follows them.

- **A function name does not repeat its module name** (`solve.solve`, `engine.run`,
  `prox.run` became `driver.minimize_with_restart`, `engine.iterate`,
  `prox.minimize_proximal`). The module is a noun, the function a verb phrase that says what
  it does.
- **`solve` is reserved for linear systems and for the public API** (`Solver.solve`,
  `solve_qp`, `solve_lp`). The Newton direction on a face is `face.newton_direction`; the
  optimization drivers `minimize…`.
- **No cryptic abbreviations in compiled code.** LINPACK-style names became
  `chol_update`/`chol_downdate`; `eps_of` → `machine_eps`, `gamma` → `rounding_gamma`
  (Higham's γₖ), `dep_tol2`/`dep_threshold2` → `dependent_tol2` (from the factor) and
  `dependent_tol2_from_kappa`; `tick`/`tock` → `timer_start`/`timer_stop`;
  `measure.finish` → `measure.write_outputs`; `certificate.measure` → `certificate.evaluate`;
  module `premap` → `presolve_map`, `solve` → `driver`.
- **One name per quantity in the public API:** the objective value is `objective`
  everywhere (`Result.objective`, `Problem.objective(x)`, the planted solutions);
  `Solver.estimate_footprint(n, m, …)` is the static estimate and `Solver.memory_footprint`
  the instance's bytes.
- **Status, option and field names are full words in `snake_case`** (`tol_primal`,
  `refactorizations`); the paper's symbols (`gamma_x`, `lam_A`) are kept only where the
  documentation defines them.
- **Constants passed as arguments to compiled functions are numpy scalars** (`TRUE`, `FALSE`,
  `plain_int` in `_jit.py`): a Python constant would compile a separate copy of the callee
  for every distinct value (`tests/test_compile.py` checks one specialization per dtype).

## 12. Sparse problems

### 12.1 What has to change

The method does not care how `H` and `A` are stored; three things do:

1. *Products with the data* (`H x`, `A x`, `Aᵀ y`, single rows of `A` and columns of `H`
   on the free set, entries `H_ij`, Ruiz norms). Already funnelled through
   `kernels.gemv` / `gemv_t_add` for whole rows (§11.1); the rest is §11.1 item 3.
2. *The face factor.* `R = chol(H_FF + ρI)`, `X = R⁻ᵀĀ_Fᵀ`, `R_S = chol(XᵀX)` are dense
   by nature (`X` fills in). For sparse data the face system
   `[H_FF + ρI  Ā_Fᵀ; Ā_F  0]` is factored as a sparse `LDLᵀ` instead.
3. *Workspace sizes* (static memory): known after the symbolic factorization, not from
   `(n, m)` alone.

Everything else is shared: `engine`, `prox`, `solve`, `start`, `rules` (except the
ratio test's products), `certificate` (through the data layer), `Options`, `Result`,
the API.

### 12.2 Minimal code stack for two versions

Exact methods only (no iterative KKT solves): the sparse face factor is the
Schur-complement method (Gill, Murray, Saunders, Wright 1990; used by SQOPT, qpOASES's
sparse mode). A reference face `F₀` is factored once, `K₀ = LDLᵀ`; later faces differ
from it by `s` changes (variables fixed or freed, rows added or removed), which border
`K₀` with `s` rows and columns, and the bordered system is solved with `K₀`'s factor
and a dense `s × s` Schur complement `C`. `C` is kept as a Cholesky-type factor and
updated by the dense kernels that exist today (`ldl_update`, `ldl_downdate`, `dyadic_delete`, `ldl_solve`).
When `s` reaches a limit (fill of `C` against a refactorization of `K₀`, the same
cost model as `refactor_every`) the reference face is moved and `K₀` refactored.

| layer | dense (today) | sparse (new) | shared |
|---|---|---|---|
| data access | `gemv`, `gemv_t_add`, row/column gather on dense arrays | the same names on a CSR `NamedTuple` (`indptr`, `indices`, `data`); `H` as CSR of the full symmetric matrix | callers in engine, rules, measure, certificate |
| face factor | `face.py` (`R`, `X`, `R_S`) | `face_schur.py`: `K₀ = LDLᵀ` + dense `C` | the contract of §7.4: `transition`, `solve`, `restore`, `noise_level`, `reset`, `invalidate` |
| linear algebra | `kernels.py` | `ldl.py`: elimination tree, symbolic, numeric (up-looking `LDLᵀ`, fixed pivot order), solves | `kernels.py` dense updates reused on `C` |
| ordering | none | AMD at setup (Python; `scipy` has only RCM: AMD from an optional dependency, RCM as fallback) | — |
| workspace | `Workspace` | `SparseWorkspace`: vectors as today, `L` sized by the symbolic phase, `C` of `s_max²` | the vector part (one `NamedTuple` of vectors used by both) |
| scaling, presolve | dense loops | CSR loops | the algorithms |
| API | `Problem(H, ...)` with arrays | `scipy.sparse` input selects the sparse path; `Solver.estimate_footprint` after the symbolic phase | `Solver`, `Options`, `Result` |

Dispatch without duplicating the engine: numba compiles each function per argument
type, so `engine.iterate(H, w, ...)` called with a dense array or a CSR `NamedTuple`
produces two machine-code versions of the same source. The few functions that differ
(the data-access kernels and the face module) are selected by type with
`numba.extending.overload` on a small stub (`gemv(M, ...)` → `_gemv_dense` or
`_gemv_csr`); `face` is a module-level choice passed down as part of the workspace
type. No `if sparse:` in the engine.

Sizes of the new code (estimate): data-access CSR kernels 250 lines, `ldl.py` 400,
`face_schur.py` 600, sparse scaling and presolve 300, workspace and API 200: about
1700 lines next to today's 6400, with the engine, rules, proximal loop, Phase I and
certificates unchanged.

### 12.3 Order of work and checks

*Update (2026-12-25).* The prediction takes more time than the face factor on most real LPs, so its
system comes first: a sparse quasi-definite `LDLᵀ` with a fixed ordering, refined to convergence
(measured in `docs/decisions/M11-sparse-factor.md`). It is step 2 below, **done** as `_core/ldl.py`;
step 3 is not planned (M11 is closed).

*Placement (master plan E3).* Steps 1–4 below are carried out in Python after the dense path
(dense convex and `discrete` v0) is done; step 1's data-access layer is already part of the
groundwork (master plan E0). The sparse path is frozen with the rest at master plan E5 and
translated to C++ in T2 and T4, with the sparse `LDLᵀ` written in the library itself.

1. Data-access layer complete for dense (§11.1 item 3), dispatch stub, CSR kernels with
   tests against dense (bitwise where the summation order is the same: CSR rows in
   column order are). **Done** (#33–#35): every read of `A` goes through `_core/data.py` and
   every read of `H` through `_core/metric.py`; only the accessors have a CSR version, so all
   296 test-set solves are bitwise equal to dense (`docs/decisions/E3-data-access.md`).
   `Problem` accepts sparse `H`, `A` and `C` without a dense copy. Still dense: presolve,
   the least-squares factor, the face factor.
2. `ldl.py` against `scipy`'s dense solves on random quasi-definite systems; symbolic
   sizes exact (static memory).
3. `face_schur.py` against `face.py` on the same faces: the same directions and
   multipliers to rounding, the same dependency decisions (the rank test on the Schur
   complement uses the same threshold, §11.3).
4. End-to-end: the dense test sets solved through the sparse path give the same
   statuses; then the sparse Maros–Mészáros set.
