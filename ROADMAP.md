# NPPro – design and open work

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
6 Algorithm specification · 7 Implementation details · 8 Open work ·
9 Testing and benchmarking · 10 Errata of the reference

**Scope of this file and the ecosystem plan.** This file is the design record of the
convex solver. The direction beyond it (`nppro.discrete` for mixed-integer problems, the delivery
strategy, the phases E0–E7 and their gates) is in [`MASTER_PLAN.md`](MASTER_PLAN.md); its Appendix B maps the
milestones here to those phases. Where the two differ on direction, the master plan decides
and this file is updated. Two decisions of the master plan change statements below: the
production core is **C++** (§11.2, M10), and it is
written **after** the Python prototype (dense convex, `discrete`, sparse) is confirmed and
frozen, so algorithm work (M8, M11, M12) stays in Python until then.

---

## 1. Quality requirements

The goal above all of them is a transparent and reliable solver through simplicity
([MASTER_PLAN.md](MASTER_PLAN.md) §0, which also has the order of the work and its rules).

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
| D1 | Python ≥ 3.12. Runtime dependency: **numpy** (and numba before 2.0.0, now for tests). scipy is for tests only | scipy's BLAS wrappers copy any strided view, measured at 720 KB per call for n_F = 300, which breaks static memory. Numba kernels work in place on views of the workspace: 0 bytes allocated, 0.36 ms vs 1.9 ms for scipy at n_F = 800 |
| D2 | Dense first; sparse follows in Python once the dense path is done (M11, master plan E3). Iterative KKT solves (MINRES) are not pursued | The thesis targets n, m ≤ 1000, dense |
| D3 | **One face factor `W = [U | X]` plus `R_S`** (dyadic) serves the Newton step, the projection, the multipliers and the LP mode (§4) | Synergy between the method and the updates: one storage, one kernel set, no factor ever out of date |
| D4 | **Euclidean projected path while few rows are active, H-metric projection otherwise.** On a face whose projection holds at most `n_F/8` rows (32 at most) and whose active rows are all in the factor, the step follows the paper's projected path (Alg. 1): every bound and row it meets is activated, many per Newton solve (`core/path.py`, §4.3; box QPs since 2026-12-14, faces with rows since 2026-12-16). For an LP and Phase I the same since 2026-12-29, with `Hd = 0`. Otherwise the step stops at the first breakpoint and the direction is re-solved on the new face with the updated factor | The Euclidean projection makes a bound O(1) and a row O(n_F² + m n_F); the cost model and the measurements put the break-even with the re-solve near `K/n_F ≈ 0.15`. The H-metric re-solve gives exactly the Newton direction of the new face, the multipliers and `Hd` with no extra mat-vec, and needs no second factor |
| D5 | Multiplier convention: `Hx + f + lam_x + Aᵀlam_A = 0`; `≥ 0` at an upper bound, `≤ 0` at a lower bound | Same as OSQP. Thesis µ maps as `lam = µ_upper − µ_lower` |
| D6 | Unified constraint index and an `int8` working-set array: variables `0…n'−1`, affine row `j` at `n'+j` (§5.1) | Vectorized breakpoints and release logic |
| D7 | Tolerance defaults depend on dtype (float64 `1e-9`, float32 `1e-4`) and are scaled by the data | 1e-9 can't be reached in float32 |
| D8 | Correct first: a dense **reference factor** (numpy, refactorizes on every operation) offers the same operations as the face factor (§7.4) and serves as its test oracle | The update path can be checked operation by operation |
| D9 | **One engine routine, no strategy classes, no mode switches.** `engine.iterate()` solves the user QP, the user LP and the Phase I LP. The only difference is the face metric (`H + ρI`, or identity when `H is None`). Only the step cap (`1` vs `∞`) is derived from it; constraints join and leave by the same rules (§6.4) | LP *is* the engine. Phase I is just one more call to it, so a phase layer or mode flag would duplicate it |
| D10 | Public surface: `Problem`, `Options`, `Result`, `Status`, `solve_qp`, `solve_lp`, `solve_ls`, `Solver`, `CsrMatrix`, `SparseInputWarning`, `compile`, `presolve`, `PresolvedProblem`, `PresolveOptions`, `kkt_residuals`, `certificate_residuals`, `testing`. Everything else lives in `nppro.core` | Internals stay free to change |
| D11 | **Presolve is a separate, explicit step.** `nppro.presolve()` returns a `PresolvedProblem` that the solver accepts in place of a `Problem`. The solver never presolves. At solve time only an O(n+m), allocation-free data map runs (new bounds in, multipliers out) | Presolve cost stays out of the solve call. It can run once at setup, or offline before deployment |
| D12 | **Convexity checked once, semidefinite `H` through a proximal loop.** `Solver` setup tries a Cholesky of `H − δ·max|H|·I` in the workspace (δ = 1e-11, float32 1e-5): success means `H` is solved directly (`ρ = 0`, one pass). Otherwise a Cholesky of `H + ρI` decides: success means semidefinite (proximal loop, §6.6), failure raises `ValueError` (not convex). `ρ = PROX_WEIGHTS·max|H|` | `H + ρI ≻ 0` holds on every face, so `reset`/`free_var` never meet an indefinite block. The proximal loop reuses the warm-start path and changes only `f`, so a semidefinite `H` costs no new engine code and no new factor. Until 2026-12-23 the direct margin was `ρ/100`: badly scaled but positive definite problems then went through hundreds of proximal passes (§6.6). A direct solve that ends in a numerical error restarts in the proximal loop |
| D13 | **Compiled core, Python shell.** Since 2.0.0 the core is C++; its reference, `core`, is written the same way: everything in it is a plain `@njit` function over arrays (state is a `NamedTuple` of arrays). Python classes only own the arrays and make one compiled call per `solve()` | No per-iteration Python overhead, which dominates for the small n of MPC. The same code runs as plain Python with `NUMBA_DISABLE_JIT=1` for debugging and coverage. Valid for the prototype stage; after the freeze the production core is C++ (§11.2) and this code remains the reference implementation |
| D14 | **MIT license.** The runtime dependency (numpy) is permissive; copyleft packages (quadprog GPL-2.0, qpsolvers LGPL-3.0) are test and benchmark dependencies only and are never imported by the library | Maximum reuse in MPC and embedded settings. The original NPPro is listed as commercial in qpsolvers, so ownership of the thesis algorithm is to be confirmed with CTU before the first release |
| D15 | **Certified statuses and cheap facial reduction.** `INFEASIBLE` and `UNBOUNDED` are returned only with a certificate that passed an O(nm) check (Farkas vector or recession ray), otherwise `NUMERICAL_ERROR`. Implicit equalities proved by a reducing certificate become `FIXED` before the engine runs. All certificates come from work already done (the start pass over `A`, the Phase I multipliers, the unbounded step); no extra LP is solved (§6.7) | A wrong `INFEASIBLE` or `UNBOUNDED` is worse than an honest failure, and the check costs one mat-vec. Implicit equalities are active at every feasible point, so treating them as inequalities only produces zero-length release/re-block cycles (E13 class) and unbounded multiplier sets |

## 3. Architecture

The module-by-module layout is generated from the docstrings into the *Package layout* block of
the [development page](docs/development.md), so it is not repeated here. In short: `api.py` (`Solver`, the one-shot
functions) sits on `core/`, where `driver.py` runs the start and Phase I (`start.py`), the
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

Since then (`core/path.py`) a pass with no active affine row (`m = 0`, QP metric) uses the
Euclidean zeroing. One solve per outer iteration, then O(#fixed) per breakpoint for the slope
and curvature of the path, and one O(n·n_F) update of `x` and `g` from the displacement.
Passes with rows and the LP metric kept the ratio test and the
H-metric re-solve at that date. Measured on random dense box QPs (cond 100, 18–93 % active bounds, n = 50
to 400, minimum of repeated runs): 7–14 iterations instead of 13–394, a cold solve 1.4–12.6×
faster (n = 400, 86 % active: 28.0 → 2.2 ms), a warm solve (a few iterations) unchanged.
There is no option for the old route; the 400 random problems of the parity check return
the same objective and status.

**One path with affine rows – analysis (2026-12-15).** The thesis' path with rows (Euclidean
projection onto the null space of every constraint it meets) was first implemented in numpy with
two backends on one control flow: `dense` (recompute at every breakpoint; the reference of the
tests today, `tests/pathref.py`) and `updated` (rank-one updates of the projection data; in
v1.3.0). After any number of events the direction is `d = d_S + Āᵀμ`, `(ĀĀᵀ)μ = −Ā d_S`: in plain
linear algebra, the smallest correction in the row space of `Ā` that restores `Ā d = 0`, from the
normal equations. Tests showed that both backends take the same events, steps and stops, the
maintained arrays match a recomputation, and whole solves reach the engine's optimum in far fewer
outer iterations (13–29 on average per family against 32–279 engine iterations).

Cost, with the factor operations of §4.2 (`path_rows_study.py` of v1.2.0; MAC **counts** from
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
path; the paper's Alg. 1 continues through rows (lines 4, 8). Costed the same way (the
`updated` backend, the arrays `N`, `Z` and the Gram factor built at the first event of each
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
- **Gate and cap** (`path.applies`, `path.row_cap`): every active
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

All operations are made of the few kernels of §7.3. They take buffers plus active sizes, never
allocate, and compile once per precision.

### 4.5 Factor ordering and refactorization policy

- **LIFO positions:** `free_var` appends at the end. Recently freed variables
  are the most likely to be fixed again, and deleting near the end is cheap.
- **Refactor** (`reset` into the same buffers) when a downdate breaks down, when many constraints
  change at once, or when the final optimality check fails (§6.3), not after a number of updates
  (`Options.refactor_every` until 2.1.0; it solved nothing more). That check computes the true KKT
  residual with `H` before `OPTIMAL` is returned. It certifies the result and detects factor drift in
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
`tol_rel`, `deadline`; M7). The metric is `H + ρI` (`ρ = 0` for a
positive definite `H`). `x` must be feasible.
The engine does not know whether it is running Phase I, an LP or a QP.

```
face.transition(ws);  g ← (H + ρI)x + f;  y ← A_ext x
γ_max ← 1 if face.metric is H else ∞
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
        face.transition(ws after release.select(β))             # §6.4: all, or one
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
  `x` is large), the active rows restored onto their bounds (`engine.restore`: one solve with
  the factor, the correction of least `H̄`-norm, as far as the feasible set allows it; at most twice per run,
  and again after a step that lowered the objective), and `g` exact. A run on perturbed bounds (§6.4) first restores the true ones.
- **Progress invariant (M7).** A full Newton step on an unchanged face must end the run at
  the next verification. After `N_SAME_FACE = 4` of them the face solve has reached its
  accuracy and the run ends with `NUMERICAL_ERROR`. (A `φ` below the rounding floor of its
  evaluation, `rules.residual_floor`, was accepted before that: the tolerance is then below what
  the working precision resolves, and the API reports the true residuals.) Before M7 such a run took the same step until the budget (DPKLO1: 4400
  iterations without one factor update).
- **Wall-clock limit (M7).** With `deadline` finite, the clock (`jit.clock`, object mode,
  0.3 µs) is read every `TIME_CHECK = 16` iterations; status `TIME_LIMIT`.
- **Trace.** `NPPRO_TRACE=1` compiles a log of every iteration in (and turns the on-disk
  cache off); the JIT-off run takes the same path up to rounding and can be patched from
  Python.

Mapping to the thesis: a run of consecutive "blocked" iterations is the
projected line search (Alg. 4), with H-metric projection. A release is
proportioning (Alg. 5 lines 17–27). Each iteration costs one `newton_direction` plus O(1)
factor operations. `Result.iterations` counts solves; `Result.updates` and
`Result.refactorizations` count factor work.

**Termination** (exact arithmetic; degenerate points: §6.4). A step without a blocker ends
at the minimizer of the face (in an LP it is a ray and ends the run); every other step adds to the working set, at most `n' + m`
times in a row. At most `n' + m` releases in a row are *early*, before the face is
minimized (`early` in `engine.iterate`); then the face is minimized first. So the number of
iterations between two minimized faces is bounded, by about `(n' + m)²`. The objective falls
from one minimized face to the next, and a working set has one minimum, so none is minimized
twice, and there are finitely many.

Without that limit the argument has a gap: a falling objective does not stop the engine from
going round the same faces for ever. It happened before the limit (PR #111) on fits of a few rows that are
unbounded or nearly so (2026-12-28): five iterations a round, two early releases, each round a
little lower, `MAX_ITER` in 72 of 4400 random fits of 1 to 5 rows in a half-open box. The limit
changed no result of the test sets, nor of 4300 other random QPs and fits (default options); a
smaller fixed limit (3 to 10) costs up to 16 % more iterations without the prediction.

### 6.4 Release rule (one function in `rules.py`)

- **Test (3.35):** release box constraints if `Γx‖φ‖ < ‖β_x‖`, and
  affine rows if `Γy‖φ‖ < ‖β_A‖`. As implemented, with `thresh` the scaled
  dual tolerance: `β > thresh and (φ ≤ thresh or (Γx·φ < β and may_be_early))`, where an
  early release is allowed unless the last step had length zero or `n' + m` early releases
  came since the last minimized face. Both guards correct the plain thesis rule (E13, E14).
- **Selection (3.36):** all constraints with `β ≠ 0` (the thesis rule), in a QP, an LP and Phase I.
  At a degenerate point only the one with the largest `|β|`, and only when the face is minimized.
- **Degenerate** is every point where a constraint is tied (`rules.any_tied`, the ties of the
  virtual perturbation below), not only one where a step has stalled. After a block release at such
  a point the tied constraints come back one per solve, without a move: with proportioning
  there, the LP of QCAPRI took 4315 iterations, 3205 of them of length zero, against 1149 with
  single releases.
- **Until 2026-12-29 an LP released one constraint at a time**, only at a face minimizer, and did not
  take the projected path. Measured without the prediction, all results right, before → after,
  iterations: 120 random LPs (50×30 to 200×600) 158 565 → 51 562, time 0.26 to 0.93 by size; Phase I of 20
  random QPs 200×300 24 354 → 6740; 49 Maros–Mészáros LPs (`H` dropped) in 3 orders 43 942 → 43 762, the
  QPs 47 350 → 46 072. Block releases without the early release of proportioning gain nothing. Slower:
  LPs in a box with few rows (200×10, 300×100: 1.6 and 2.2 times the time, though a tenth
  of the iterations or less, because each solve is on a larger face), QSHARE1B (twice the iterations). With the
  prediction the engine has little left to do and nothing changes much.
- **Anti-cycling: the virtual perturbation (2026-12-16; replaced bound perturbation and Bland's
  rule, see the end of this section).** At the first step that does not lower the objective
  (`N_VIRTUAL = 1`; a zero-length step, or one of rounding length: the stall counter counts
  steps without progress, `rules.made_progress`), the engine treats the point as degenerate.
  One step is no stall: the one that returns constraints that were released together in vain
  (2027-01-01, [the record](docs/decisions/M14-released-in-vain.md)).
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
    there is `DEP_BLOCKED`, so a dependent one is tried once more and, if still
    dependent, becomes `DEP_MEASURED` instead of being tied again;
  - constraints released at a face minimizer (one at a time, as wherever a constraint is tied)
    and rows that became dependent are tied on the next level, with slacks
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
  defences: the factor holds rows down to a distance of `√eps` (§7.5), and the violation of the bounds is
  measured at the end of the solve like the other residuals (`refinement.minimize_refined`): a miss continues the
  solve from the point with a fresh factor, and what is left makes the result `SUBOPTIMAL`. (Until 2.1.0 the
  engine accepted `100·tol_primal` by itself, and the result was `OPTIMAL`.) Within the proximal loop
  the rows also tell that a weight is too small for the face: beyond `tol_primal` the weight goes up
  again (`prox._with_rows`).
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
- **ρ** is a fixed part of `max|H|` (`PROX_WEIGHTS`; until 2.1.0 the option `prox_rho` could set it).
  The weights and their restarts are listed under
  *Direct solve and shrinking weight* below. The first weights (M8: `1e-6`, then `1e-4` on a
  restart; float32 `1e-3`, then `1e-2`) were chosen from `prox_rho.py` of v1.2.0 (1 500 float64 and 600 float32 random semidefinite QPs,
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
  3. up to two restarts: a direct solve restarts at `1e-6`, then `1e-4`; a semidefinite one once, at
     `1e-4` (float32: `1e-3`, then `1e-2`).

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

A ray proves `UNBOUNDED` only together with a feasible point. The prediction of an infeasible LP can
run along the ray to `|x| ≈ 1e9`, where the rounding error of `Ax` that `rules.row_violation` deducts
hides a violation of 1e-5: 1378 of 1500 random LPs (40 variables, 5 rows, infeasible by 1e-5) ended
`UNBOUNDED` in 2.0.0. So the driver asks for a point that is feasible whatever rounding hides
(`rules.surely_feasible`), and if it knows none, Phase I looks for one from the origin while the ray is
kept (`driver._feasible_ray`). Measurements and what was rejected:
[M14](docs/decisions/M14-block-changes.md).

**Scope.** This is facial reduction from by-products only. Full facial
reduction (auxiliary LPs repeated until the minimal face) is not planned; M8
checks on Maros–Mészáros whether any remaining failure is caused by an
implicit equality the cheap tests miss. Parallel rows with coinciding bounds,
another common source, are presolve's job (M6).

## 7. Implementation details

### 7.1 Compiled core, Python shell (D13)

*Since 2.0.0 the package runs on the C++ core* ([docs/cpp-port.md](docs/cpp-port.md)). This section describes
its reference in Python, which numba compiles in the tests.

*Translation readiness (master plan R9).* Everything below holds, and in addition `core` is written so that a
C++ port is a mechanical translation (§11.2): explicit loops with a fixed summation order,
typed scalars and integers, no allocation, no numba-only features in the solve path.

`core` contains only `@njit(cache=True)` functions over arrays; no jitclass
and no Python objects inside. `engine.iterate` is one compiled call per `solve()`,
so the loop has no interpreter overhead. State travels as `NamedTuple`s of
arrays, which numba accepts and plain Python treats as ordinary tuples. With
`NUMBA_DISABLE_JIT=1` the same code runs as Python, which makes debugging and
line coverage possible. Python classes (`Workspace`, `Solver`) own the arrays,
validate data and translate results.

*Cache freshness.* numba's `cache=True` keys a cached function on its own source
file only, so after an edit of a callee in another module a caller would run stale
machine code. `jit._drop_stale_cache` keeps a SHA-256 digest of all `core` sources
next to the cache and empties the cache at import when it differs (M8 review: stale
code silently produced the results of the previous version during development).

*The cost of a call (measured 2026-12-16).* A compiled call that LLVM does not inline passes
every array of its arguments with a reference count each, about 10 ns per array: the 50 arrays
of the workspace make such a call cost about 0.5 µs (3 arrays: 60 ns; numba's reference-count
pruning is already at its strongest setting and cannot remove them). The engine makes 6–8 of
these per iteration (`face.transition`, `newton_direction`, the residuals, the release, the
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

| Kernel | Effect | Used by |
|---|---|---|
| `trsv_unit(M, n, b)` | `b ← U⁻¹ b` (dot form, four rows at a time ([decision](docs/decisions/M14-four-rows-everywhere.md)); unit diagonal, `D` not read) | the face solve, `free_var`, row insertion |
| `trsv_unit_t(M, n, b)` | `b ← U⁻ᵀ b` (axpy form: after `b_i` is final, subtract `M[i, i+1:]·b_i` from the rest, so it also streams along rows) | same |
| `ldl_solve(M, n, b) → bᵀ(UᵀDU)⁻¹b` | `b ← (UᵀDU)⁻¹ b`; the value is the squared length that a projection takes away | `R_S` solves |
| `gemv_xt(W, nF, K, w, out)`, `gemv_x(W, nF, K, lam, out)` | `out = Xᵀw`, `out = Xλ` | the face solve, row insertion, `free_var` |
| `gemv_sub(M, x, ncols, out)` | `out −= M x` | the face solve |
| `dyadic_add_row(W, n, v, g) → g'` | a row of weight `g ≥ 0` enters: `+ g vᵀv` (destroys `v`); columns beyond `n` are carried along, `v[n:]` and `g'` are what is left in them | `free_var`, `change_metric`, the prediction |
| `dyadic_add_rows(W, n, V, g, rows, nc, first)` | any number of rows enters, four at a time ([decision](docs/decisions/M14-rows-at-once.md)) | fits, the prediction |
| `dyadic_remove_row(W, n, v, g, q, σ, tol²) → α²` | a row leaves: `− g vᵀv` (method C2 of Gill, Golub, Murray and Saunders, the dyadic form of LINPACK `dchdd`); `0` and no change if `α² = 1 − g v(UᵀDU)⁻¹vᵀ ≤ tol²` | `fix_var`, `change_metric`, the path, the prediction, `remove_rows` of a fit |
| `dyadic_delete(M, p, n, X, xc0, xc1) → g` | column `p` of `M[:n,:n]` leaves in **all** rows; rotations restore the form, `X[:, xc0:xc1]` is rotated along; returns the weight of the dropped row | `fix_var` (`U` and `X` together), `remove_rows` (`R_S`), the prediction |
| `dependent_tol2(RS, K, eps)`, `machine_eps(a)` | dependence threshold of a factor that knows differences only, machine epsilon | the path |
| `metric.ldl_inplace(H, perm, nF, ρ, W) → int` | `U, D ← H[F,F] + ρI = UᵀDU`; returns `0` or the failing pivot + 1 | `reset` |

Rows and columns that enter or leave go through one rotation, `kernels._rotation`: its division is done
once, it is skipped when the weight of the row underflows, and no weight can turn negative.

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
| `reset(H, A, w, ρ) → code` | `ws` | `W`, `RS`, `perm`, `pos`, `rows`, `rpos`, `cnt`; `DEPENDENT` marks in `ws` |
| `newton_direction(H, A, w) → fits` | `g` (by variable), `W`, `RS` | `d`, `hd`, `lam` (by factor position); `False` if the factor turned out not to fit its rows: `reset` and ask again |
| `correction(H, A, w)`, `shift(w, t)` | `ws`, `x` | `d`, the step that puts `x` back onto its active rows; `x ← x + t·d` |
| `fix_var(H, w, i) → code` | `pos[i]` | `W`, `RS`, `perm`, `pos`, `cnt`; `BREAKDOWN` if rows became dependent |
| `free_var(H, A, w, i, ρ) → code` | `H[F,i]`, `A[rows,i]` | same, appended at position `nF`; `BREAKDOWN` on a non-positive pivot (factor unchanged) |
| row insertion (`_add_rows`, inside `transition`) | `A[j,F]` | `W` (new X column), `RS`, `rows`, `rpos`, `cnt`; `DEPENDENT` leaves them unchanged |
| `remove_rows(w) → count` | `ws` of the factor rows | `W`, `RS`, `rows`, `rpos`, `cnt`; `y` of each released row recomputed |
| `transition(H, A, w, ρ) → code` | `ws` and the factor's own face | the factor for the face in `ws` |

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

**Reference oracle.** `ReferenceFace(H, A, ρ)` offers the same operations on dense
numpy arrays: it stores only the face and solves the KKT system from scratch on every `newton_direction`.
The tests drive both with one random operation sequence and compare what the
engine can observe, namely `d`, `hd`, `lam` and the return codes, not the
internal storage. Dependence decisions that fall in a gray zone (too large to
be rounding noise, too small to be clearly independent) are flagged by the
oracle, and the tests discard those cases: either answer is acceptable there.

### 7.5 Engine details

- **Numerical constants** (initial values, tuned in M8). All of them are in `core/settings.py`. In
  December 2026 each was varied by a factor of ten and more on 7600 problems, and 21 that decide
  nothing were removed ([measurements](docs/decisions/M14-status-and-settings.md)). A new one needs
  a measurement that the general rules (`ROUNDING`, `REFINE_GAIN`, the tolerances) do not do:

  | Constant | float64 | float32 | Use |
  |---|---|---|---|
  | `tol_primal`, `tol_dual` | 1e-9 | 1e-4 | feasibility, optimality (scaled by `s`, §6.1) |
  | `τ_tie` | `16·eps·max(1, ‖x‖∞)` | same | ties between blocking constraints |
  | `N_VIRTUAL` | 1 | 1 | steps without progress before the virtual perturbation (§6.4) |
  | `LEVEL` | 1e-6 | 1e-6 | slacks of a tie inside the virtual problem, relative to the smallest (§6.4) |

- **Projections and the dependence test** ([decision](docs/decisions/M14-projections-on-demand.md)). The factor keeps
  `X` and the triangle of `XᵀDX`, no orthogonal basis. A projection on the rows is repeated until the next one would
  take away only rounding; each takes away the error of the one before, so rows far from dependent need two. A row is
  dependent if what is left of it is rounding, `‖z_⊥‖ ≤ 16·eps·κ(U)·‖z‖`, or if it is nearer to the others than
  `√eps` of its length. The fast difference `zᵀz − tᵀt` decides only while it keeps half of its digits (`√eps`), and a
  variable is fixed by an update only if it does, else the factor is rebuilt. If the
  second projection of a solve does not halve the error of the first, the factor does not fit its rows any more: it
  is rebuilt once. (Until 2026-12-31 thresholds on the difference, `max(τ_dep², 16·eps·κ²)`, with exceptions for rows
  that moved with the direction.)
- **Active set from a point:** `x_i ≤ lb_i + tol_primal·max(1, |lb_i|)` gives
  `LOWER`, the same for `UPPER`, and `lb = ub` gives `FIXED`. Affine rows use
  the same rule with `y_j`.
- **Ratio test (as built in M3):** rows whose `|dy|` is below the rounding of the
  product (`16·eps` times the size of its terms) do not move and are skipped. (Until 2026-12-25 below
  a level that grew with the condition of the face, which hid real motion; an active row
  outside the factor that blocks is tried once more, `DEP_BLOCKED`.) One two-pass Harris test over variables and rows (since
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
| `add_rows(C, d, forget=)`, `remove_rows(C, d)` | rows rotated into or out of the row factor (`core/rows.py`), new metric and proximal weights; keeps `x` and `ws`, the face factor is rebuilt | the metric |
| `update(C=, d=)` | `C` checked, scaled with the `D` and `c` of the setup and factored (`setup.factor_metric`; soft rows: `SoftRows.allocate`), new proximal weights; keeps `x` and `ws`, the face factor is rebuilt | the metric |
| `solve(x0=None)` | `x0 / D` (default: the previous `x`); `driver.minimize_with_restart`; for `OPTIMAL` the residuals in the units of the problem (`measure.residuals`) and, if they miss the tolerances, refinement re-solves (§7.9); unscale `x`, multipliers, certificate | no |
| `memory_footprint` | `Solver.estimate_footprint(n, m, dtype, qp=, m_reduced=)`: workspace, `H̃`, `D`, `E`, output buffers, presolve state | no |

### 7.7 Failure handling

Invalid input raises `ValueError` (non-finite data, wrong shapes, `H` not
convex: an eigenvalue below `−ρ`, with `ρ` the larger weight times `max|H|`). Everything numerical returns a `Status`.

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
- Releases: the version lives in `src/nppro/__init__.py` (the build reads it). Publishing a GitHub
  release runs `.github/workflows/workflow.yml`, which builds and uploads to PyPI through trusted
  publishing (configure the publisher on PyPI once; no token is stored). CI builds the wheel and
  installs it in a clean environment on every push.

### 7.9 Scaling, tolerances and the residuals of the problem (M7)

- **Scaling** (`core/scaling.py`, `Options.scaling=True`): Ruiz equilibration of the KKT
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
- **Residuals of the problem** (`core/measure.py`): primal violation, `‖Hx + f + lam_x +
  Aᵀlam_A‖∞` and the duality gap `|xᵀHx + fᵀx + Σ bound·multiplier|`, computed from the
  workspace without allocating, reported by `Result.primal_residual`, `dual_residual`,
  `duality_gap`; the KKT oracle (`kkt_residuals`) also reports the gap.
- **Refinement** (`refinement.minimize_refined`): the measured violation of the bounds (relative to
  `max(1, |bound|)`), stationarity and gap decide the status. If one misses its tolerance, the solve is
  repeated from the point and its working set, for stationarity and gap with the dual tolerances
  divided by four times the miss (at least ten), only while each attempt halves the miss, with the full
  iteration budget (a cycling one is stopped by the cycle detection); a refinement that does
  not end optimal is undone by one more solve with the original tolerances. The counters of
  `Result` add up all solves.

## 8. Open work

The milestones M0 to M14, with what was measured and tried at each, are in
[docs/history.md](docs/history.md). What they left open, in order of importance:

1. **Tight rows that are nearly dependent.** A row that differs from the active ones by less than
   about `√eps` on the face cannot join the factor, is ignored and drifts by up to 1e-7
   (`tests/test_near_dependent.py`). DAQP's exchange was tried and does not help, because the row
   often depends on an equality; it needs another factor or a presolve step
   ([measurements](docs/decisions/M14-near-dependent-rows.md)).
2. **Warm starts in the closed loop.** DAQP takes about a quarter of the time of a warm NPPro
   ([docs/benchmarks.md](docs/benchmarks.md#closed-loop)).
3. **Degenerate LPs without prediction**: the length of the path depends on which of the
   dependent rows is held (M13 item 3).
4. **Soft rows**: rows cannot be added to a problem that has them (`Solver.add_rows`).
5. **The C++ core** (§11.2, [docs/cpp-port.md](docs/cpp-port.md)) and, on top of it, the
   mixed-integer layer ([MASTER_PLAN.md](MASTER_PLAN.md)).

---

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
| E7 | Phase II with H = 0 | Not specified | Same `engine.iterate`; the identity metric implies step cap ∞; release rule and projected path as for a QP; degeneracy is handled by the virtual perturbation (§6.4) |
| E8 | Phase II | Dependent active rows are not discussed | `DEPENDENT` state, detected in `add_row` and at downdate breakdown |
| E9 | (3.36) | Releasing everything can cycle | Virtual perturbation and cycle detection (§6.4) |
| E10 | Sec. 3.1 | Postsolve for implied bounds and fixed-variable elimination conflicts with static memory | Detection only; fixed variables stay in `ws` as `FIXED` |
| E11 | Sec. 3.2 (row downdate) | Deleting a column of `R` shifts the entries of *all* rows, not only those below it | `dyadic_delete` (§7.3) |
| E12 | Sec. 3.2 | No numerical test for dependent rows | Conditioning-aware threshold (§7.5) |
| E13 | (3.35), Alg. 5 | The proportioning rule cycles at degenerate points: after a multi-release the Newton direction can push a just-released variable outward; it is blocked at α = 0, re-fixed, and the Γ-test releases it again (25 of 300 random cases hit `MAX_ITER`) | `last_zero` guard: no Γ-release directly after a zero-length blocked step; single releases wherever a constraint is tied (§6.4) |
| E14 | (3.35), Alg. 5 | Nothing bounds the number of Γ-releases between two minimized faces: with a (nearly) singular `H` the loop can go round the same faces for ever while the objective falls | At most `n' + m` in a row, then the face is minimized (§6.3) |

## 11. Engineering review (2026-12-08)

### 11.1 Findings

Fixed in `0c175c2` and after:

- *Stale compiled code* (critical for development, invisible to users of a release):
  numba's cache keys a function on its own file, so an edit of a callee left callers
  on old machine code; during M8 this silently reproduced results of the previous
  version. `jit._drop_stale_cache` now empties the cache when any `core` source changes.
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
   set), `face.correction`, `certificate.ray_ok` and the Farkas residual need the sum of
   absolute terms as well (rounding bounds). One more kernel, `gemv_abs`, covers them;
   needed for §12 anyway.
4. *Two row-insertion paths:* `_add_row` (single rows in `transition`) and `_add_rows`
   (blocks: rebuild, retest) compute the same quantities; a test should assert that they
   agree on random faces (today only the regression set covers it).
5. *Allocation at construction:* `scaling._compute` allocates two scratch vectors in
   compiled code (construction time, not the solve; the workspace does not exist yet).

### 11.2 C++ core

*Done in 2.0.0 (December 2026); what follows is the plan and its measurements.* The production core
is C++, written after the Python prototype was confirmed. The delivery strategy, phases and gates are in `MASTER_PLAN.md` (§1.1, §7.4,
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

*Rules for the prototype (master plan R9).* From now on `core` is written for translation:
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

*Interface* (planned; what exists is [nppro.h](docs/c-interface.md)). The boundary is the `core` package as it stands: everything under it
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

Every division in `core` is safe by an invariant, checked where the invariant is made:

| divisor | invariant | established by |
|---|---|---|
| weights `D`, `D_S` (diagonals of `W`, `R_S`) | > 0 | pivot tests of `ldl_inplace`, `free_var`, `_add_rows`; dyadic rotations keep them positive (`h_i = g_i a² + g_j` with `g_j > 0`, `h_j = g_i g_j / h_i`) |
| `dyadic_remove_row` `σ_k`, `σ_{k+1}` | > 0 | sums of positive terms from `α²/g > 0`, the singularity test before them |
| scaling `D`, `E`, `c` | powers of two in `[2⁻⁴⁰, 2⁴⁰]` (`SCALE_LIMIT`), `c` in `[2⁻²⁰, 2²⁰]` (its square root) | `scaling._pow2` (argument > 0: zero norms keep factor 1) |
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
  (Higham's γₖ), `dep_tol2`/`dep_threshold2` → `dependent_tol2`; `tick`/`tock` → `timer_start`/`timer_stop`;
  `measure.finish` → `measure.write_outputs`; `certificate.measure` → `certificate.evaluate`;
  module `premap` → `presolve_map`, `solve` → `driver`.
- **One name per quantity in the public API:** the objective value is `objective`
  everywhere (`Result.objective`, `Problem.objective(x)`, the planted solutions);
  `Solver.estimate_footprint(n, m, …)` is the static estimate and `Solver.memory_footprint`
  the instance's bytes.
- **Status, option and field names are full words in `snake_case`** (`tol_primal`,
  `refactorizations`); the paper's symbols (`GAMMA`, `lam_A`) are kept only where the
  documentation defines them.
- **Constants passed as arguments to compiled functions are numpy scalars** (`TRUE`, `FALSE`,
  `plain_int` in `jit.py`): a Python constant would compile a separate copy of the callee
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
updated by the dense kernels that exist today (`dyadic_add_row`, `dyadic_remove_row`, `dyadic_delete`, `ldl_solve`).
When `s` reaches a limit (fill of `C` against a refactorization of `K₀`, the same
cost model as `refactor_every`) the reference face is moved and `K₀` refactored.

| layer | dense (today) | sparse (new) | shared |
|---|---|---|---|
| data access | `gemv`, `gemv_t_add`, row/column gather on dense arrays | the same names on a CSR `NamedTuple` (`indptr`, `indices`, `data`); `H` as CSR of the full symmetric matrix | callers in engine, rules, measure, certificate |
| face factor | `face.py` (`R`, `X`, `R_S`) | `face_schur.py`: `K₀ = LDLᵀ` + dense `C` | the contract of §7.4: `transition`, `solve`, `restore`, `reset`, `invalidate` |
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
(measured in `docs/decisions/M11-sparse-factor.md`). It is step 2 below, **done** as `core/ldl.py`;
step 3 is not planned (M11 is closed).

*Placement (master plan E3).* Steps 1–4 below are carried out in Python after the dense path
(dense convex and `discrete` v0) is done; step 1's data-access layer is already part of the
groundwork (master plan E0). The sparse path is frozen with the rest at master plan E5 and
translated to C++ in T2 and T4, with the sparse `LDLᵀ` written in the library itself.

1. Data-access layer complete for dense (§11.1 item 3), dispatch stub, CSR kernels with
   tests against dense (bitwise where the summation order is the same: CSR rows in
   column order are). **Done** (#33–#35): every read of `A` goes through `core/data.py` and
   every read of `H` through `core/metric.py`; only the accessors have a CSR version, so all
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
