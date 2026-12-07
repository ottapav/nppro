# NPPro – Python implementation roadmap

Python implementation of **NPPro** (Newton Projection with Proportioning), an
active-set solver for convex QP and LP with box and affine constraints,
following Chapter 3 of P. Otta, *Multiple-Domain Optimal Control*, PhD thesis,
CTU Prague, 2023.

```
minimize    ½ xᵀ H x + fᵀ x                      (thesis eq. 3.1)
subject to  lb  ≤  x  ≤ ub       box constraints   (n)
            lbA ≤ A x ≤ ubA      affine constraints (m)
```

QP: `H ≻ 0`. LP: `H = 0`. Missing bounds are `±inf`. Equalities are written
as `lb == ub`.

Contents: 1 Requirements · 2 Design decisions · 3 Architecture ·
4 Face factor (method–update synergy) · 5 Static memory ·
6 Algorithm specification · 7 Phases · 8 Testing and benchmarking ·
9 Thesis errata

---

## 1. Quality requirements

| Requirement | How it is designed in | How it is checked |
|---|---|---|
| **Efficient** | One face factor serves every step of the method (§4); each active-set change is an O(n²) or cheaper update; JIT-compiled kernels work in place on the workspace | Benchmarks from Phase 2 on (time, iterations, updates vs refactorizations) against quadprog, HiGHS and OSQP |
| **Static memory** | All arrays are allocated once in `Solver` setup, sized by a closed-form footprint (§5); `solve()` allocates no arrays | A `tracemalloc` test checks that peak allocation in `solve()` stays below a constant independent of n |
| **Reliable** | Never raises on numerical trouble: returns a `Status` and the best feasible iterate. Deterministic. Finite iteration cap. Dependent-row detection. Refactorization on drift. Stall fallback | Every `OPTIMAL` result in tests passes the KKT oracle; Hypothesis property tests; the update path is checked against a reference factor; coverage ≥ 90 % |
| **Easy to use** | `solve_qp` / `solve_lp` one-liners; separate `presolve()` whose result goes straight into the solver; `Solver` for repeated (MPC) solves with warm start; documented multiplier signs; `qpsolvers` backend | Doctests; typed public API |
| **Modular, maintainable, testable** | Layers with one-directional imports. One engine routine for QP, LP and Phase I. One factor class with five operations. Small kernel set reused by all operations | Unit tests per layer; `ruff` + `mypy --strict` in CI |

## 2. Design decisions

| ID | Decision | Reason |
|---|---|---|
| D1 | Python ≥ 3.15. Runtime dependencies: **numpy + numba**. scipy is for tests only | scipy's BLAS wrappers copy any strided view, measured at 720 KB per call for n_F = 300, which breaks static memory. Numba kernels work in place on views of the workspace: 0 bytes allocated, 0.36 ms vs 1.9 ms for scipy at n_F = 800 |
| D2 | Dense first; sparse/MINRES is optional (Phase 8) | The thesis targets n, m ≤ 1000, dense |
| D3 | **One face factor `W = [R | X]` plus `R_S`** serves the Newton step, the projection, the multipliers and the LP mode (§4) | Synergy between the method and the updates: one storage, one kernel set, no factor ever out of date |
| D4 | Projection is done in the **H-metric**: after an activation, the direction is re-solved on the new face with the updated factor | It gives exactly the Newton direction of the new face, the multipliers, and `Hd` with no extra mat-vec. The thesis' Euclidean projection would need a second factor (§4.4) |
| D5 | Multiplier convention: `Hx + f + lam_x + Aᵀlam_A = 0`; `≥ 0` at an upper bound, `≤ 0` at a lower bound | Same as OSQP. Thesis µ maps as `lam = µ_upper − µ_lower` |
| D6 | Unified constraint index 0…n+m−1 and an `int8` working-set array | Vectorized breakpoints and release logic |
| D7 | Tolerance defaults depend on dtype (float64 `1e-9`, float32 `1e-4`) and are scaled by the data | 1e-9 can't be reached in float32 |
| D8 | Correct first: a dense **reference factor** (numpy, refactorizes on every operation) has the same interface as the face factor and serves as its test oracle | The update path can be checked operation by operation |
| D9 | **One engine routine, no strategy classes.** `engine.run()` solves the user QP, the user LP and the Phase I LP. The differences follow from the data: the face metric (H, or identity when `H is None`) sets the step rule, and `max_release` sets how many constraints a release may free | LP *is* the engine. Phase I is just one more call to it, so a phase layer would duplicate it |
| D10 | Public surface: `Problem`, `Options`, `Result`, `Status`, `solve_qp`, `solve_lp`, `Solver`, `presolve`, `PresolvedProblem`, `PresolveOptions`, `kkt_residuals`, `testing`. Everything else lives in `nppro._core` | Internals stay free to change |
| D11 | **Presolve is a separate, explicit step.** `nppro.presolve()` returns a `PresolvedProblem` that the solver accepts in place of a `Problem`. The solver never presolves. At solve time only an O(n+m), allocation-free data map runs (new bounds in, multipliers out) | Presolve cost stays out of the solve call. It can run once at setup, or offline before deployment |

## 3. Architecture

```
src/nppro/
  __init__.py _typing.py problem.py options.py result.py kkt.py testing.py   ✅ Phase 0
  api.py            solve_qp, solve_lp, Solver – the pipeline below         (P2→P4)
  presolve.py       presolve(), PresolvedProblem, PresolveOptions,
                    PresolveMap (data map + postsolve) (Sec. 3.1)          (P5)
  _core/
    workspace.py    all buffers, footprint formula, ws codes (§5)           (P1)
    kernels.py      numba kernels (§4.4)                                    (P1)
    face.py         FaceFactor: reset, solve, fix_var, free_var,
                    add_row, remove_row; metric H or identity               (P1)
    reference.py    ReferenceFaceFactor – dense numpy test oracle           (P1)
    rules.py        pure functions: breakpoints (3.22), residuals (3.32),
                    proportioning test (3.35), release selection (3.36)    (P2)
    engine.py       run(): the active-set loop (§6.3)                       (P2)
    start.py        feasible_start(): clip, else Phase I LP via run()       (P4)
tests/  benchmarks/  examples/
```

### Public API and pipeline

```python
import nppro

# once – at setup or offline (O(nnz), allocates)
pre = nppro.presolve(problem, nppro.PresolveOptions())
pre.status, pre.stats              # e.g. INFEASIBLE found statically; rows removed
pre.save("mpc_problem.npz")        # optional: ship the presolved problem

# setup – allocates the workspace for the reduced sizes
solver = nppro.Solver(pre, nppro.Options())     # or Solver(problem): no presolve
res = solver.solve()                            # result in ORIGINAL variables
res = solver.update(f=f_k, lb=lb_k, ubA=ubA_k).solve()   # original-space data

# one-shot convenience (setup and solve together; presolve is opt-in)
res = nppro.solve_qp(H, f, A=A, lb=lb, ub=ub, lbA=lbA, ubA=ubA, presolve=False)
```

What runs where:

```
nppro.presolve()   [once]        structural analysis of A  → PresolvedProblem
Solver(...)        [setup]       Workspace, JIT warm-up, initial data map
solve()            [every call]  map data (O(n+m)) → feasible_start → engine.run
                                 → postsolve map (O(n+m))
                                        │                 ▲
                                        └── engine.run ───┘  (Phase I LP, only if needed)
```

Import direction: `api → start → engine → rules, face → kernels`.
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
W   = [ R | X ]   R: n_F × n_F upper triangular, RᵀR = H̄
                  X: n_F × k,  RᵀX = Āᵀ           (X = R⁻ᵀĀᵀ)
R_S               k × k upper triangular, R_SᵀR_S = XᵀX = Ā H̄⁻¹ Āᵀ   (Schur complement)
```

`R` and `X` share rows: row `r` of `W` belongs to the free variable at factor
position `r` (`perm[r]`). Every row operation on the Hessian factor therefore
carries the constraint factor along at no extra bookkeeping. This is the
structural link the thesis exploits with its "reduction / augmentation" and
"row update / downdate" (Sec. 3.2). Here they are one operation, not two.

### 4.2 Operations

| Operation | Method event | What happens | Cost |
|---|---|---|---|
| `solve(g_F)` | Newton direction, projected direction, multipliers | `w = R⁻ᵀ(−g_F)`; `R_SᵀR_S λ = Xᵀw`; `d = R⁻¹(w − Xλ)`; `(Hd)_F = −g_F − Āᵀλ` | O(n_F² + n_F k + k²) |
| `fix_var(i)` | box constraint becomes active (step) | Delete column `p = pos[i]` of `R`. Givens rotations on rows `p…n_F−1` of `W` restore triangularity of `R` and transform `X` with them. The dropped last row `x_drop` of `X` gives the downdate `R_S ← downdate(R_S, x_drop)` | O((n_F−p)(n_F−p+k) + k²) |
| `free_var(i)` | box constraint released (proportioning) | Append at position n_F: `Rᵀu = H[F,i]`, `v = √(H_ii − uᵀu)`, new `X` row `x = (A[W_A,i] − Xᵀu)/v`, then `R_S ← update(R_S, x)` | O(n_F² + n_F k + k²) |
| `add_row(j)` | affine constraint becomes active (step) | `z = R⁻ᵀ A[j,F]` becomes a new column of `X`; `R_S` is bordered: `R_Sᵀt = Xᵀz`, `ρ² = zᵀz − tᵀt`. If `ρ² ≤ τ_dep²·zᵀz` the row is **dependent**: mark it `DEPENDENT` and leave the factor unchanged | O(n_F² + n_F k + k²) |
| `remove_row(j)` | affine constraint released | Delete column `q` of `X` and of `R_S`; Givens restore `R_S` | O(n_F k + k²) |
| `reset(ws)` | start, refactorization | In-place Cholesky of `H[F,F]` into `R`, then `X = R⁻ᵀĀᵀ` and `R_S = chol(XᵀX)` | O(n_F³/3 + n_F² k + n_F k² ) |

**Identity metric (LP mode, Phase I).** With `H = 0`, the factor runs with
`R ≡ I` (not stored): `X = Āᵀ`, `fix_var` just drops row `p` of `X`,
`free_var` appends a row, and `solve` returns the projected steepest descent.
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
  the "projected direction" is one `solve` with the factor that `fix_var`/
  `add_row` has just updated. These updates are needed for the next Newton
  step in any case, so nothing is computed twice.
- `solve` returns `λ`, so the multipliers (Alg. 5 line 9) come for free. At
  the face minimizer they are exact, and they are constant along the face.
  No least-squares solve is needed.
- `solve` also returns `(Hd)_F = −g_F − Āᵀλ`, so no `H·d` mat-vec is needed
  and the (3.31) problem disappears.
- The exact step on a Newton direction is always `γ = 1`, so (3.26) is not
  needed on the QP path. It survives only in the optional Euclidean variant.
- The inner/outer split collapses into one loop: every iteration does one
  `solve`, then either a step with activations or a proportioning release
  (§6.3).

**Trade-off.** In a box-only pass, the thesis' Euclidean projection
(zero `d_i`, O(n_F)) is cheaper than a re-solve (O(n_F²)). However, the factor
must absorb each `fix_var` before the next Newton step anyway, which costs
O((n_F−p)²) per change. The re-solve adds at most one triangular-solve pair
per activation and buys an exact Newton direction. An option
`expansion="euclid_box"` (thesis behaviour for passes with `k = 0`, no extra
memory) is benchmarked against the default `"newton"` in Phase 6.

### 4.4 Kernel set (reused by every operation)

| Kernel | Used by |
|---|---|
| `trsv_upper(W, nF, x)` / `trsv_upper_T(...)` – in place on a strided block | `solve`, `free_var`, `add_row`, `R_S` solves |
| `givens_rows(W, r, c0, c1)` – rotate rows r, r+1 over a column range | `fix_var` (R and X together), `remove_row` (R_S), `R_S` update |
| `delete_column(T, p, n)` – shift columns left, then `givens_rows` sweep | `fix_var` (R), `remove_row` (X, R_S) |
| `rank1_update(R_S, k, x)` / `rank1_downdate(...)` (LINPACK `dchud`/`dchdd` style, breakdown flag) | `free_var`, `fix_var` |
| `cholesky_inplace(W, nF)` | `reset`, refactorization |
| `gemv_block(...)` – `Xᵀw`, `Xλ`, `A[:,F] d` on index maps | `solve`, steps |

All kernels use `@njit(cache=True)`, take buffers plus active sizes, and never
allocate. The float32 and float64 specializations compile once per dtype.

### 4.5 Factor ordering and refactorization policy

- **LIFO positions:** `free_var` appends at the end. Recently freed variables
  are the most likely to be fixed again, and deleting near the end is cheap.
- **Refactor** (`reset` into the same buffers) after `Options.refactor_every`
  updates, or when a cheap residual check `‖H̄d + g_F + Āᵀλ‖` (one mat-vec,
  every `check_every` solves) exceeds the drift tolerance, or when a downdate
  breaks down.
- **Batch rule:** when proportioning releases `r` constraints at once and the
  estimated update cost exceeds the `reset` cost, refactor instead.

## 5. Static memory

### 5.1 Footprint (known before solving)

Let `n' = n + 1` (one extra slot for the Phase I slack κ) and `p = min(m, n')`
(an upper bound on the independent active affine rows). With item size `s`
(8 or 4 bytes):

| Buffer | Shape | Purpose |
|---|---|---|
| `W` | `n' × (n' + p)` | face factor `[R | X]` |
| `RS` | `p × p` | Schur factor |
| `x, g, d, hd, w, tmp` | `6 × n'` | iterate, gradient, direction, `Hd`, solve work |
| `y, dy, r` | `3 × m` | `Ax`, `A d`, Phase I direction `r` |
| `lam, t` | `2 × p` | multipliers on factor rows, solve work |
| `lam_x, lam_A` | `n + m` | output multipliers |
| `ws` | `n' + m` (int8) | working set |
| `perm, pos, rows` | `2n' + p` (int32) | factor position ↔ variable, X column → row |

```
bytes = s·(n'(n'+p) + p² + 6n' + 4m + 2p + n) + (n'+m) + 4(2n'+p)
```

For n = m = 1000: 24 MB in float64, 12 MB in float32. `Workspace.nbytes(n, m,
dtype)` returns this before anything is allocated, and
`Solver.memory_footprint` reports it after setup.

### 5.2 Rules

- `Solver.__init__` allocates the `Workspace` for the sizes of the problem it
  receives (the reduced sizes for a `PresolvedProblem`) and JIT-warms the
  kernels. It does not presolve. `solve()` and `update()` allocate no arrays.
- `Result` arrays are read-only views of the solver's output buffers. They
  are valid until the next `solve()`; `Result.copy()` keeps them. The one-shot
  functions return copies.
- Presolve reductions depend on the structure of `A` only (Phase 5), so
  `update(f=…, lb=…, ubA=…)` never changes buffer sizes. Fixed variables are
  handled as `FIXED` working-set entries, not eliminated.
- Phase I and Phase II share the same buffers. κ uses slot `n`, and the
  Phase I column `r` is applied implicitly, without forming `[A | r]`.
- Warm start: if `H` and `A` are unchanged, the final face factor of the
  previous solve is reused as is. In MPC this skips the initial factorization
  entirely.
- Kernels are verified allocation-free in tests (`tracemalloc`, see §8).

## 6. Algorithm specification

### 6.1 Notation

`g = Hx + f`, `y = Ax`, `F`, `W_A`, `k`, `n_F` as in §4.1. `s = max(1,
‖f‖∞, ‖g‖∞)` scales the tolerances.

### 6.2 Multipliers and residuals (3.32)

From `solve`: `λ_A[W_A] = λ`, `λ_A[j] = 0` otherwise. For fixed variables,
`λ_x[i] = −(g + Aᵀλ_A)[i]`, `i ∉ F`. Free residual: `φ = g_F + Āᵀλ =
−(Hd)_F` (QP) or `−d_F` (LP). Chopped residual `β`: the wrong-sign parts of
`λ_x` and `λ_A` (`< 0` at UPPER, `> 0` at LOWER; 0 for FIXED and DEPENDENT).
The thesis' `φ_y` is identically zero, so both proportionality tests use
`‖φ‖`.

### 6.3 `engine.run` (Alg. 4 + Alg. 5, unified)

Signature: `run(data, x, ws, face, work, opts) → status`. `data` holds
`H` (or `None`), `f`, `A`, the bounds and an optional implicit extra column
`r` (Phase I only). `x` must be feasible. The engine does not know whether it
is running Phase I, an LP or a QP.

```
face.reset(ws) unless reusable;  g ← Hx + f;  y ← Ax + r·x_κ
γ_max ← 1 if face.metric is H else ∞
for it in 1 … max_iter:
    if the last step was a full step without blocking:       # at face minimizer
        d ← 0; reuse λ                                       # λ is constant on a face
    else:
        d_F, λ, Hd_F ← face.solve(g_F)                       # §4.2 (LP: identity metric)
    λ_x, λ_A, φ, β ← multipliers(...)                        # §6.2
    if ‖φ‖∞ ≤ tol_d·s and ‖β‖∞ ≤ tol_d·s:  return OPTIMAL
    if release.test(φ, β):                                   # (3.35), §6.4
        release.apply(...) → face.free_var / face.remove_row
        continue
    dy ← A[:,F] d_F
    α, blocking ← breakpoints over FREE box and inactive affine (3.22)
    step ← min(γ_max, α);  if step = ∞: return UNBOUNDED
    x += step·d;  y += step·dy;  g_F += step·Hd_F;  g_¬F += step·H[¬F,F] d_F   (QP)
    if step = α:                                             # blocked
        for c in blocking (ties within τ_tie): snap; face.fix_var / face.add_row
return MAX_ITER
```

Mapping to the thesis: a run of consecutive "blocked" iterations is the
projected line search (Alg. 4), with H-metric projection. A release is
proportioning (Alg. 5 lines 17–27). Each iteration costs one `solve` plus O(1)
factor operations. `Result.iterations` counts solves; `Result.updates` and
`Result.refactorizations` count factor work.

**Termination.** Each iteration either strictly decreases the objective, or
grows the face (at most n + m times in a row), or releases with a
wrong-sign multiplier. Degenerate cycling is handled by §6.4 and the stall
rule.

### 6.4 Release rule (one function in `rules.py`)

- **Test (3.35):** release box constraints if `Γx‖φ‖ < ‖β_x‖`, and
  affine rows if `Γy‖φ‖ < ‖β_A‖`.
- **Selection (3.36):** take the constraints with `β ≠ 0`, ordered by
  `|β|`, and release at most `max_release` of them. `max_release = ∞` (all,
  as in the thesis) is the QP default. `max_release = 1` is the LP default,
  because `φ = 0` at a vertex and releasing everything would break the
  vertex-to-vertex progress. Phase 4 benchmarks against HiGHS confirm or
  change the LP default.
- **Anti-cycling:** after `N_stall` zero-length steps, selection switches to
  the lowest index (Bland's rule) with `max_release = 1`. If an iteration
  neither moves nor changes `ws` and `β = 0`, return `NUMERICAL_ERROR`.
- `DEPENDENT` rows are re-tested with `add_row` whenever something is released.

### 6.5 `feasible_start` (Phase I, 3.6–3.8)

The thesis' four cases reduce to one formula plus one engine call:

```
x_c ← clip(x₀, lb, ub)                     # cases "no constraints" and "box only"
r   ← clip(A x_c, lbA, ubA) − A x_c        # constraint violation, kept in workspace
if r = 0:  return x_c, ws(x_c)             # feasible (also the warm-start case)
run(data = (H=None, f=e_κ, A, r, bounds + 0 ≤ κ ≤ 1),
    x = (x_c, κ=1), ws = ws(x_c) ∪ {κ at upper})          # LP (3.8), same workspace
if κ* > tol_p:  return INFEASIBLE
return x*, ws* without κ                    # the working set seeds the second run
```

The linear-system case (3.7) is dropped: it is an optimization of the same
result, and it would be a second code path. Phase 6 brings it back only if
benchmarks show the Phase I LP matters.

## 7. Implementation phases

Dependencies: `0 → 1 → 2 → 3 → 4 → 5 → 7`, with `3 → 6 → 7`. Phase 8 is
optional.

### Phase 0 – Foundations ✅ (`17a0a67`)

`Problem`, `Options`, `Result`/`Status`, KKT oracle, planted QP/LP
generators, 41 tests, CI.

### Phase 1 – Workspace, kernels, face factor

- Runtime dependency `numba`; scipy moves to the test group (D1).
- `workspace.py`: the buffers of §5.1, `nbytes()`, views by active size.
- `kernels.py`: the kernel set of §4.4. Settle the memory layout
  (row- vs column-major `W`) by micro-benchmark, because `givens_rows` wants
  rows and `trsv_upper_T` wants columns.
- `face.py`: `FaceFactor` with the operations of §4.2, Hessian and identity
  metrics, and dependency detection.
- `reference.py`: `ReferenceFaceFactor` (numpy, rebuilds on every operation).
- **Tests:**
  - Hypothesis state machine: random sequences of the five operations, with
    `solve` results equal to the reference after every step, in float64 and
    float32, with cond up to 1e10.
  - Dependent rows detected; downdate breakdown triggers a refactorization.
  - Zero array allocation in every kernel and operation (`tracemalloc`).

### Phase 2 – Box-QP engine and first public API

- `rules.py` (box breakpoints, residuals, proportioning, release
  selection) and `engine.run` (§6.3 with `m = 0`). The ws codes live in
  `workspace.py`.
- `api.solve_qp` for box-only problems (`m > 0` raises
  `NotImplementedError` with a clear message).
- `Options`: dtype-dependent tolerances (D7), `max_iter` default
  `5(n+m)+50`, `refactor_every`, `check_every`, `expansion`.
- `Result`: `working_set`, `updates`, `refactorizations`.
- `benchmarks/run.py` (random box-QP, box-MPC; nppro vs quadprog, HiGHS,
  OSQP) with JSON output.
- **Done when:** planted box-QPs up to n = 500 match `x*` and the KKT oracle,
  `solve()` is allocation-free, and a baseline benchmark is committed.

### Phase 3 – Affine constraints

- `add_row`/`remove_row` wired into the engine, affine breakpoints,
  `DEPENDENT` handling, independent Γx/Γy tests.
- Tests start from a known feasible point.
- **Tests:** mixed constraints, equalities, degenerate multipliers,
  duplicated rows, `m ≫ n`, the stall path.

### Phase 4 – LP mode, Phase I, `Solver`

- LP through the same `engine.run`: identity metric, `max_release = 1`,
  `UNBOUNDED`.
- `start.py` (§6.5) in the shared workspace, including the implicit column
  `r` in the kernels (`y = Ax + rκ`).
- `solve_lp`, `solve_qp` from any `x0`; `Solver(problem, options)` with
  `solve()`, `update(f, lb, ub, lbA, ubA)`, `memory_footprint`, and factor
  reuse across solves.
- Generators `random_infeasible` and `random_unbounded_lp`.
- **Tests:**
  - LP vs HiGHS (optimal, infeasible, unbounded).
  - Warm-started MPC-like sequences need fewer iterations and allocate
    nothing.

### Phase 5 – Presolve as a separate step (Sec. 3.1)

Presolve is split into a structural part, which runs once in
`nppro.presolve()`, and a data map, which runs in `solve()`/`update()` at
O(n+m) with no allocation:

| Reduction | Structural part (once, from `A`) | Data map (each solve) | Postsolve (each solve) |
|---|---|---|---|
| Empty rows | find rows with no non-zeros, drop them | check `lbA_j ≤ 0 ≤ ubA_j`, else `INFEASIBLE` | `lam_A_j = 0` |
| Singleton rows | record `(j, k, a_jk)`, drop row `j` | merge `lbA_j/a`, `ubA_j/a` into the bounds of `x_k` (swapped if `a < 0`); remember which bound binds | if the row bound was binding, move `lam_x_k` to `lam_A_j = lam_x_k / a_jk` |
| Row normalization | `‖A_j‖`, store `A_j/‖A_j‖` in the reduced `A` | scale `lbA_j`, `ubA_j` by `1/‖A_j‖` | `lam_A_j = lam_scaled / ‖A_j‖` |
| Bound compatibility | – | `lb ≤ ub`, `lbA ≤ ubA`, else `INFEASIBLE` | – |
| Bound tightening (3.2)–(3.5) | infeasibility check on the data given to `presolve()` | not repeated (O(nnz)) | – |

- `PresolvedProblem` holds the reduced `Problem`, the `PresolveMap` (index
  arrays and scales, all fixed-size) and `stats`. It is immutable and has
  `save()`/`load()` (`.npz`), so presolve can run offline.
- `PresolveOptions` switches each reduction on or off.
  `Options.presolve` from Phase 0 is removed: the solver never presolves,
  and the one-shot functions take a `presolve=` argument (default `False`).
- **Tests:**
  - `Solver(presolve(p))` and `Solver(p)` give the same `x`.
  - Postsolved multipliers pass the KKT oracle on the original problem.
  - `update()` through the map equals presolving the updated problem from
    scratch.
  - `solve()` on a `PresolvedProblem` is allocation-free, and its time
    differs from `Solver(p)` only by the O(n+m) map.
  - `save`/`load` round trip.

### Phase 6 – Performance tuning

- Cost-model batch rule, `refactor_every`/`check_every` defaults, and
  validation of the LIFO ordering.
- Benchmark `expansion="newton"` vs `"euclid_box"` (§4.3).
- Profile and tune the kernels (layout, loop order, `fastmath` off for
  reproducibility).
- **Done when:** the defaults are justified by the benchmark data in
  `benchmarks/results/`.

### Phase 7 – Robustness and external benchmarks

- `qpsolvers` backend; `qpbenchmark` runs on the Maros–Mészáros subset (PD,
  n, m ≤ 1000; the thesis solves 15/19) and the MPC set (the thesis solves
  58/64).
- Optional Ruiz equilibration (structure-only, so static memory still holds).
- float32 runs and a non-blocking benchmark CI job.

### Phase 8 – Optional extensions

- Packed triangular storage for `R` (halves `W`).
- An embedded C port of the kernels (the same in-place, fixed-size design).
- Sparse KKT with MINRES (3.18)–(3.19).
- The speed-profile QP (2.16) with `c_f` bisection as an example.

## 8. Testing and benchmarking

- **Oracle:** every `OPTIMAL` result passes `kkt_residuals`. QP solutions must
  also match the planted `x*`.
- **Factor equivalence:** `FaceFactor` vs `ReferenceFaceFactor` after every
  operation (Hypothesis state machine).
- **Static memory:** after setup, `tracemalloc` peak during `solve()` stays
  below a fixed small bound, independent of n (checked for n = 50 and
  n = 500).
- **Property tests:** sizes, conditioning, degeneracy, equality share,
  infinite-bound share, dtype.
- **Regression set** in `tests/data/`.
- **Benchmarks:** JSON with time, iterations, updates, refactorizations and
  residual, per phase.

## 9. Thesis errata and ambiguities

| # | Location | Issue | Resolution |
|---|---|---|---|
| E1 | (3.26) | Minus sign missing in the exact step | `γ = −dᵀg/dᵀHd`. Only the optional Euclidean variant needs it; Newton steps have `γ = 1` |
| E2 | Alg. 5 line 6 | Condition `0 = d·g` is inverted | Unified loop (§6.3): a release happens only through the proportioning test |
| E3 | Alg. 5 line 9 | `Z_xᵀAᵀλ = −Z_xᵀg` is overdetermined | `λ` comes from the face solve, exact and constant on the face (§4.3) |
| E4 | (3.32), (3.35b) | `φ_y ≡ 0` | Both tests use `‖φ‖` (§6.2) |
| E5 | Alg. 2 vs Alg. 3 | **R̄₀ denotes two different factors**, which clash between the inner and outer loop | A single face factor with H-metric projection (§4) |
| E6 | (3.31) | The `Hd` update is valid only for box-only steps | `(Hd)_F = −g_F − Āᵀλ` comes out of `solve` |
| E7 | Phase II with H = 0 | Not specified | Same `engine.run` with identity metric, `max_release = 1`, Bland fallback |
| E8 | Phase II | Dependent active rows are not discussed | `DEPENDENT` state, detected in `add_row` and at downdate breakdown |
| E9 | (3.36) | Releasing everything can cycle | Stall rule (§6.4) |
| E10 | Sec. 3.1 | Postsolve for implied bounds and fixed-variable elimination conflicts with static memory | Detection only; fixed variables stay in `ws` as `FIXED` |
