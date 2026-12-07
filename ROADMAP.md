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

QP: `H ≻ 0` (strictly convex, as in the thesis). LP: `H = 0`. Missing bounds
are `±inf`; equalities are `lbA[j] == ubA[j]` (or `lb[i] == ub[i]`).

Contents: 1 Requirements · 2 Design decisions · 3 Architecture ·
4 Algorithm specification · 5 Factor management (inner vs. outer loop) ·
6 Phases · 7 Testing and benchmarking · 8 Thesis errata

---

## 1. Quality requirements

| Requirement | How it is designed in | How it is checked |
|---|---|---|
| **Efficient** | NPPro keeps Newton steps few through projection and proportioning. Three factors are maintained by O(n²) updates instead of O(n³) refactorization (§5). LAPACK/BLAS through scipy. No per-iteration reallocation in the inner loop. Kernels sit behind a backend interface, so a compiled backend can be dropped in | Benchmarks from Phase 2 on (time, iterations and factor-update counts vs quadprog, HiGHS, OSQP); performance-regression job in CI |
| **Reliable** | `solve` never raises on numerical trouble: it returns a `Status` plus the best feasible iterate. Bad input raises `ValueError` up front. Deterministic. Finite iteration caps on both loops. Dependent-constraint detection, periodic refactorization, a stall fallback | Every `OPTIMAL` result in tests is checked by the KKT oracle. Hypothesis property tests on planted-solution problems (degenerate, ill-conditioned, dependent, infeasible, unbounded). Update-vs-refactor equivalence tests. Coverage ≥ 90 % |
| **Easy to use** | One-call `solve_qp` / `solve_lp`, `None`/`±inf` for missing bounds. `Result.ok`, `status`, `message`, documented multiplier signs. Reusable `Solver` with warm start for MPC. `qpsolvers` backend | Doctest examples; typed public API |
| **Modular, maintainable, testable** | Layers (§3) with one-directional imports. Strategy objects for direction and release rules (QP vs LP). Private `_core` package. Every function cites its thesis equation | Unit tests per layer; `ruff` + `mypy --strict` in CI |

## 2. Design decisions

| ID | Decision | Reason |
|---|---|---|
| D1 | Python ≥ 3.15. Runtime dependencies: **numpy + scipy** | numpy has no triangular solve, and that is O(n³) through `np.linalg.solve`. `scipy.linalg` gives LAPACK `potrf`/`trtrs` and BLAS. This replaces the earlier "numpy only" plan |
| D2 | **Dense first.** Sparse/MINRES is optional (Phase 8) | The thesis targets n, m ≤ 1000, dense and strictly convex |
| D3 | Factors are stored in **Cholesky form** (`LLᵀ`, lower). The thesis UDU/dyadic-reduction updates are realised as Givens-based Cholesky updates | LAPACK has Cholesky, not UDU. It's mathematically equivalent (R = Lᵀ/diag, D = diag²). The square-root-free form only matters for a future embedded C port |
| D4 | **Correct first, then fast.** Phase 1–5 refactorize, but behind the same factor objects that Phase 6 makes incremental | The equivalence tests in Phase 6 need a trusted reference |
| D5 | Multiplier convention (OSQP-style): `Hx + f + lam_x + Aᵀlam_A = 0`, `lam ≥ 0` at an active upper bound, `≤ 0` at an active lower bound, `0` if inactive | Matches common solvers. Thesis µ maps as `lam = µ_upper − µ_lower` |
| D6 | **Unified constraint index** 0…n+m−1: box constraints first, then affine. One `int8` state array holds the working set | Vectorized breakpoints, release logic and warm start over both kinds at once |
| D7 | Tolerances depend on dtype: the `Options` tolerances default to `None` and resolve to float64 `1e-9`, float32 `1e-4`, scaled by the data | The Phase 0 fixed `1e-9` can't be reached in float32 (changed in Phase 2) |
| D8 | Precision follows `Problem.dtype` end to end; the KKT oracle always uses float64 | Single precision for embedded use, as in the thesis |
| D9 | Strategy objects: `NewtonDirection` (QP) / `SteepestDirection` (LP), `ProportioningRelease` (QP) / `SingleRelease` (LP) | One engine serves QP, LP and the Phase I LP (3.8) |
| D10 | Public surface: `Problem`, `Options`, `Result`, `Status`, `solve_qp`, `solve_lp`, `Solver`, `kkt_residuals`, `testing`. Everything else lives in `nppro._core` | Freedom to refactor internals |

## 3. Architecture

### Package layout

```
src/nppro/
  __init__.py   _typing.py   problem.py   options.py   result.py   kkt.py   testing.py   ✅ Phase 0
  api.py                     solve_qp, solve_lp, Solver                          (P2→P4)
  _core/
    state.py                 SolverState: x, y=Ax, g, ws, counters               (P2)
    workset.py               ws codes, free set F, active rows, snapping         (P2)
    factors/
      cholesky.py            factor, solves, append, delete, rank-1 up/down      (P1, P6)
      hessian.py             HessianFactor  – L_H of H[F,F]                      (P1, P6)
      gram.py                GramFactor     – L_P of Ā Āᵀ  (Euclidean)           (P1, P6)
      schur.py               SchurFactor    – L_S of Ā H̄⁻¹ Āᵀ (Newton)            (P1, P6)
    direction.py             NewtonDirection (3.15) / SteepestDirection (LP)     (P2, P4)
    linesearch.py            breakpoints (3.22), exact step (3.26–27), Alg. 4    (P2, P3)
    multipliers.py           λ by least squares, φ, β (3.32), stop (3.33)        (P2, P3)
    release.py               proportionality (3.35) + release (3.36) strategies  (P2, P4)
    engine.py                outer loop (Alg. 5, as corrected in §4.6)           (P2, P3)
    phase1.py                feasible start (3.6)–(3.8)                          (P4)
  presolve/
    steps.py                 individual reductions (Sec. 3.1)                    (P5)
    stack.py                 PresolveStack: apply / postsolve                    (P5)
tests/   benchmarks/   examples/
```

Import direction: `api → presolve, _core.engine → direction, linesearch, multipliers,
release → factors → cholesky`. Factors know nothing about the algorithm.

### Data flow

```
Problem ─▶ presolve ─▶ Phase I ─▶ Phase II engine ─▶ postsolve ─▶ Result
                         │  (LP mode of the same engine for case 3.8)
                         └─▶ INFEASIBLE
```

### Working-set encoding (D6)

`ws: int8[n+m]` with `FREE = 0`, `LOWER = −1`, `UPPER = +1`, `FIXED = 2`
(equality, never released), `DEPENDENT = 3`. A dependent row is active at a
bound but excluded from the factors because its row lies in the span of the
other active rows; its multiplier is 0 (§4.8). Derived index arrays:
`F = {i < n : ws[i] = FREE}` (free variables) and
`W_A = {j : ws[n+j] ∈ {LOWER, UPPER, FIXED}}` (active affine rows in the factors).

## 4. Algorithm specification

This section is the single source of truth for the implementation. It resolves
the thesis ambiguities listed in §8.

### 4.1 Notation

- `g = Hx + f` (gradient), `y = Ax`, `k = |W_A|`, `n_F = |F|`.
- `H̄ = H[F,F]`, `Ā = A[W_A, F]` (k × n_F). Directions are zero outside `F`.
- Factors (§5): `L_H Lᵀ_H = H̄`, `L_P Lᵀ_P = ĀĀᵀ`, `L_S Lᵀ_S = ĀH̄⁻¹Āᵀ`.

### 4.2 Newton direction on the face (3.15) – outer loop only

Solve `min ½dᵀH̄d + g_Fᵀd  s.t.  Ā d = 0` via the Schur complement (Alg. 2):

```
w   = L_H⁻¹ (−g_F)                       # trsv
X   = L_H⁻¹ Āᵀ                           # kept inside SchurFactor
λ_N = L_S⁻ᵀ L_S⁻¹ (Xᵀ w)                 # = S⁻¹ Ā H̄⁻¹ (−g_F)
d_F = L_H⁻ᵀ (w − X λ_N)                  # trsv
```

Cost with valid factors: O(n_F² + n_F k). If `|g_Fᵀd_F| ≤ ε‖g_F‖‖d_F‖` or
`d_F ≈ 0`, the iterate is already the face minimizer (3.17).

### 4.3 Projected direction (3.28)–(3.29) – inner loop

Euclidean projection onto the current face, using the **Gram** factor:

```
d_F ← d_F − Āᵀ L_P⁻ᵀ L_P⁻¹ (Ā d_F)       # O(n_F k + k²)
```

With no active affine rows (`k = 0`), this reduces to zeroing the newly fixed
components (pure NPP).

### 4.4 Multipliers and residuals (Alg. 5 line 9, eq. 3.32) – outer loop

Least squares on the free components, using the **Gram** factor:

```
λ_A[W_A] = −L_P⁻ᵀ L_P⁻¹ (Ā g_F)          # argmin ‖g_F + Āᵀλ‖
φ        = g_F + Āᵀ λ_A[W_A]             # free residual (only on F)
λ_x[i]   = −(g + Aᵀλ_A)[i]  for i ∉ F    # box multipliers of fixed variables
β        = wrong-sign part of λ_x, λ_A   # chopped residual; FIXED/DEPENDENT → 0
```

Wrong sign: `λ < 0` at UPPER, `λ > 0` at LOWER (D5). The thesis also defines a
free residual `φ_y` for affine rows, but it is identically zero (λ_j = 0 off
`W_A`). So both proportionality tests compare against the same `‖φ‖`.

### 4.5 Projected line search (Alg. 4, corrected) – inner loop

```
input: x, d (Newton), state; t = 0
loop (at most n+m times; each pass adds ≥ 1 constraint):
    dy  = A d                                        # O(m n_F)
    α   = min breakpoint over FREE box and inactive affine (3.22), clamp ≥ 0
    c1  = dᵀg ;  c2 = dᵀHd                           # Hd via §5.3
    γ   = −c1 / c2  if c2 > 0 else +∞                # sign fixed vs (3.26)
    if α = ∞ and γ = ∞:  return UNBOUNDED            # LP only
    β   = min(max(0, γ), α)                          # (3.27)
    x  += β d ;  y += β dy ;  g_F += β (Hd)_F         # g outside F: deferred, §5.3
    if β < α: stop                                    # minimizer inside segment
    activate every constraint with breakpoint ≤ α + τ_tie; snap x to the bound
    update GramFactor (§5)                            # eager
    record the changes for HessianFactor and SchurFactor   # lazy
    zero d on newly fixed variables; project d (4.3)
    if d ≈ 0 or dᵀg ≥ 0: stop                         # no descent left
    if Options.project_affine is False and an affine row was activated: stop  (§5.4)
```

### 4.6 Outer loop (Alg. 5, corrected)

```
x, ws ← Phase I ;  g ← Hx + f ;  factors.reset(ws)
for it in 1 … max_iter:
    factors.sync()                                    # apply lazy changes (§5)
    d, λ_N ← direction.compute(state)                 # 4.2 (QP) or −projected g (LP)
    if d is a descent direction (dᵀg < −ε‖g‖‖d‖):     # thesis line 6 had this inverted
        status ← projected_line_search(...)           # 4.5
        if status is UNBOUNDED: return
    g ← Hx + f   (full refresh, O(n²); or partial, §5.3)
    λ, φ, β ← multipliers(state)                      # 4.4
    if ‖φ‖∞ ≤ tol_d·s and ‖β‖∞ ≤ tol_d·s: return OPTIMAL
    release.apply(φ, β, ws)                           # 4.7
    if no move and no release: stall handling         # 4.8
return MAX_ITER
```

The scale is `s = max(1, ‖f‖∞, ‖g‖∞)`. The objective strictly decreases on
every move, and the same face cannot repeat without a release, so the loop
terminates. Stall handling covers the floating-point exceptions.

### 4.7 Proportioning and release (3.35)–(3.36)

- **QP (`ProportioningRelease`):** if `Γx‖φ‖ < ‖β_x‖`, release every box
  constraint with a non-zero `β` component. The affine test
  `Γy‖φ‖ < ‖β_A‖` works the same way, independently. This is the
  thesis rule.
- **LP (`SingleRelease`):** release only the constraint with the largest
  `|β|`. After `N_stall` steps of zero length, switch to the lowest index
  (Bland's rule) to prevent cycling. With H = 0 it is `φ = 0` at a vertex, so
  the proportionality test would always release everything, and releasing
  everything breaks the vertex-to-vertex structure.

### 4.8 Degeneracy and safeguards

- **Dependent rows:** when an affine row is about to enter the factors, the
  Gram append computes `‖r‖ = ‖(I − ĀᵀS_P⁻¹Ā)a_F‖`. If `‖r‖ ≤ τ_dep‖a_F‖`,
  the row is marked `DEPENDENT`. The same test runs when a Gram *downdate*
  (a box variable fixed) drives a pivot to `≤ τ_dep`. The affected row is
  then moved to `DEPENDENT` and deleted from the factors. When anything is
  released, `DEPENDENT` rows are re-tested at the next `sync()`.
- **Ties:** all constraints within `τ_tie = 10 · eps · scale` of the
  breakpoint are activated together, and `x` is snapped exactly to box bounds.
- **Stall:** if an outer iteration neither moves nor releases, force-release
  the largest `|β|`. If `β = 0`, return `NUMERICAL_ERROR` with the best
  iterate.
- **Limits:** `max_iter` defaults to `5(n+m) + 50`. Inner passes are at most
  `n + m`.

### 4.9 LP mode (`SteepestDirection`)

`d_F = −(g_F − Āᵀ S_P⁻¹ Ā g_F)`, which is the negative free residual `−φ`.
Only the Gram factor is needed. Since `c2 = 0`, the line search always goes
to the breakpoint. `α = ∞` with descent means `UNBOUNDED`. At a vertex
`d = 0`, so multipliers are computed and one constraint is released (4.7).

### 4.10 Phase I (3.6)–(3.8)

1. **No finite constraints:** `x_f = x₀`.
2. **Box only:** `x_f = clip(x₀, lb, ub)`.
3. **Finite constraints independent and ≤ n in total (3.7):** least-norm
   correction of `x₀` onto `{x_B = clip(x₀_B), Ax = clip(Ax₀)}`, via QR of
   `[P_xᵀ; A]ᵀ`. If the rank test fails, fall through to case 4.
4. **General (3.8):** LP over `(x, κ)` with `0 ≤ κ ≤ 1`, the constraint
   `lbA ≤ Ax + rκ ≤ ubA`, and `r = clip(A x_c, lbA, ubA) − A x_c`. It starts
   at `(x_c, 1)` and runs the LP mode of the engine. If `κ* > tol_p`, return
   `INFEASIBLE`.

First check whether `x₀` is already feasible, and skip Phase I if so (the
common warm-start case). The initial `ws` contains the constraints within
`tol_p` of a bound, with `x` snapped, plus all equalities. In case 4 the final
LP working set (minus the κ bound) seeds Phase II.

## 5. Factor management: inner vs. outer loop (review result)

**Finding.** The thesis writes **R̄₀** for two *different* matrices. In
Alg. 2 (Newton) it factors `S_N = ĀH̄⁻¹Āᵀ`. In Alg. 3 (projection) it factors
`S_P = ĀĀᵀ`. The "constraint factor updates" in Sec. 3.2 (rank-one
up/downdate with `z = (Āᵀ)_{i,W_y}`) are valid **only for S_P**. When a box
variable leaves `F`, `S_N` also changes, through `H̄⁻¹`. So one factor
cannot serve both loops, and naively updating "R̄₀" in the inner loop would
corrupt the next Newton step. A second problem: the cheap `Hd` update (3.31)
is valid only for box-only steps. Once an affine row is active, every
projection changes `d` on all free components.

**Resolution.** Keep three factors with different update policies:

| Factor | Matrix | Used by | Changes when | Update policy |
|---|---|---|---|---|
| `HessianFactor` L_H | `H[F,F]` | Newton (outer) | `F` changes | **Lazy.** Changes are queued during the inner loop and applied in `sync()` at the start of the next outer iteration |
| `GramFactor` L_P | `ĀĀᵀ` | projection (inner), multipliers (outer), LP direction | `F` changes → rank-one downdate/update with `a_i = A[W_A, i]`; `W_A` changes → append/delete | **Eager**, at every activation in the inner loop and every release in the outer loop |
| `SchurFactor` L_S | `ĀH̄⁻¹Āᵀ` | Newton (outer) | both `F` and `W_A` change | **Lazy**: recomputed in `sync()` from the updated L_H, or updated (§5.2) |

### 5.1 Why this is consistent

- The inner loop never touches L_H or L_S, so queued changes cannot clash with
  a half-updated factor.
- `sync()` applies the queued box deletions first and then the appends from
  releases, so L_H always describes the current `F`. L_S follows from L_H.
- Multipliers (4.4) and the LP direction (4.9) use L_P, which is always current.

### 5.2 Costs and when to refactor

| Operation | Update cost | Refactor cost |
|---|---|---|
| L_H: delete variable at factor position p | O((n_F − p)²) Givens | O(n_F³/3) |
| L_H: append variable (release) | O(n_F²) trsv | – |
| L_P: rank-one up/downdate (box change) | O(k²) | O(n_F k² + k³/3) |
| L_P: append/delete row (affine change) | O(n_F k + k²) / O(k²) | – |
| L_S: recompute from L_H | O(n_F² k + n_F k² ) | – |
| L_S: rank-one per box change (`w = H̄⁻¹e_i`, `S ← S − (Āw)(Āw)ᵀ/w_i`) | O(n_F² + k²) each | – |

Policies:

- **LIFO order in L_H:** released variables are appended at the end of the
  factor. Variables that were freed recently are the most likely to be fixed
  again, and deleting near the end is cheap.
- **Batch rule in `sync()`:** estimate the update cost from the queued
  changes. Refactor when it exceeds the refactor cost, or after
  `Options.refactor_every` updates (drift control).
- **L_S policy:** recompute when `k` is small or after many changes; use
  rank-one updates when `#changes < k`.

### 5.3 The `Hd` and gradient problem

- **Box-only inner step** (`k = 0`): `(Hd)_F ← (Hd)_F − H[F,i]·d_i` costs O(n_F)
  per newly fixed `i`. This is (3.31), restricted to `F`.
- **With active affine rows:** the projection changes all of `d_F`, so
  recompute `(Hd)_F = H[F,F] d_F` at O(n_F²). This is the same order as a
  Newton step with updated factors, so the thesis claim that projection is
  "substantially cheaper" holds only for box-only steps.
- **Gradient:** only `g_F` is needed inside the inner loop. The fixed
  components are refreshed once per outer iteration
  (`g_{¬F} = H[¬F,:]x + f`), not once per inner pass.

### 5.4 Open efficiency question (decided by benchmark in Phase 6)

When an affine row becomes active in the inner loop, continuing to project
costs O(n_F²) per pass and gives a non-Newton direction. Stopping and taking a
fresh Newton step costs about the same and gives a better direction.
`Options.project_affine` (default `True`, as in the thesis) switches between
the two. Phase 6 benchmarks pick the default.

## 6. Implementation phases

Dependencies: `0 → 1 → 2 → 3 → 4 → 5`, with `3 → 6` and `{5, 6} → 7`.
Phase 8 is optional.

### Phase 0 – Foundations ✅ (commit `17a0a67`)

`Problem`, `Options`, `Result`/`Status`, KKT oracle, planted QP/LP generators,
41 tests (98 % coverage), CI (ruff, mypy `--strict`, pytest on 3.15).

### Phase 1 – Factor objects and kernels (refactor-only)

- Add `scipy` to the runtime dependencies (D1).
- `factors/cholesky.py`: `factor`, `solve_lower`, `solve_upper` (LAPACK via
  `scipy.linalg`), plus stubs for `append`, `delete`, `rank1_update` and
  `rank1_downdate`.
- `HessianFactor`, `GramFactor`, `SchurFactor`, sharing one interface:

  ```python
  class Factor(Protocol):
      def reset(self, F: IntArray, W_A: IntArray) -> None: ...
      def queue(self, fixed: IntArray, freed: IntArray,
                rows_in: IntArray, rows_out: IntArray) -> None: ...
      def sync(self) -> None: ...        # Phase 1: always refactor
      @property
      def dependent(self) -> IntArray: ...
  ```

- Solves for §4.2, §4.3 and §4.4. Dependent-row detection by rank test (§4.8).
- Factors keep `perm` (factor position → variable index) for the LIFO
  ordering in Phase 6.
- **Tests:** compare against `numpy.linalg.solve`/`lstsq` on random
  well- and ill-conditioned problems (`cond` up to 1e10 in float64, 1e4 in
  float32), rank-deficient `Ā`, and `k = 0` and `n_F = 0` edge cases.

### Phase 2 – Box-QP engine (NPP) and first public API

- `state.py`, `workset.py`, `direction.NewtonDirection` (k = 0 path),
  `linesearch` (box breakpoints, exact step, O(n_F) `Hd` update),
  `multipliers` (k = 0), `release.ProportioningRelease`, `engine`.
- Feasible start by clipping. `api.solve_qp` for box-only problems; a
  `NotImplementedError` with a clear message when `m > 0`.
- `Options`: dtype-dependent tolerance defaults (D7), `max_iter` default,
  `refactor_every`, `project_affine` (introduced now, used in Phase 3).
- `Result` gains `working_set` (int8 copy of `ws`) for warm starts.
- `benchmarks/run.py`: problem families (random box-QP, box-MPC), solvers
  (nppro, quadprog, HiGHS, OSQP if available), and a JSON record of time,
  iterations and KKT residual.
- **Tests:** planted box-QPs (n ≤ 500, cond ≤ 1e8); every result passes the
  KKT oracle and matches `x*`. Degenerate cases (zero multipliers at bounds),
  float32, iteration counts compared with quadprog.
- **Done when:** all tests pass and a baseline benchmark is committed.

### Phase 3 – Affine constraints

- Full §4.2–§4.5 with `k > 0`, the Gram/Schur factors in refactor mode,
  affine breakpoints, `DEPENDENT` handling, and independent Γx/Γy tests.
- Tests use a **known feasible start**: the planted `x*` perturbed and pulled
  back into the feasible set.
- **Tests:** planted QPs with mixed constraints, equalities, degenerate
  multipliers, duplicated/dependent rows, and `n + m ≫ n`. The stall fallback
  is exercised.
- **Done when:** these solve to KKT tolerance with no `NUMERICAL_ERROR`.

### Phase 4 – LP mode, Phase I, warm start

- `SteepestDirection`, `SingleRelease` with Bland fallback, UNBOUNDED detection.
- `phase1.py`: the four cases of §4.10, feasibility short-cut, initial `ws`.
- `api.solve_lp`, `solve_qp` with arbitrary `x0`, and
  `Solver(problem, options)` with `solve()` and `update(f=…, lb=…, …)`. The
  solver keeps the last `x`/`ws` for warm start; factors are reused when only
  `f` or bounds changed.
- Generators: `random_infeasible` (adds a row contradicting the planted
  feasible set) and `random_unbounded_lp`.
- **Tests:** LPs vs HiGHS (optimal, infeasible, unbounded); QPs from
  infeasible starts; warm start reduces iterations on perturbed MPC-like
  sequences.

### Phase 5 – Presolve and postsolve (Sec. 3.1)

- Steps, each a class with `apply(problem) → problem` and
  `postsolve(x, lam_x, lam_A)`, pushed onto a `PresolveStack`:
  1. bound compatibility → `INFEASIBLE`
  2. empty rows (drop, or `INFEASIBLE`)
  3. fixed variables (`lb == ub`): eliminate them by shifting `f` and the
     row bounds; postsolve `lam_x = −(Hx+f+Aᵀλ)_i`
  4. singleton rows → box bounds; postsolve moves the multiplier back to the
     row when the row was the tighter bound
  5. row normalization; postsolve `lam_A = lam_scaled / ‖A_j‖`
  6. bound tightening (3.2)–(3.5), used for infeasibility detection only by
     default (`Options.tighten_bounds = False`). Implied bounds that become
     active need a non-trivial multiplier transfer.
- **Tests:** presolve on vs off gives the same `x`; postsolved multipliers
  pass the KKT oracle on the *original* problem.

### Phase 6 – Incremental factors (§5)

- Implement `append`, `delete` (Givens), `rank1_update` and `rank1_downdate`,
  with breakdown detection (a downdate breakdown means a dependent row, §4.8).
- Lazy `sync()` with LIFO ordering, the batch rule and `refactor_every`;
  eager Gram updates; L_S policy.
- **Tests:** after every random sequence of add/remove operations, the updated
  factor equals the refactorized one (Hypothesis state-machine test), and
  whole solves produce identical iterates in update and refactor modes.
- **Benchmarks:** wall time, update vs refactor counts, and the
  `project_affine` default (§5.4).

### Phase 7 – Robustness and external benchmarks

- `qpsolvers` backend wrapper and `qpbenchmark` runs: the Maros–Mészáros
  subset (PD Hessian, n, m ≤ 1000; the thesis solves 15/19) and the MPC set
  (the thesis solves 58/64).
- Ruiz equilibration (optional presolve step), float32 runs, profiling of hot
  spots, a non-blocking benchmark CI job.
- **Done when:** the thesis numbers are reached or every failure is
  documented with its cause.

### Phase 8 – Optional extensions

Sparse KKT path with MINRES and the augmented-Lagrangian preconditioner
(3.18)–(3.19); compiled kernels (Numba/C); upper-triangle Hessian storage;
the speed-profile QP (2.16) with bisection on `c_f` (Sec. 2.5) as an example.

## 7. Testing and benchmarking strategy

- **Oracle first:** every `OPTIMAL` result in any test must pass
  `kkt_residuals(...).is_optimal(tol)`. For QPs, `x` must also match the
  planted `x*`.
- **Layers:** factor kernels are tested against dense numpy; strategies are
  tested on hand-built states; the engine is tested end to end.
- **Property tests:** Hypothesis over sizes, conditioning, degeneracy,
  equality share and infinite-bound share; state-machine tests for the
  factor updates.
- **Regression set:** small fixed instances (including any past failures)
  stored in `tests/data/`.
- **Benchmarks:** `benchmarks/run.py` writes JSON (time, outer/inner
  iterations, factor updates vs refactors, residual), so the effect of each
  phase on efficiency is measurable.

## 8. Thesis errata and ambiguities, with resolutions

| # | Location | Issue | Resolution |
|---|---|---|---|
| E1 | (3.26) | Minus sign missing in the exact step | `γ = −dᵀg / dᵀHd` (§4.5) |
| E2 | Alg. 5 line 6 | Condition `0 = d·g` is inverted | Project iff `dᵀg < −ε‖g‖‖d‖` (§4.6) |
| E3 | Alg. 5 line 9 | `Z_xᵀAᵀλ = −Z_xᵀg` is overdetermined | Least squares through the Gram factor (§4.4) |
| E4 | (3.32), (3.35b) | `φ_y ≡ 0`, so the y-test degenerates | Both tests use `‖φ‖` of the free x-components (§4.4) |
| E5 | Alg. 2 vs Alg. 3, Sec. 3.2 | **R̄₀ denotes two different factors**; the row up/downdates are valid only for `ĀĀᵀ` | Three factors with lazy/eager policies (§5) |
| E6 | (3.31) | The `Hd` update is valid only for box-only steps | O(n_F) box update, O(n_F²) refresh otherwise, `project_affine` option (§5.3–5.4) |
| E7 | Phase II with H = 0 | "Subtle modifications" are not specified | LP mode (§4.9) with single release and Bland fallback (§4.7) |
| E8 | Phase II | Dependent active constraints are not discussed | `DEPENDENT` state, detected at append and at downdate breakdown (§4.8) |
| E9 | (3.36) | Releasing all wrong-sign constraints can cycle in degenerate cases | Stall fallback releases one (§4.8) |
| E10 | Sec. 3.1 bound tightening | Multiplier postsolve for implied bounds is not discussed | Default to detection only (Phase 5) |
