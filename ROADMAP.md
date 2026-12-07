# NPPro – Python implementation roadmap

Python implementation of **NPPro** (Newton Projection with Proportioning) for
LP/QP with box and affine constraints, following Chapter 3 of P. Otta,
*Multiple-Domain Optimal Control*, PhD thesis, CTU Prague, 2023.

Target problem (thesis eq. 3.1):

```
min_x  ½ xᵀHx + fᵀx
s.t.   x_lo ≤ x  ≤ x_hi        (box)
       y_lo ≤ Ax ≤ y_hi        (affine)
```

QP: `H ≻ 0` (strictly convex, as in the thesis). LP: `H = 0`.

## Quality requirements and how they are enforced

| Requirement | How it is designed in | How it is checked |
|---|---|---|
| **Efficient** | The NPPro algorithm itself (projection and proportioning keep Newton steps few); O(n²) factor updates instead of O(n³) refactorization (Phase 6); vectorized numpy with no per-iteration allocation (a preallocated `Workspace`); hot kernels behind a `linalg` backend interface, so a Numba/C backend can be swapped in without touching the algorithm | Benchmark suite from Phase 2 on (time and iterations vs quadprog, HiGHS, OSQP via `qpsolvers`); performance-regression job in CI |
| **Reliable** | `solve` never raises on numerical trouble: it returns a status and the best iterate. Bad input raises `ValueError` up front. Deterministic, finite iteration cap, periodic refactorization, guards for dependent constraints | Every `OPTIMAL` result is checked by the KKT oracle in tests; property-based tests (Hypothesis) on planted-solution problems, including degenerate, ill-conditioned, dependent, infeasible and unbounded families; coverage gate ≥ 90 % |
| **Easy to use** | One-call API with `None`/±∞ for missing bounds and equalities as `lbA == ubA`; `Result` with `status`, `message`, `ok` and documented multiplier signs; reusable `Solver` object for repeated (MPC) solves with warm start; `qpsolvers` backend | Doc examples run as tests (doctest); typed public API |
| **Modular, maintainable, testable** | Strict layers: data types → linalg kernels (pure functions) → active-set components (working set, line search, proportioning) → Phase I/II drivers → presolve/postsolve → public API. No global state. Docstrings cite thesis equations | Each layer has its own unit tests; `ruff` + `mypy --strict` in CI |

### Public API (target)

```python
import nppro

res = nppro.solve_qp(H, f, A=A, lb=lb, ub=ub, lbA=lbA, ubA=ubA)   # one-shot
res = nppro.solve_lp(f, A=A, lb=lb, ub=ub, lbA=lbA, ubA=ubA)
res.status, res.x, res.obj, res.lam_x, res.lam_A, res.iterations

solver = nppro.Solver(nppro.Problem(H, f, A, lb, ub, lbA, ubA), nppro.Options(...))
res = solver.solve()                     # reuses workspace and factorizations
res = solver.update(f=f_new, lb=lb_new).solve()   # warm-started (MPC)
```

Multiplier convention (OSQP-style): `H x + f + lam_x + Aᵀ lam_A = 0`, with
`lam ≥ 0` at an active upper bound, `lam ≤ 0` at an active lower bound and
`lam = 0` for inactive constraints.

## Guiding decisions

- **Get it right first, then make it fast.** The first working solver
  refactorizes from scratch every iteration. The factor-update machinery
  (dyadic reduction, augmentation) arrives in a later phase and is checked
  against the from-scratch path.
- **Dense first.** The thesis targets small, dense, strictly convex
  problems (n, m ≤ 1000). A sparse/MINRES path is an optional late phase.
- **Runtime dependency: `numpy` only.** `scipy`, `qpsolvers`, `highspy` and
  `pytest` are dev/test dependencies, used as reference oracles.
- **An independent KKT oracle (eq. 3.11) from day one.** Every test
  checks primal feasibility, stationarity, dual sign and complementarity,
  not just agreement with another solver.
- **Precision as a parameter** (`float64` by default, `float32` supported),
  because the thesis stresses single-precision embedded use.

## Package layout (target)

```
nppro/
  __init__.py          public API: solve_qp, solve_lp, Problem, Options, Result
  problem.py           problem container + validation
  options.py           tolerances, k_max, Γx, Γy, dtype, warm start
  result.py            Result, Status enum
  kkt.py               KKT residuals (3.11) – test oracle & stopping aid
  linalg/
    udu.py             RᵀDR factorization, triangular solves
    saddle.py          Schur-complement solves: Alg. 2 (3.15), Alg. 3 (3.29)
    updates.py         dyadic reduction, augmentation, row up/downdate
  presolve.py          preprocessing (Sec. 3.1) + postsolve mapping
  phase1.py            feasible initial guess (3.6)–(3.8)
  active_set.py        NPPrimal: working sets, Newton step, Alg. 4, Alg. 5
  solver.py            orchestration: presolve → Phase I → Phase II → postsolve
tests/
benchmarks/
examples/
```

---

## Phase 0 – Foundations and test oracle

**Scope**
- `pyproject.toml`, `ruff`, `mypy --strict`, `pytest` + Hypothesis +
  coverage, GitHub Actions CI (Python 3.10–3.13).
- `Problem` dataclass: H, f, A, box and affine bounds, with ±∞ handling,
  shape/dtype checks and symmetry checks.
- `Options`, `Result` (x, y=Ax, μx, λ, working sets, iterations, status),
  `Status` enum (`OPTIMAL`, `INFEASIBLE`, `UNBOUNDED`, `MAX_ITER`,
  `NUMERICAL_ERROR`).
- `kkt.py`: residuals of (3.11) for any candidate (x, λ, μ).
- Test generators: random strictly convex QPs/LPs with **known** solutions
  (construct x*, the active set and multipliers first, then derive f and the
  bounds), plus cross-checks against HiGHS (LP) and `qpsolvers` (QP).

**Done when:** CI is green, the generators produce problems whose planted
solution passes the KKT oracle, and the reference solvers agree with it.

## Phase 1 – Dense linear-algebra kernels (Sec. 3.2, from scratch)

**Scope**
- RᵀDR (UDU) factorization with unit upper-triangular R and forward/
  backward/diagonal solves.
- Saddle-point solve for the face problem (3.15) via the Schur complement
  (Alg. 2).
- Least-squares projection (3.29) for H̄ = I (Alg. 3).
- Guard for a rank-deficient Ā₀ (linearly dependent active constraints),
  which would make the Schur complement singular: detect it and report it.
- `LinalgBackend` protocol (factorize / solve / update) and a preallocated
  `Workspace`, so the algorithm never depends on a concrete kernel
  implementation.

**Done when:** results match `numpy.linalg.solve`/`lstsq` to tolerance on
random well- and ill-conditioned systems, in float64 and float32.

## Phase 2 – Box-constrained QP (the NPP baseline)

Phase II restricted to m = 0. This is effectively the NPP method (Šantin 2016)
and an early end-to-end milestone.

**Scope**
- Working set W_x, split into lower and upper bounds (L_x, U_x).
- Newton direction on free variables, orthogonality check (3.17).
- Projected line search (Alg. 4) for box bounds only: breakpoints (3.22),
  exact line search (3.26)–(3.27).
- Free/chopped residuals (3.32), stopping test (3.33), proportionality
  test (3.35a) and proportioning (3.36a).
- Feasible start by clipping x₀ to the box.

- First public `solve_qp` (box only) and the `benchmarks/` harness
  (time and iterations against quadprog, HiGHS and OSQP).

**Done when:** box-QPs up to n = 500 solve to KKT tolerance, the
iteration counts are reasonable, results match reference solvers, and a
baseline benchmark is recorded.

## Phase 3 – NPPrimal with affine constraints (Alg. 4 + Alg. 5)

**Scope**
- Reformulation (3.9) with auxiliary y = Ax and working set W_y.
- Reduced system (3.14)–(3.16): Z_x, P_y, Ā₀, Ā_I.
- Breakpoints for both box and affine constraints (3.22).
- Projected direction computation (3.28)–(3.29) inside Alg. 4.
- Multiplier recovery (Alg. 5, line 9) and residuals for y (3.32).
- Independent proportioning for x and y (Γx, Γy).
- `k_max` safeguard and basic anti-cycling.
- Tests use a **known feasible x₀**. Phase I comes next.

**Done when:** random QPs with mixed box/affine constraints, including
degenerate and linearly dependent active sets, solve to KKT tolerance.

## Phase 4 – LP mode and Phase I (feasible initial guess)

The thesis solves the Phase I LP (3.8) with "subtle modifications" of the
Phase II engine. That LP mode doubles as the public `solve_lp`.

**Scope**
- **LP mode in the engine (H = 0):** the face problem has no Newton step,
  so use the projected steepest-descent direction (3.29 applied to −g).
  When dᵀHd ≤ ε the line search goes to the next breakpoint (β = α).
  Detect unboundedness when α = ∞ and dᵀg < 0. Move vertex to vertex,
  releasing constraints by the multiplier sign.
- **Phase I (3.6)**, handled case by case:
  1. no constraints → x_f = x₀
  2. box only → clip
  3. linearly independent finite constraints → linear system (3.7)
  4. general → augmented LP (3.8) with one scalar slack κ, started at
     [x_c; 1]. κ* > 0 means infeasible.
- Warm start: the user passes x₀ (and optionally an initial working set).
- Public `solve_qp` / `solve_lp` work from **any** x₀.

**Done when:** `solve_lp` matches HiGHS on random and small netlib-style
LPs (optimal, infeasible and unbounded cases), and `solve_qp` reaches
OPTIMAL or INFEASIBLE correctly from infeasible starts.

## Phase 5 – Preprocessing and postprocessing (Sec. 3.1)

**Scope**
- Bounds compatibility, empty rows, singleton rows turned into box bounds,
  row normalization, bound tightening (3.2)–(3.5).
- Postsolve: map x and **all multipliers** back. This covers the
  singleton-row multipliers that moved to the box, the scaling of
  normalized rows and the removed rows.
- Make each step switchable in `Options`, for testing and benchmarks.

**Done when:** solutions with presolve on and off agree, and the
multipliers after postsolve pass the KKT oracle on the original problem.

## Phase 6 – Factor updates (performance)

**Scope**
- Hessian factor: reduction (box constraint activated → remove a column by
  dyadic reduction) and augmentation (3.20)–(3.21), including the block
  variant.
- Constraint factor R̄₀: column updates plus row rank-one update/downdate
  when box constraints are deactivated or activated.
- Cheap gradient/Hd updates along the projected path (3.30)–(3.31).
- Periodic refactorization to control drift; compare against the Phase 1
  path in tests.

**Done when:** iterates match the from-scratch path, and wall-time and
flop counts drop measurably on n ≈ 200–1000.

## Phase 7 – Robustness and benchmarks

**Scope**
- `qpsolvers` backend wrapper, then runs on `qpbenchmark`:
  - Maros–Mészáros subset (PD Hessian, n, m ≤ 1000). The thesis C
    implementation solves 15 of 19.
  - MPC test set. The thesis reports 58 of 64.
- Hardening: tolerances relative to data scale, degenerate or duplicated
  constraints, float32 runs, near-singular H̄ (optional regularization).
- Profiling report and benchmark CI job (non-blocking).

**Done when:** solve counts reach or beat the thesis numbers, or every
failure is documented.

## Phase 8 – Optional extensions

- Sparse path: KKT system (3.15) via preconditioned MINRES with the
  augmented-Lagrangian preconditioner (3.18)–(3.19).
- Compiled kernels (Numba or C/Cython) for the inner loops.
- Upper-triangle-only Hessian storage.
- Example application: the speed-profile QP (2.16) with bisection on c_f
  (Sec. 2.5), using NPPro as the QP engine.

---

## Open points found in the thesis text (resolve during implementation)

1. **Exact step sign (3.26):** the minimizer of q(x + γd) is
   γ = −dᵀ(Hx + f) / (dᵀHd). The printed formula drops the minus sign.
2. **Alg. 5, line 6:** "if 0 = d·g then project" reads inverted. The text
   suggests projecting when d is a descent direction (dᵀg < 0) and
   checking multipliers otherwise (no descent, or the working set did not
   change).
3. **Multiplier recovery (Alg. 5, line 9):** Z_xᵀAᵀλ = −Z_xᵀg is
   generally overdetermined. Solve it in the least-squares sense,
   restricted to active affine rows, and fix one sign convention for μ and λ
   consistent with (3.10)–(3.11).
4. **(3.36) release rule:** keep i ∈ W only where (β)ᵢ = 0. That means
   releasing *all* constraints with a wrong-signed multiplier at once, as
   the text says. Consider a "release only the worst" fallback if this
   cycles.
5. **LP mode:** Phase II assumes H ≻ 0. The H = 0 handling in Phase 4 is our
   interpretation of the "subtle modifications" for the LP (3.8).
6. **Dependent active constraints:** not discussed for Phase II. The
   breakpoint step must not add a constraint whose row is in the span of the
   active ones, or the Schur complement becomes singular.
