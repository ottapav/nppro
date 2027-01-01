# Differences from the NPPro paper

This note compares the implementation in this repository with the paper draft
*NPPro – Newton projection with proportioning for quadratic programming* (P. Otta, O. Šantin,
V. Havlena; manuscript rev. 3, compiled 29 April 2023). Equation, section and algorithm numbers
below are those of that draft. The published version (Optimization Methods and Software 40(3),
2025) may number them differently. ROADMAP.md uses the numbering of the thesis (P. Otta, PhD
thesis, CTU Prague, 2023, Chapter 3); its errata table (ROADMAP §10, E1–E13) is cross-referenced
where an item here is the same issue.

Three lists follow: what the paper has and the code does not (§1), where the code fixes an error
or a gap of the paper (§2), and where it extends or deliberately changes the method (§3).
State: `main` after version 2.1.0 (2027-01-01).

## 1. In the paper, missing here

| Paper | What it does | State here | Reference |
|---|---|---|---|
| Sec. 3.3.3, (25)–(27), Alg. 1 | **Euclidean projected line search on every face**: one Newton solve can activate any number of bounds and rows | Implemented for faces whose projection holds at most `n_F/8` rows (and 32); on faces with more active rows, or with dependent active rows, the engine stops at the first breakpoint and re-solves in the H-metric (§3.1). Block changes with many rows come from a second search that treats rows as penalties ([side by side](projected-search.md)) | ROADMAP D4, §4.3 |
| Sec. 2.2, (6) | Phase I finds the **nearest** feasible point to `x0` | Phase I finds *a* feasible point: `x0` is clipped to the box, then the LP (8) drives the row violation to zero. Distance to `x0` is not minimized | ROADMAP §6.5 |
| Sec. 2.2, (7) | Phase I by **one linear system** when all finite constraints are linearly independent | Dropped on purpose: it gives the same result as the general case and would be a second code path | ROADMAP §6.5 |
| Sec. 2.1, (2)–(5) | **Bound tightening** from the affine rows, in preprocessing | Not in the convex presolve, which keeps no postsolve state for implied bounds (static memory). Forcing rows are detected in the start pass and certified (§3). The same propagation exists for the mixed-integer layer (`nppro/discrete/propagate.py`) | ROADMAP E10, §6.7 |
| Sec. 4 | Generated **C code** (double and single precision, no dependencies); interfaces for C++, MATLAB and Simulink; Hessian accepted in **economic (upper-triangle) storage** | A C++ core without dependencies behind a C interface, in double and single precision ([C interface](c-interface.md)); no code is generated, and there is no MATLAB or Simulink interface. `H` is given in full storage | docs/history.md M10, §11.2; MASTER_PLAN |

## 2. Fixed: errors and gaps of the paper

| # | Paper | Issue | Resolution here | ROADMAP |
|---|---|---|---|---|
| F1 | (24) | The exact step has the **wrong sign**: `β = (dᵀHx + dᵀf)/(dᵀHd)` | `β = −dᵀ(Hx + f)/(dᵀHd)`. On the first segment of a Newton direction it is exactly 1, which the path uses directly | E1 |
| F2 | (20) | The breakpoints of **lower bounds** have the wrong sign: `(x_k − x_lo)/(d_x)_i` with `(d_x)_i < 0` is never positive. The same holds for the rows | `(x_lo − x_k)_i/(d_x)_i`, one routine for variables and rows (`rules.breakpoint_of`) | – |
| F3 | Alg. 2, line 2 | `while flag ≠ opt or k < k_max`: with `or`, the iteration cap is ignored while the point is not optimal | `and`: the loop ends at the optimum or at the iteration cap (`MAX_ITER`) | – |
| F4 | Alg. 2, lines 5–12; Sec. 3.6 | The branch test "`d_x` is not orthogonal to `g_k`" disagrees with the text (proportioning when `d` is not a descent direction or the working set did not change) and is not a usable numerical test | One loop where each pass does exactly one of: exit, release (proportioning), step. A release happens only through the proportioning test | E2 |
| F5 | (17), (27) | `R̄₀`, `D̄₀` name **two different factors**: of `ĀH̄⁻¹Āᵀ` (Newton step) and of `ĀĀᵀ` (projection). Read literally, the inner and outer loops need two constraint factors with different update rules | One face factor `W = [U | X]`, `R_S` serves the Newton step, the multipliers and the H-metric projection. The Euclidean Gram factor appears only inside a projected path | E5, §4.3 |
| F6 | (17d), (17e), (27b) | Notation slips: (17d) mixes the LDL form with a `Q̄₀` from a QR form not defined for that system; (17e) writes `dλ` for `d̃λ`; (27b) has `d̄_x` on the right-hand side where the unprojected `d̄` is meant | Solve formulas of the dyadic factor | §4.2 |
| F7 | (8) | The sign constraint is written `0 ≤ µ` but is meant for the slack `κ`; the brackets of `r` are garbled | `r = clip(y, lbA, ubA) − y` on the clipped start, `0 ≤ κ ≤ 1`. The κ column is normalized (`r/‖r‖∞`): a raw violation made the Schur factor so ill-conditioned that independent rows were declared dependent | §6.5 |
| F8 | (28) | With `µ_y = λ`, the free residual of the rows `φ_y` is identically zero (the multipliers of inactive rows are zero) | Both proportionality tests use `‖φ‖` | E4 |
| F9 | (31) | Releasing every wrong-signed constraint **cycles** at degenerate points: after a release the Newton direction can push a just-released variable outward, it is blocked at length 0, fixed again and released again (25 of 300 random cases hit the iteration limit) | `last_zero` guard (no proportioning release right after a zero-length blocked step); at the first stalled step the tied constraints get virtual slacks (Wolfe's perturbation, the lexicographic rule in effect: no repeat of a working set), and wherever a constraint is tied one is released at a time (until 2026-12-16: bound perturbation and Bland's rule); cycle detection as a safety net | E9, E13, §6.4 |
| F10 | Sec. 3.2.2 | Deleting a column of the Hessian factor shifts the entries right of it in **every** row, not only in the rows below it | `dyadic_delete` works on all rows of `W` and carries `X` along | E11 |
| F11 | Sec. 3.2 | **Dependent active rows** in Phase II are not discussed, and there is no numerical test for them | Rank test on what a repeated projection leaves of the row (`face._block_careful`); a dependent row stays active as `DEPENDENT` outside the factor and is re-tested when the face grows | E8, E12, §7.5 |
| F12 | Sec. 3, Phase I | "The same algorithm, with minor modifications" solves the LP (8); the modifications are not given | The same engine with the identity metric: step capped only by breakpoints; proportioning, block releases and the projected path as for a QP; degeneracy handled as in F9 | E7, D9 |
| F13 | Alg. 2, (31) | Nothing bounds the number of proportioning releases between two minimized faces: with a singular or nearly singular Hessian the loop can go round the same faces for ever while the objective falls a little each time (72 of 4400 random fits with 1 to 5 rows hit the iteration limit) | At most as many in a row as there are variables and rows, then the face is minimized first. The number of iterations between two minimized faces is bounded, and no face is minimized twice | E14, §6.3 |

## 3. Extended or changed

### 3.1 Method

| Paper | Here | Reference |
|---|---|---|
| (17b)–(17c): `X̄₀` and the Schur factor are formed again for every Newton step | `X` and `R_S` are kept by **updates** through every face change (`fix_var`, `free_var`, `add_row`, `remove_rows`). A Newton step is one solve, O(n_F² + n_F K + K²). Rows join in blocks of 32 | §4.1–4.2 |
| Alg. 3/4: fast dyadic rotation for the Hessian factor | Adopted throughout (Alg. 4, without recursion): the factors are square-root free. The Schur downdate uses positive weights only (Gill, Golub, Murray, Saunders 1974, method C2) | §4.1 |
| Alg. 1, (25)–(27): Euclidean projected line search; (27) refactors `ĀĀᵀ` and (24) forms `Hd` at every breakpoint | The same path (`core/path.py`), with its data **updated** instead of recomputed: the Gram factor `ĀĀᵀ` is downdated when a variable freezes and bordered when a row joins, `N = H̃Āᵀ` and `Z = AĀᵀ` give `H̃d` and the row rates after a correction in `O((n_F + m)K)`. While no row is in the projection the search is lazy (`O(#frozen)` per bound, as on a box QP). Every correction is computed from the exact residual `Ā d`, so `Ā d = 0` does not drift along the path. Rows tied at an event are activated together | D4, §4.3 |
| (25)–(27) on every face | Used while the projection holds at most `n_F/8` rows (32 at most); beyond that, and on faces with a dependent active row, the **H-metric projection**: after an activation the direction is the Newton direction of the new face, with exact multipliers and `Hd` at no extra cost. The cost model and measurements put the break-even near `K/n_F ≈ 0.15` | D4, §4.3 |
| Sec. 3.2.1: `H̄` must be nonsingular | **Semidefinite `H`** through a proximal loop on `H + ρI` (the weight shrinks while the passes converge slowly, and grows on a restart); positive definite `H` is solved directly. Convexity is checked once at setup | D12, §6.6 |
| LP only as the Phase I problem | **LP is a public solver mode** (`solve_lp`): the same engine in the identity metric, with unbounded rays certified | D9, M4 |
| Infeasibility from Phase I `κ > 0` | **Certified statuses**: `INFEASIBLE` only with a checked Farkas vector, `UNBOUNDED` only with a checked ray, otherwise `NUMERICAL_ERROR`. Forcing rows found in the start pass are fixed as implicit equalities (cheap facial reduction), with multiplier repair | D15, §6.7 |
| Exact ratio test | Harris ratio test for rows (relaxed by `tol_primal`, best-conditioned pivot), exact for the box. Ties within tolerance are activated together and snapped to their bound | §6.3 |
| Stopping test (28)–(29) | Exit also requires the part of the duality gap made by `φ`, an exact gradient, and the active rows restored onto their bounds as far as the other rows allow it (`engine.restore`). The violation of the bounds is measured with the other residuals at the end of the solve (`refinement.py`) | §6.3, §7.7 |
| – | Stagnation guard, refactorization policy (rebuild when an update breaks down or more than a quarter of the face changes), deterministic results | §4.5, §6.3 |
| Rows met by the search join the projection | On a cold or infeasible start a **second search** treats the rows as penalties and proposes a point and a working set. Every penalty problem is solved before multipliers and penalties change | [side by side](projected-search.md) |
| The iterates of Phase II are feasible | Kept as a rule for the whole solve: from a feasible start `x` stays feasible and the objective never rises. A proposed point replaces `x` only if it is feasible and better | [how it works](how-it-works.md) |

### 3.2 Preprocessing and data

| Paper | Here | Reference |
|---|---|---|
| Sec. 2.1: empty rows, singleton rows, row normalization | The same, as a **separate step** (`nppro.presolve`) whose result the solver accepts; at solve time only an O(n + m), allocation-free data map runs. Adds **merging of parallel rows** (intersection of their bounds; crossing bounds give a two-row Farkas certificate) | D11, M6 |
| Scaling named as a standard technique | Ruiz equilibration of the KKT matrix with **power-of-two** factors, so scaling and unscaling are exact | §7.9 |
| Bound compatibility check | Same; inverted bounds are reported as `INFEASIBLE` (they are their own proof) | §6.7 |

### 3.3 Solver and software

- **Static memory**: one workspace, sized in closed form from `(n, m, dtype)`; `solve()` allocates
  nothing (checked by tests). ROADMAP §5.
- **Repeated solves** (MPC): `Solver` with warm start from the previous working set and factor,
  data updates in place, time limit, interrupt. ROADMAP §7.6.
- **Outputs**: multipliers with a documented sign convention (OSQP's, D5; the paper's `µ` maps
  as `lam = µ_upper − µ_lower`), KKT and certificate residuals, solve statistics.
- **Beyond the QP of the paper**: exact (L1) penalties on bounds, soft and recursive least
  squares (`solve_svm` among them), derivatives of the solution, new matrices and low-rank
  changes of `H` with a warm start.
- **Mixed-integer layer** (`nppro.discrete`): branch and bound on top of the convex solver, with
  bound propagation. MASTER_PLAN.
- **Test and benchmark setup**: a dense reference factor as the oracle of the updated one, the
  qpbenchmark test sets (Maros–Mészáros dense subset and others) with the benchmark's own
  measures, the paper's oscillating-masses MPC benchmark (`benchmarks/oscillating_masses.py`),
  and a `qpsolvers` backend (the one in `qpsolvers` 4.14.0 is still written for the original
  C++ interface; its update to this package is proposed upstream).

## 4. Maintenance

Update this file when a row changes state. New errors found in the paper go to §2 with the next free `F` number and, if they also
appear in the thesis, to ROADMAP §10.
