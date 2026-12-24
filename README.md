<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro-icon-dark-256.png">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro-icon-256.png" alt="NPPro logo" width="120" align="right">
</picture>

# NPPro

[![CI](https://github.com/ottapav/nppro/actions/workflows/ci.yml/badge.svg)](https://github.com/ottapav/nppro/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/ottapav/nppro/branch/main/graph/badge.svg)](https://codecov.io/gh/ottapav/nppro)
[![PyPI](https://img.shields.io/pypi/v/nppro.svg)](https://pypi.org/project/nppro/)
[![Python](https://img.shields.io/pypi/pyversions/nppro.svg)](https://pypi.org/project/nppro/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-2a6db2.svg)](https://mypy-lang.org/)

NPPro (Newton Projection with Proportioning) is an active-set solver for convex quadratic
and linear programs with box and affine constraints:

```
minimize    ½ xᵀ H x + fᵀ x          H symmetric positive semidefinite (H = 0: an LP)
subject to  lb  ≤ x  ≤ ub
            lbA ≤ A x ≤ ubA          equalities: lbA = ubA
```

This package is a Python implementation of the NPPro method:

> P. Otta, O. Šantin, V. Havlena,
> [*NPPro: a Newton projection with proportioning solver for quadratic programming with affine constraints*](https://doi.org/10.1080/10556788.2024.2436180),
> Optimization Methods and Software 40(3), 525–556, 2025. ([BibTeX](#citing))

It is written for the setting where active-set methods excel: small and medium dense problems
solved many times with changing data, as in model predictive control (MPC). Each solve
returns an exact vertex-type solution with its multipliers, or a certified reason why there is none.

**Status:** 1.1, with a [stable public interface](docs/user-guide.md#public-api). Data may be dense
or sparse: scipy sparse `H`, `A` and `C` are stored by compressed rows. The factorization is
dense, so this saves memory for the data, not time, and the size limit stays that of a dense
solver.

## Contents

- [Quick start](#quick-start)
- [How it fits together](#how-it-fits-together)
- [The method](#the-method)
- [The implementation](#the-implementation)
- [Reliability and benchmarks](#reliability-and-benchmarks)
- [Using the solver](#using-the-solver)
- [Package layout](#package-layout)
- [Development](#development), [citing](#citing), [license](#license)

## Quick start

```bash
pip install nppro
```

Python 3.12 or newer on Linux, macOS or Windows. The only runtime dependencies are numpy and numba.

```python
import numpy as np
from nppro import solve_qp

# min ½‖x‖² − 2·(x₁ + x₂)   s.t.  x₁ + x₂ ≤ 1
r = solve_qp(np.eye(2), [-2.0, -2.0], A=[[1.0, 1.0]], ubA=1.0)
r.status, r.x, r.lam_A  # OPTIMAL, [0.5, 0.5], [1.5]
```

For repeated solves, a `Solver` keeps one workspace and starts each solve from the previous
solution:

```python
from nppro import Problem, Solver

solver = Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0))
solver.solve().x                         # [1.0, 1.0]
solver.update(ub=[0.5, 2.0]).solve().x   # [0.5, 2.0]
```

`solve_lp` takes the same arguments without `H`. The [user guide](docs/user-guide.md) covers
the options, statuses, warm start, memory, float32, time limits, threads and presolve.

Least squares has its own entry points. The factor of the rows is kept, so the accuracy is about
`κ(C)·ε` where the QP form `H = CᵀC` loses `κ(C)²`
([decision record](docs/decisions/M13-least-squares.md)). All of them take hard constraints
(`solve_svm` bounds on the weights):

```python
from nppro import solve_ls, solve_svm

C = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
d = np.array([1.0, 2.0, 2.0])

# targets: min ½‖Cx − d‖²   s.t.  x ≤ 1
solve_ls(C, d, ub=1.0).x  # [1.0, 1.0]

# soft rows: a row costs only where Cx is outside its range [lbC, ubC]
solve_ls(C, lbC=[1.0, 2.0, -np.inf], ubC=[np.inf, np.inf, 2.0]).x  # [0.667, 1.667]

# rows that arrive over time (recursive least squares): each costs O(n²) and is not stored
solver = Solver(Problem(None, np.zeros(2), C=C, d=d))
solver.add_rows([[1.0, -1.0]], [0.0], forget=0.99).solve().x

# linear SVM: hinge rows y_i X_i w ≥ 1 and a ridge term
X = np.array([[2.0, 1.0], [1.0, 2.0], [-1.0, -1.0], [-2.0, -1.0]])
solve_svm(X, [1, 1, -1, -1], rho=0.1).x  # weights w; the class of a point is sign(X @ w)
```

More in [least squares](docs/user-guide.md#least-squares).

A bound with a finite weight is soft: `solve_qp(H, f, A=A, ubA=1, wA=100)` pays 100 per unit
beyond it, exactly and without slack variables. That covers soft limits of a controller, lasso,
least absolute deviations and hinge losses
([exact penalties](docs/user-guide.md#bounds-that-may-be-violated-exact-penalties)).

A solve can be differentiated with respect to all its data, at the cost of one more solve with the
factor that the solver holds ([derivatives](docs/user-guide.md#derivatives-of-the-solution)):

```python
solver = Solver(Problem(np.eye(2), [-2.0, -0.5], ub=1.0))
solver.solve().x               # [1.0, 0.5]
g = solver.gradient([1.0, 1.0])  # of L = x[0] + x[1]
g.f, g.ub                      # [0, -1], [1, 0]
```

Sparse matrices go in as they are, and the result is that of the same data given dense:

```python
import scipy.sparse as sp

H, A = sp.eye_array(2), sp.csr_array([[1.0, 1.0]])
solve_qp(H, [-2.0, -2.0], A=A, ubA=1.0).x  # [0.5, 0.5]
```

## How it fits together

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_ecosystem-dark.svg">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_ecosystem.svg" alt="How NPPro fits together: a QP, LP or least-squares problem goes to solve_qp, solve_lp or solve_ls for one solve, or to a Solver for repeated solves, optionally presolved; the result can be checked independently. Use through qpsolvers is not released yet." width="640">
</picture>

Inside, every problem goes through one engine and one set of kernels. Least squares, recursive
and soft least squares and the SVM add only a factor of their rows, which is the `H` that the
engine reads:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_architecture.svg" alt="Architecture of NPPro. solve_svm calls solve_ls; solve_ls, solve_qp and solve_lp build a Problem for Solver. The rows of least squares are held in a row factor: all rows at setup, rows added or removed by the caller, or the soft rows outside their range, chosen by a Newton loop around the engine. The engine reads H (dense, sparse or the row factor) and A (dense or sparse) through two interfaces, and works on the face factor. The row factor and the face factor use the same dyadic kernels." width="640">
</picture>

## The method

NPPro is a primal active-set method. It keeps a feasible iterate `x` and a **working set**:
the constraints currently held at a bound. Fixing those constraints defines a **face** of
the feasible set. On it, the variables that are not at a bound are *free*, and the active
affine rows restrict how they can move. Each iteration does exactly one of three things.

1. **Newton step on the face.** The direction `d` minimizes the objective on the face
   from `x`, so it solves the equality-constrained QP of the face. The step follows the
   projected line search of the method: the piecewise linear path of the Newton direction,
   projected (in the Euclidean metric) onto every bound and row it meets, to its first local
   minimizer, so one solve can activate many constraints. On faces with many active rows
   (more than one per eight free variables), the step instead stops at the first constraint
   it would cross, the *breakpoint*; that constraint joins the working set, and the next
   direction is the Newton direction of the new face, the projection of the remaining step in
   the metric of `H`. A cold start with rows therefore first *predicts* the working set, with
   the rows as penalties, which the search passes as cheaply as bounds: 32 Newton solves
   instead of 339 for 186 active constraints
   ([the two searches side by side](docs/projected-search.md)).
2. **Proportioning release.** The face solve also gives the multipliers `λ`. Two residuals
   compare progress on the face with progress from leaving it:
   - the *free residual* `φ`, the gradient left on the free variables;
   - the *chopped residual* `β`, the multipliers with the wrong sign, which mark the
     constraints that block descent.

   When `β` dominates (`Γ‖φ‖ < ‖β‖`, tested separately for variables and rows), the
   constraints with wrong-sign multipliers are released together, not one at a time. This
   is what lets the method change many constraints per iteration where a classical active-set
   method changes one.
3. **Exit.** When both `φ` and `β` are below tolerance, the point is a KKT point. Before
   returning `OPTIMAL`, the solver recomputes the gradient and the row activities exactly
   and checks stationarity, the duality gap and the constraint violation.

The same loop solves every problem class:

- **Positive definite QP:** one run of the loop.
- **LP:** the same loop in the identity metric. The direction is projected steepest descent,
  there is no step cap, and one constraint is released at a time, so the iterates move from
  vertex to vertex.
- **Infeasible start:** a Phase I LP finds a feasible point. It runs on the same workspace,
  with one extra variable `κ` that measures the violation.
- **Semidefinite QP:** a proximal loop solves a sequence of strictly convex problems
  `½xᵀ(H + ρI)x + (f − ρx_k)ᵀx`. Each pass is a warm start; the factor is kept as long as
  the weight `ρ` is, and `ρ` shrinks while the passes converge slowly. A nearly singular
  positive definite `H` is solved directly, with the loop as the fallback.

**Degeneracy.** A degenerate vertex can make the iterates cycle through working sets
without progress. At the first step that does not lower the objective, the constraints tied
at the point get distinct *virtual* slacks (Wolfe's perturbation, the lexicographic rule in
effect): they block in that order while the real point and bounds stay put, so every step of
the local problem makes progress and no working set repeats. Nothing has to be restored. A
detector of exact repetition remains as a safety net against rounding and ends a true cycle
with `NUMERICAL_ERROR` rather than running to the iteration limit.

**Certified failures.** `INFEASIBLE` is returned only with a Farkas vector and `UNBOUNDED`
only with a recession ray. Both come from work the solver has already done, such as the
start pass over `A`, the Phase I multipliers and the step that found no breakpoint, and
both pass an independent check. Rows whose bounds force their variables (implicit equalities)
are detected in the same start pass and held fixed.

## The implementation

### One factor for every step

Every operation of the method is served by a single factorization of the face. With `F`
the free variables, `H̄ = H[F,F] + ρI` and `Ā` the active rows restricted to `F`:

```
W  = [ U | X ]    UᵀDU  = H̄          (dyadic factor of the face Hessian)
                  UᵀD X = Āᵀ         (the active rows in the metric of H̄)
U_S, D_S          U_SᵀD_SU_S = XᵀDX = Ā H̄⁻¹ Āᵀ   (Schur complement of the rows)
```

The factors are *dyadic* (square-root free): `U` is unit upper triangular and the weights
`D` are kept on its diagonal, so they cost no extra memory. A matrix is the dyadic sum
`Σ dᵢ uᵢᵀuᵢ` of the rows of its factor, and every update is a sequence of dyadic rotations
(V. Peterka's dyadic reduction, the paper's appendix A) that keeps that sum. The rotations
need no square roots and are at least as accurate as Givens rotations on a Cholesky factor:
on face factors kept through long random update sequences, they give the same or smaller
reconstruction and solve errors, from well-conditioned to `cond = 1e14` matrices, and up to
half the error in float32 (`experiments/dyadic`).

`U` and `X` share rows, so every row operation on the Hessian factor carries the row factor
along. One solve with `W` and the Schur factor gives the Newton direction `d`, the
multipliers `λ` and `(Hd)_F`. The gradient is therefore updated without a product with `H`,
and the multipliers need no separate least-squares problem. Working-set changes are rank-one
updates:

| Event | Operation | Cost |
|---|---|---|
| a variable hits a bound | delete a column of `U`, dyadic rotations over `[U \| X]`, downdate the Schur factor | O(n_F² + n_F k + k²) |
| a variable is released | append a row and column to `U` and a row to `X`, update the Schur factor | O(n_F² + n_F k + k²) |
| a row becomes active | border `X` and the Schur factor; the pivot decides linear dependence | O(n_F² + n_F k + k²) |
| a row is released | delete a column of `X` and of the Schur factor, dyadic rotations on it | O(n_F k + k²) |
| many changes, or a breakdown | rebuild in place: `UᵀDU`, then the rows in blocks | O(n_F³/3 + n_F² k + n_F k²) |

The downdate of the Schur factor computes its new weights as ratios of sums of positive
terms, so rounding cannot make a weight negative. In the identity metric (LP, Phase I) `U`
and `D` are the identity and are not stored. The same code then maintains the Gram factor of
the active rows.

**Linearly dependent rows.** A row whose pivot falls below a threshold set by the
conditioning of the Schur factor stays active but outside the factor. Rows enter the factor in one
canonical order: rows already in the factor keep their place, and new rows are chosen
rank-revealing, largest relative pivot first. An updated factor and a rebuilt one therefore
choose the same rows. A row judged dependent that the direction nevertheless
moves is checked against its combination of the factor rows. If the motion is its own,
the row joins the factor.

### One engine, one family of constraints

A single compiled routine, `engine.iterate`, runs the QP, the LP, Phase I and every proximal
pass. The only difference between them is the metric, `H + ρI` or the identity, and the
step cap and release size follow from it. There are no mode flags or strategy classes.

Variables and affine rows share one index `k` (`k < n'` is a variable, `k = n' + j` is row
`j`). Each constraint has a value `[x | Ax]`, two bounds, a rate of change `[d | Ad]`, a
multiplier and an `int8` working-set code. One ratio test (Harris-relaxed for rows, exact
for the box), one activation, one release and one virtual perturbation serve both families.

### Static memory, compiled core

- **One workspace.** All arrays are views of three buffers (float, int32, int8) allocated
  once by `Solver`. Their size is known before setup: for n = m = 1000 the workspace is
  33 MB in float64 (17 MB in float32), and `Solver.estimate_footprint`, which also counts the
  scaled copy of `H` and the outputs, gives 42 MB (21 MB). `solve()` allocates no arrays. A test counts
  runtime allocations inside a compiled loop of every face operation.
- **Compiled core, thin Python shell.** Everything under `nppro._core` is a plain numba
  function over arrays. The Python classes own the arrays and make one compiled call per
  solve, so there is no per-iteration Python overhead. With `NUMBA_DISABLE_JIT=1` the same
  code runs as plain Python for debugging and coverage. float64 and float32 each compile once.
- **Warm start.** `update()` overwrites `f`, the bounds, the row bounds or a least-squares
  target `d` in place and keeps
  `H`, `A` and the final face factor. Rows added to or removed from a least-squares problem
  update the factor of `C` in `O(n²)` each. The next solve moves the factor to the new working set
  with a few updates instead of a factorization, which is the typical MPC step.

### Numerical safeguards

- **Exact scaling.** Ruiz equilibration of the KKT matrix uses powers of two, so scaling and
  unscaling introduce no rounding. Results and tolerances refer to the unscaled problem.
- **Verified exit.** The gradient and the row activities are recomputed exactly before
  `OPTIMAL`, the active rows are restored onto their bounds, and the constraint violation is
  checked. A result whose residuals still miss the tolerance is refined from its own point
  and working set. One that cannot reach the tolerance is reported as `SUBOPTIMAL`.
- **No exceptions on numerical trouble.** A breakdown restarts the solve from the last
  iterate with a larger proximal weight (at most twice). If that fails, the solver returns
  `NUMERICAL_ERROR` with the last good iterate. Invalid input raises `ValueError`.

### Presolve

`nppro.presolve()` is an explicit, separate step. It analyses the structure of `A` once:
empty and singleton rows, row normalization, parallel rows with merged bounds, and early
infeasibility. The `PresolvedProblem` can be saved and shipped. The solver applies only an
O(n + m), allocation-free data map at each solve, and returns `x`, multipliers and
certificates in the original variables.

### Pipeline

```
presolve()   once, optional   structure of A             → PresolvedProblem
Solver(...)  setup            workspace, compiled kernels, data map
solve()      every call       map data → start pass (certificates, forcing rows)
                              → prediction of the working set (QP with rows, cold start)
                              → Phase I if x is still infeasible → proximal loop of engine.iterate
                              → exact verification, refinement → map back
```

## Reliability and benchmarks

Results on the dense test sets of [qpbenchmark](https://github.com/qpsolvers/qpbenchmark),
written by CI:

<!-- benchmarks:start -->
| Test set | Problems | Solved at 1e-6 | Solved at 1e-9 | Unsolved at 1e-6 |
|---|---|---|---|---|
| Maros–Mészáros (dense subset) | 62 | 61 | 49 | QFORPLAN |
| MPC | 64 | 64 | 64 | – |
| Free-for-all (dense) | 22 | 21 | 20 | ICULS1 |

Measured on 2026-12-24 at `febfe08` (nppro 1.1.0): each set is solved twice, with
`tol_primal = tol_dual` equal to the level and `tol_rel = 0`, and judged by the
benchmark's absolute primal, dual and gap measures. A problem solved once must
stay solved: CI fails on a regression (`benchmarks/report.py`).
<!-- benchmarks:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/maros_meszaros_time-dark.svg">
  <img src="docs/assets/maros_meszaros_time.svg" alt="Setup and solve time of every Maros–Mészáros problem at absolute tolerance 1e-9, against problem size">
</picture>

The same problems at 1e-9 with 15 other solvers (Clarabel, CVXOPT, DAQP, ECOS, HiGHS, jaxopt
OSQP, KVXOPT, OSQP, PIQP, ProxQP, QPALM, qpax, quadprog, SCS and SIP), all on one CI machine, one
solve at a time. The curve of a solver is the fraction of the problems it solves within a factor τ
of the fastest solver's time on that problem (a performance profile); the five strongest others are
in colour. The others are called through qpsolvers with qpbenchmark's settings at this accuracy
(the two JAX solvers in 64-bit floats), and every solver is judged by the benchmark's measures as
above, with a time limit of 60 s (`benchmarks/compare.py`). NPPro counts as solving a problem
only with status `OPTIMAL`; the others count when they report success. CI redraws the figure on
every merge to `main`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/maros_meszaros_profile-dark.svg">
  <img src="docs/assets/maros_meszaros_profile.svg" alt="Performance profile of NPPro and 15 other solvers on the Maros–Mészáros problems at absolute tolerance 1e-9">
</picture>

On the MPC set the geometric mean time of a solve, setup included, is about 1 ms. The
unsolved problems and the open work are listed in the [roadmap](ROADMAP.md).

**Closed loop.** `benchmarks/oscillating_masses.py` runs the paper's oscillating-masses MPC
(horizons 5 to 50, up to 450 variables and 300 rows, 1000 steps each) and warm-starts every
step through `Solver.update`. Warm-started NPPro has the lowest mean solve time from horizon 10
upward: at horizon 50, 6.3 ms against 17 ms for OSQP (at its looser default tolerance), 30 ms
for quadprog and 44 ms for DAQP, all through qpsolvers. No solver failed, and the exact
solvers agree on the objective to 1e-13 (`benchmarks/results/oscillating_masses_20261209.*`).
Since 0.1.3 the projected path takes every bound and row it meets in one Newton solve: the
largest warm-started step of the 20 configurations takes 9–23 iterations, against 8–22 for a
cold start (135–216 before), and a warm step stays 2.5–4× faster than a cold one because it
keeps the factor (ROADMAP M12).

The test suite checks every `OPTIMAL` result against an independent KKT oracle and every
certificate with `certificate_residuals`. It also checks the factor updates operation by
operation against a dense reference factor, generates random problems and operation
sequences with Hypothesis, and covers float32 as well as float64. CI runs the suite on
Linux and Windows for Python 3.12 to 3.15 and on macOS for 3.12 and 3.15, with `ruff` and `mypy --strict`. The
test sets above are regression tests: every problem in `benchmarks/results/baseline.json`
must stay solved at its level, unless the miss is within the rounding error of the
benchmark's own measures, and the table is rewritten when the solved sets change.

## Using the solver

| `Status` | Meaning |
|---|---|
| `OPTIMAL` | KKT point within `tol_primal`, `tol_dual`, `tol_rel`, measured on the problem as given |
| `SUBOPTIMAL` | KKT point whose residuals miss the tolerance after refinement (below what rounding allows) |
| `INFEASIBLE` | no feasible point; `Result.certificate` is a Farkas vector |
| `UNBOUNDED` | the objective decreases along the ray in `Result.certificate` |
| `MAX_ITER`, `TIME_LIMIT`, `INTERRUPTED` | stopped early; `x` is the last feasible iterate |
| `NUMERICAL_ERROR` | breakdown or cycling after the restarts; `message` says which |

- **Multipliers** follow `Hx + f + lam_x + Aᵀlam_A = 0`: positive at an upper bound and
  negative at a lower bound.
- **Tolerances** default to 1e-9 in float64 and 1e-4 in float32. `tol_rel=0` gives the
  absolute measures used by benchmarks.
- **Result arrays** from `Solver.solve()` are read-only views of the workspace, valid until
  the next solve. `Result.copy()` keeps them; the one-shot functions return copies.
- **First solve.** The core is compiled on first use and cached on disk next to the
  package, which takes about a minute after an install or upgrade. Later processes load the
  cache in well under a second. Call `nppro.compile()` at build time to move that cost, and
  set `NUMBA_CACHE_DIR` for a read-only installation.
- **Threads.** A `Solver` is not thread-safe, but the compiled core releases the GIL, so
  independent solvers run in parallel threads.

## Package layout

<!-- layout:start -->
```
src/nppro/           NPPro – Newton Projection with Proportioning for convex QP, LP and least squares
  api.py             Public entry points: Solver, solve_qp, solve_ls and solve_lp
  certificates.py    Independent check of the certificates a Result carries
  _compile.py        Compile the solver ahead of the first solve (nppro.compile)
  derivative.py      Derivatives of the solution with respect to the data (Solver.derivative, .gradient)
  _interrupt.py      Ctrl-C support for Solver.solve (status INTERRUPTED)
  kkt.py             KKT residuals – the independent optimality oracle
  options.py         Solver options
  presolve.py        Presolve as a separate, explicit step
  problem.py         Problem data for NPPro
  result.py          Solver result and status
  sparse.py          Sparse matrices: CsrMatrix, the form in which a Problem keeps them
  _typing.py         Shared type aliases
  convex/            nppro.convex – convex QP and LP: the solver as users know it
  _core/             Compiled solver core (internal; not part of the public API)
    certificate.py   Certificates of infeasibility, implicit equalities and unboundedness
    cycle.py         Exact detection of a cycling run (Brent's algorithm on the state of the engine)
    data.py          Data access: every read of A by the core
    driver.py        One solve: feasible start, Phase I if needed, then the proximal loop
    engine.py        The active-set loop: one routine for QP, LP and the Phase I LP
    face.py          The dyadic face factor W = [U | X] with R_S and its operations
    invariants.py    Invariants of the working set, checked at every iteration under NPPRO_CHECK=1
    _jit.py          Typed wrapper around numba.njit so that mypy keeps the signatures
    kernels.py       In-place numba kernels for the face factor
    measure.py       Residuals of the original problem at the end of a solve
    metric.py        Metric access: every read of H by the core
    path.py          Projected path search: many constraints per Newton direction
    penalty.py       Exact (L1) penalties: a bound that may be crossed at a price
    predict.py       Prediction of the working set: block changes of rows and bounds before the first face
    presolve_map.py  The data map and the postsolve of a presolved problem
    profile.py       Timers around the parts of the engine, compiled in with NPPRO_PROFILE=1 (else nothing)
    propagate.py     Bound propagation from row activities
    prox.py          Proximal loop for a semidefinite Hessian
    rows.py          The row factor of least squares: [C | d] as UᵀDU, rows rotated in and out
    rules.py         Pure decision rules of the active-set loop
    scaling.py       Ruiz equilibration of the problem data
    sensitivity.py   Linear solves with the KKT matrix of the final face, for derivatives of the solution
    setup.py         Setup of the workspace matrices: scaling of sparse rows and the least-squares factor
    soft.py          Soft least squares: rows lo ≤ Cx ≤ hi that cost ½·dist² when they are violated
    start.py         Feasible start: clip, classify, forcing rows, Phase I setup
    workspace.py     Static workspace: every buffer the solver touches, allocated once
    wset.py          Changes of the working set, in one place
  core/              nppro.core – the shared computational layer
  discrete/          Mixed-integer layer on top of nppro.convex, not released yet
    tree.py          Reference branch and bound over the node operations of nppro.Solver
  testing/           Random test problems with known ("planted") solutions; golden artifacts and references below
    golden.py        Golden artifacts: problems with recorded results, in a format a C++ test can read
    golden_face.py   Golden artifacts of the face factor: recorded operation sequences
    golden_trace.py  Golden engine traces: the structure of every iteration of a corpus solve
    miqp.py          Mixed-integer test families and a brute-force oracle
    pathref.py       Reference of the projected path search for QP with affine rows (numpy, no jit)
```
<!-- layout:end -->

`_core` is the implementation (private, compiled with numba). `core`, `convex` and `discrete`
are the layers of [MASTER_PLAN.md](MASTER_PLAN.md): `core` and `convex` re-export what each
layer may rely on, and `_core` becomes `core` once that contract has held through the
branch-and-bound prototype. The block above is generated from the module docstrings
(`python tools/readme_layout.py --update`); a test fails when it is stale.

The design and its rationale are in [ROADMAP.md](ROADMAP.md), the changes in
[CHANGELOG.md](CHANGELOG.md).

## Development

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e . --group dev
.venv/bin/pytest
.venv/bin/ruff check
.venv/bin/mypy
```

`NPPRO_CHECK=1` compiles invariant checks into the engine, `NPPRO_TRACE=1` logs every
iteration, and `NPPRO_PROFILE=1` times the parts of the engine. Each of them turns the
on-disk cache off.

## Citing

If you use NPPro, please cite the paper:

```bibtex
@article{otta2025nppro,
  author  = {Otta, Pavel and {\v S}antin, Ond{\v r}ej and Havlena, Vladim{\'\i}r},
  title   = {{NPPro}: a {N}ewton projection with proportioning solver for quadratic
             programming with affine constraints},
  journal = {Optimization Methods and Software},
  volume  = {40},
  number  = {3},
  pages   = {525--556},
  year    = {2025},
  doi     = {10.1080/10556788.2024.2436180},
}
```

The software itself: [CITATION.cff](CITATION.cff), or *Cite this repository* on GitHub.

## License

MIT, see [LICENSE](LICENSE).
