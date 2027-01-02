<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro-icon-dark-256.png">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro-icon-256.png" alt="NPPro logo" width="120" align="right">
</picture>

# NPPro

[![CI](https://github.com/ottapav/nppro/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ottapav/nppro/actions/workflows/ci.yml?query=branch%3Amain)
[![CodeQL](https://github.com/ottapav/nppro/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/ottapav/nppro/actions/workflows/codeql.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/ottapav/nppro/branch/main/graph/badge.svg)](https://codecov.io/gh/ottapav/nppro)
[![PyPI](https://img.shields.io/pypi/v/nppro.svg)](https://pypi.org/project/nppro/)
[![Downloads](https://img.shields.io/pypi/dm/nppro.svg)](https://pypistats.org/packages/nppro)
[![Python](https://img.shields.io/pypi/pyversions/nppro.svg)](https://pypi.org/project/nppro/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/ottapav/nppro/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-2a6db2.svg)](https://mypy-lang.org/)
[![C++: clang-tidy](https://img.shields.io/badge/C%2B%2B-clang--tidy-00599c.svg)](https://clang.llvm.org/extra/clang-tidy/)

**An exact solver for small and medium quadratic programs that you solve again and again.**

```
minimize    ½ xᵀ H x + fᵀ x          H symmetric positive semidefinite (H = 0: an LP)
subject to  lb  ≤ x  ≤ ub
            lbA ≤ A x ≤ ubA          equalities: lbA = ubA
```

- **Made for repeated solves**, as in model predictive control: each solve starts from the last
  solution and its factor.
- **Exact.** You get the solution with its multipliers, or a certificate that there is none.
- **One interface** for quadratic and linear programs, least squares, soft constraints, and the
  derivatives of the solution.
- **Easy to install.** Compiled packages for Linux, macOS and Windows that need only numpy, and a
  [C library](https://github.com/ottapav/nppro/blob/main/docs/c-interface.md) without any dependencies, also for microcontrollers.

## Install

```bash
pip install nppro
```

Python 3.12 or newer on Linux (x86-64 and ARM), macOS (Apple silicon) or Windows (x86-64). Elsewhere
pip compiles the source, which needs [g++ or clang](https://github.com/ottapav/nppro/blob/main/docs/user-guide.md#installation).

## Quick start

```python
import numpy as np
from nppro import solve_qp

# min ½‖x‖² − 2·(x₁ + x₂)   s.t.  x₁ + x₂ ≤ 1
r = solve_qp(np.eye(2), [-2.0, -2.0], A=[[1.0, 1.0]], ubA=1.0)
r.status, r.x, r.lam_A  # OPTIMAL, [0.5, 0.5], [1.5]
```

To solve the same problem with new data, keep a `Solver`:

```python
from nppro import Problem, Solver

solver = Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0))
solver.solve().x                         # [1.0, 1.0]
solver.update(ub=[0.5, 2.0]).solve().x   # [0.5, 2.0], from the last solution
```

## What it solves

| Problem | Call |
|---|---|
| Quadratic program | `solve_qp(H, f, A=A, lb=…, ub=…, lbA=…, ubA=…)` |
| Linear program | `solve_lp(f, A=A, …)` |
| Least squares with constraints | `solve_ls(C, d, …)` |
| Robust least squares, for data with outliers (Huber loss) | `solve_ls(C, d, wC=1.5)` |
| Constraints that may be violated at a price | `solve_qp(H, f, A=A, ubA=1, wA=100)` |
| Lasso, `½‖Cx − d‖² + μ‖x‖₁` | `solve_ls(C, d, lb=0, ub=0, wx=μ)` |
| Linear support vector machine, squared hinge loss | `solve_svm(X, y, rho)` |
| Linear support vector machine, standard hinge loss | `solve_svm(X, y, rho, loss="hinge")` |
| Data that arrive over time (recursive least squares) | `solver.add_rows(c, y, forget=0.99)` |
| Nonlinear least squares with constraints, a local minimum | `solve_nls(residual, x0, jacobian, lb=…, A=…, ubA=…)`, robust with `wr=…` |
| New matrices, warm start | `solver.update(H=…, A=…)`, `solver.update_hessian(V, g)` |
| Derivatives of the solution | `solver.gradient(v)` |

`H`, `A` and `C` may be numpy arrays or scipy sparse matrices. The
[user guide](https://github.com/ottapav/nppro/blob/main/docs/user-guide.md) explains each of these, with examples.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_ecosystem-dark.svg">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/nppro_ecosystem.svg" alt="How NPPro fits together: a QP, LP or least-squares problem goes to solve_qp, solve_lp or solve_ls for one solve, or to a Solver for repeated solves, optionally presolved; the result can be checked independently. Use through qpsolvers is not released yet." width="640">
</picture>

**When to use something else.** The main factorization is dense, so memory grows with the square of
the size, and sparse data save only part of the time. For tens of thousands of variables with very
sparse matrices, a sparse interior-point or first-order solver is the better choice. A nonconvex `H`
is refused.

## Performance

The dense test sets of [qpbenchmark](https://github.com/qpsolvers/qpbenchmark), run by CI every week:

<!-- benchmarks:start -->
| Test set | Problems | Solved at 1e-6 | Solved at 1e-9 | Unsolved at 1e-6 |
|---|---|---|---|---|
| Maros–Mészáros (dense subset) | 62 | 61 | 50 | QFORPLAN |
| MPC | 64 | 64 | 64 | – |
| Free-for-all (dense) | 22 | 21 | 20 | ICULS1 |

Measured on 2027-01-02 at `7386561` (nppro 2.2.0): each set is solved twice, with
`tol_primal = tol_dual` equal to the level and `tol_rel = 0`, and judged by the
benchmark's absolute primal, dual and gap measures. A problem solved once must
stay solved: CI fails on a regression (`benchmarks/report.py`).
<!-- benchmarks:end -->

NPPro and 15 other solvers on the Maros–Mészáros problems at 1e-9. A curve shows the fraction of
the problems that a solver solves within a factor τ of the fastest one; higher and further left is
better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/maros_meszaros_profile-dark.svg">
  <img src="https://raw.githubusercontent.com/ottapav/nppro/main/docs/assets/maros_meszaros_profile.svg" alt="Performance profile of NPPro and 15 other solvers on the Maros–Mészáros problems at absolute tolerance 1e-9">
</picture>

These are single solves from a cold start, where PIQP and DAQP are often faster. In closed-loop
model predictive control with 450 variables and 300 rows, a warm-started NPPro takes 2.9 ms per step
on average, a quarter of a cold start; a warm-started DAQP takes 1.0 ms. How all this is
measured, and how many problems of QPLIB and MIPLIB 2017 it solves: [benchmarks](https://github.com/ottapav/nppro/blob/main/docs/benchmarks.md).

## How it works

NPPro keeps a feasible point, whose objective never rises, and the set of constraints that are
active there. It repeats three steps:

1. **Newton step.** Minimize the objective with the active constraints held. Follow the step
   along the constraints it meets, to the exact minimum on that path.
2. **Release.** When the multipliers say that active constraints block the descent, release
   all of these together.
3. **Check.** At a solution, recompute the residuals exactly before reporting `OPTIMAL`.

Steps 1 and 2 change many constraints at a time, where a classical active-set method changes one:
32 Newton solves instead of 339 for a problem with 200 variables, 300 rows and 186 active
constraints. (On a cold start, a [prediction](https://github.com/ottapav/nppro/blob/main/docs/projected-search.md) proposes the first set.) One small factor serves every step and is updated, not rebuilt.

The [full description](https://github.com/ottapav/nppro/blob/main/docs/how-it-works.md) covers the method, the factorization and the safeguards;
[the projected search](https://github.com/ottapav/nppro/blob/main/docs/projected-search.md) compares the published search with the new one.

## Documentation

- [User guide](https://github.com/ottapav/nppro/blob/main/docs/user-guide.md): statuses, options, warm start, soft constraints, derivatives,
  threads, and what the [stable interface](https://github.com/ottapav/nppro/blob/main/docs/user-guide.md#public-api) covers
- [How it works](https://github.com/ottapav/nppro/blob/main/docs/how-it-works.md): the method and its implementation;
  [why the prediction converges](https://github.com/ottapav/nppro/blob/main/docs/convergence.md)
- [One core, many problems](https://github.com/ottapav/nppro/blob/main/docs/shared-core.md): what QPs, LPs, fits and support vector machines share, and
  what is within reach
- [Benchmarks](https://github.com/ottapav/nppro/blob/main/docs/benchmarks.md): results and how they are measured
- [NPPro from C](https://github.com/ottapav/nppro/blob/main/docs/c-interface.md): the C library, for programs without Python
- [Development](https://github.com/ottapav/nppro/blob/main/docs/development.md): setup, tests, package layout
- [Design and open work](https://github.com/ottapav/nppro/blob/main/ROADMAP.md), [milestones](https://github.com/ottapav/nppro/blob/main/docs/history.md), [changelog](https://github.com/ottapav/nppro/blob/main/CHANGELOG.md)

## Origin

The method was developed for model predictive control at the Department of Control Engineering,
Faculty of Electrical Engineering, [Czech Technical University in Prague](https://www.cvut.cz/en) (CTU):

- O. Šantin,
  [*Numerical Algorithms of Quadratic Programming for Model Predictive Control*](https://dspace.cvut.cz/handle/10467/65525),
  doctoral thesis, CTU in Prague, 2016: introduces Newton Projection with Proportioning.
- O. Šantin, M. Jarošová, V. Havlena and Z. Dostál,
  [*Proportioning with second-order information for model predictive control*](https://doi.org/10.1080/10556788.2016.1213840),
  Optimization Methods and Software 32(3), 2017.
- P. Otta, O. Šantin and V. Havlena, [*NPPro*](https://doi.org/10.1080/10556788.2024.2436180),
  Optimization Methods and Software 40(3), 2025: the method with affine constraints, which this
  package implements.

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

The software itself: [CITATION.cff](https://github.com/ottapav/nppro/blob/main/CITATION.cff), or *Cite this repository* on GitHub.

## License

MIT, see [LICENSE](https://github.com/ottapav/nppro/blob/main/LICENSE).
