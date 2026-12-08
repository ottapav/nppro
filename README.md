# NPPro

[![CI](https://github.com/ottapav/nppro/actions/workflows/ci.yml/badge.svg)](https://github.com/ottapav/nppro/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/ottapav/nppro/branch/main/graph/badge.svg)](https://codecov.io/gh/ottapav/nppro)
[![PyPI](https://img.shields.io/pypi/v/nppro.svg)](https://pypi.org/project/nppro/)
[![Python](https://img.shields.io/pypi/pyversions/nppro.svg)](https://pypi.org/project/nppro/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-2a6db2.svg)](https://mypy-lang.org/)

Python implementation of **NPPro** (Newton Projection with Proportioning), an
active-set solver for convex quadratic and linear programs with box and
affine constraints:

```
minimize    ½ xᵀ H x + fᵀ x
subject to  lb  ≤ x  ≤ ub
            lbA ≤ A x ≤ ubA
```

The method follows
P. Otta, O. Šantin and V. Havlena, *NPPro: a Newton projection with proportioning solver for
quadratic programming with affine constraints*, Optimization Methods and Software 40(3), 525–556 (2025),
[doi:10.1080/10556788.2024.2436180](https://doi.org/10.1080/10556788.2024.2436180).
The thesis P. Otta, *Multiple-Domain Optimal Control*, CTU in Prague (2023), Chapter 3, is the longer
version of the same method.

**Status:** alpha (0.1). Dense convex QP (positive definite or semidefinite `H`) and LP with box and
affine constraints, from any start (a Phase I LP, run by the same engine, finds a feasible point).
`Solver` keeps one static workspace for repeated solves (`update`, warm start, known
`memory_footprint`); `presolve` reduces the structure of `A` once; `INFEASIBLE` and `UNBOUNDED` come
with certificates that `certificate_residuals` checks independently. Sparse storage is not
supported yet (sparse input is converted to dense, see the [user guide](docs/user-guide.md)).
The roadmap is in [ROADMAP.md](ROADMAP.md), the changes in [CHANGELOG.md](CHANGELOG.md).

```python
import numpy as np
from nppro import solve_qp

# min ½‖x‖² − 2·(x₁ + x₂)   s.t.  x₁ + x₂ ≤ 1
r = solve_qp(np.eye(2), [-2.0, -2.0], A=[[1.0, 1.0]], ubA=1.0)
r.status, r.x, r.lam_A  # OPTIMAL, [0.5, 0.5], [1.5]
```

Repeated solves with changing data reuse one workspace and start from the previous solution:

```python
from nppro import Problem, Solver

solver = Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0))
solver.solve().x  # [1.0, 1.0]
solver.update(ub=[0.5, 2.0]).solve().x  # [0.5, 2.0]
```

The arrays of a `Result` from `Solver.solve()` are read-only views of the solver's buffers and
stay valid until the next `solve()`; call `Result.copy()` to keep them.

More in the **[user guide](docs/user-guide.md)**: what `OPTIMAL` guarantees, all statuses, warm start
and `update`, result lifetime, memory, float32, time limits, Ctrl-C, threads, presolve.

## Installation

```bash
pip install nppro                                   # from PyPI
pip install git+https://github.com/ottapav/nppro    # latest development version
```

Python 3.12 or newer (Linux, macOS, Windows); numpy and numba are installed with it.

**First solve.** The computational core is compiled by numba on first use and cached on disk next
to the installed package: the first solve after an install or upgrade takes about a minute (every
path compiled: QP, LP, proximal loop, certificates). Move that cost to a build step with

```python
import nppro
nppro.compile()                           # float64; nppro.compile((np.float64, np.float32)) for both
```

Later processes load the cache in well under a second. A read-only installation (a container
layer, a system site-packages) needs `nppro.compile()` at build time, or `NUMBA_CACHE_DIR` pointing
to a writable directory.

## Development

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e . --group dev
.venv/bin/pytest
.venv/bin/ruff check
.venv/bin/mypy
```

## Citing

See [CITATION.cff](CITATION.cff) (GitHub: *Cite this repository*).

## License

MIT, see [LICENSE](LICENSE).
