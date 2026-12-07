# NPPro

Python implementation of **NPPro** (Newton Projection with Proportioning), an
active-set solver for convex quadratic and linear programs with box and
affine constraints:

```
minimize    ½ xᵀ H x + fᵀ x
subject to  lb  ≤ x  ≤ ub
            lbA ≤ A x ≤ ubA
```

The method follows Chapter 3 of P. Otta, *Multiple-Domain Optimal Control*,
PhD thesis, CTU in Prague (2023).

**Status:** early development (milestone M4). `solve_qp` and `solve_lp` solve strictly convex QPs
and linear programs with box and affine constraints from any start: a Phase I LP, run by the same
engine, finds a feasible point. `Solver` keeps the workspace for repeated solves (`update`,
warm start, `memory_footprint`). `INFEASIBLE` and `UNBOUNDED` come with a certificate that
`certificate_residuals` checks independently. Semidefinite `H` and presolve follow in M5-M6.
See [ROADMAP.md](ROADMAP.md).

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

## Requirements

Python 3.15 or newer, numpy and numba (the first call of each kernel is compiled and cached).

## Development

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv -e . --group dev
.venv/bin/pytest
.venv/bin/ruff check
.venv/bin/mypy
```

## License

MIT, see [LICENSE](LICENSE).
