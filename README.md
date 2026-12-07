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

**Status:** early development (milestone M3). `solve_qp` solves strictly convex QPs with box
and affine constraints, starting from a feasible point (the origin by default). Linear programs,
the Phase I that finds a feasible start, semidefinite `H`, presolve and `Solver` for repeated
solves follow in M4-M6. See [ROADMAP.md](ROADMAP.md).

```python
import numpy as np
from nppro import solve_qp

# min ½‖x‖² − 2·(x₁ + x₂)   s.t.  x₁ + x₂ ≤ 1
r = solve_qp(np.eye(2), [-2.0, -2.0], A=[[1.0, 1.0]], ubA=1.0)
r.status, r.x, r.lam_A  # OPTIMAL, [0.5, 0.5], [1.5]
```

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
