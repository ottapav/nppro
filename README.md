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

**Status:** early development (M0-M1: problem definition, KKT oracle, face-factor kernels, test
generators). The solver is not implemented yet. See [ROADMAP.md](ROADMAP.md).

## Requirements

Python 3.15 or newer, numpy.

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
