# Dyadic (UᵀDU) versus Cholesky + Givens face factors

`stability.py` keeps a face factor of `H[F, F]` through 300 random variable fixes (delete a
column, re-triangularize) and frees (append a column), as the engine does, and records the
worst reconstruction error `‖UᵀDU − H_F‖/‖H_F‖` (Cholesky: `‖RᵀR − H_F‖`) and the worst
error of the solve `H_F x = b`, median over five seeds, n = 60.

Result (2026-12-09):

| dtype   | cond  | reconstruction, Cholesky | reconstruction, dyadic | solve, Cholesky | solve, dyadic |
|---------|-------|--------------------------|------------------------|-----------------|---------------|
| float64 | 1e2   | 4.8e-16 | 2.9e-16 | 5.2e-15 | 3.4e-15 |
| float64 | 1e6   | 4.2e-16 | 3.6e-16 | 1.3e-11 | 1.3e-11 |
| float64 | 1e10  | 4.5e-16 | 4.3e-16 | 9.1e-08 | 8.3e-08 |
| float64 | 1e14  | 4.6e-16 | 4.5e-16 | 6.7e-04 | 5.4e-04 |
| float32 | 1e2   | 2.3e-07 | 1.2e-07 | 2.1e-06 | 1.2e-06 |
| float32 | 1e4   | 1.9e-07 | 1.2e-07 | 5.6e-05 | 4.8e-05 |
| float32 | 1e6   | 1.8e-07 | 1.2e-07 | 3.8e-03 | 3.4e-03 |

The dyadic factor is never less accurate, and up to twice as accurate in float32. Both are
backward stable; the dyadic rotations also need no square roots. Outcome: the engine's
factor is dyadic (`nppro._core.kernels`, `nppro._core.face`).

![Solve error, dyadic vs Cholesky + Givens](stability.png)

`plot.py` redraws the figure from the table above.
