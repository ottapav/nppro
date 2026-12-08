# numba vs Rust on the factor kernels (ROADMAP §11.2)

Rust ports of `chol_inplace`, `delete_col_triu` + `givens_sweep`, `gemv_x` and
`trsv_upper_t` with the same arithmetic (same products, same summation order, no FMA
contraction), compiled for the host CPU like numba. `compare.py` times both and checks
that the results agree bitwise.

    cd experiments/rust_kernels && cargo build --release && cd ../..
    python experiments/rust_kernels/compare.py

## Results (2 vCPU Xeon @ 2.3 GHz, shared VM, µs per call)

Before (inner loops written as `for j in range(i + 1, n): b[j] -= row[j] * bi`):

| kernel              |    n | numba | Rust | Rust/numba |
|---------------------|-----:|------:|-----:|-----------:|
| chol_inplace        |  200 |   298 |  132 |       0.44 |
| chol_inplace        | 1200 | 63827 | 32891|       0.52 |
| delete+givens_sweep |  200 |  59.5 | 31.2 |       0.52 |
| trsv_upper_t        |  600 |   117 | 36.3 |       0.31 |
| gemv_x              |  600 |  51.5 | 34.0 |       0.66 |

numba emitted only scalar instructions for these loops (no packed `vmulpd`), Rust
vectorized them with AVX. The cause is the loop form, not the language: numba
vectorizes a loop over a zero-based slice (`tail = b[i+1:n]; for j in
range(tail.shape[0])`) but not one over `range(i + 1, n)` on the full array.

After rewriting the inner loops over zero-based slices (same operations, bitwise the
same results): `results.txt`. numba and Rust are within 3 % of each other for n ≥ 600
and within 10–25 % at n = 50–200 (call overhead of the timing loop).

Conclusion: a Rust port of the kernels gives no speed by itself. Its benefits are
elsewhere (no JIT warm-up, a C ABI for embedded use, a cheaper call boundary for tiny
problems); see ROADMAP §11.2.
