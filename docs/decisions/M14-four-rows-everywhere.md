# Back substitution takes four rows at a time, as the rest of the core (2027-01-02)

**Question.** Products, the forward substitution, the projection and the rows that enter together take four rows at a time.
Back substitution did not: `trsv_unit`, and a copy of it in `face.backward`, were one running sum per row, which a
processor cannot do in parallel. `backward` was about a fifth of the kernel time of warm model predictive control. Can
the core follow one scheme?

**Decision** (`kernels`, `face`).

- `trsv_unit` takes groups of four from the last row: first the columns behind the group, whose four sums run side by
  side, then the 4 x 4 triangle. The rows left over come first, where they are short.
- `face.backward` is `d -= X t` (`gemv_sub`, new) and `trsv_unit`. It has no loop of its own any more.
- The four sums are one kernel in C++, `add_four_sums`, also in `gemv` and `face.project`.
- `us_solve_t`, `x_solve` and `x_subtract`, the products with a block of entering rows, use `add_scaled_rows`, and
  `trmv_unit_t_add` uses `add_four_rows`: four rows at a time, the same bits.

The order of the sums of back substitution changes and with it the last bits, so the golden data is recorded again. The
reference in Python has the same order.

**What stays one row at a time, and why**

| | Why |
|---|---|
| `dyadic_add_row`, `dyadic_remove_row`, `dyadic_delete` | one row or column enters or leaves, and there is no second one. Several that enter go through `dyadic_add_rows` |
| `row_dot` and its relatives | they read one row of the data, dense or sparse, chosen by the caller |
| `block_schur`, `block_ldl`, `block_residual`, `block_project` | their loops run along the up to 32 columns of the block, with terms weighted in double precision |

**Measured.** `backward` alone, `K = n/2`, float64, AVX2, ns:

| n | g++ before | g++ after | clang before | clang after |
|---|---|---|---|---|
| 4 | 20 | 15 | 14 | 12 |
| 20 | 228 | 140 | 153 | 111 |
| 100 | 3415 | 2402 | 3843 | 2131 |
| 400 | 71284 | 35968 | 77532 | 31025 |

Whole solves, best / median of 4 runs on a shared machine, time after / before: oscillating masses, horizon 10: 0.93 / 0.96,
horizon 30: 0.90 / 0.86; QP n = 50: 1.00 / 0.98, n = 200: 0.96 / 0.96; least squares n = 100: 1.00 / 1.00; LP n = 60: 1.01 / 1.02.

Results: of 1500 random QPs and LPs with up to 50 variables none ends with another status, 8 take another number of Newton
solves, and the objectives agree to 2e-15. Not measured: the Maros-Meszaros and MPC test sets.

**Rejected**

| | Why |
|---|---|
| each sum in 8 or 16 parts | slower than before below 50 to 100 variables |
| eight rows in `forward` | 0 to 15 % faster from 200 variables on, 20 to 40 % slower below 50 (g++, AVX2) |
| `gemv` with 16 rows in AVX2 intrinsics | up to 1.9 times as fast alone, little in a whole solve, 110 more lines |
