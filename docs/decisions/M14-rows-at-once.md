# Several rows rotated in at once (2026-12-27)

**Question.** A fit is reduced to its factor one row at a time (`kernels.dyadic_add_row`), 1.5 to 3
times slower than LAPACK. Can the same rotations be done faster, without another method?

**Decision.** `kernels.dyadic_add_rows` takes any number of weighted rows. It does the rotations of the
one-row kernel in another order: at a pivot, four rows are reduced before the next pivot. Callers fill a
block and do not see the grouping. It serves the rows of a fit wherever several enter together: setup
and `add_rows` (`rows.rotate_in`, `rows.merge`), soft rows, the face factor of a fit
(`metric._ldl_factor`) and the rows of its prediction (`predict._build`).

The rotation itself is one function, `kernels._rotation`, for rows that enter (one or four at a time)
and for a column that leaves (`kernels.dyadic_delete`).

**Why it is faster.**

* One division per rotation instead of one per entry: the new row is `(d/h) u + (a g/h) v`. This is
  about 2.6 of the gain at 200 columns.
* A row of the factor is read and written once for four rows: another 1.5 to 1.7.

**Why four.** Loads and stores per entry and row are `2 + 2/k` for `k` rows, so little is left to gain
beyond four, and the 12 coefficients of four rotations fit the 16 vector registers of AVX2. Measured from
1 to 10 rows with numba, gcc and clang: 3 to 5 are within a few percent, 6 and more are slower.

**What was rejected.**

* `u + (a g/h) (v - a u)` saves one multiplication and cancels when a heavy row meets a light pivot:
  133 eps on random rows against 4, and a complete loss on sparse ones.
* A Householder reflector on the dyads is as fast, but needs a square root per pivot and is 3 to 13 times
  slower for one row.
* The Gram matrix with Cholesky is 2.5 times faster and loses half of the digits.
* For QPs and LPs, whose working set changes by single rows and columns: a pass that lets rows enter and
  leave together (3 to 8 % of a predicted solve, 0 to 1 % of the active-set loop), entering rows of a
  prediction in fours (1 %), and keeping the matrix beside its factor. Each needs a second code path for
  what one rotation does already.

**Accuracy.** The error of `UᵀDU` is that of the one-row kernel (median 2 to 6 eps on random, badly
weighted, nearly dependent and sparse rows, in both precisions). An entry whose `g a²` underflows counts as
zero, so an empty pivot is not divided by zero.

**Time** (ms, one thread, random data, runs of both versions in turn):

| | Before | After | |
|---|---|---|---|
| `solve_ls` with bounds, 40 x 10 | 0.33 | 0.32 | 1.0 |
| 800 x 20 | 0.76 | 0.59 | 1.3 |
| 2 000 x 50 | 3.7 | 2.1 | 1.8 |
| 20 000 x 100 | 103 | 47 | 2.2 |
| 4 000 x 400 | 249 | 102 | 2.4 |
| `solve_svm`, 2 000 x 50 | 9.1 | 7.7 | 1.2 |
| `add_rows`, 1 row, 100 columns | 0.055 | 0.057 | 1.0 |
| `add_rows`, 64 rows, 100 columns | 0.35 | 0.17 | 2.1 |

**Golden data.** Fits change in the last digits: 15 records of whole solves, with the same verdicts and
counts. One of them, `fit_dependent`, ends at another of its many minimizers with the same objective: which
one it finds changes with one unit in the last place of the data, before and after. All records of QPs
and LPs are unchanged.
