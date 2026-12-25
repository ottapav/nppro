# Tree reductions, and where rounding errors build up (2026-12-25)

**Question.** A dyadic reduction eliminates one entry of a column at a time. Many of them in a row on
one column make a long chain: does reducing them as a batch lose fewer digits, and where in the
solver would that help?

**Why a chain loses digits.** Each entry of the factor is a sum over all rows, updated one row at a
time. Its error grows like the square root of the number of rows, as in any running sum. There is no
cancellation in a reduction (all weights are positive). Reducing a whole column as one batch does
not help by itself (43 eps against 45 at 20 000 x 20): the sum over the rows is as long. A better
summation does: with error-carrying sums 0.4 eps, but 1.5 to 2.5 times the time.

**Decision.** Pairwise summation of triangles (a tree, TSQR without `Q`): blocks of `4(n + 1)` rows are
reduced with the present kernel, and the triangles are merged in pairs with the same kernel
(`rows.rotate_in_tree`). Every fit goes through that routine: `solve_ls`, the squared hinge of
`solve_svm`, soft rows, `add_rows`. The leaves are independent, so they could run in parallel.

Relative error of the solution of `solve_ls` against a long double reference, and time (one thread):

| Rows x columns, cond | Before | Tree | Time |
|---|---|---|---|
| 2 000 x 20, 1e3 | 3.0e-15 | 1.3e-15 | 1.10 -> 1.12 ms |
| 20 000 x 20, 1e3 | 4.0e-15 | 7.0e-16 | 8.8 -> 9.0 ms |
| 200 000 x 20, 1e3 | 2.8e-14 | 5.8e-16 | 92 -> 94 ms |
| 20 000 x 20, 1e6 | 7.7e-15 | 8.4e-16 | 8.9 -> 8.9 ms |
| 20 000 x 200, 1e3 | 1.8e-14 | 8.2e-15 | 300 -> 304 ms |

**The other places**, error in eps, short and long chain:

| Place | Short | Long | Decision |
|---|---|---|---|
| Dense factorization of `H` | 0.9 (n = 50) | 4.9 (n = 800) | leave: LAPACK has 1.9 |
| Face factor of a fit | 3.2 (n = 20) | 7.0 (n = 400) | leave: the chain is at most `n` |
| Matrix of the prediction | 1.0 (32 rows) | 8.3 (3 200 rows) | leave: it only predicts |
| Matrix-vector product | 1.0 | 1.6 (5 000) | leave |
| Updates in a row on one factor | 2.3 (10) | 39 (5 000) | leave: at most 252 between rebuilds on 73 solves, median 2 |
| Rows added one call at a time (`add_rows`) | | grows | not possible: they arrive one by one |

**Schur factor.** On ill-conditioned faces `U_S^T D_S U_S` differs from `X^T D X` by up to 4e6 eps: the
insertion on residuals (`face._block_residual`) loses `eps*cond`. It does not reach the results. With
the correction step after every solve, the multipliers of 86 faces of real problems (cond up to
4e6) have a relative error of at most 6e-15 and the directions of at most 2.4e-14. Sums in pairs there
change nothing.
