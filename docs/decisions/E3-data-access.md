# Sparse step 1: the data through one layer, dense or CSR, and the interface (E3)

## Why

E3 (MASTER_PLAN) adds a sparse path with the same method: the same rules, rank tests and
projected path, with only the storage of `A`, `H` and the face changing. The metric layer (#29)
did this for `H`, so a second storage (the least-squares factor, #30) replaced one module. This
step does the same for `A`.

## Design

* **One layer.** Every read of `A` by the core goes through `_core/data.py`.
  `tests/test_data.py` forbids any other read: a subscript, an attribute other than shape and
  dtype, or a kernel call on `A`. On `main` before #33 it found 27.
* **Two storages, chosen at compile time.** `A` is either a dense array or a `data.Csr`. The
  choice is made by `_jit.by_storage` (moved from `metric.py` and shared with it), so each
  compiled path holds the code of one storage only.
* **Only the accessors have two versions.** Those are the walk over a row's entries
  (`row_begin/row_end/row_col/row_val`), the walk over a column's entries (`col_*`), a loaded
  row (`load_row/loaded/unload_row`), one entry (`entry`) and the κ slot (`kappa/set_kappa`).
  Every kernel is written once on top of them.
  The exceptions are `mul` and `mul_t_add`, whose dense versions keep the four-row `kernels.gemv`.
* **`Csr`.** Each row's nonzeros are stored in ascending column order, followed by a slot for κ,
  Phase I's column, which is stored even when zero. Phase I writes it in O(1), and as the last
  index it keeps every sum in index order. The column index holds positions in the row values,
  not copies, so a write of κ is seen by both.
* **Gathers keep the factor's order.** `row_gather`, `row_dot_gather` and their relatives sum
  over the free set in factor order (`perm`), not by column. A CSR row is therefore scattered
  into a scratch row of length `n'` (`load_row`), read like a dense row, and cleared again
  (`unload_row`). That costs `2·nnz(row)` plus the dense gather and keeps the sums bitwise
  equal. A first version found each entry by binary search instead, a call per entry in the
  hottest loops, and made CSR solves 13× slower than dense (median over the Maros–Mészáros
  dense set). `entry` stays for single entries of different rows.
* **Inlined accessors hold no loop.** numba's IR checks reject a loop inlined into a large
  caller, so the CSR searches and products are compiled functions of their own.

## Gate

Skipping a zero term changes no floating-point sum, apart from the sign of a zero result, so the
two storages must agree exactly, not within a tolerance.

* The 296 test-set solves (Maros–Mészáros dense, MPC, free-for-all, at 1e-6 and 1e-9) are run
  with dense input and with `H` and `A` given sparse. Both must be bitwise equal to `main` in
  every field but time.
* `tests/test_sparse.py` covers the `Csr` structure, every kernel of both layers against dense
  (float64 and float32, with an empty row and an empty column), solves of QP, equality (Phase I),
  LP, infeasible (certificate) and least squares with the matrices given as scipy matrices, as
  `CsrMatrix`, or only `A` or only `H` sparse, plus presolve, update, fork, the measures,
  `save`/`load` and the canonical copy kept by `Problem`.
* The compile census allows one specialization per dtype and per storage of each argument.
  `nppro.compile(sparse=True)` also compiles the sparse paths, which the default leaves out
  because they double the time.

## Cost and limits of this step

* **No speed-up yet.** The face stays dense (`W = [U | X]`), so a CSR `A` only changes how rows
  are read. A gather still costs `nF` per row, as dense, because the factor's order sets the
  sum. A row read that costs only its nonzeros needs the sparse face's own order (step 3).
* **Speed with `H` by rows.** Setup plus solve at 1e-6, one process, against the dense storage
  of the same problem (median per set): 1.7 on MPC and 1.8 on free-for-all, whose `H` is mostly
  dense; 1.3 on Maros–Mészáros (1.8 where more than half of `H` is nonzero, 1.1 where less than
  a tenth is). Maximum 2.9. A mostly dense matrix is better given as an array.
* **Compile time.** The dense paths are unchanged (252 s against 253 s on `main`, a two-core
  container). `compile(sparse=True)` takes 545 s against 465 s for the sparse `A` alone.
* **`n²` memory remains.** A sparse `A` or `H` has no dense copy in the solver (the workspace
  leaves out the block of `A`), but the dense face factor `W` is `n' × (n' + p)`.

## The interface (decided before the first release with sparse data)

* **Storage follows the input type.** `H`, `A` and the least-squares `C` given as scipy sparse
  matrices (anything with `tocsr()`) or as `nppro.CsrMatrix` are kept sparse; arrays stay dense.
  There is no option: the `Options.sparse` of #34 was removed before any release.
* **scipy stays optional.** nppro recognises a sparse matrix by `tocsr()` and reads its arrays.
  It needs sparse matrices of its own (the symmetric part of `H`, `CᵀC`), so `Problem` keeps a
  read-only canonical `CsrMatrix` (rows, columns ascending, duplicates summed, no explicit
  zeros) with the few operations nppro needs: `M @ x`, `M.T @ y`, `abs`, `astype`, `toarray`.
* **`H` by rows.** A `data.Csr` without the κ slot is a third storage of the metric
  (`metric.py`, beside the dense `H` and the least-squares `Factor`). Its accessors keep the
  dense order as for `A`: rows in column order, gathers through the scratch row, `column_axpy`
  through the column index, and the face block of `ldl` filled from loaded rows before the
  elimination shared with the dense storage. `_jit.by_storage` takes any number of storages.
* **Around the solver.** Scaling walks the rows of `H` (a maximum over the same entries: the
  same factors), and the KKT and certificate measures and `PresolvedProblem.save`/`load` read
  sparse matrices. Presolve compares whole rows of `A` and still makes a dense copy, as do the
  least-squares factor (it reads `C` dense) and branch-and-bound (it permutes `H` and `A`), with
  a `SparseInputWarning` when the copy is large.

## Next

1. The sparse face: an LDLᵀ of the free block, refactored now and then, and a dense Schur
   complement of the updates in between. The rank test, the insertion pivots and the projected
   path work on that Schur complement unchanged.
2. Presolve and the least-squares factor on sparse data.
