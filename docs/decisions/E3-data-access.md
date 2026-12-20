# Sparse step 1: `A` through one layer, dense or CSR (E3)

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
  compiled path holds the code of one storage only. `Options(sparse=True)` turns the scaled `A`
  into a `Csr` after scaling.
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
  dense and with `sparse=True`. Both must be bitwise equal to `main` in every field but time.
* `tests/test_sparse.py` covers the `Csr` structure, every kernel against dense (float64 and
  float32, with an empty row and an empty column), and solves of QP, equality (Phase I), LP,
  infeasible (certificate) and least squares, plus presolve, update and fork.
* The compile census allows one specialization per dtype and per storage of `A` and of `H`.
  `nppro.compile(sparse=True)` also compiles the CSR path, which the default leaves out because
  it doubles the time.

## Cost and limits of this step

* **No speed-up yet.** The face stays dense (`W = [U | X]`), so a CSR `A` only changes how rows
  are read. A gather still costs `nF` per row, as dense, because the factor's order sets the
  sum. A row read that costs only its nonzeros needs the sparse face's own order (step 3).
* **The dense block stays allocated.** The workspace still carves a dense `m × n'` block for
  `A` from its shared buffer, and `Csr` is built from it. A caller's sparse matrix (scipy)
  reaching the solver without a dense copy is the next step; `memory_footprint` counts both.

## Next

1. `A` from a scipy sparse matrix, through `Problem`, scaling and presolve, without a dense
   copy and without the dense block of the workspace.
2. A CSR `H` in `metric.py` (a third storage there).
3. The sparse face: an LDLᵀ of the free block, refactored now and then, and a dense Schur
   complement of the updates in between. The rank test, the insertion pivots and the projected
   path work on that Schur complement unchanged.
