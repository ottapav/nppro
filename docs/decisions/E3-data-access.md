# Sparse step 1: every read of `A` through one layer (E3)

Planned on branch `feat/data-access`, from `main` after the constants cleanup.

## Why

E3 (MASTER_PLAN) adds a sparse path with the same method: the same rules, rank tests and
projected path, with only the storage of `A`, `H` and the face changing. The metric
layer (#29) did this for `H`, so a second storage (the least-squares factor, #30) replaced one
module. `A` needs the same before CSR data can reach the core.

## What is left

`tests/test_data.py` counts 20 direct subscripts of `A` outside `data.py` and `kernels.py`.
They fall into three groups:

* **Row loops** (scaling 1, propagate 2, invariants 1, start 3, certificate 2, rules 1):
  every entry of one row in index order. In CSR they are loops over the row's nonzeros.
* **Single entries and columns** (face 3, rules 1, certificate 1): `A[j, i]` for given
  `j, i`, or a column gathered on the active rows. In CSR an entry is a binary search in its
  sorted row, and a column is a read of a CSC copy that is built once at setup.
* **Writes of the Phase I column** (start 4 reads and writes of `A[j, n]`): `κ`'s column
  lives inside `A` as its last column.

The whole-matrix uses do not show up as subscripts, but they read `A` too:
`kernels.gemv` and `gemv_t_add` on `w.A` (engine, measure, certificate, rules), and
`w.A.ravel()` for `‖A‖∞` (engine). They become `data` functions with the same summation order.

## Design

* `data.py` gets the storage dispatch of `metric._by_storage`: a dense array, or a `data.Csr`
  (`indptr`, `indices`, `values`, `ncols`, plus the CSC copy). Each compiled path holds one
  storage only.
* A row loop becomes `for p in range(data.row_begin(A, j), data.row_end(A, j, ncols))` with
  `data.col(A, j, p)` and `data.val(A, j, p)`. Dense: `p` is the column and the inlined loop is
  the loop it replaces. CSR: `p` walks the row's nonzeros in index order.
* **The κ column** gets a reserved last slot in every CSR row. Phase I writes it in O(1)
  (`data.set_kappa`), and as the last index it keeps every sum in index order.
* **Gate**: dense results bitwise unchanged on the 296 test-set solves, and the same 296 solves
  with `A` stored as CSR bitwise equal to dense. Skipping a zero term changes no
  floating-point sum, apart from the sign of a zero result, so equality is the
  right test, not closeness. The compile census allows one specialization per dtype and per
  storage of `A`. The direct-access count in `test_data.py` drops to zero.

## Not in this step

The face stays dense (`W = [U | X]`): a CSR `A` here only changes how rows are read. The
sparse face (an LDLᵀ of the free block, refactored now and then, plus a dense Schur complement
of the updates in between) is step 3, and a CSR `H` in `metric.py` is step 2.
