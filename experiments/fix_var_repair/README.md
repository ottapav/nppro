# Local repair of the `fix_var` breakdown (2026-12-16) — not adopted

**Question.** On the slow Maros–Mészáros problems, 99 % of the factor rebuilds follow a failed
`ldl_downdate` in `face.fix_var`, and `transition` then calls `reset` (ROADMAP M8, *Measured
2026-12-16*). Can the factor be repaired in place, with the rows a rebuild would keep?

**Two causes of the failed downdate**, counted with temporary counters:

1. *A kept row became dependent* on the smaller face. Fixing a variable lowers the rank of
   the active rows by at most one. `reset` inserts the kept rows in their order without
   pivoting and rejects the first whose pivot fails the per-row test of `_block_pivot`.
   After a sequence of fixes, the greedy choice of rows equals the choice on the final face:
   a row dependent on its predecessors stays dependent on a smaller face.
2. *Accuracy alone.* The downdate's global test (`α² = 1 − g tᵀS⁻¹t ≤ τ²`, LINPACK `dchdd`)
   fails, yet no row fails the per-row test. `reset` then rebuilds with the same rows. After
   variant (a) below, this is most of the rebuilds that remain (QSCFXM1 5 697 of 5 699,
   QSCTAP1 410 of 412, QSCSD1 514 of 715).

When the same `transition` also frees variables, both variants still call `reset`. A rebuild
judges the rows on the final face, where a dropped row may be independent again.

**Variants** (patches against `main` 9020fd9, `git apply`):

- (a) `drop_row.patch`. From `q = U_S⁻ᵀt` (left by the failed downdate), the downdated pivots
  are `d̄_k = d_k σ_{k+1}/σ_k` (method C2). The first that fails the per-row test, with
  `‖z_k‖² = S_kk − g t_k²`, is removed from `R_S` (`dyadic_delete`) and `X`, marked dependent,
  and the downdate repeated: O(n_F·K + K²). Cause 2 still calls `reset`.
- (b) `schur_from_x.patch`. Any failed downdate rebuilds `R_S` alone, as the `LDLᵀ` of `XᵀDX`
  with the per-row test, kept rows in order: O(n_F·K² + K³). This covers both causes.
- (a′) (a) plus `forget_measured` and a re-test of every dependent row after a drop, as
  `reset` does (not saved as a patch: two lines in `transition`).

**Results** (tolerance 1e-6 absolute; time in ms, one run after compilation; *base* is
`main`, best of three from `benchmarks/results/vs_active_set_20261216.json`; `it` counts
iterations including Phase I and discarded attempts; `rb` counts rebuilds):

| problem | base | (a) | (b) | (a′) |
|---|---|---|---|---|
| QSCFXM1 | 4 123, 5 153 it, 1 037 rb | **MAX_ITER** | **MAX_ITER** (3 rb) | **MAX_ITER** |
| QGROW7 | 563 | **cycling** | **cycling** | 681 |
| QGROW15 | 5 247 | **inaccurate** | **inaccurate** | **NUMERICAL_ERROR** |
| QSCSD1 | 3 128, 4 179 rb | 2 011, 715 rb | **NUMERICAL_ERROR** | **NUMERICAL_ERROR** |
| QSCTAP1 | 2 863, 1 108 rb | 2 083, 412 rb | 2 630 (restart, 4 rb) | 2 073 |
| QSTAIR | 2 638 | 2 293 | 1 449 | 1 409 |
| QBANDM | 2 416, 334 rb | 1 732, 103 rb | 1 501, 2 rb | 1 738 |
| QSCORPIO | 1 577, 325 rb | 1 107, 140 rb | 1 808, 2 rb | 1 192 |
| QSCAGR25 | 1 239 | 1 371 | 1 819 (restart) | 1 331 |
| QBRANDY | 1 141, 960 rb | 536, 233 rb | 830, 4 rb | 708 |
| QBORE3D | 624 | 467 | 408 | 512 |
| QE226 | 357 | 443 | 340 | 460 |

`refactor_every = 100` or `400` brings QSCFXM1 back under (a), not QGROW7 or QGROW15.

**Findings.**

- The rebuilds are not wasted work. A rebuild also recomputes `U` and `X` from `H` and `A`,
  forgets the measured dependencies and re-tests the dependent rows. Each variant removes
  some of this and loses two to four problems that ended `OPTIMAL` before.
- Which problems a variant loses changes from variant to variant: (a′) recovers QGROW7 but
  loses QSCSD1. The degenerate Maros–Mészáros problems are path sensitive, so a change of
  the rebuild schedule cannot be judged by itself until the path is robust (lexicographic
  ratio test, ROADMAP M12 item 1).
- Even where the variants solve, the gain is at most 2× (QBRANDY under (a)). These problems
  take 1 000–3 000 iterations at O(n_F²) per update, where DAQP needs 6–130 ms in total. The
  gap to DAQP is mostly the number of iterations on degenerate vertices, not the rebuilds.
- (b) shows that K ≈ n_F on these faces: rebuilding `R_S` alone costs nearly as much as
  `reset`.

**Not adopted.** The solver is unchanged. Revisit (a) once the path is robust: it removes up
to 80 % of the rebuilds at O(n_F·K) each.
