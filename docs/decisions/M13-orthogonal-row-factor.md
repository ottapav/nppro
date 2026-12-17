# Decision: an orthogonal factor of the active rows (M13 item 1)

Owner's decision, 2026-12-17: replace the Schur-complement factor of the active rows by an
orthogonal one, carefully and without regression (option (b) of
`experiments/near_dependent/README.md`).

## Problem

The face factor stores `UᵀDU = H̄`, `X = D⁻¹U⁻ᵀĀᵀ` and the dyadic factor
`U_SᵀD_SU_S = S = XᵀDX = Ā H̄⁻¹ Āᵀ`. Inserting a row computes its pivot as a difference of
squares, `ρ² = ‖z‖² − ‖t‖²`, and every solve goes through `S`, so the conditioning of the
active rows is squared: a row independent to a relative residual below about `√eps·κ`
cannot be told from a dependent one, and the rank test needs the floor `16·eps·κ²`. The
small reproductions of QCAPRI (`experiments/near_dependent`) fail exactly there; DAQP
solves them all.

## Design

Keep `U, D` and the dyadic style (no square roots). Replace `X` by `V` in the same columns
of `W`, with

* `X = V U_S` (`U_S` unit upper triangular, in `RS`),
* `VᵀDV = D_S` (diagonal, on the diagonal of `RS`): the columns of `V` are `D`-orthogonal.

`V` is the thin `Q` of the QR factorization of `D^½X` with its columns scaled by the
diagonal of `R = D_S^½U_S`: `D^½X = (D^½V D_S^-½)(D_S^½U_S)`. `S = U_SᵀD_SU_S` as before, so
`RS` keeps its meaning; what changes is how it is computed and how it is used.

| operation | now (Schur complement) | orthogonal |
|---|---|---|
| insert a row | `s = U_S⁻ᵀXᵀy`, `ρ² = yᵀD⁻¹y − sᵀD_S⁻¹s` | residual `r = D⁻¹y − Vc`, `c = D_S⁻¹Vᵀy`, reorthogonalized once (CGS2); `ρ² = rᵀDr` as a sum of squares; new `V` column `r`, new `U_S` column `c` |
| block of rows | pivoted `LDLᵀ` of the block's Schur complement | pivoted Gram–Schmidt of the block's residuals (largest relative residual first, reorthogonalized) |
| remove a row | dyadic column deletion in `RS` | the same rotations, applied to the columns of `V` as well (`v_t ← v_j + a v_i`, `v_b ← (g_j v_i − a g_i v_j)/h_i`) |
| fix a variable | dyadic deletion in `U` (rows of `[U | X]`), then `ldl_downdate(S, g xxᵀ)` | the same deletion on `[U | V]`, then the downdate of the diagonal `D_S − g ttᵀ = MᵀD̄M` (method C2), `V ← V M⁻¹`, `U_S ← M U_S` |
| free a variable | new row of `[U | X]`, `ldl_update(S, g xxᵀ)` | new row `t = U_S⁻ᵀ(ā − U_SᵀVᵀu)/g` of `V`, the update `D_S + g ttᵀ = MᵀD̄M` (method C1), `V ← V M⁻¹`, `U_S ← M U_S` |
| Newton direction | `λ = S⁻¹Xᵀy`, `d̃ = D⁻¹y − Xλ`, a second projection | `c = D_S⁻¹Vᵀy`, `d̃ = D⁻¹y − Vc`, a second projection; `λ = U_S⁻¹c` |
| restore, `prove` | solves with `S` | `V D_S⁻¹U_S⁻ᵀ` and `U_S⁻¹D_S⁻¹Vᵀ` |

`M` of a rank-one change of a diagonal is the identity plus, in row `k`, a multiple of `t`
right of the diagonal, so `V M⁻¹` and `M U_S` cost `O(nF·K)` and `O(K²)` with running sums:
the same order as now.

Projections onto the span of `V` are orthogonal projections: their error is `O(eps)` relative
to `‖y‖`, independent of `κ(R_S)`, so a pivot is resolved down to a relative residual of
`O(eps·κ)` instead of `O(√eps·κ)`.

## Plan, each step measured before the next

1. **Same rules, new representation.** The rank test keeps `τ_dep` and its floor, the noise
   level keeps its formula. Expected: the same rows chosen up to rounding, the same results
   on the three test sets, the face tests against the dense reference unchanged.
2. **Rules that use the accuracy.** The floor of the rank test from `16·eps·κ²` to a bound of
   the rounding of the residual (`O(eps·κ)`), then `τ_dep`, judged on the family of
   `experiments/near_dependent` and the three test sets.
3. **Simplify.** With pivots resolved to rounding, the lenient tolerances of blocked and
   proven rows (`evidenced_tol2`, the floor `eps`) and part of the `DEP_*` machinery may no
   longer be needed; each removal measured.

A step that regresses a test set is not merged.

## Results of step 1 (2026-12-17, branch `feat/orthogonal-row-factor`)

Implemented as designed (`kernels.dyadic_delete_cols`, `apply_col_rotations`,
`rank_one_*`; `face._block_project`, `_block_orthogonalize`). The face tests against the
dense reference pass unchanged, and the full suite passes once the face corpus is
re-recorded.

Three test sets against `main` (frozen copies, 2 vCPU, geometric mean with a 1 ms shift):

| set | tolerance | solved, `main` → orthogonal | geometric mean | total time |
|---|---|---|---|---|
| Maros–Mészáros | 1e-6 | 60 → 61 | 14.4 → 17.9 ms | 15.5 → 29.5 s |
| Maros–Mészáros | 1e-9 | 48 → 50 | 15.2 → 18.3 ms | 24.1 → 29.0 s |
| free-for-all | 1e-6 | 21 → 21 | 2.7 → 3.3 ms | 0.45 → 0.74 s |
| MPC | 1e-6 | 64 → 64 | 1.02 → 1.29 ms | 0.41 → 0.74 s |

At 1e-9 QGROW7, QADLITTL, QSHARE2B, QPCBOEI1 and QSHARE1B are solved, QPCBOEI2 is lost.

**Cost.** Every row insertion reads `V` twice (coefficients, then the residual), where the
Schur complement read `X` once; every change of the free set applies a rank-one transform
to `V` (`O(nF·K)`); every row removal rotates the columns of `V` after it. Measured on
QUADCMPC3 (n 384, m 448): 31.6 → 60 ms; QGROW15 about 2× per iteration. The second
projection is already limited to the columns that lose all but `1e-6` of their squared
norm, and the rotations are batched and interleaved.

**Family of `experiments/near_dependent`** (clean solves of 200): unchanged at the same
rules (188/160/195/200 at `δ` = 1e-5/1e-7/1e-9/1e-11, `main` 186/160/190/200). Using the
accuracy (step 2) does not help it: the floor `(16·eps·κ)²` instead of `16·eps·κ²` gives
185/162/195/200, and lowering `τ_dep` to 1e-9 or 1e-11 makes it worse (156/178 and 149/142
at `δ` = 1e-7/1e-9). The failures of the family are not a matter of resolving the pivot: a
row independent to 3e-9 that joins the factor makes it ill-conditioned for every later step.

**Reading.** The orthogonal factor is more accurate (two more problems at 1e-9, one at 1e-6)
and about 25 % slower in the geometric mean, up to 2× on problems dominated by the factor.
It does not by itself remove the cause of the QCAPRI loop. Not merged; owner to decide.
