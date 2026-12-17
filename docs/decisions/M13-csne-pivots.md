# Prototype: insertion pivots from corrected seminormal equations (M13 item 1)

Branch `feat/csne-pivots`, from `main`. It is the alternative to the orthogonal factor
(`feat/orthogonal-row-factor`, `docs/decisions/M13-orthogonal-row-factor.md` there) that keeps
`main`'s representation.

## Why

The orthogonal factor fixes QCAPRI, but its basis `V` fills in. On QUADCMPC3 `V` has 33 % of
its entries nonzero where `X` has 1.7 %; on QSTAIR the figures are 52 % and 4.2 %. Every
operation on `V` therefore costs the dense `nF·K`.

## What changes

Nothing in the representation: `W = [U | X]` with `X` sparse, and the dyadic factor `U_S, D_S`
of `XᵀDX` (the dyadic `R` of `D^½X`, a QR without `Q`), with `main`'s updates, downdates
and column deletion. Only the pivots of inserted rows change:

* A block of rows is first factored as in `main` (difference formula `‖z‖² − ‖t‖²`, pivoted
  `LDLᵀ` of the block's Schur complement).
* If a pivot it tested is below `CANCEL = 1e-4` of `‖z‖²`, it has cancelled: its relative
  error, about `2·eps·κ/CANCEL`, may decide the rank test. The block is then decided on
  residuals instead (`face._block_residual`, `_block_pivot`):
  * `r = x − Xc` with `U_SᵀD_SU_S c = XᵀDx`, solved once more for `r` (Björck's corrected
    seminormal equations);
  * a pivoted Gram–Schmidt of the block's residuals, reorthogonalized when a column keeps
    less than `1e-6` of its squared norm.

  Every pivot is then a sum of squares. The rank rules (`τ_dep` and the floor `16·eps·κ²`)
  are unchanged.

The accuracy of the corrected equations matches QR while `eps·κ(R_S)²` stays well below 1,
that is `κ < 1/√eps ≈ 6.7·10⁷`. The downdate of `fix_var` stays `main`'s.

## Results

Three test sets, all three branches run back to back on the same machine (frozen copies,
2 vCPU, geometric mean with a 1 ms shift). Each cell gives problems solved, then the
geometric mean.

| set | tolerance | `main` | orthogonal | this prototype |
|---|---|---|---|---|
| Maros–Mészáros | 1e-6 | 60/62, 15.4 ms | 61/62, 16.9 ms | 61/62, 17.6 ms |
| Maros–Mészáros | 1e-9 | 48/62, 15.9 ms | 48/62, 16.6 ms | 50/62, 17.7 ms |
| free-for-all | 1e-6 | 21/22, 3.0 ms | 21/22, 3.4 ms | 21/22, 3.4 ms |
| free-for-all | 1e-9 | 20/22, 3.1 ms | 20/22, 3.6 ms | 20/22, 3.3 ms |
| MPC | 1e-6 | 64/64, 1.14 ms | 64/64, 1.21 ms | 64/64, 1.21 ms |
| MPC | 1e-9 | 64/64, 1.14 ms | 64/64, 1.34 ms | 64/64, 1.24 ms |

* QCAPRI is solved at 1e-6 (`main`: `SUBOPTIMAL`).
* At 1e-9 QADLITTL, QSHARE2B and QSHARE1B are solved and QPCBOEI2 is lost; the orthogonal
  branch gains QSHARE2B and also loses QPCBOEI2.
* Small problems take the same time on all three.
* Iterations: 33 779 at 1e-6 (`main` 34 736).

**Cost.** The median time ratio per problem against `main` is 1.09 on Maros–Mészáros and
1.04 on MPC.

* Same iterations, more time: problems whose blocks cancel and take the residual path.
  QBORE3D (1.9×) and QUADCMPC1–4 (1.3–1.65×) re-test their dependent rows at every
  transition, and a dependent row's pivot cancels by nature.
* More iterations: QPCBLEND (166 → 334) and QE226 (819 → 1422), because the more accurate
  pivots change which rows join the factor.

A first version that always used residuals was much slower: QUADCMPC1 2.6 s instead of
0.27 s, Maros–Mészáros 19.8 ms in the geometric mean.

## Open

* The re-test of dependent rows dominates the remaining cost: a cheaper rejection of
  clearly dependent rows would recover most of it.
* `CANCEL` was set once (1e-4), not tuned.
* `κ` of the active rows has not been measured on the test sets (the `1/√eps` condition).
