# Prototype: insertion pivots from corrected seminormal equations (M13 item 1)

Branch `feat/csne-pivots`, from `main`. It is the alternative to the orthogonal factor
(branch `feat/orthogonal-row-factor`, with its decision record) that keeps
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
* If a pivot it accepted is below `CANCEL = 1e-4` of `‖z‖²`, it has cancelled: its relative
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

## Follow-up: only acceptances need the residuals

The first version sent a block to residuals when any pivot it *tested* had cancelled. A trace of
every tested pivot, by both formulas, on QCAPRI (5215 pivots) and QBORE3D (2228) shows:

* above 1e-13 of `‖z‖²`, the two formulas agree within 10 % on every pivot;
* every verdict that differs is a false acceptance by the difference formula: a row whose
  residual is 1e-34 to 1e-46 of `‖x‖²` (exactly dependent) gets a pivot of 1.0e-12 to
  5.1e-12, just above `τ_dep² = 1e-12`, and joins the factor (QCAPRI 7 such verdicts,
  QBORE3D 3);
* no row the difference formula rejects is independent by its residual.

So only a cancelled pivot that the difference formula *accepts* needs the residuals. A
rejection stands, as in `main`; a false rejection would be benign, because a dependency
verdict is checked against the direction (`face.prove`). Most of the cost was the dependent
rows re-tested at every transition, whose pivots always cancel; with this rule they never
take the residual path.

| set | tolerance | `main` | residuals on any cancelled pivot | on accepted ones only |
|---|---|---|---|---|
| Maros–Mészáros | 1e-6 | 60/62, 15.4 ms, 17.0 s | 61/62, 17.6 ms, 22.0 s | 61/62, 16.8 ms, 17.2 s |
| Maros–Mészáros | 1e-9 | 48/62, 15.9 ms, 26.4 s | 50/62, 17.7 ms, 22.2 s | 50/62, 16.7 ms, 17.3 s |
| free-for-all | 1e-6 | 21/22, 3.0 ms | 21/22, 3.4 ms | 21/22, 3.0 ms |
| free-for-all | 1e-9 | 20/22, 3.1 ms | 20/22, 3.3 ms | 20/22, 3.3 ms |
| MPC | 1e-6 | 64/64, 0.47 s total | 64/64, 0.61 s | 64/64, 0.47 s |
| MPC | 1e-9 | 64/64, 0.60 s total | 64/64, 0.76 s | 64/64, 0.62 s |

(Solved, geometric mean, total time. MPC is given by its total, because its geometric mean
moves with the noise of sub-millisecond runs.)

QUADCMPC1–4 are back to `main`'s times, QCAPRI takes 0.69 s (`main` 1.7 s, `SUBOPTIMAL`).
Iterations at 1e-6 are 32 132 (`main` 34 736). The remaining 9 % of the geometric mean on
Maros–Mészáros comes from different paths, not from the cost of a pivot: QPCBLEND
166 → 346 iterations, QE226 819 → 1628.

## Open

* QPCBLEND and QE226: see below.

## Why QE226 and QPCBLEND take longer paths (2026-12-17)

Nothing is decided wrongly, and nothing costs more per iteration. These two problems now
choose a different set of rows from a dependent set to put in the factor, and their paths
are very sensitive to which set they choose.

* With `CANCEL = 0` (never the residual path) both reproduce `main`'s paths exactly
  (QE226 819 iterations, QPCBLEND 166). Every difference comes from the residual path.
* Counting the rows each path accepts, the residual path agrees with the difference formula
  in every block of QE226 (135 blocks) and QPCBLEND (24 blocks). The *sets* differ in a few
  blocks: QE226 two (Phase I, iterations 26 and 28, `K ≈ 20`, `κ = 42`), QPCBLEND one (17 of
  23 candidate rows, iteration 4). In each case the residual path accepts a different but
  equally valid row from a dependent set, because the pivots compare in a different order at
  the level of rounding.
* Keeping the difference formula's numbers in every block whose sets agree does not restore
  the paths (QE226 1487, QPCBLEND 284). A tie tolerance in the pivoted choice (a pivot must
  beat the best one by a relative 1e-6 or 1e-3) moves QE226 to 2251 or 1293 iterations. The
  path length follows the chosen set, in both directions.
* The longer paths are degeneracy, not row work. QE226: degenerate points 75 → 146, zero
  steps 609 → 1267, releases 227 → 330, with about 7.5 virtual steps per degenerate point
  in both runs. QPCBLEND: degenerate points 22 → 33, zero steps 81 → 199.
* Across Maros–Mészáros at 1e-6, the iteration counts of 26 problems change, in both
  directions: from QCAPRI 0.46× and QSCTAP1 0.75× to QE226 1.99×, QPCBLEND 2.08× and QSCAGR7
  2.62×. The total falls by 7 %.

Which subset of a dependent set of tight rows joins the factor decides which rows carry
multipliers. Only those rows can be released by their sign; the others stay active without
a multiplier. On degenerate near-LP problems this choice sets the number of degenerate
points the path visits. This belongs to M13 item 3 (iterations on degenerate near-LP
problems). It is also the case for the exchange rule from the `near_dependent` family: a
blocking row that depends on the working set replaces, chosen by sign, a row it depends
on. Pivot rules alone do not make the path robust.

**A sign rule instead of the pivot rule does not either (tested).** The re-test of dependent
rows (`face._retest_dependent`) is the one place where a pivot size, not a sign, chooses
which tight rows enter the factor. Switched off, a dependent active row leaves when the
direction moves it into its feasible side and re-enters only by blocking the ratio test,
in the order of the virtual perturbation: by sign, as an exchange would choose.

| problem | re-test on | re-test off | re-test off, `CANCEL = 0` |
|---|---|---|---|
| QE226 | 1628 | 933 | 2230 |
| QPCBLEND | 346 | 397 | 465 |
| QSCAGR7 | 194 + 171 | 142 + 272 | 145 + 269 |
| CVXQP1_S | 19 + 49 | 45 + 87 | |
| QCAPRI | 903 + 643 | 1079 + 814 | `NUMERICAL_ERROR` |

(Iterations, Phase II + Phase I where both.) With the re-test off, the path still swings with
the pivot formula (QE226 933 or 2230), so the sensitivity does not come from the re-test's
choice: the ratio test's choices at degenerate points carry it too. The re-test stays; an
exchange is not a cure for this sensitivity.
* `CANCEL` was set once (1e-4), not tuned.
* `κ` of the active rows has not been measured on the test sets (the `1/√eps` condition).
