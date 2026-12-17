# Nearly dependent tight rows (ROADMAP M13 item 1)

QCAPRI and QFORPLAN loop where a tight row is a combination of active rows and an active
variable, up to a relative residual between the noise floor of the ratio test (`1024·eps`)
and the tolerance of the rank test (`τ_dep = 1e-6`). This family plants such rows in small
semidefinite near-LPs, so the phenomenon can be studied at n ≤ 40.

`family.near_dependent_qp(n, m, rank, rows, delta, seed)` takes `random_psd_qp` (active
fraction 0.6, a third of the multipliers zero) and replaces `rows` inactive rows by
`A_r = c₁A_i + c₂A_k + β·e_v + δ·noise` (two tight rows, one variable at a bound), tight at
the planted point with multiplier zero. The planted point stays optimal.

| script | what it does |
|---|---|
| `search.py SEEDS [DELTA ...]` | solves the family, prints the slow or failed solves and a summary per `δ` |
| `one.py SEED DELTA` | one problem (run with `NPPRO_TRACE=1`) |
| `classify.py SEEDS DELTA` | why the first attempt failed (run with `NPPRO_TRACE=1`) |
| `cmpseeds.py SEEDS DELTA` | per seed: clean solve or not (to compare two builds) |
| `daqp_check.py SEEDS DELTA` | DAQP on the same problems (qpsolvers) |

## Results (2026-12-17, 200 seeds per `δ`)

Clean = `OPTIMAL` or `SUBOPTIMAL` at the planted objective (relative 1e-5), restarts allowed.

| `δ` | 0 | 1e-11 | 1e-9 | 1e-7 | 1e-5 |
|---|---|---|---|---|---|
| `main` before | 200 | 191 | 160 | 104 | 172 |
| with `DEP_UNRESOLVED` | — | 200 | 190 | 160 | 186 |
| DAQP 0.12.1 | — | — | 200 | 200 | — |

Exact dependence (`δ = 0`) is handled; the failures peak near `τ_dep`, as the analysis of
QCAPRI predicted, and DAQP solves every problem, so this is a weakness of nppro, not of the
problems.

**First mechanism, fixed.** A blocking row whose Schur pivot is below `eps` times its size
(relative residual about 3e-9) is rejected by the factor and becomes `DEP_MEASURED`;
`face.prove` then finds that the direction moves it (1.3e-8 against a noise of 4e-14) and
marks it `DEP_PROVEN`; the factor rejects it again, with no change of the iterate, at every
iteration until the cycle detector stops the run. The pivot is a difference of squares, so
below `eps·‖z‖²` the Schur complement cannot hold the row however real its motion is. Now a
proven row that is rejected becomes `DEP_UNRESOLVED`, which `prove` does not try again
(until the face grows). No problem of the three test sets changes.

**Left, at `δ = 1e-7` (40 of 200 not clean, 78 with a restart):**
- *Row violation at exit* (52 first attempts): rows measured dependent never block, and the
  steps carry them past their bounds by `δ` times the distance travelled.
- *Phase I stops with `κ > 0`* (24): the multipliers that would lower `κ` further are below
  the dual threshold, so Phase I ends at `κ ≈ 1e-7`, which `phase1_feasible` (scaled by the
  initial violation) does not accept as feasible.

Both come from the same limit: the Schur complement squares the conditioning of the active
rows, so a row independent only to `√eps` cannot be held. DAQP's answer is an exchange: a
blocking constraint that is dependent on the working set replaces one of the constraints it
depends on (with the sign that keeps the step feasible), instead of joining as an active
row without a multiplier. That is the candidate design for the rest of M13 item 1.

## The exchange, first prototype (2026-12-17, `exchange.patch`, not adopted)

`face.exchange` computes the coefficients `c` of a blocking dependent row over the factor
rows (the least-squares solve of `face.prove`) and releases the factor row `q` of largest
`|c_q|` whose predicted rate after the exchange, `−s/c_q` (`s` the blocking row's rate),
moves it into its feasible side; the blocking row then takes `q`'s place in the factor.
Environment switches in the patch: `X_EXCHANGE` (the exchange in `rules.activate`),
`X_STRICT` (blocked and proven rows face the normal tolerance `τ_dep` instead of the
lenient `16·eps·κ` and `eps`), `X_HARRIS` (rows ignored by the ratio test still block at
their bound relaxed by `tol`).

Clean solves of the family (200 seeds):

| variant | δ = 1e-5 | 1e-7 | 1e-9 |
|---|---|---|---|
| `main` (with `DEP_UNRESOLVED`) | 186 | 160 | 190 |
| exchange, lenient tolerances | 189 | 159 | 190 |
| strict tolerance alone | 179 | 177 | 195 |
| exchange and strict | 185 | 177 | 195 |
| exchange, strict and Harris | 173 | 177 | 195 |

With the lenient tolerances the exchange barely triggers: the blocked row is admitted with
its tiny pivot instead, the factor becomes ill-conditioned, and the active rows end up to
1e-2 off their bounds. The strict tolerance is what helps the family; the exchange is what
keeps the strict tolerance from hurting the test sets (strict alone: QSCFXM1 at 1e-9 from
3 565 to 20 812 iterations, QE226 3.6× slower, QCAPRI and QFORPLAN `NUMERICAL_ERROR`).

Exchange and strict on the test sets (Maros–Mészáros; MPC and free-for-all unchanged):
- 1e-9: 48 → 49 solved (+QADLITTL, +QSHARE2B, −QPCBOEI2).
- faster: QSTAIR −43 %, QSCFXM1 −40 %, QBRANDY −36 % (1e-6 iterations).
- slower: QGROW7 2.4×, QGROW15 +50 %, QPCBOEI1 +47 %; geometric mean 8.9 → 10.0 ms.
- QFORPLAN: `SUBOPTIMAL` → `NUMERICAL_ERROR`. A row that no exchange fits stays ignored
  (`DEP_UNRESOLVED`), and a Phase I step of length 6e5 carries it 0.13 past its bound.
  Letting such rows block at their relaxed bound (`X_HARRIS`) makes QFORPLAN, QCAPRI and
  QGROW7 loop to the iteration limit: the row blocks again at every step, and no exchange
  frees it.

**Reading.** The exchange is the right move when a fitting partner exists, and the strict
tolerance is what keeps the factor well conditioned. What remains is the row for which no
partner passes the sign test: neither ignoring it (drift) nor blocking on it (loop) works.
Two ways on: (a) widen the exchange to the active variables of the dependency
(`β_v = a_j[v] − Σ c_q A[q, v]` for a fixed `v`, released like a row) and to the
variable-fixing case of QCAPRI (fixing `v` makes rows dependent: exchange `v` with a row);
(b) remove the cause, the squared conditioning, with an orthogonal factor of the active
rows (QR of `D^{1/2}X` instead of the Cholesky of `XᵀDX`), which represents rows
independent down to `eps·κ` instead of `√eps`.
