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
