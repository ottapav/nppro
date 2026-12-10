# Failure modes of the dependent-row logic (ROADMAP M12, item 1)

Why 11 of the 62 dense Maros–Mészáros problems need a restart (QCAPRI, QFORPLAN and
QSCSD1 fail outright), traced to the event that starts each failure, and small random
families that reproduce it. Measured on main at 07c4c39 (2026-12-10). No fix here: the
options are at the end.

## Summary

All failures come from one decision: *is active row `j` in the span of the factor rows
on this face?* The engine makes that decision with five different tests (three pivot floors,
the motion test of `face.prove`, the noise filter of `rules.directions`), and the factor
tests are made in the face metric `H̄⁻¹`, `H̄ = H_FF + ρI`, where the Schur complement
`Ā H̄⁻¹ Āᵀ` carries both the conditioning of the rows and that of `H̄`. Rows that are plainly
independent are declared dependent, and the engine's handling of a dependent row that the
direction moves has no terminal outcome. Three mechanisms follow:

| | mechanism | outcome | where |
|---|---|---|---|
| **B** | the κ² floor rejects an independent row; it blocks a zero-length step, is accepted on that evidence, loses the evidence on insertion, and is rejected again after the next rebuild | zero-length steps without progress, cycle detector | QSCFXM1, QBRANDY, CVXQP3_S, QGROW15, QSCSD1, QGROW7, QSCTAP1, QSTAIR, QSCORPIO |
| **A** | in the metric `H̄⁻¹` a row's separation shrinks below what any pivot resolves, while `prove` sees the direction move it | `prove` → PROVEN → rejected → MEASURED → `prove` …, with no change of state | QFORPLAN, QCAPRI, QSCSD1 (restart) |
| **C** | a row declared dependent drifts past its bound with the step | row violation at the exit check | QGROW7, LP families |

Their common amplifier is a small proximal weight: `cond(H̄) ≈ ‖H‖/ρ`, 1e6 in the first
attempt (`ρ = 1e-6·max|H|`). The restart's `ρ = 1e-4` is why the restart rescues most of
these problems.

## The failures on main

`Result.restart_iterations` on the Maros–Mészáros dense set (qpbenchmark loader): 11
problems restart, with up to 5 711 discarded iterations (QSCFXM1, solved in 93 after the
restart). Loaded with two-sided rows (`mm.py`) the set changes (QSCTAP1, QSTAIR, QSCORPIO
no longer restart, QCAPRI ends in NUMERICAL_ERROR instead of MAX_ITER): the failures are
path-sensitive, not tied to a problem's data.

The first attempts end at three of the engine's six NUMERICAL_ERROR exits (9 problems traced):
the cycle detector 7 times, a failed transition once (VALUES), a row violation at the exit
check once (QGROW7, 3.9e5).

## Mechanism B: the evidence is thrown away

`face._add_rows` accepts a new row if its squared relative pivot `ρ²/‖z‖²` exceeds a floor
that depends on what is known about the row:

| row | floor | meaning |
|---|---|---|
| no history (`DEP_NONE`, `DEP_FLOOR`) | `max(τ², 16·eps·κ²)` | conditioning margin, `κ = cond(R_S)` estimated from the dyadic weights |
| blocked a step (`DEP_BLOCKED`) | `16·eps·κ` | rounding floor of the pivot |
| proven by the direction (`DEP_PROVEN`) | `eps` | |

An accepted row is re-coded `DEP_NONE` (`_add_rows`, the line `w.dep[row] = DEP_NONE`).
At the next rebuild it is a kept row with no history and meets the κ² floor again.

QSCFXM1, first attempt: 2 713 of its 3 645 zero-length steps are blocked by an *active
dependent* row, and 2 329 of those rows move at 100–10 000 per unit step: they are not
dependent. Row 194 (index 652) blocks 499 times. Its pivot is 3.0e-6 (sin ≈ 1.7e-3) against
the κ² floor 5.6e-6 (κ ≈ 4e4): rejected. It blocks, is accepted against the rounding floor
1.4e-10, re-coded `DEP_NONE`, rejected at the next rebuild — 23–24 times each. The bound
perturbation cannot break this: it relaxes the bounds of *inactive* constraints only. After the
three perturbations the engine stays in Bland mode (lowest index), which has no finiteness
guarantee for this QP iteration, and the cycle detector ends the attempt (QBRANDY: stall
counter 571–593, a repeating pattern of blockers).

**Causal check** (not a fix): the rounding floor `16·eps·κ` for every row. Maros–Mészáros
restarts 11 → 3 (CVXQP3_S, QGROW7, QSCFXM1, QBRANDY, QSCTAP1, QSTAIR, QSCORPIO, QGROW15,
QSCSD1 no longer restart; QCAPRI now restarts; QFORPLAN and VALUES still do), solved at 1e-6 52 → 53 (+QSCSD1, +QSTAIR, −QGROW7 on accuracy), QGROW15
OPTIMAL → OPTIMAL_INACCURATE. QPCBLEND and QADLITTL, which this floor lost in M8, are solved.
Total work rises (QSCSD1 needs 20 192 iterations).

## Mechanism A: metric compression

`face.prove` measures the motion `A_j d − Σ c_q A_q d` of a row measured dependent; motion
beyond the noise of the products makes it `DEP_PROVEN`, and `_add_rows` then tests it against
`eps`. When that fails the row is `DEP_MEASURED` again, nothing else changed, and `prove`
proves it again: the engine loops until the cycle detector stops it.

At the loop, in 60-digit arithmetic (`separation.py`):

| | sin_E (Euclidean) | sin²_M (factor's pivot, exact) | cond(H̄) | ρ |
|---|---|---|---|---|
| QFORPLAN row 123, it. 535 | 1.65e-6 | 6.8e-17 | 1.4e6 | 1.1e-6 |
| generated, δ = 1e-5, row 8 | 1.19e-6 | 3.2e-17 | 3.5e6 | 4.9e-7 |
| generated, δ = 1e-6, row 8 | 1.19e-7 | 3.2e-19 | 3.5e6 | 4.9e-7 |

The rows are independent; the pivot the factor computes is below `eps` *in exact arithmetic*
— no pivot formula resolves it. The `H̄⁻¹`-projection removes the residual's components along
the null space of `H` (weight `1/ρ`) and keeps those along its range (weight `1/λ`), so the
squared separation shrinks by up to `cond(H̄)`. `prove` is right too: the generated row moves
by 3.2e-6 per unit step against a noise of 8e-8 (QFORPLAN row 88: 3.12e-6 against 3.10e-6, at
the threshold; QSCSD1: 1.4e-10 against 2.6e-11 with a computed pivot of −7e-17).

## Mechanism C

A row declared dependent (by `τ` or a floor) and moving is either followed by the ratio test
(it blocks, mechanism B) or, once `DEP_MEASURED`, not followed: a long LP step then carries it
past its bound, found only by the exit check (generated LP, δ = 1e-6: a Phase I step of
2.6e5; QGROW7). With the κ² floor at 0.038 (κ ≈ 3e6 once near-parallel rows are in the
factor), rows with sin < 0.19 are declared dependent.

## The families

`generate.problem(n, m, rank=, dependent=, parallel=, delta=, along=)`: planted KKT point,
semidefinite `H` of rank `rank` (0: LP; `n`: positive definite), `dependent` active rows that
are combinations of two active rows, `parallel` active rows `a_i + δ·u` (`u` random, or in
the range of `H` with `along="range"`), all with multiplier zero. The knobs are the
mechanism's quantities.

`run.py`, n = 30, m = 40, 40 seeds per setting, main, default options. Unsolved (not
OPTIMAL) out of 40; no solve returned a wrong objective:

| near-parallel rows, δ | 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|
| LP (identity metric) | 0 | 0 | 0 | 17 |
| positive definite `H` | 0 | 0 | 0 (7 restarts) | 9 |
| semidefinite `H` (rank 3) | 0 | 4 | 5 | 31 |
| semidefinite, `u` in range(H) | 0 | 2 | 11 | 37 |

The controls (LP, semidefinite, positive definite, no extra rows) and the semidefinite
family with dependent rows only solve all 40 without a restart. The semidefinite metric moves the breakdown 1–2
decades earlier; double precision itself supports row separations far below 1e-5.

**Dose-response in ρ** (`--rho`, same problems):

| family | ρ = 1e-6 | 1e-4 | 1e-2 |
|---|---|---|---|
| semidefinite, δ = 1e-4 | 9 | 7 | 1 |
| semidefinite, δ = 1e-4, range | 20 | 5 | 3 |
| semidefinite, δ = 1e-6 | 38 | 35 | 19 |
| semidefinite, δ = 1e-6, range | 35 | 34 | 26 |

`attribute.py` reads a trace (branch `failure-modes`: blocker code, dep and motion on the
step line; every pivot decision; the face when `prove` proves) and counts the prove-loop
iterations, the zero-length steps blocked by moving dependent rows and the churn (rows
accepted on evidence and rejected again). Every failing generated case traced (five) shows
the churn (5–60 events) and iterations of `prove` alone (6–56).

## What a fix has to do (for discussion)

1. **One rank decision per row and face, kept.** The floor that separates "independent"
   from "cannot be told from 0" is the rounding floor of the pivot, `16·eps·κ`; the κ²
   margin is a measured choice (M8) that now rejects independent rows. A row accepted
   keeps its standing on the face (no re-test at a rebuild of the same face).
2. **A terminal outcome for "moves, but cannot be inserted".** Either the metric is changed
   — ρ raised for the rest of the pass, which keeps the proximal method exact, with a bound
   derived from the separation the face must resolve, not fitted — or the motion is
   accepted only while it stays within the primal tolerance.
3. **Decide rank where it is defined.** Independence of the active rows is a Euclidean
   property of `Ā`; the Schur complement decides it in `H̄⁻¹`, at the cost of `cond(H̄)`. An
   orthogonal factor of the active rows (or a null-space method on the face) decides it at
   `cond(Ā)`. This is a structural choice for the C++ engine as much as for this one.

## Files

- `generate.py` — the families.
- `run.py` — solve a sweep, print one line per setting (`PYTHONPATH` selects the nppro).
- `attribute.py` — event counts from a trace.
- `separation.py` — Euclidean and metric separation of a row at a stopped or traced face.
- `mm.py` — Maros–Mészáros loader with two-sided rows (`MM_DATA`).
