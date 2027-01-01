# Constraints released in vain return together (2027-01-01)

**Question.** After a large change of `f` a warm solve took up to ten times the time of a cold one, with far more
Newton solves than constraints that change (`MASTER_PLAN.md` §0.3, step 7). Where do they go?

**Cause.** A release sets many constraints free at once, and the new direction pushes some of them straight back over their
bounds. The step has length zero and returns them all: the ratio test takes ties together. But a step without
progress counted as a stall, the first stall means a degenerate point (`N_VIRTUAL = 1`), and there constraints join one
per Newton solve.

**Decision.** That step is no stall. Several constraints are released together only where no other is tied, so what
blocks at length zero are the released ones themselves. The flag `freed` of the engine says that several were
released and the objective has not fallen since. A second release without progress clears it, so the
rule for degenerate points still ends every cycle. No setting, and no new kind of step.

**Measured** against `main` `5ce7497` without prediction by design: a feasible warm start skips it. Random QPs, `H` with
condition 100, `f + d normal`, median us (mean Newton solves):

| n x m, d | before | after |
|---|---|---|
| 200 x 200, 1e-3 | 383 (3.1) | 376 (3.1) |
| 200 x 200, 1 | 8 600 (88) | 6 230 (64) |
| 100 x 1000, 1 | 18 260 (151) | 12 690 (104) |
| 100 x 300 with a box, 1 | 4 310 (94) | 3 410 (67) |
| 20 x 2000, 1 | 2 170 (37) | 1 850 (31) |
| LP 100 x 150, 1 | 5 310 (182) | 3 880 (110) |
| MPC 75 x 200, closed loop | 117 (3.1) | 116 (3.1) |

- About one solve is left for every constraint that changes: a step activates one.
- **14 families of 1000 problems** (degenerate, semidefinite, ill-conditioned, nearly dependent, badly scaled,
  infeasible, penalized, sparse, single precision), cold without prediction: 1 to 12 % fewer solves; in warm
  sequences up to 9 % fewer. Statuses differ only with nearly dependent rows and `H` of condition 1e9, as often one
  way as the other. 48 000 more solves with nearly dependent rows: three iteration limits go, one comes.
- **Real problems** (Maros-Meszaros as QP and LP in 3 orders, 82 HiGHS LPs, 1e-6 and 1e-9): every status the same.

**Rejected**

| | Why |
|---|---|
| to exempt every release, also a single one where others are tied | that is a degenerate point: QETAMACR took 20 to 30 % more solves |
| to ask for a length of exactly zero | the values of released rows are at their bounds up to rounding, and the step is 1e-17 |
| at the exit, the multipliers at hand with a fresh gradient instead of one more solve | saves 5 to 12 % of a solve after a small change, but that solve also polishes the multipliers: QFORPLAN at 1e-6 and QGROW15 at 1e-9 end `SUBOPTIMAL` |
