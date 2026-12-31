# Nearly dependent rows: three limits, and why not the exchange (2026-12-30)

ROADMAP §8 listed the failures of nearly dependent tight rows as one problem, with DAQP's exchange
as the candidate. Measured on 29cf5fe they are three problems, and the exchange cures none of them.

Families, 300 seeds each per size of the noise `δ`, default prediction and without it:

- *planted*: `tests/test_near_dependent.py`, a row that is a combination of two tight rows and an
  active variable (tolerance 1e-6);
- *copies, LP and QP*: a quarter of the rows are scaled copies of others, in a box.

## 1. Phase I stopped at a violation of 1e-8 and gave up. Fixed

Phase I accepted `κ` only below `tol_primal` (1e-9), while the engine accepts a row violation of
`ENGINE_ROW_VIOLATION · tol_primal` (1e-7) at its own exit. In between there was often no Farkas
vector either, and the solve ended `NUMERICAL_ERROR`. Now a certificate still decides first; without
one, a violation that the engine would accept is accepted (`driver._phase1`). (Later the same day:
any violation is, and the end of the solve judges it, [M14-status-and-settings](M14-status-and-settings.md).)

Failures of 300, with the tolerance 1e-6 of the caller, before → after:

| `δ` | 1e-9 | 1e-8 | 1e-7 | 1e-6 | 1e-5 |
|---|---|---|---|---|---|
| planted | 1 → 0 | 18 → 0 | 18 → 2 | 0 | 0 |
| planted, no prediction | 6 → 0 | 53 → 0 | 32 → 5 | 0 | 2 → 2 |
| copies, LP | 4 → 0 | 21 → 0 | 56 → 32 | 3 → 1 | 2 → 1 |
| copies, LP, no prediction | 5 → 0 | 31 → 0 | 62 → 44 | 5 → 3 | 1 → 1 |
| copies, QP | 0 | 4 → 0 | 7 → 2 | 3 → 3 | 0 |
| copies, QP, no prediction | 10 → 0 | 22 → 0 | 32 → 13 | 12 → 11 | 0 |

A problem that is infeasible by a margin keeps its verdict: with margins from 1e-10 to 1e-4 (800
solves each) the number of `INFEASIBLE` results is the same as before.
Without a proof, 66 of 800 problems that are infeasible by 3e-8 ended `OPTIMAL` instead of
`NUMERICAL_ERROR`, with that violation in `Result.primal_residual`; now they are `SUBOPTIMAL`.

## 2. The multipliers lost the digits that `x` kept. Fixed

The Schur complement squares the conditioning of the active rows. At a vertex, and after a full
Newton step, the engine takes the free residual for 0, so nothing saw the error of `λ`: with
`δ = 1e-5` the dual residual was 1e-6 where 1e-9 can be reached, and the solve ended `SUBOPTIMAL`.
`engine.refine_multipliers` corrects them with the factor while a correction halves the residual, and
only if it is above the tolerance. Copies, LP, tolerance 1e-9: 32 → 1 failures of 300 at `δ = 1e-5`,
12 → 3 at 1e-6.

## 3. Two rows that the factor cannot hold together. Solved the next day

A row that differs from the active ones by less than about `√eps` on the face cannot join the factor.
It is ignored (`DEP_UNRESOLVED`) and drifts by up to 1e-7 over long steps. At the end `face.restore`
puts the active rows back onto their bounds; with two nearly parallel ones among them that moves `x`
by about 1, through other rows (violations up to 4.6), and the attempt fails.

*The exchange, tried and rejected.* The blocking row takes the place of a constraint it depends on:
a row of the factor or an active variable, the sign such that it moves inward, the smallest ratio of
multiplier and coefficient. Two triggers: any row that `face.prove` finds moving, or only those the
factor rejects. On all families it is equal or worse (copies QP, `δ = 1e-7`: 5 → 17 failures), on
1249 well-posed LPs 1182 → 1179 right answers, with 14 % more Newton solves. The reason: where it is
needed, the row depends on an *equality*, which cannot leave. Both have to be held.

*A guard on `restore`* (undo it if it violates the rows more) saves the restarts, but the attempt then
ends `SUBOPTIMAL` where the restart often finds the solution: QPs 5 → 17 failures. Rejected.

What is left needs a factor that keeps an orthogonal basis of the active rows instead of `XᵀDX`, or
a presolve that subtracts equalities from nearly parallel rows. (2026-12-31: neither. Projections that are
repeated until they are exact do what the basis would do, [M14-projections-on-demand](M14-projections-on-demand.md).) With copies at `δ = 1e-7` the
multipliers are 1e8 to 1e9, and HiGHS misses 1e-9 as well (dual residuals 1e-8 to 1e-6).

## Elsewhere

36 000 random solves of 12 families: 53 differ, all nearly dependent LPs or solutions of 1e8 and more;
38 change their status, all for the better. 63 Maros–Mészáros problems (as QP and LP, 1e-6 and 1e-9,
with and without prediction): identical.
