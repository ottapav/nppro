# E1: node-solve study and the go/pivot outcome

Status: **primal route measured; decision open until S1 (dual route) is run or the owner
pivots.** Date 2026-12-13. Everything below is a count, not a time (stage P, MASTER_PLAN §1.1).
Reproduce with `python benchmarks/node_study.py` (S0 needs `pip install daqp`; the DAQP version
used was 0.12.0). The tree is `nppro.discrete.tree`, the instances `nppro.testing.miqp`.

Note (2026-12-15): the counts were taken before the box path (`_core/path.py`, PR #6) was
merged. That path is used only by problems without rows (`m == 0`); node QPs of problems
with rows take the same route as measured. The study was not re-run after the merge, and a
purely box-constrained MIQP would now behave differently from the numbers below.

## What was built

* `nppro.discrete.tree.branch_and_bound`: depth-first, first fractional variable, nearest
  integer first, exactly BnB-DAQP's rules, on the node operations of `Solver` (`set_bounds`,
  `checkpoint`, `rollback`, `snapshot`, `restore`). Rules are switches of `TreeRules`: child
  bound, checkpoint pool, integers-last column order, reduced-cost fixing, binary
  regularization. Every node is logged (start kind, outcome, iterations, Phase I iterations,
  factor updates and rebuilds, size of the face).
* Three seeded families, each with an exhaustive oracle for up to 16 binaries
  (`bruteforce`): random MIQP, hybrid MPC of a double integrator with a binary actuator,
  and a cardinality-constrained portfolio (`H` is semidefinite there).
* `tests/test_tree.py`: 74 tests; every rule variant reaches the brute-force optimum on the
  three families, the start strategy changes no node, infeasible and node-limit outcomes,
  general integers, validation of the input.

## S0: the same tree as BnB-DAQP

The child bound `f* + ½ δ² / (H⁻¹)_ii` (derived from convexity of the node problem and valid
for any `H ≻ 0`) reproduces BnB-DAQP's node counts exactly:

| Family (instances) | solved nodes, NPPro | nodes, BnB-DAQP | iterations per node, NPPro | iterations per node, BnB-DAQP | ratio |
|---|---|---|---|---|---|
| random, 14 binaries + 5 continuous, 8 rows (8) | 664 | 664 | 8.33 | 2.17 | **3.84** |
| hybrid MPC, N = 9 (8) | 401 | 401 | 6.53 | 1.59 | **4.11** |
| portfolio, 12 assets, `H` semidefinite (6) | 1155 | 1152 | 11.79 | 3.34 | **3.53** |

Objectives agree on every instance (BnB-DAQP run with its presolve off). The equal node counts
are the differential test the plan asked for (§6.2.3): the tree is the same, so the remaining
gap is the cost of a node.

Per solved node the primal route spends (random / MPC / portfolio): Phase I 3.04 / 2.79 / 2.79
iterations, 4.7 / 5.6 / 6.8 factor updates and 1.8 / 1.7 / 4.0 rebuilds. **Phase I is 35 to 45 %
of the iterations**; without it the primal route would still be 2.4 / 2.4 / 2.7 times BnB-DAQP's
iterations per node.

Unit of comparison: an iteration of either method is one search direction (one solve with the
factor) plus the factor updates for the working-set change. NPPro's iteration changes the set
by a block and carries more updates (about two per iteration here against one per iteration for
a dual active-set step), so the ratio of *time* per node is at least the ratio of iterations
unless the C++ kernel rates say otherwise (spike T0, not run).

## S2: semidefinite `H` (portfolio)

| Policy | solved nodes | iterations per node | rebuilds per node | iterations in total (relative) |
|---|---|---|---|---|
| global proximal weight (default) | 1155 | 11.79 | 3.97 | 1.00 |
| binary regularization ε = 0.01 | 1606 | 8.03 | 2.82 | 0.95 |
| ε = 0.1 | 3357 | 7.60 | 2.56 | 1.87 |
| ε = 1 | 6370 | 7.41 | 2.70 | 3.46 |

The regularization makes a node 32 % cheaper but loosens the relaxation (39 % more nodes at
ε = 0.01, much more beyond), so the totals are equal at ε = 0.01 and worse after. It is **not
a clear win**; per-face ρ (second option of S2) was not implemented.

## S4: hot start (the claims of §2.4 against the data)

| Claim | Measurement | Verdict |
|---|---|---|
| H7: a checkpoint for the second child pays | pool 0, 2, 4, unlimited: iterations per node identical to the second digit on the three families (8.33, 6.5, 8.03); rebuilds 1.82 vs 1.81, 1.66 vs 1.66, 2.82 vs 2.82; updates 4.68 vs 4.70, **6.08 vs 5.63** (MPC, -7 %) | **Not supported by counts.** A checkpoint reaches the same iterate; the rebuild count does not move, so the rebuilds are probably caused by something other than the distance of the factor (Phase I entry and exit are the candidate; not isolated) |
| H8: integers last make `fix_var` cheaper | `fix_var` at position 0 against the last column, median µs: n = 20: 7.3 vs 5.9; n = 40: 7.1 vs 6.0; n = 80: 11.0 vs 6.5. Node counts, iterations and updates unchanged | **Weakly supported**: 1.2 to 1.7 times, at n = 80 only, microseconds either way |
| H9: reduced-cost fixing prunes | solved nodes 664 to 654 (random, -1.5 %); no change on the other two | **Not supported**: depth-first finds the incumbent late, so the gap is large when it matters |
| Face shrinks with depth | free variables by depth, random (n = 19): 12.8, 10.5, 8.8, 7.2; portfolio (n = 24): 21.7, 16.4, 11.3, 6.7; MPC (n = 36): 31.6, 29.9, 28.7, 26.9 (equalities pin the face) | Supported for random and portfolio, not for MPC |

Start kinds: the first child (hot) costs 8.06 / 7.35 / 7.74 iterations, the second child by
checkpoint 9.25 / 5.29 / 8.44. The first child is **not** cheaper, and Phase I runs in both cases (1.1 to 3.8 iterations).
A checkpoint holds the whole state: 27.8 KiB at n = 20, m = 10 and 79.8 KiB at n = 45, m = 28
(float64, copy of every buffer, not packed).

## What the data says

1. **The cost of a node is the restart, not the factor.** After a bound change the clipped
   iterate violates affine rows and Phase I runs (about three iterations); the rest is
   Phase II. Keeping or restoring the factor changes the counts by at most 7 %.
2. **The primal route is 3.5 to 4.1 times BnB-DAQP in iterations per node** on the same tree.
   By the rule of §7.3 that is beyond 3×, but the rule needs both routes, and the dual route
   (S1) has not been measured.
3. **The three hot-start devices of §2.4 do not move the counts**, so by themselves they do
   not justify their memory (the pool) or code (integers-last permutation, reduced-cost fixing).
   They stay as `TreeRules` switches, off.

## Decision (proposed; the owner decides)

* **Search policy**: depth-first, first fractional, nearest first, child bound on. (Best-first
  and jump costs, S3, were not run; they matter only after the node cost is settled.)
* **Hot-start policy**: pool size 0, integers last off, reduced-cost fixing off, until a
  timed study in C++ says otherwise (the counts here cannot see a rebuild's time).
* **Semidefinite policy**: global proximal weight; regularization ε = 0.01 as an option.
* **Go/pivot (§7.3)**: primal route is above 3×. Two ways forward, in this order:
  1. **S1, a time-boxed dual-route prototype** (`experiments/dual_form`): NPPro's box-QP
     engine on the dual of the node problem (two-sided rows and singular `A H⁻¹ Aᵀ` are the
     known costs, §6.2.1). Go only if it reaches 3× or better in iterations per node on these
     three families. **S1b**: a restart without Phase I (feasible start from a known
     feasible point of the child, or a dual-simplex-like repair of the bound), which would
     bring the primal route to about 2.4 to 2.7×.
  2. If neither reaches 3×: **pivot** as written in §7.3: keep `discrete/tree.py` as a small
     exact, certified MIQP tool (S3) and put the effort into `convex`.

Not done: S1, S3, per-face ρ, the C++ kernel spike T0 (the cost model needs real kernel
rates), the DAQP suite itself (the three families here are generated, not the paper's data),
instances beyond 19 to 36 variables.
