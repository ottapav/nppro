# Where a sparse factor pays (2026-12-25)

**Question.** The data may be sparse, but every factor is dense. Where does a sparse factor help most,
and in which order should it be built?

**Where the time goes.** On most of the real LPs measured (the test files of HiGHS, 400 to 5 400
variables), more time went into the prediction of the working set than into the engine: it forms and
factors `H_F + ρI + Σ σ_j a_j a_jᵀ` densely at nearly every Newton solve. The plan of ROADMAP §12
predates the prediction and starts with the face factor.

**The system.** The same Newton step solves

    [ H + ρI   Aᵀ  ] [ d ]   [ −g ]
    [   A     −1/σ ] [ ν ] = [  0 ]

which is quasi-definite: `LDLᵀ` exists for every symmetric ordering, without pivoting. The ordering and
the pattern of `L` are found once, at setup. Fixed variables and inactive rows are masked, so the
memory is known in advance (static, as the C++ core needs). A masked factor is computed anew at each
Newton solve; no update is needed.

**Prototype.** Up-looking `LDLᵀ` with a minimum-degree ordering in place of the dense matrix, nothing
else changed. 46 LPs at `1e-9`, one thread, time limit 60 s; setup included:

| Dense time | LPs | Sparse / dense (geometric mean) |
|---|---|---|
| below 10 ms | 21 | 1.80 |
| 10 to 100 ms | 6 | 1.00 |
| above 100 ms | 15 | 0.67 |
| not solved by either | 4 | – |

| LP | n x m | Dense | Sparse |
|---|---|---|---|
| 25fv47 | 1571 x 821 | 3.22 s | 1.69 s |
| shell | 1775 x 536 | 1.31 s | 0.43 s |
| gesa2 | 1224 x 1392 | 0.73 s | 0.29 s |
| scrs8 | 1169 x 490 | 0.45 s | 0.15 s |
| standmps | 1075 x 467 | 0.15 s | 0.05 s |
| etamacro | 688 x 400 | 0.73 s | 0.79 s |
| issue-2446 | 2200 x 1963 | 7.70 s | 6.59 s |

The statuses are the same on all 46 and the objectives agree to 5e-9 or better. Still unsolved within
60 s: 80bau3b, cplex1, greenbea, perold.

**Refinement is required.** A fixed ordering without pivoting loses digits when `ρ` is small and `σ` is
large: the first residual on gesa2 reaches 3e-5 (relative). With one refinement step its passes stalled
and the engine needed 5 969 iterations. Refining until the residual stops halving takes about 2 steps
on average, brings it to about 1e-13, and restores the path (166 iterations, 126 with the dense
matrix).

**What is left.** With the sparse prediction the engine dominates: on greenbea 118 ms per iteration
against 5 ms per Newton solve of the prediction. Its time is in the changes of the dense face factor and in
testing the dependent rows again (about half of the time on gesa2 and issue-2446).

**Decision.**

1. A module `ldl` in the core: elimination tree, symbolic and numeric `LDLᵀ`; the prediction uses it with
   refinement to convergence. The ordering is our own (approximate minimum degree): scipy is not a
   runtime dependency, and the C++ core needs one.
2. Dense or sparse is chosen at setup from the operation counts, which the symbolic phase gives
   exactly. Small and dense problems keep the dense matrix (first row of the table).
3. Then the face factor of the engine, on the same `LDLᵀ`. Two candidates to compare first: the Schur
   complement of ROADMAP §12.2, or a new masked factor at every iteration, which needs no update code
   but a rank test from the pivots.
4. Testing the dependent rows again is costly with the dense factor too, and is looked at on its own.

Not covered by the prototype: QPs with a sparse `H`, `float32`, warm starts.

## Step 1 as built (2026-12-26)

The module `ldl` in the core has its own ordering (approximate minimum degree on the quotient
graph): on 13 LPs 3 % more entries in `L` than with SuperLU's, and several times faster. What differs
from the prototype:

- **The plan** holds the ordering, the tree, the pattern and the place of every nonzero in the storage
  of `H` and `A`. A factorization that walked the matrices themselves was up to 6 times slower than the
  dense way when they were dense arrays with many zeros, and faster with the plan.
- **No second workspace.** `L` lies in the buffer `W` of the face factor, which a prediction uses as
  scratch. Only the plan is new memory: one int32 array.
- **Refinement** stops at a backward error of 16 eps, or when a step no longer halves it. A pivot of
  the wrong sign fails the pass, as a failed dense factorization does.
- **QPs with a sparse `H`** and `float32` work too. Least squares keeps the dense way.

**Dense or sparse.** Time per Newton solve on 86 problems (LPs of HiGHS, dense Maros–Mészáros) against
the ratio of the operation counts: the sparse way wins from a ratio of about 64 on. Then the choice
takes 0.64 of the dense time on average, and the worst case is 1.65 times slower. The ratio is far from
1 because the dense matrix is mostly updated, not built anew, which the count does not know.

Whole solves at `1e-9`, setup included, one thread:

| Set | Problems | Solved before / now | Time, geometric mean | Total |
|---|---|---|---|---|
| LPs of HiGHS | 44 | 43 / 43 | 0.85 | 46.1 -> 40.7 s |
| Maros–Mészáros, dense | 62 | 52 / 52 | 1.08 | 3.1 -> 2.8 s |

| LP | Before | Now |
|---|---|---|
| 25fv47 | 3.33 s | 1.87 s |
| shell | 1.32 s | 0.43 s |
| gesa2 | 0.73 s | 0.24 s |
| scrs8 | 0.45 s | 0.17 s |
| issue-2446 | 7.8 s | 6.5 s |

Small problems pay for the check: 2 to 4 us below 20 variables, about 0.1 ms at 100. What remains on
the large ones is the engine (step 3).

**Not adopted.** Not counting a pass as stuck while the proximal term still moves the solution and the
violation is small: no difference on either set.
