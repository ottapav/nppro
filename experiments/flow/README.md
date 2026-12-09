# The engine's flow on small problems with known solutions

`generate.py` builds small QPs (n = 5..25, m ≤ 1.5 n) from their KKT conditions, so the
optimum and the phenomena are known exactly: dual degeneracy (`weak`), dependent tight rows
(`dependent`), inactive constraints with tiny slack (`near`), conditioning (`illcond`,
cond H = 1e8), semidefinite H (`semidef`, rank n/3), LPs (`lp`), many tight constraints
(`many_tight`), and box-only problems with M-matrix or mixed coupling of equal conditioning
(`box_mmatrix`, `box_mixed`). Each problem is solved from the origin (`cold`) and from a
random corner of the box (`corner`, many active bounds, many of them wrong); sequences keep
H and A and let the solution drift (`warm` through `Solver.update`, `cold-seq` from scratch).

`run.py` solves them with the trace compiled in and counts the engine's events per solve;
`analyze.py` tabulates them. The trace marks every release (proportioning or at a face
minimizer, with the constraints it frees) and every *undone* release: a zero-length step
blocked by a constraint the release had just freed, before any step of positive length.

    python experiments/flow/run.py /tmp/flow/base.jsonl            # 3680 solves, ~5 min
    python experiments/flow/run.py /tmp/flow/d.jsonl --drift 0.3 --per-family 0
    python experiments/flow/analyze.py /tmp/flow/base.jsonl

## Findings (2026-12-09, branch `undone-release`)

All 3680 solves (and 2880 in large-drift sequences) end OPTIMAL at the constructed optimum
(one `near` problem misses 1e-6 relative in the objective). No restart, no cycling: the
failure modes of the Maros–Mészáros problems are not reproduced at this scale.

**1. Releasing several constraints at once is what gets undone.** Over all proportioning
releases (baseline):

| released together | releases | undone |
|---|---|---|
| 1 | 1105 | 0.04 |
| 2 | 885 | 0.18 |
| 3 | 661 | 0.48 |
| 4–5 | 900 | 0.57 |
| 6+ | 1097 | 0.77 |

After a release of the set `R` from the face `F`, the Newton step moves the released
constraints by `d_R = −S⁻¹ ĝ_R`, with `S` the reduced Hessian of `F ∪ R` on `R` and `ĝ_R`
the multipliers at the face minimizer. For one constraint the sign of `d_R` is that of its
multiplier: it moves inward. For several, `S⁻¹` mixes them, and the more there are, the
likelier one is pushed back. 43 % of proportioning releases and 30 % of minimizer releases
are followed by at least one zero-length step; zero-length steps are 12 % of all steps.

**2. Not the multipliers' point of evaluation.** Proportioning reads the bound multipliers
at the current point, not at the face minimizer (the row multipliers of the face solve are
already the minimizer's). Correcting them by `H_iF d_F` (`NPPRO_MINMULT=1`) halves the
undone single releases (4 % → 2 %, the remainder ties and rows) and changes nothing else:
total iterations 64 756 → 65 282. Not adopted.

**3. Coupling sign matters less than the start.** From the origin, box-only problems need
almost no releases (0.45 per solve) and nothing is undone, M-matrix or mixed. From a corner
the undone fraction is 0.35 (M-matrix) and 0.54 (mixed): the M-matrix monotonicity of the
primal–dual active-set method holds for bounds on one side only, and a corner mixes sides.

**4. Conditioning costs through the release path.** Iterations per tight constraint (cold):
plain 2.9, ill-conditioned 5.6, semidefinite 4.5, LP 2.1 (single releases only). The
ill-conditioned and semidefinite families have more zero-length steps (20 % and 18 % of
steps against 11 %) and more undone releases (0.72, 0.69 against 0.46).

**5. Warm starts help on these sequences**, in the mean and the worst case, for every
family and both drifts. The closed-loop worst case (oscillating masses, q = 1e3) needs what
the random sequences lack: releases of ~25 coupled bounds at once, which by the table above
are almost always undone, repeated after every short step (23 times in the worst step).

**6. The hold rule** (`NPPRO_HOLD=1`, proportioning waits for the face minimizer after an
undone release) fixes that repetition in the closed loop and is about neutral here (first
2240 solves: 40 913 → 41 529 iterations; the worst, a `many_tight` problem, 98 → 163).

## Open

* A generator for the Maros–Mészáros failure modes: degenerate LP-like problems (semidefinite
  H, dependent tight rows, ties at a vertex), where the engine cycles or stalls.
* A release rule with a merit: block releases while they reduce the number of wrongly signed
  constraints, single releases (finite, by item 1) when a block release is undone — the
  safeguard of block principal pivoting for LCPs (Júdice and Pires), with item 1 as its
  justification.
