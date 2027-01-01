# The projected search: thesis and now

NPPro takes a Newton direction and follows it along the constraints with an exact line search.
In the thesis (P. Otta, CTU Prague, 2023, Chapter 3; paper Alg. 1) the search **projects** the
direction onto every bound and every row it meets. Since December 2026 a second search projects
onto the bounds only and lets the rows **count as penalties** until the active ones are known.
This note puts the two side by side. Code: `src/nppro/core/path.py` (thesis search) and
`src/nppro/core/predict.py` (new);
the walk along the path that both make is `src/nppro/core/line.py`.

```
minimize ½xᵀHx + fᵀx    subject to    lb ≤ x ≤ ub  (bounds),   lbA ≤ Ax ≤ ubA  (rows)
```

## In short

| | Thesis search | New search |
|---|---|---|
| Origin | Gradient projection for bounds (Nocedal and Wright, *Numerical Optimization*, §16.7), with the Newton direction and with rows | The same search on a function that contains the rows |
| Rows are | walls: `Ad = 0` for every row met | springs: a cost `½σ·dist²` outside the range |
| Path of `x` | feasible for bounds and rows | feasible for bounds; rows are met at the end |
| A row on the way | joins the projection, for the rest of the path | starts **or stops** to count, and the path goes on |
| Cost of a row event | `O(n_F² + m·n_F)`: a new column of the projection | `O(n + m)`, as for a bound |
| Dependent rows | end the path | cannot occur |
| Start | a feasible point (Phase I) | any point in the box |
| Result | a step | a proposal: a point and a working set, from which the active-set iterations start |

## The two algorithms

<table>
<tr><th>Thesis: project onto bounds and rows</th><th>New: project onto bounds, penalize rows</th></tr>
<tr valign="top"><td>

```
given feasible x, face (F, W)


solve the face for d            (Newton)
     H_F d + Āᵀλ = −g_F,  Ā d = 0

repeat                            (search)
  t ← nearest breakpoint
       of a bound or a row along d
  if the minimizer of φ comes first
       go there, stop
  go to the breakpoint
  bound i met:
       d_i ← 0
  row j met:
       add a_j to Ā
  project d onto Ā d = 0
       (Gram factor of ĀĀᵀ, H d, A d)
  stop if d no longer descends

all constraints met become active
release wrong signs     (proportioning)
```

</td><td>

```
given x in the box, multipliers λ, weights σ
φ(x) = ½xᵀHx + fᵀx
       + Σ_j ½σ_j dist(a_jᵀx + λ_j/σ_j, [l_j, u_j])²
solve for d                     (Newton)
     (H + Σ_out σ_j a_j a_jᵀ)_F d = −∇φ_F

repeat                            (search)
  t ← nearest breakpoint
       of a bound or a row along d
  if the minimizer of φ comes first
       go there, stop
  go to the breakpoint
  bound i met:
       d_i ← 0
  row j met:
       curvature ± σ_j (a_jᵀd)²
       (d and the slope stay)

  stop if d no longer descends

release wrong bounds    (proportioning)
only at the minimum of φ:  λ_j ← σ_j·(signed distance)
                      σ_j ← 10 σ_j,
                      bounded if H is singular
rows with λ_j ≠ 0 = predicted active rows
```

</td></tr>
</table>

The skeleton is the same: Newton direction, piecewise path, exact minimizer, block release.
One line differs in substance: what happens at **row j met**.

## Why the row event is the point

Along the path the objective is piecewise quadratic, and the search only needs its slope and
curvature.

* **Wall.** The direction itself must change: `d ← d + Āᵀμ` with a solve in `ĀĀᵀ`, then new
  products `Hd` and `Ad`. That costs as much as updating the face factor, so the search pays off
  only for few rows. We cap it at one row per eight free variables, 32 at most. Beyond that the
  engine stops at the first breakpoint: about one row per Newton solve.
* **Spring.** The distance to a range is zero at its bound, so value and slope of `φ` are
  continuous there. Only the curvature jumps, by a number we already have. The direction stays.

Three consequences:

1. **Both ways in one search.** A wall is only added; it is taken down after another Newton
   solve. A spring also lets go: a violated row that comes back into its range stops to count on
   the same path. Active rows are corrected while the search runs.
2. **No feasible start.** A violated row is a stretched spring. Phase I is needed only if the
   prediction fails.
3. **No degeneracy.** `H + Σσaaᵀ` is a sum of squares. Any number of active rows, also more
   than there are variables or linearly dependent ones, leaves it positive definite.

And the price:

* the rows are satisfied only after a few passes (`λ` and `σ` updated between them),
* so the search **proposes**, and the active-set method decides. It starts from the predicted
  set, usually needs a few iterations, and makes the same final checks as always.

## The rules

Four rules for the passes:

1. **The same step after every pass.** The penalties `σ` grow ten times, and the proximal weight `ρ` (if `H` is
   singular) falls a hundred times, within bounds set by the arithmetic. `σ` never falls and `ρ` never grows, so
   [no pass moves away from a solution](convergence.md).
2. **A pass is solved before `λ` and `σ` change.** The method of multipliers is defined that way.
3. **A pass can end exactly.** `φ` is piecewise quadratic and convex. After a full Newton step
   that meets no breakpoint and leaves no bound to release, the point is its minimizer. Otherwise
   a pass ends at its tolerance.
4. **Infeasible only with a proof.** When `x` stands still, the change of `λ` is tested as a
   Farkas certificate. Without a proof the passes go on.

As a safety net, a pass that is not solved after `n + m` Newton solves or that breaks down ends the
prediction, and so does a limit on the number of passes. Phase I and the engine then go on from the
last pass that was solved, or from the start if there is none.

And one rule for the result:

5. **A feasible start is kept.** The passes may break rows on their way, so their result is only a
   candidate. It is made feasible by Phase I if needed, and replaces `x` only if it is feasible and
   has a lower objective. From a feasible start, `x` therefore stays feasible and the objective
   never rises, also when the solve is stopped by a limit.

## One run

200 variables, 300 rows, cold start (the first problem of `benchmarks/block_changes.py` at that
size). A pass is one minimization of `φ`:

| Pass | Newton solves | Breakpoints passed | Rows with `λ ≠ 0` | Largest violation |
|---|---|---|---|---|
| 1 | 3 | 422 | 272 | 22 |
| 2 | 5 | 240 | 240 | 2.3 |
| 3 | 7 | 112 | 206 | 0.20 |
| 4 | 10 | 76 | 187 | 0.0098 |
| active-set iterations | 7 | – | 185 | 0 |

The passes met 850 breakpoints in 25 solves, 34 per solve. The active-set iterations alone need
355 solves for the same solution.

## Measured

Prediction off and on, everything else equal (`benchmarks/block_changes.py`, median of 5 random
problems, one thread, C++ core, 2027-01-01):

| n × m | active | Newton solves | time |
|---|---|---|---|
| 200 × 10 | 94 | 13 → 13 | 2.3 → 1.5 ms |
| 200 × 300 | 186 | 339 → 32 | 39 → 12 ms |
| 200 × 1000 | 192 | 492 → 49 | 124 → 29 ms |
| 400 × 400 | 346 | 511 → 29 | 202 → 54 ms |

With few rows the thesis search was already good, and the number of solves is the same. The
gain appears where rows dominate. When the prediction was introduced, on the 143 test-set problems with `n ≤ 700` both ways solved all
at 1e-6, and Maros–Mészáros problems took 2.1× less time (geometric mean). More in
[the decision record](decisions/M14-block-changes.md).

## When each one runs

| Situation | Search |
|---|---|
| Bounds only | thesis search |
| Rows, cold start, or a start that violates a row | new search first, then the engine |
| Rows, feasible warm start (MPC) | engine: thesis search with few active rows, else one breakpoint at a time |
| `predict=False` | thesis search, after Phase I if the start violates a row |
| LP | the same as a QP: new search on a cold or infeasible start (with `H = 0` and a proximal weight `ρ`), then the engine: thesis search with few active rows, else one breakpoint at a time |

## What is known and what is ours

The parts have a history, which any publication should state:

* The passes are the **method of multipliers** (Hestenes; Powell, 1969; Rockafellar, 1976).
* A Newton direction with an exact piecewise search on that function is the core of
  [QPALM](https://arxiv.org/abs/1911.02934) (Hermans, Themelis, Patrinos, 2019). There, all
  constraints are rows of `A`, bounds included.
* Bounds by projection and proportioning, rows by multipliers is the structure of **SMALBE**
  (Dostál, 2006), with equality rows and conjugate gradients inside. Proportioning itself comes
  from Dostál (1997).

What we have not seen in one method:

* one exact search that **projects** onto bounds and **passes** inequality rows, with block
  release of the bounds;
* the result used as a prediction for an exact active-set method, which removes the need for
  large weights and returns a vertex-type solution with exact multipliers;
* both stages on one dyadic factor, updated by the same rotations.

This is our reading of the literature, not a systematic search. That the passes converge is proved in
[convergence.md](convergence.md). The end result does not depend on it, because the active-set method
verifies every solution.
