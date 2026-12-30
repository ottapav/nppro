# Why the prediction converges

A solve with constraint rows starts with the *prediction* ([the method](projected-search.md)):
minimize the objective with the rows as penalties, update the multipliers, repeat. This page
proves, in exact arithmetic, that every pass ends and that the passes converge to a solution.
That the active-set iterations after it end is shown in [ROADMAP.md](../ROADMAP.md) §6.3.

**What the proof is for.** No answer depends on it. The prediction only proposes a point, and the
engine finishes and checks every solution. The proof says why the proposal is good.

## The method on one page

```
minimize ½xᵀHx + fᵀx   subject to   lb ≤ x ≤ ub,   Ax ∈ C = [lbA, ubA]

pass k:   x⁺ = argmin over the box of
               F(x) = ½xᵀHx + fᵀx + ½ρ‖x − x_k‖² + Σ ½σ_j·dist(a_jᵀx + λ_j/σ_j, C_j)²
          λ_j⁺ = σ_j · (signed distance of a_jᵀx⁺ + λ_j/σ_j from C_j)
then      ρ may fall and σ may grow, both within fixed bounds
```

`ρ = 0` if `H` is positive definite. Otherwise, and in an LP, `ρ > 0`. So `F` is strictly convex:
its Hessian is at least `μI` with `μ > 0`. The rows need not be independent, and there may be more of
them than variables.

## 1. Every pass ends, at the exact minimizer

`F` is piecewise quadratic with finitely many pieces, and its gradient `g` is continuous. A Newton
solve takes the free variables: those inside the box, and also those at a bound whose gradient pulls
them inside if `β > φ` (largest such gradient against the largest gradient inside; *proportioning*).
It minimizes the quadratic piece at `x` over them. The search then follows the direction `d`,
stops variables at their bounds, passes the breakpoints of the rows, and ends where the slope
first is `≥ 0`.

**(a) Every step lowers `F`.** The slope of the Newton direction is `−g_JᵀK⁻¹g_J < 0`, with `K` the
Hessian of the piece and `J` the free variables. A released variable that would move out of the box
is held instead. It has `g_i d_i > 0`, so without it the slope is lower still. All other variables
have room to move, so the step is longer than zero.

**(b) The steps become short.** On each straight part of the path the slope is `≤ 0` to its end, so
`F` falls by at least `½μ` times its squared length. There are finitely many parts, and `F` is
bounded below. So the lengths of the steps go to zero.

**(c) Every limit point `x̄` is the minimizer.** Look at iterates near `x̄`, and call a variable
*loose* if it is off a bound at which `x̄` has it and to which the gradient at `x̄` pushes it. If
`g_J` is not small, the slope starts clearly below zero, and by (b) it must reach zero on a very
short path. Curvature cannot do that; only a variable that hits its bound with a clearly negative
`g_i d_i` can, and that is a loose one. It stays at its bound from then on, because near `x̄` the
gradient keeps pushing it there. So this happens at most `n` times in a row, and there are iterates
near `x̄` with `g_J` as small as we like. If `β > φ`, then `J` holds every variable that violates
optimality; if not, `β ≤ φ` and `φ` is small. Both ways `x̄` is optimal, and as the minimizer `x*`
is unique, all iterates converge to it.

**(d) The end is exact.** Near `x*` there is no loose variable left after at most `n` steps. Then every
variable of `J` has gradient zero at `x*`, every other one is at its bound in `x*`, and `x*` lies in
the closed piece at `x`. So `x*` is the minimizer of that piece, and the Newton step goes there. The
way is a segment inside the box and the piece: no breakpoint. This is the end that the code looks
for: a full step, no breakpoint, nothing to release. ∎

**Why proportioning is there.** The proof holds as well if every pulled variable is always
released. But that can be slow: with 4 variables and 3 or 4 rows there are examples where two
variables release each other in turns and each step gains 1 % or less. On random problems it costs
3 to 49 % more Newton solves.

## 2. The passes converge to a solution

Write `z = (x, λ)`, and the optimality conditions as `0 ∈ T(z)`, where `T` is maximal monotone. The
minimizer of a pass satisfies, exactly,

```
M(z_k − z⁺) ∈ T(z⁺),        M = diag(ρI, 1/σ)
```

a step of the **proximal point method** in the metric `M` (Rockafellar, 1976). In words, **the
residuals of the original problem are the weighted moves**: after a pass the gradient condition
misses by `ρ·(x_k − x⁺)`, and row `j` misses its range by at most `|λ_j⁺ − λ_j|/σ_j`. When nothing moves,
the point is a solution. When it moves little, the point is nearly one, and by how much is known.

**(e) No pass moves away from a solution.** For every solution `z*`, since `T` is monotone,

```
‖z⁺ − z*‖²_M  ≤  ‖z_k − z*‖²_M  −  ‖z⁺ − z_k‖²_M
```

If `ρ` only falls and `σ` only grows, the next metric is not larger, so the distance also does not
grow when the weights change. (With `ρ = 0` this is about `λ` alone; `x` follows, as it is the only
minimizer for its `λ`.)

**(f) Convergence.** Summing (e), the moves go to zero, and with them the residuals. The weights stay
within fixed bounds, so the iterates are bounded and every limit point is a solution. By (e) the
distance to it never grows, so the whole sequence converges to it. ∎

**(g) The rate.** The conditions are linear on finitely many pieces, so near the solutions the
distance to them is at most `L` times the residual (Robinson, 1981). With (e), each pass multiplies
the distance to the solutions by at most `c/√(1 + c²)`, `c = L·max(ρ, 1/σ)`. This is always below
one, and about `c` once `c` is small: then weights ten times better make the error ten times smaller
per pass. The bounds on the weights are there for the arithmetic only.

**(h) The working set.** If the solution is unique and every active constraint has a nonzero
multiplier, the signs of `λ` and the bounds of `x` are right after finitely many passes. The solve on
that face then gives the solution exactly, which is why the engine often has nothing left to do.

**If there is no feasible point,** the passes do not converge. For the proximal point method with
constant weights it is known that the moves then converge to a certificate of infeasibility (Banjac
and Lygeros, 2021). The code tests the move of `λ` as a Farkas vector, and without a valid one it
concludes nothing.

## Where the code differs, and why it does no harm

| In the code | Effect on the proof |
|---|---|
| A pass may end at a tolerance, a tenth of the last one | allowed: the errors have a finite sum, as `ρ` and `1/σ` are bounded below (Rockafellar's condition) |
| `σ_j‖a_j‖²` stays below `ε^(−3/4)·ρ`, for the arithmetic, so `σ` can fall when `ρ` does | `ρ` falls a few times at most, down to its bound. From the last time on, (e) holds, and with it the rest |
| A pass that is not solved after `n + m` Newton solves, or breaks down, ends the prediction | (d) gives no bound for the number of steps; the engine goes on from the pass before |
| At most 40 passes; `x` is handed over as soon as it is good enough | the engine finishes |
| A penalized row (`wA`) has `λ` limited by its weight | the penalty is convex, so `T` stays maximal monotone |
| Rounding | a pass also ends at its rounding floor; every result is checked by the engine |

## Checked

In exact rational arithmetic, with every inequality above asserted at every step (scratch scripts,
2026-12-30). Small integer data, so degenerate; half of the problems with more than two rows have
a row twice:

* (a) to (d): 9 000 passes with 1 to 4 variables and 1 to 6 rows (positive definite, semidefinite,
  LP). All end at the exact minimizer, the same one from three starts, after at most 12 Newton
  solves.
* (e) and the residual identity: 1 196 problems, 6 406 passes, `ρ` divided and `σ` multiplied by 10 after
  each, against an exactly verified solution. No exception.

## References

* R. T. Rockafellar, *Monotone operators and the proximal point algorithm*, SIAM J. Control Optim. 14
  (1976) 877–898; *Augmented Lagrangians and applications of the proximal point algorithm in convex
  programming*, Math. Oper. Res. 1 (1976) 97–116.
* L. A. Parente, P. A. Lotito, M. V. Solodov, *A class of inexact variable metric proximal point
  algorithms*, SIAM J. Optim. 19 (2008) 240–260: metrics that change from pass to pass.
* S. M. Robinson, *Some continuity properties of polyhedral multifunctions*, Math. Program. Study 14
  (1981) 206–214.
* G. Banjac, J. Lygeros, *On the asymptotic behavior of the Douglas–Rachford and proximal-point
  algorithms for convex optimization*, Optim. Lett. (2021),
  [doi:10.1007/s11590-021-01706-3](https://doi.org/10.1007/s11590-021-01706-3).
* Z. Dostál, *Box constrained quadratic programming with proportioning and projections*, SIAM J. Optim.
  7 (1997) 871–887.
* B. Hermans, A. Themelis, P. Patrinos, [QPALM](https://arxiv.org/abs/1911.02934) (2019): the same outer
  method with a Newton method and exact search on unconstrained passes.
