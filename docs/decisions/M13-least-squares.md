# Least squares with the quadratic term as a factor (M13 item 6)

Branch `feat/least-squares`, from `main` after the metric access layer (#29).

## Why

Many convex QPs are least squares: regression with constraints, condensed MPC
(`H = ΓᵀQΓ + R`), factor-model portfolios. Given as a QP, `H = CᵀC` is formed by the
user, which rounds it by about `ε‖C‖²`: the solver then works with `κ(H) = κ(C)²`. Kept as
the factor, the problem `½‖Cx − d‖² + fᵀx` can be solved to about `κ(C)·ε`.

## What changes

`_core/metric.py` holds two storages of the metric, chosen by the type of the argument when a
caller compiles (`numba.extending.overload`, and `isinstance` in plain Python): a dense array,
whose code is the code of `main`, and a `metric.Factor` (`C`, `d`, the formed `CᵀC`, and
`|C|ᵀ|C|`, `|C|ᵀ|d|` for the rounding bounds). From `C` and `d` directly:

* **The gradient term** `Cᵀ(Cx − d)`. The difference is taken in the space of the fit, so its
  rounding error `δr` reaches the step only as `(CᵀC)⁻¹Cᵀδr = C⁺δr`, of norm `κ(C)/‖C‖`.
  `CᵀCx − Cᵀd` cancels in the space of `x` and is amplified by `κ(C)²`.
* **The face factor**: the dyadic QR of `[C[:, F]; √ρ I]`, row by row with positive weights
  (square-root-free Givens rotations, Gentleman 1973). No pivot can turn negative.
* **The pivot of a joining variable**: the Schur complement as `‖r‖² + ρ‖z‖² + ρ` of the
  regularized fit `z` of its column on `C[:, F]`, with one corrected seminormal step, not as the
  difference `d₀ − ‖U⁻ᵀh‖²_D` that cancels.
* **The direct solve or the proximal loop**: a factor is solved directly if the QR of `C`
  (`ρ = 0`) has every pivot `d_i > 100·ε·‖C[:, i]‖²`, about `κ(C)² ε < 1/100`. The dense test
  (`H − ρ/100·I` positive definite, `ρ = 10⁻⁶ max|H|`) stops at `κ(C) ≈ 10⁴`.
* **Refinement at the optimum**: the engine takes the Newton step from the fresh gradient
  term while it at least halves (Wilkinson's rule, at most 10). For least squares the
  gradient's rounding hides an error `e` along a singular direction `σ` (its signal `σ²e` is
  below the noise of `φ`), while the step still corrects it: these are Björck's corrected
  seminormal steps. A dense `H` keeps `main`'s refinement on `φ`.

The reads that steer the search (the projected path, the gradient updates between
refreshes, the scaling) read the formed `CᵀC`. The rounding floors of the residuals use
`|C|ᵀ(|C||x| + |d|)` and count the `mc` terms more of `Cᵀ(Cx − d)`.

## Results

Zero-residual fits inside the box, `C` 30×12 with singular values from 1 to `1/κ`, error of
`x` against the exact solution (two seeds each), at tolerance 1e-14:

| `κ(C)` | `solve_ls` | `solve_qp(CᵀC, −Cᵀd)` | `numpy.linalg.lstsq` (QR) |
|---|---|---|---|
| 1e2 | 9e-16 | 1e-13 | 1e-15 |
| 1e4 | 2e-14 | 3e-7 | 5e-14 |
| 1e6 | 3e-12 | `MAX_ITER` | 9e-12 |
| 1e8 | 3e-10 | `MAX_ITER` | 6e-10 |
| 1e10 | `MAX_ITER` | `MAX_ITER` | 2e-8 |

At the default tolerance (1e-9) `solve_ls` gives the same errors; `solve_qp` reports
`OPTIMAL` with errors of 1e-2 to 0.5 from `κ = 10⁴`, since a small gradient does not fix `x`
along the weak directions. With active bounds (box ±0.8, small residual, `κ = 10⁴…10⁸`),
`solve_ls` matches `lstsq` on the free variables to 1e-12 to 1e-14 with correct multiplier
signs; the QP form is off by 1e-4 to 5e-2.

Beyond `κ(C) ≈ 10⁸` (`κ²ε > 1`) the seminormal steps no longer converge and the proximal
loop takes over, which is slow on these directions: a QR with `Q` (or a regularized fit)
would be needed.

A dense `H` is unchanged: the three test sets at 1e-6 and 1e-9 give the same status,
iterations, work counts and measures as `main`, bit for bit.

## Not done

* The products that steer the search read the formed `CᵀC` (`n²` memory and work). For
  `mc ≪ n` (low rank) they could use `C`: the speed side of the factor form.
* `nppro.compile()` compiles the dense metric only; the first least-squares solve compiles
  the core for the factor (about a minute).
* Presolve turns a least-squares problem into its QP (`Problem.qp_f`, the formed `CᵀC`).
