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

**Superseded (2026-12-26):** the limit below is not one of the seminormal steps, and the proximal
loop did not only get slow, it stopped at wrong points. See
[M14-ill-conditioned-fits.md](M14-ill-conditioned-fits.md).

Beyond `κ(C) ≈ 10⁸` (`κ²ε > 1`) the seminormal steps no longer converge and the proximal
loop takes over, which is slow on these directions: a QR with `Q` (or a regularized fit)
would be needed.

A dense `H` is unchanged: the three test sets at 1e-6 and 1e-9 give the same status,
iterations, work counts and measures as `main`, bit for bit.

## Speed (follow-up)

* **Tall fits** (`mc > n`) are reduced once to their triangle: the R-only Householder QR of
  `[C | d]` (`numpy.linalg.qr(mode="r")`, no `Q` formed) gives `R` and `Q₁ᵀd` in its last
  column, and `½‖Cx − d‖² = ½‖Rx − Q₁ᵀd‖² + const`. Every later read costs `n` instead of
  `mc`; the residual is still formed in the space of the fit, so the accuracy is the same.
* **Low rank** (`4·mc ≤ n`): the reads that steer the search use `C` (a product with `C`
  once per vector through `metric.prepare_*`, then dots of length `mc`), and no `n × n`
  array is formed. Between `n/4` and `n` the formed `CᵀC` is cheaper for those reads.
* The row update of the face factor uses Gentleman's `c̄ = d/d′`, `s̄ = g·a/d′` (no division
  in the inner loop), and the refinement at the optimum runs in a direct solve only (a
  proximal pass is a regularized subproblem).

Time per one-shot solve (box and 20–40 rows, `solve_qp` timed on a formed `H`):

| `n` | `mc` | `solve_ls` | `solve_qp(CᵀC)` |
|---|---|---|---|
| 200 | 20 | 1.1 ms | 1.4 ms |
| 400 | 20 | 2.6 ms | 5.5 ms |
| 400 | 80 | 5.4 ms | 6.7 ms |
| 800 | 40 | 12.2 ms | 30.8 ms |
| 800 | 400 | 114 ms | 52 ms |
| 400 | 800 | 22 ms | 6.7 ms |

The last two rows are the price of the accuracy: the QR of the face costs `mc·n_F²` against
the `n_F³/3` of `LDLᵀ` (800×400, semidefinite), and the one-time QR and setup of a tall fit
(400 columns, 800 rows; a solve on a kept `Solver` takes 5 ms against 4.7 ms).
`nppro.compile()` compiles the least-squares path too.

## Not done

* A QR with `Q` for `κ(C) > 10⁸` (not needed: [M14-ill-conditioned-fits.md](M14-ill-conditioned-fits.md)).
* Presolve turns a least-squares problem into its QP (`Problem.qp_f`, the formed `CᵀC`).
* `Problem` keeps the formed `CᵀC` (`n²` memory once) for presolve, the certificates and the
  scaling.
