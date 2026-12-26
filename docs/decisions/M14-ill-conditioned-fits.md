# Ill-conditioned and rank-deficient fits (2026-12-26)

**Question.** From `κ(C) ≈ 10⁸` on, `solve_ls` returned `OPTIMAL` with `x` wrong by 80 to 100 %, where
`numpy.linalg.lstsq` keeps 7 to 9 digits. With dependent columns it began at `κ ≈ 10⁴` of the
others. Why, and what is the right limit?

## Cause

1. Beyond `κ(C)² ε ≈ 1/100` a fit went to the proximal loop, as a semidefinite `H` does. The loop stops
   when `ρ‖x − x_k‖` is small. Along a singular direction `σ` an error `e` of `x` makes a gradient of
   `σ²e`: with `σ = 10⁻⁸` nothing can be seen of it. The status was right by its own test.
2. The limit was taken for the one of the corrected seminormal steps
   ([M13-least-squares.md](M13-least-squares.md)). It is not. With `UᵀDU` from the dyadic QR of `C`, one step
   from the fresh `Cᵀ(Cx − d)` leaves the rounding `ε‖C‖‖r‖` of `Cᵀr`, which `U⁻ᵀ` amplifies by
   `κ(C)`: **the error of the fit, `‖C(x − x*)‖`, shrinks by about `κ(C)·ε` per step**. The steps
   converge while `κ(C) ε ≪ 1`, however large `κ(C)² ε` is. Only in `x` the first steps may be wrong by
   `κ(C)² ε`, and the next ones repair that.

## Decision

* **Finish** (`prox.finish_fit`). When the passes of a fit converge or get slow, solve on from the face they
  found with `ρ = 0`. If the free columns are dependent, use passes with `ρ = 0.01·ε·‖|C|ᵀ|C|‖∞` instead.
  If both fail, `x` and the working set go back to where they were and the loop goes on as before.
* **Rank** (`metric.rank_floor`). The pivots of a factor of `C` are squares, so a column is dependent
  below `(100 ε)²`, not below `ε`, of its squared norm.
* **Size of a step** (`metric.fit_norm`). Refining steps are compared by `‖Cd‖`, where they contract, not
  by `‖d‖∞`, where the second may be larger than half of the first.
* **A refining step that a bound blocks** is a real step if it changes the fit by more than rounding
  (`16 ε`), and activates the bound. It was always taken for noise.
* **Noise of the rows** (`face.noise_level`). `κ(C)` enters once for a fit, not squared. (Since
  2026-12-26 the noise is measured, for every storage: `face.prove`.)
* **Where the finish must not run or not end** (2026-12-26). At a vertex no direction is left to
  correct, and a weight of rounding size spoils the multipliers: the passes that converged are the
  answer. And a pass of an unbounded fit with such a weight jumps to 1e16: it is tested as a ray
  first, and the solve returns to the point before it.

A fit up to `κ(C) ≈ 7·10⁶` is still solved directly from the start. Two decisions change for it too: the
size of a step and the noise of the rows. A dense or sparse `H` is unchanged.

## Alternatives

* **Direct from the start for every `κ`.** As accurate, but long steps along the weak directions zigzag
  between the bounds: up to 8 505 iterations at `n = 8`, `κ = 10¹²`. The proximal loop and a
  finish of 3 to 8 iterations need 24 to 50 there.
* **A more accurate Newton direction** (one or two corrections per direction). Same iterations, so the
  zigzag does not come from rounding.
* **A QR with `Q`.** Not needed: the error is within the bound of a backward stable method.
  `numpy.linalg.lstsq` stays further below that bound: 3 to 30 times smaller errors on 200 x 20 fits.
* **Other finishing weights** for dependent columns: `1·ε` leaves the fit unresolved from `κ = 10⁸`;
  `10⁻⁴·ε` resolves more, but rounding moves `x` along the dependent directions to 25 times its size.

## Results

Error of `x` against the exact solution of its working set, in units of what a backward stable method may
make, `ε(κ‖x‖ + κ²‖r‖/‖C‖)`; `20 × 8`, the worst of 12 seeds, `main` -> now:

| Fit | `κ = 10⁵` | `10⁸` | `10¹⁰` | `10¹²` |
|---|---|---|---|---|
| exact data | 0.07 -> 0.07 | 3e7 -> 0.04 | 5e5 -> 0.3 | 5e3 -> 0.06 |
| noisy data | 0.05 -> 0.05 | 1e7 -> 0.05 | 2e5 -> 0.04 | 2e3 -> 0.05 |
| box | 0.06 -> 0.2 | 3e6 -> 0.4 | 4e8 -> 0.2 | 3e8 -> 0.1 |
| two equality rows | 0.04 -> 0.04 | 3e7 -> 0.04 | 1e8 -> 0.04 | 5e6 -> 0.05 |
| box and five rows | 0.2 -> 0.2 | 1e8 -> 0.3 | 2e8 -> 0.3 | 5e8 -> 0.3 |
| box and two equality rows | 0.1 -> 0.3 | 4e7 -> 0.3 | 1e8 -> 0.2 | 6e8 -> 7e5 |

Noisy fits ended in `MAX_ITER` or `SUBOPTIMAL` in 18 of 60 cases at `κ = 10⁸` and 38 of 60 at `10¹⁰`; now none.

Dependent columns (rank 6 of 8), consistent data, the part of the residual in the range of `C`: 3e-6 -> 2e-16
at `κ = 10⁴`, 2e-5 -> 2e-16 at `10⁶` and at `10⁸`.

3 000 random fits (`n ≤ 8`, integer and badly scaled data, dependent columns, soft rows, SVMs): no
objective above that of `main` by more than 2e-14 (relative). 22 went from `SUBOPTIMAL` to `OPTIMAL`, 5 from
`MAX_ITER` to a solution, 6 from `OPTIMAL` to `SUBOPTIMAL` at the same objective. QPs and LPs: bit-identical on
800 random problems.

Time against `main` (one thread, best of 7): tall fits 0.8 to 1.1 times (0.6 for 1000 x 300 without
constraints at `κ = 10⁹`); fits with more columns than rows 0.9 to 1.4 times in a box, 1.1 to 1.65 times without.

## Limits

* Several rows active at once and `κ(C) > 10¹⁰`: the Schur factor of the rows (`XᵀDX`) carries `κ²`. Errors of
  `x` up to 6e-8 were seen at `10¹²` (last row of the table).
* With dependent columns, singular values below about `10⁻⁹‖C‖` count as zero.
* Some rank-deficient fits in a box still end in `MAX_ITER`: 3 of 40 in two families. They zigzag in
  the first proximal pass, before the finish, as on `main`.
* `Solver.gradient` and `derivative` still use the factor with the proximal weight. On such fits they raise
  `ValueError` ("no derivative here") rather than return a wrong value.
