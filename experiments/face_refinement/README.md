# Iterative refinement of the face solve (2026-12-08)

Question: does a refinement step of the face KKT solve (the Newton direction `d` and the
multipliers `λ`) improve convergence?

`refine_patch.py` copies `src` and adds, after `face.newton_direction`, steps of iterative
refinement in working precision: the residual of
`[M Āᵀ; Ā 0](d, λ) = (−g_F, 0)` is formed from the data (`M = H_FF + ρI`, `Ā` from
`A`), the correction is solved with the stored factors
(`ŵ = R⁻ᵀr`, `δλ = (XᵀX)⁻¹(Xᵀŵ + Ā d)`, `δd = R⁻¹(ŵ − X δλ)`), no allocation.
`run_variant.py` solves the cached test sets (1e-6, absolute, benchmark criterion),
`compare.py` compares. Variants: `s0` statistics only (iterates as today), `s1` one
step, `s2` two steps, `t1` one step without statistics (timing).

Measure of accuracy: normwise backward error `‖residual‖∞ / (‖K‖∞‖(d, λ)‖∞ + ‖g_F‖∞)`.
(A componentwise measure gives 1 at vertices, where entries of `d` are rounding noise
of size 1e-30, and says nothing.)

## Results (`results/summary.txt`)

| | MM solved | MM iterations (common) | MPC | FFA |
|---|---:|---:|---:|---:|
| no refinement | 54/62 | 3895 | 64/64, 464 it | 21/22, 213 it |
| 1 step | 56/62 | 3962 | 64/64, 464 it | 21/22, 213 it |
| 2 steps | 55/62 | (vs 1 step: 6039 vs 5591) | 64/64, 464 it | 21/22, 213 it |

- The face solves are already backward stable: mean backward error 1e-17, worst over
  all solves of all 148 problems 5.3e-12 (QGROW15); only 4 problems ever exceed 1e-14.
  One step brings the worst to 1e-13, two to 6e-16.
- MPC and FFA: identical iterates' counts and outcomes; time within the noise of the VM.
- Maros–Mészáros: outcomes change in both directions (1 step: QSCAGR25, QSCFXM1 gained,
  QSCSD1 lost; 11 problems slower, 8 faster). The 2-step control, at the backward-error
  floor, scatters as much against 1 step (QE226 and QSCFXM1 lost, QGROW15 gained,
  QSCTAP1 44 → 1536 iterations, QSHARE1B 1664 → 205). The changes are the path
  sensitivity of degenerate problems to any change of rounding, not an effect of the
  quality of the direction.

## Conclusion

Not adopted. In working precision, refinement of a backward-stable solve cannot reduce
the forward error below `cond·eps` (Higham, *Accuracy and Stability*, §12), and the
solves here are backward stable to 1e-12 or better even with factors updated for
thousands of iterations without a rebuild. What limits the hard Maros–Mészáros problems
is the handling of degeneracy (rows declared dependent, cycling; ROADMAP M8), not the
Newton direction. Refinement would become useful with a less stable factorization
(a sparse Schur-complement face, ROADMAP §12, or float32 factors with float64
residuals: mixed-precision refinement does lower the forward error).
