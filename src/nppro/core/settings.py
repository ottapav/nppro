"""Every numerical threshold and internal limit of the solver, in one place.

Three kinds of numbers control a solve:

- **Options** (:class:`nppro.Options`): what a user sets per solve. The defaults that depend on
  the precision are the tables at the top of this module.
- **Settings** (the rest of this module): tuned constants of the algorithms, grouped by the
  module that uses them, which is also their prefix. They are compiled in: after an edit the
  next import compiles the core again. Change one only with the benchmarks at hand.
- Codes and sizes (status codes, counter indices, block sizes of the kernels) are no settings
  and stay in their modules.

Units are part of each comment. "Scaled" means the problem after the Ruiz scaling, where the
largest entries are near one. ``tests/test_architecture.py`` checks that no other module of the
solver defines a floating-point constant of its own.
"""

from __future__ import annotations

#: A bound that is absent, a step without an end.
INF = float("inf")

# ---------------------------------------------------------------- defaults of nppro.Options
#: ``tol_primal`` and ``tol_dual``; the primal decisions never use a looser one.
TOLERANCE = {"float64": 1e-9, "float32": 1e-4}
#: ``max_iter=None``: ``ITERATIONS_PER_SIZE·(n + m) + ITERATIONS_BASE`` for each run, times
#: ``ITERATIONS_PROXIMAL`` for a semidefinite ``H`` (every pass costs a few iterations).
ITERATIONS_PER_SIZE = 10
ITERATIONS_BASE = 100
ITERATIONS_PROXIMAL = 4
#: ``max_iter`` given: the prediction may use this part of it, so the engine always gets a share.
PREDICT_SHARE = 0.5
#: Weights ``ρ`` of the proximal term for a semidefinite ``H``, in units of ``max|H|``: first
#: attempt, retry after a numerical error. The retry never failed in the stress benchmark, the first
#: one is the fastest that fails rarely (ROADMAP §6.6). One weight of 1e-4 for both loses 27 of 1440
#: real problems. The retry is also the tolerance of the convexity test: ``H`` is refused if it has
#: an eigenvalue below ``−ρ``. (Until 2.1.0 ``Options.prox_rho``.)
PROX_WEIGHTS = {"float64": (1e-6, 1e-4), "float32": (1e-3, 1e-2)}
#: A pass that converges slowly shrinks the weight, down to this part of the first weight of the
#: attempt (1: never, which solves more in float32).
PROX_FLOOR = {"float64": 1e-4, "float32": 1.0}
#: ``H`` is solved directly if ``H − δ·max|H|·I`` factors (ROADMAP §6.6). Least squares:
#: ``FACTOR_DIRECT_MARGIN``.
DIRECT_MARGIN = {"float64": 1e-11, "float32": 1e-5}

#: ``PresolveOptions.parallel_tol`` in units of eps.
PARALLEL_ROWS = 64.0
#: Below this ``n + m`` a solve takes microseconds: Ctrl-C is not worth a signal handler (1.7 µs).
INTERRUPTIBLE_SIZE = 40

# ---------------------------------------------------------------- the solve in the user's units
#: A re-solve because the unscaled residuals miss (``refinement.py``) divides the dual tolerances by
#: this times the miss.
REFINE_MARGIN = 4.0
#: The one rule for every iterative refinement (of a solve, a Newton step, the multipliers, a sparse
#: factor): go on while each step divides the error by this, the rule of LAPACK. So each one ends.
REFINE_GAIN = 2.0

# ---------------------------------------------------------------- rounding (kernels.py)
#: Two models of rounding. A tolerance that must not be missed (the stopping floors) uses the
#: worst case of a sum of k terms, ``rounding_gamma(k) = k·eps/(1 − k·eps)``. A test that tells a
#: computed value from zero (a residual, a violation, a pivot, the noise of a product) uses
#: ``ROUNDING·eps`` times the size of the terms: the error such values show, well below γ_k for
#: long sums. A larger floor there would hide real changes of the value; a smaller one would act
#: on rounding.
ROUNDING: float = 16.0

#: A dyadic weight below ``SMALL_WEIGHT`` is moved into the entries of its row, and a rotation is
#: skipped if ``g a²`` is not above ``SMALL_SQUARE``: together no weight underflows
#: (``kernels._settle``). Both are zero in float32, which has no room for them.
SMALL_WEIGHT: float = 1e-100
SMALL_SQUARE: float = 1e-200

# ---------------------------------------------------------------- the data (convex/problem.py)
SYMMETRY_RTOL: float = 1e-6  # H may be asymmetric by this times max(1, max|H|): rounding

# ---------------------------------------------------------------- scaling (scaling.py)
RUIZ_ITERATIONS = 15
RUIZ_TOL = 0.1  # stop when every row/column norm of the KKT matrix is within 10 % of one
COST_LIMITS = (2.0**-20, 2.0**20)  # range of the cost scaling c (powers of two: exact)
SCALE_LIMITS = (2.0**-40, 2.0**40)  # range of the entries of D and E

# ---------------------------------------------------------------- active-set loop (engine.py)
#: The proportioning parameters ``Γx = Γy`` of the paper (``rules.release_constraints``): before a
#: face is minimized, wrongly signed constraints are released as soon as ``GAMMA·‖φ‖ < ‖β‖``, that
#: is when their residual outweighs that of the free variables. Smaller values release earlier.
#: From 0.01 to 100 nothing more was solved, with 3 to 7 % more Newton solves. (Until 2.1.0
#: ``Options.gamma_x`` and ``Options.gamma_y``.)
GAMMA: float = 1.0

# There is no periodic rebuild of the face factor: updates do not drift (2.3 million of them in a
# row, relative error 1e-12), and a rebuild every 50 updates solved nothing more. It is rebuilt when
# an update breaks down, when many rows change at once (``face.transition``) and for a restart.
# (Until 2.1.0 ``Options.refactor_every``.)

ENGINE_TIME_CHECK: int = 16  # iterations between two reads of the clock (with a deadline)
ENGINE_N_VIRTUAL: int = 1  # stalled steps before the virtual perturbation (rules.enter_virtual)
ENGINE_N_SAME_FACE: int = 4  # full Newton steps on one face before the engine gives up
ENGINE_N_RESTORE: int = 2  # restorations of the active rows per run (each is then verified)

# ---------------------------------------------------------------- cycle detection (cycle.py)
CYCLE_START: int = 32  # iterations of a run before the detector starts looking
CYCLE_CONFIRM: int = 2  # returns to the snapshot that make a cycle
CYCLE_STALL_CAP: int = 64  # stall counts above this are one state

# ---------------------------------------------------------------- degenerate points (rules.py)
VIRTUAL_LEVEL: float = 1e-6  # a tie inside the virtual problem: slacks below the smallest one

# ---------------------------------------------------------------- pivots (face.py, metric.py)
# The factors are ``UᵀDU``, so a pivot is a squared length: what is left of a row or a column after
# its projection on the others, relative to its own ``‖·‖²``. Every limit here is the relative
# *length*, about the reciprocal of a condition number, and is squared where it meets a pivot.
#
# Two limits on a pivot are no settings, for they follow from the rounding of the pivot itself:
# ``ROUNDING·eps·κ`` and ``ROUNDING·eps·κ²`` (``kernels.evidenced_tol2`` and
# ``dependent_tol2_from_kappa``), and the one rule for every value that is updated as a difference,
# ``kernels.half_digits``.

#: Rank-test thresholds τ_dep (ROADMAP §7.5).
FACE_TAU_DEP = {"float64": 1e-6, "float32": 3e-3}
#: A row or column that keeps less than this part of its length in a projection has cancelled: two
#: digits of it are gone, and four of its pivot. Two places act on it.
#:
#: The pivot of the difference formula has then a relative error of about
#: ``2·eps·κ(R_S)/FACE_CANCEL²``, which may decide the rank test. A row it accepts may be dependent
#: (QCAPRI: rows with residual 1e-46 had pivots 5e-12 > τ²), so the block is decided on residuals
#: (``face._block_residual``) instead. A row it rejects stays rejected: a dependency verdict is
#: checked against the direction (``face.prove``), and the dependent rows re-tested at every
#: transition would otherwise all take the residual path.
#:
#: A column projected on a row of its own block is projected once more on every accepted row of the
#: block ("twice is enough"). Without that QSTAIR is lost.
FACE_CANCEL: float = 1e-2
#: A least-squares factor is solved directly from the start if every column keeps more than this,
#: in units of ``√ε``, about ``κ(C) < 7·10⁶``. Beyond, the direct solve is still accurate,
#: but on a face far from the solution its long steps along the weak directions zigzag between the
#: bounds (thousands of iterations): the proximal loop finds the face, ``prox.finish_fit`` ends.
FACTOR_DIRECT_MARGIN: float = 10.0
#: A column of a least-squares factor depends on the others if it keeps less than this, in units of
#: ``ε``, about ``κ(C) > 4·10¹³``: ``CᵀC`` is never formed, so that length is known to about ``ε``.
FACTOR_RANK: float = 100.0

# ---------------------------------------------------------------- projected path (path.py)
#: Free variables per row of the projection: the path takes a face only while ``K ≤ n_F / 8``. The
#: cost model (ROADMAP §4.3) puts the break-even with the one-event-per-iteration route near
#: ``K/n_F ≈ 0.15``; the rows met along the path count too.
PATH_ROW_SHARE: int = 8

# ---------------------------------------------------------------- proximal loop (prox.py)
PROX_SLOW: float = 0.1  # a pass that leaves more of the last residual ρ‖x − x_k‖ is slow
PROX_SHRINK: float = 0.1  # of the weight after a slow pass
#: The weight that finishes a fit on a face with dependent columns, in units of ``ε·‖|C|ᵀ|C|‖∞``.
#: Singular values above about ``√(this·ε)·‖C‖`` are resolved; rounding moves ``x`` along the
#: dependent directions by up to ``1/this`` of the residual. ``1`` leaves ``κ = 10⁸`` unresolved,
#: ``10⁻⁴`` moves ``x`` by 25 times its size (docs/decisions/M14-ill-conditioned-fits.md).
PROX_FINISH: float = 0.01

# ---------------------------------------------------------------- driver (driver.py)
SETTLE_MOVES: int = 4  # moves of a predicted point onto its active rows; each may meet more rows

# ---------------------------------------------------------------- prediction (predict.py)
#: The first penalties make the penalty of a row as curved as H along it. They grow by
#: ``PREDICT_GROWTH`` per pass. Larger first penalties need fewer passes with many more Newton
#: solves each. All rows have the same ``σ_j‖a_j‖²``.
PREDICT_GROWTH: float = 10.0
PREDICT_MAX_RATIO: float = -0.75  # σ_j‖a_j‖²/ρ ≤ ε to this power (5.5e11; float32 1.6e5)
PREDICT_MAX_PASSES: int = 40
PREDICT_PASS_TOL: float = 0.1  # each pass divides its first residual and the last tolerance by 10
#: The proximal weight of a problem that is not strictly convex, in units of ``max|f|`` (scaled):
#: the first one; the least one is √ε. After every pass it falls by ``PREDICT_SHRINK``: by 0.1
#: it costs up to 7 % more Newton solves on real problems.
PREDICT_WEIGHT: float = 1e-3
PREDICT_SHRINK: float = 0.01
PREDICT_SETTLED: float = 1e-6  # ρ‖x − x_k‖ of the last pass, in units of max|f|
PREDICT_UPDATE_COST: int = 8  # an update costs as much as this many rows of a rebuild

# ---------------------------------------------------------------- sparse Newton systems (ldl.py)
#: A sparse factor is used if its work, times this, is below the multiplications of a dense
#: factorization from scratch. Most of it is that the dense matrix is mostly updated and not built
#: anew, the rest the indirect addressing. Measured per Newton solve on 86 problems: from 64 on
#: the sparse way is faster on average, and at most 1.7 times slower on any.
LDL_ENTRY_COST: float = 64.0

# ---------------------------------------------------------------- least-squares fits (rows.py)
#: Rows of a leaf of the tree reduction, in units of the columns. A merge costs about a twelfth of
#: such a leaf; smaller leaves gain less than one eps and cost more.
FIT_LEAF: int = 4
#: Rows of a fit gathered before they are rotated in together (:func:`kernels.dyadic_add_rows`): any
#: number gives the same factor, a multiple of four is fastest, and more only takes more cache.
FIT_BLOCK: int = 4
#: A new target of a tall fit is computed without rotating the rows again if that leaves an error of
#: at most this many eps of its norm (:func:`setup.compressed_target`). Measured on 3940 fits with
#: ``κ(C)`` from 10 to 1e9: up to 20 the error of ``x`` is within 2.3 of its bound for a backward
#: stable method, from 50 on it can be far beyond.
TARGET_ERROR: float = 20.0

# ---------------------------------------------------------------- derivatives (sensitivity.py)
SENSITIVITY_REFINEMENTS: int = 20  # refinement steps, at most
