"""Solver options."""

from dataclasses import dataclass

from nppro.core import prox, settings
from nppro.core.arrays import DType

__all__ = ["Options"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Options:
    """Settings for the NPPro solver.

    Parameters
    ----------
    max_iter : int or None
        Limit on the Newton solves of one call of :meth:`Solver.solve`, everything included: the
        prediction of the working set (at most half of the limit), Phase I, the active-set
        iterations, proximal passes, restarts and refinements. The solve then ends with status
        ``MAX_ITER``; ``Result.events["newton_solves"]`` is the number used. ``None`` sets no
        limit on the whole, but one of ``10 (n + m) + 100`` on each run, and four times that
        for a semidefinite ``H``, where every pass costs a few iterations.
    tol_primal : float or None
        Tolerance on constraint violation and on "at a bound", relative to
        ``max(1, |bound|)``. ``None`` chooses ``1e-9`` (float64) or ``1e-4`` (float32).
        The point returned is ``OPTIMAL`` only if it violates no bound by more. In its
        decisions (which constraints sit at a bound, ties, the Harris ratio test) the
        solver never uses more than the default: a looser value makes only the check
        at the end looser.
    tol_dual : float or None
        Absolute tolerance on the dual residuals: the free and chopped residuals of
        the paper (stationarity and the sign of the multipliers) and the duality gap.
        ``None`` chooses like ``tol_primal``.
    tol_rel : float or None
        Relative part of the dual tolerance. A residual passes when it is at most
        ``tol_dual + tol_rel·scale``, with ``scale = max(‖f‖∞, ‖g‖∞)`` for the residuals
        and ``max(|fᵀx|, |xᵀHx|)`` for the duality gap (least squares: ``f − Cᵀd`` for ``f`` and
        ``CᵀC`` for ``H``). ``None`` takes ``tol_dual``. Set
        ``tol_rel=0`` for absolute tolerances, as benchmarks measure them.
    prox_rho : float or None
        Weight of the proximal term for a semidefinite ``H``, relative to the largest
        entry of ``H`` after scaling (``max|H|`` itself with ``scaling=False``). ``H`` is
        treated as convex down to eigenvalues ``−ρ`` (below that it is rejected) and,
        unless positive definite, solved by a proximal loop (ROADMAP §6.6). Smaller values
        need fewer proximal passes (their number grows like ``1/ρ``) but give a worse
        conditioned subproblem. ``None`` (recommended) solves ``H`` directly if
        ``H ⪰ 1e-11·max|H|·I`` (float32: ``1e-5``), and otherwise starts the loop with ``1e-6``
        (float32: ``1e-3``), shrinking the weight while the passes converge slowly (float64
        only, down to ``1e-10``). A numerical error restarts the solve with a larger weight,
        at most twice. A given value is used as it is, for the solve and its one restart,
        and ``H`` is solved directly if ``H ⪰ ρ/100·I``.
    predict : bool
        Predict the working set of a problem with affine rows before the first iteration, by a few
        Newton solves that treat the rows as penalties and change many of them at once. Used at
        a cold start and when the start point violates a row (before Phase I); skipped for a
        feasible warm start with multipliers. The result is a proposal: it replaces a feasible
        start only if it is feasible and lowers the objective. The active-set iterations start
        from it and decide the result; ``False`` starts them directly.
    scaling : bool
        Equilibrate the problem (Ruiz scaling by powers of two, exact) before solving. The
        result is always in the units of the problem.
    gamma_x, gamma_y : float
        Proportionality parameters Γx, Γy of the proportioning test of the paper. Smaller values
        release constraints from the working set more eagerly.
    time_limit : float or None
        Wall-clock limit of a solve in seconds (``None``: no limit). The solver reads the
        clock every 16 iterations, so it stops within that many iterations of the limit,
        with status ``TIME_LIMIT``.
    refactor_every : int or None
        Rebuild the factor from scratch after this many updates. ``None`` (default): only
        when needed, that is when an update breaks down or a run fails its accuracy checks
        (the solve then restarts once on a fresh factor). The benchmark data show no gain in
        reliability from periodic rebuilds, and they cost up to half of a solve.
    verbose : bool
        Print :meth:`Result.summary` after every solve (one line).

    Raises
    ------
    ValueError
        If a value is out of its valid range.

    Examples
    --------
    >>> Options(tol_dual=1e-8).tol_dual
    1e-08
    """

    max_iter: int | None = None
    tol_primal: float | None = None
    tol_dual: float | None = None
    tol_rel: float | None = None
    prox_rho: float | None = None
    predict: bool = True
    scaling: bool = True
    gamma_x: float = 1.0
    gamma_y: float = 1.0
    time_limit: float | None = None
    refactor_every: int | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        for name in ("max_iter", "refactor_every"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        rel = self.tol_rel
        if rel is not None and not (
            isinstance(rel, (int, float))
            and not isinstance(rel, bool)
            and 0.0 <= rel < float("inf")
        ):
            raise ValueError(f"tol_rel must be a non-negative finite number, got {rel!r}")
        for name in ("tol_primal", "tol_dual", "prox_rho", "time_limit", "gamma_x", "gamma_y"):
            value = getattr(self, name)
            if value is None and name in ("tol_primal", "tol_dual", "prox_rho", "time_limit"):
                continue
            if not (isinstance(value, (int, float)) and 0.0 < value < float("inf")):
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")

    def _primal_tolerance(self, dtype: DType) -> float:
        """Return ``tol_primal`` or the default for ``dtype``."""
        if self.tol_primal is not None:
            return float(self.tol_primal)
        return settings.TOLERANCE[dtype.__name__]

    def _internal_primal_tolerance(self, dtype: DType) -> float:
        """Return the primal tolerance of the solver's decisions: at most the default."""
        return min(self._primal_tolerance(dtype), settings.TOLERANCE[dtype.__name__])

    def _dual_tolerance(self, dtype: DType) -> float:
        """Return ``tol_dual`` or the default for ``dtype``."""
        if self.tol_dual is not None:
            return float(self.tol_dual)
        return settings.TOLERANCE[dtype.__name__]

    def _relative_tolerance(self, dtype: DType) -> float:
        """Return ``tol_rel``, or the dual tolerance for ``dtype`` if it is ``None``."""
        if self.tol_rel is not None:
            return float(self.tol_rel)
        return self._dual_tolerance(dtype)

    def _proximal_weights(self, dtype: DType) -> prox.Weights:
        """Return the proximal weights of the attempts for ``dtype``, relative to ``max|H|``.

        A given ``prox_rho`` is the only one: no weight is left for a third attempt (0).
        """
        if self.prox_rho is not None:
            return prox.Weights(float(self.prox_rho), float(self.prox_rho), 0.0)
        name = dtype.__name__
        return prox.Weights(*settings.PROX_WEIGHTS[name], settings.PROX_LAST_WEIGHT[name])

    def _direct_margin(self, dtype: DType) -> float:
        """Return δ of the direct solve (a given ``prox_rho`` replaces it by ``ρ/100``)."""
        return settings.DIRECT_MARGIN[dtype.__name__]

    def _shrink_floor(self, dtype: DType) -> float:
        """Return the fraction of the proximal weight it may shrink to (1: a given weight)."""
        return 1.0 if self.prox_rho is not None else settings.PROX_FLOOR[dtype.__name__]

    def _iteration_limit(self, n: int, m: int, proximal: bool = False) -> int:
        """Return ``max_iter`` or the size-based default (four times larger if ``proximal``)."""
        if self.max_iter is not None:
            return self.max_iter
        limit = settings.ITERATIONS_PER_SIZE * (n + m) + settings.ITERATIONS_BASE
        return (settings.ITERATIONS_PROXIMAL if proximal else 1) * limit
