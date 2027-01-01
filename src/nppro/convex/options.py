"""Solver options."""

import warnings
from dataclasses import InitVar, dataclass
from numbers import Integral, Real

from nppro.core import settings
from nppro.core.arrays import DType

__all__ = ["Options"]


def _is_number(value: object, kind: type) -> bool:
    """Whether ``value`` is a number of this kind, of Python or NumPy; a bool is none."""
    return isinstance(value, kind) and not isinstance(value, bool)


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
    time_limit : float or None
        Wall-clock limit of a solve in seconds (``None``: no limit). The solver reads the
        clock every 16 iterations, so it stops within that many iterations of the limit,
        with status ``TIME_LIMIT``.
    verbose : bool
        Print :meth:`Result.summary` after every solve (one line).

    Other Parameters
    ----------------
    prox_rho, gamma_x, gamma_y, refactor_every
        No effect, whatever is given.

        .. deprecated:: 2.2.0
            No other value was better than the defaults, which are fixed now
            (``nppro/core/settings.py`` says why). The names will be removed in 3.0.0.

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
    predict: bool = True
    scaling: bool = True
    time_limit: float | None = None
    verbose: bool = False
    # accepted without an effect until 3.0.0
    prox_rho: InitVar[float | None] = None
    gamma_x: InitVar[float | None] = None
    gamma_y: InitVar[float | None] = None
    refactor_every: InitVar[int | None] = None

    def __post_init__(
        self, prox_rho: float | None, gamma_x: float | None, gamma_y: float | None,
        refactor_every: int | None,
    ) -> None:  # fmt: skip
        fixed = {
            "prox_rho": prox_rho,
            "gamma_x": gamma_x,
            "gamma_y": gamma_y,
            "refactor_every": refactor_every,
        }
        for name, value in fixed.items():
            if value is not None:
                warnings.warn(
                    f"Options({name}=...) has no effect since nppro 2.2.0, where the solver has a "
                    "fixed value for it: remove it",
                    DeprecationWarning,
                    stacklevel=3,
                )
        limit = self.max_iter
        if limit is not None:
            if not (_is_number(limit, Integral) and limit >= 1):
                raise ValueError(f"max_iter must be a positive int, got {limit!r}")
            object.__setattr__(self, "max_iter", int(limit))
        for name in ("tol_primal", "tol_dual", "tol_rel", "time_limit"):
            value = getattr(self, name)
            if value is None:
                continue
            may_be_0 = name == "tol_rel"
            if not (
                _is_number(value, Real) and 0.0 <= value < float("inf") and (value or may_be_0)
            ):
                sign = "non-negative" if may_be_0 else "positive"
                raise ValueError(f"{name} must be a {sign} finite number, got {value!r}")
            object.__setattr__(self, name, float(value))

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

    def _iteration_limit(self, n: int, m: int, proximal: bool = False) -> int:
        """Return ``max_iter`` or the size-based default (four times larger if ``proximal``)."""
        if self.max_iter is not None:
            return self.max_iter
        limit = settings.ITERATIONS_PER_SIZE * (n + m) + settings.ITERATIONS_BASE
        return (settings.ITERATIONS_PROXIMAL if proximal else 1) * limit
