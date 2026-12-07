"""Solver options."""

from dataclasses import dataclass

from nppro._typing import DType

__all__ = ["Options"]

_DEFAULT_TOL = {"float64": 1e-9, "float32": 1e-4}
# (first attempt, retry after a numerical error): the retry is the weight that never failed in
# the stress benchmark, the first one is the fastest that fails rarely (benchmarks/prox_rho.py)
_DEFAULT_PROX = {"float64": (1e-6, 1e-4), "float32": (1e-3, 1e-2)}


@dataclass(frozen=True, slots=True, kw_only=True)
class Options:
    """Settings for the NPPro solver.

    Parameters
    ----------
    max_iter : int or None
        Limit on active-set iterations (one Newton solve each), shared by all
        proximal passes. ``None`` chooses ``5 (n + m) + 50``, and four times
        that for a semidefinite ``H``, where every pass costs a few iterations.
    tol_primal : float or None
        Tolerance on constraint violation and on "at a bound". ``None``
        chooses ``1e-9`` (float64) or ``1e-4`` (float32).
    tol_dual : float or None
        Tolerance on the optimality residuals (the free and chopped residuals of
        the paper), relative to ``max(1, ‖f‖∞, ‖g‖∞)``. ``None``
        chooses like ``tol_primal``.
    prox_rho : float or None
        Weight of the proximal term for a semidefinite ``H``, relative to
        ``max(1, max|H|)``. ``H`` is solved directly if ``H ⪰ ρ/100·I``
        and treated as semidefinite (solved by a proximal loop, ROADMAP §6.6) down to
        eigenvalues ``−ρ``; below that it is rejected as not convex. Smaller
        values need fewer proximal passes (their number grows like ``1/ρ``) but give a
        worse conditioned subproblem. ``None`` starts with ``1e-6`` (float64) or
        ``1e-3`` (float32) and, if that ends in a numerical error, restarts once with
        ``1e-4`` or ``1e-2``. A given value is used for both attempts.
    gamma_x, gamma_y : float
        Proportionality parameters Γx, Γy of the proportioning test of the paper. Smaller values
        release constraints from the working set more eagerly.
    refactor_every : int
        Rebuild the factor from scratch after this many updates, to limit
        accumulated rounding error.
    verbose : bool
        Reserved for an iteration log (no output yet).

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
    prox_rho: float | None = None
    gamma_x: float = 1.0
    gamma_y: float = 1.0
    refactor_every: int = 100
    verbose: bool = False

    def __post_init__(self) -> None:
        for name in ("max_iter", "refactor_every"):
            value = getattr(self, name)
            if value is None and name == "max_iter":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        for name in ("tol_primal", "tol_dual", "prox_rho", "gamma_x", "gamma_y"):
            value = getattr(self, name)
            if value is None and name in ("tol_primal", "tol_dual", "prox_rho"):
                continue
            if not (isinstance(value, (int, float)) and 0.0 < value < float("inf")):
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")

    def primal_tolerance(self, dtype: DType) -> float:
        """Return ``tol_primal`` or the default for ``dtype``."""
        if self.tol_primal is not None:
            return float(self.tol_primal)
        return _DEFAULT_TOL[dtype.__name__]

    def dual_tolerance(self, dtype: DType) -> float:
        """Return ``tol_dual`` or the default for ``dtype``."""
        if self.tol_dual is not None:
            return float(self.tol_dual)
        return _DEFAULT_TOL[dtype.__name__]

    def proximal_weights(self, dtype: DType) -> tuple[float, float]:
        """Return the relative proximal weights ``(first attempt, retry)`` for ``dtype``."""
        if self.prox_rho is not None:
            return float(self.prox_rho), float(self.prox_rho)
        return _DEFAULT_PROX[dtype.__name__]

    def iteration_limit(self, n: int, m: int, proximal: bool = False) -> int:
        """Return ``max_iter`` or the size-based default (four times larger if ``proximal``)."""
        if self.max_iter is not None:
            return self.max_iter
        return (4 if proximal else 1) * (5 * (n + m) + 50)
