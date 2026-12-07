"""Solver options."""

from dataclasses import dataclass

from nppro._typing import DType

__all__ = ["Options"]

_DEFAULT_TOL = {"float64": 1e-9, "float32": 1e-4}


@dataclass(frozen=True, slots=True, kw_only=True)
class Options:
    """Settings for the NPPro solver.

    Parameters
    ----------
    max_iter : int or None
        Limit on active-set iterations (one Newton solve each). ``None``
        chooses ``5 (n + m) + 50``.
    tol_primal : float or None
        Tolerance on constraint violation and on "at a bound". ``None``
        chooses ``1e-9`` (float64) or ``1e-4`` (float32).
    tol_dual : float or None
        Tolerance on the optimality residuals (free and chopped residuals of
        thesis eq. 3.32–3.33), relative to ``max(1, ‖f‖∞, ‖g‖∞)``. ``None``
        chooses like ``tol_primal``.
    gamma_x, gamma_y : float
        Proportionality parameters Γx, Γy of thesis eq. (3.35). Smaller values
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
        for name in ("tol_primal", "tol_dual", "gamma_x", "gamma_y"):
            value = getattr(self, name)
            if value is None and name.startswith("tol_"):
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

    def iteration_limit(self, n: int, m: int) -> int:
        """Return ``max_iter`` or the size-based default."""
        return self.max_iter if self.max_iter is not None else 5 * (n + m) + 50
