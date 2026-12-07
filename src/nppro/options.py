"""Solver options."""

from dataclasses import dataclass

__all__ = ["Options"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Options:
    """Settings for the NPPro solver.

    Parameters
    ----------
    max_iter : int or None
        Limit on outer (Newton) iterations. ``None`` chooses a limit from the
        problem size.
    tol_primal : float
        Tolerance on constraint violation.
    tol_dual : float
        Tolerance on the optimality residuals (free and chopped residuals of
        thesis eq. 3.32–3.33).
    gamma_x, gamma_y : float
        Proportionality parameters Γx, Γy of thesis eq. (3.35). Smaller values
        release constraints from the working set more eagerly.
    presolve : bool
        Apply the preprocessing of thesis Sec. 3.1.
    verbose : bool
        Print an iteration log.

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
    tol_primal: float = 1e-9
    tol_dual: float = 1e-9
    gamma_x: float = 1.0
    gamma_y: float = 1.0
    presolve: bool = True
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.max_iter is not None and (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise ValueError(f"max_iter must be a positive int or None, got {self.max_iter!r}")
        for name in ("tol_primal", "tol_dual", "gamma_x", "gamma_y"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and 0.0 < value < float("inf")):
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")
