"""Solver result and status."""

import enum
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from nppro._typing import FloatArray

__all__ = ["Result", "Status"]


class Status(enum.Enum):
    """Outcome of a solve."""

    OPTIMAL = "optimal"
    """A KKT point was found within tolerances."""
    INFEASIBLE = "infeasible"
    """The constraints admit no point."""
    UNBOUNDED = "unbounded"
    """The objective is unbounded below (LP only; a strictly convex QP is bounded)."""
    MAX_ITER = "iteration limit reached"
    """``Options.max_iter`` was hit; ``Result.x`` is the last feasible iterate."""
    NUMERICAL_ERROR = "numerical error"
    """The linear algebra broke down; ``Result.x`` is the last good iterate."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Solution returned by the solver.

    Attributes
    ----------
    status : Status
        Outcome of the solve.
    x : ndarray of shape (n,)
        Primal solution (or best iterate when not optimal).
    lam_x : ndarray of shape (n,)
        Multipliers of the box constraints.
    lam_A : ndarray of shape (m,)
        Multipliers of the affine constraints.
    obj : float
        Objective value at ``x``.
    iterations : int
        Number of active-set iterations (Newton solves).
    updates : int
        Number of factor updates (add/remove of a variable or row).
    refactorizations : int
        Number of factor rebuilds from scratch.
    working_set : ndarray of int8, shape (n + m,), or None
        Final working set: variables first, then affine rows. Codes: 0 free,
        -1 at lower bound, +1 at upper bound, 2 equality, 3 dependent row.
    solve_time : float
        Wall-clock time in seconds.
    message : str
        Human-readable detail about the outcome.

    Notes
    -----
    Multipliers follow the convention ``H x + f + lam_x + Aᵀ lam_A = 0``,
    where a multiplier is non-negative at an active upper bound, non-positive
    at an active lower bound and zero for an inactive constraint.
    """

    status: Status
    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    obj: float
    iterations: int = 0
    updates: int = 0
    refactorizations: int = 0
    working_set: NDArray[np.int8] | None = None
    solve_time: float = 0.0
    message: str = ""

    @property
    def ok(self) -> bool:
        """``True`` if the solve finished with :attr:`Status.OPTIMAL`."""
        return self.status is Status.OPTIMAL

    def __repr__(self) -> str:
        return (
            f"Result(status={self.status.name}, obj={self.obj:.6g}, "
            f"iterations={self.iterations}, solve_time={self.solve_time:.3g}s)"
        )
