"""``nppro.Solver``: the C++ solver, or with ``NPPRO_BACKEND=numba`` its reference in Python."""

from typing import TYPE_CHECKING

from nppro.core.backend import BACKEND

if TYPE_CHECKING or BACKEND == "cpp":
    from nppro.convex.solver import Solver
else:
    from nppro.convex._reference import ReferenceSolver as Solver

__all__ = ["Solver"]
