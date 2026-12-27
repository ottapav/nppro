"""Nonlinear least squares, as a sequence of the fits that :mod:`nppro.convex` solves.

This layer stands on what :mod:`nppro.convex` exports; nothing below it knows of it.
"""

from nppro.nonlinear.nls import NonlinearFit, solve_nls

__all__ = ["NonlinearFit", "solve_nls"]
