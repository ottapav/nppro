"""NPPro – Newton Projection with Proportioning for convex QP and LP.

Solves ``min ½xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ Ax ≤ ubA``
following P. Otta, *Multiple-Domain Optimal Control*, PhD thesis, CTU Prague
(2023), Chapter 3.
"""

from nppro.kkt import KKTResiduals, kkt_residuals
from nppro.options import Options
from nppro.problem import Problem
from nppro.result import Result, Status

__all__ = ["KKTResiduals", "Options", "Problem", "Result", "Status", "kkt_residuals"]
__version__ = "0.0.1"
