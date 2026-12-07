"""NPPro – Newton Projection with Proportioning for convex QP and LP.

Solves ``min ½xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ Ax ≤ ubA``
following P. Otta, *Multiple-Domain Optimal Control*, PhD thesis, CTU Prague
(2023), Chapter 3.
"""

from nppro.api import Solver, solve_lp, solve_qp
from nppro.certificates import CertificateResiduals, certificate_residuals
from nppro.kkt import KKTResiduals, kkt_residuals
from nppro.options import Options
from nppro.problem import Problem
from nppro.result import Result, Status

__all__ = [
    "CertificateResiduals",
    "KKTResiduals",
    "Options",
    "Problem",
    "Result",
    "Solver",
    "Status",
    "certificate_residuals",
    "kkt_residuals",
    "solve_lp",
    "solve_qp",
]
__version__ = "0.0.1"
