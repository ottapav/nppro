"""NPPro – Newton Projection with Proportioning for convex QP, LP and least squares.

Solves ``min ½xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ Ax ≤ ubA``
following P. Otta, O. Šantin and V. Havlena, *NPPro: a Newton projection with
proportioning solver for quadratic programming with affine constraints*,
Optimization Methods and Software 40(3), 525–556 (2025),
doi:10.1080/10556788.2024.2436180.
"""

from nppro._compile import compile
from nppro.api import NodeState, Solver, solve_lp, solve_ls, solve_qp, solve_svm
from nppro.certificates import CertificateResiduals, certificate_residuals
from nppro.derivative import Derivative, Gradient
from nppro.kkt import KKTResiduals, kkt_residuals
from nppro.options import Options
from nppro.presolve import PresolvedProblem, PresolveOptions, PresolveStats, presolve
from nppro.problem import Problem, SparseInputWarning
from nppro.result import Result, Status
from nppro.sparse import CsrMatrix

__all__ = [
    "CertificateResiduals",
    "CsrMatrix",
    "Derivative",
    "Gradient",
    "KKTResiduals",
    "NodeState",
    "Options",
    "PresolveOptions",
    "PresolveStats",
    "PresolvedProblem",
    "Problem",
    "Result",
    "Solver",
    "SparseInputWarning",
    "Status",
    "certificate_residuals",
    "compile",
    "kkt_residuals",
    "presolve",
    "solve_lp",
    "solve_ls",
    "solve_qp",
    "solve_svm",
]
__version__ = "1.2.0"
