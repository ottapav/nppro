"""The convex solver: QP, LP, least squares and support vector machines.

What users import from ``nppro`` is defined here. This layer uses :mod:`nppro.core` and nothing
else of the package.
"""

from nppro.convex._choice import Solver
from nppro.convex._compile import compile
from nppro.convex.api import solve_lp, solve_ls, solve_qp, solve_svm
from nppro.convex.certificates import CertificateResiduals, certificate_residuals
from nppro.convex.derivative import Derivative, Gradient
from nppro.convex.kkt import KKTResiduals, kkt_residuals
from nppro.convex.options import Options
from nppro.convex.presolve import PresolvedProblem, PresolveOptions, PresolveStats, presolve
from nppro.convex.problem import Problem, SparseInputWarning
from nppro.convex.result import LogLine, NodeState, Result, Status
from nppro.convex.sparse import CsrMatrix

__all__ = [
    "CertificateResiduals",
    "CsrMatrix",
    "Derivative",
    "Gradient",
    "KKTResiduals",
    "LogLine",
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
