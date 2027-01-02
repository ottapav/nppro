"""NPPro – Newton Projection with Proportioning for convex QP, LP and least squares.

Solves ``min ½xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ Ax ≤ ubA``
following P. Otta, O. Šantin and V. Havlena, *NPPro: a Newton projection with
proportioning solver for quadratic programming with affine constraints*,
Optimization Methods and Software 40(3), 525–556 (2025),
doi:10.1080/10556788.2024.2436180.
"""

from nppro.convex import (
    CertificateResiduals,
    CsrMatrix,
    Derivative,
    Gradient,
    KKTResiduals,
    LogLine,
    NodeState,
    Options,
    PresolvedProblem,
    PresolveOptions,
    PresolveStats,
    Problem,
    Result,
    Solver,
    SparseInputWarning,
    Status,
    certificate_residuals,
    compile,
    kkt_residuals,
    presolve,
    solve_lp,
    solve_ls,
    solve_qp,
    solve_svm,
)
from nppro.nonlinear import NonlinearFit, solve_nls

__all__ = [
    "CertificateResiduals",
    "CsrMatrix",
    "Derivative",
    "Gradient",
    "KKTResiduals",
    "LogLine",
    "NodeState",
    "NonlinearFit",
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
    "solve_nls",
    "solve_qp",
    "solve_svm",
]
__version__ = "2.3.0"
