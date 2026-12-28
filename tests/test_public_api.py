"""The public interface is stable from 1.0 (``docs/user-guide.md``, "Public API").

This test lists it. A failure means a change of the interface: adding a name or an argument
is a minor release; removing or renaming one, or moving a positional argument, needs 2.0.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable
from typing import Any

import nppro
import nppro.testing

PROBLEM = "f A lb ub lbA ubA"
NAMES = """CertificateResiduals CsrMatrix Derivative Gradient KKTResiduals NodeState NonlinearFit
Options PresolveOptions PresolveStats PresolvedProblem Problem Result Solver
SparseInputWarning Status certificate_residuals compile kkt_residuals presolve solve_lp
solve_ls solve_nls solve_qp solve_svm"""


def _signature(function: Callable[..., Any]) -> tuple[list[str], set[str]]:
    """``(positional arguments in order, keyword-only arguments)``, without ``self``."""
    params = [p for p in inspect.signature(function).parameters.values() if p.name != "self"]
    keyword = {p.name for p in params if p.kind is p.KEYWORD_ONLY}
    return [p.name for p in params if p.name not in keyword], keyword


def test_names() -> None:
    assert sorted(nppro.__all__) == sorted(NAMES.split())
    assert sorted(nppro.convex.__all__ + nppro.nonlinear.__all__) == sorted(nppro.__all__)


def test_signatures() -> None:
    one_shot = {"x0", "options", "presolve", "dtype"}
    weights = {"wx", "wA"}
    expected: dict[Callable[..., Any], tuple[str, set[str]]] = {
        nppro.Problem: (f"H {PROBLEM}", {"C", "d", "lbC", "ubC", "wC", "wx", "wA", "dtype"}),
        nppro.solve_qp: (f"H {PROBLEM}", one_shot | weights),
        nppro.solve_lp: (PROBLEM, one_shot | weights),
        nppro.solve_ls: ("C d A lb ub lbA ubA", one_shot | weights | {"lbC", "ubC", "wC"}),
        nppro.solve_svm: ("X y rho lb ub", {"loss", "x0", "options", "dtype"}),
        nppro.solve_nls: ("residual x0 jacobian A lb ub lbA ubA", {"wr", "tol", "max_iter"}),
        nppro.Solver: ("problem options", set()),
        nppro.Solver.solve: ("x0", set()),
        nppro.Solver.update: (
            "",
            {"f", "lb", "ub", "lbA", "ubA", "C", "d", "lbC", "ubC", "wC", "H", "A", "wx", "wA"},
        ),
        nppro.Solver.update_hessian: ("V g", set()),
        nppro.Solver.add_rows: ("C d", {"forget"}),
        nppro.Solver.remove_rows: ("C d", set()),
        nppro.Solver.gradient: ("v", set()),
        nppro.Solver.derivative: (
            "",
            {"H", "f", "A", "lb", "ub", "lbA", "ubA", "d", "lbC", "ubC", "wC"},
        ),
        nppro.presolve: ("problem options", set()),
        nppro.kkt_residuals: ("problem x lam_x lam_A", set()),
        nppro.certificate_residuals: ("problem result", set()),
        nppro.compile: ("dtypes", {"sparse"}),
    }
    for function, (positional, keyword) in expected.items():
        assert _signature(function) == (positional.split(), keyword), function


def test_fields_and_statuses() -> None:
    options = """max_iter tol_primal tol_dual tol_rel prox_rho predict scaling gamma_x gamma_y
    time_limit refactor_every verbose"""
    assert [f.name for f in dataclasses.fields(nppro.Options)] == options.split()
    result = """status x lam_x lam_A objective iterations outer_iterations updates
    refactorizations phase1_iterations restart_iterations restarts working_set stats
    certificate primal_residual dual_residual duality_gap solve_time message"""
    assert [f.name for f in dataclasses.fields(nppro.Result)] == result.split()
    fit = """status x residual jacobian lam_x lam_A objective optimality iterations evaluations
    message"""
    assert [f.name for f in dataclasses.fields(nppro.NonlinearFit)] == fit.split()
    status = (
        "OPTIMAL SUBOPTIMAL INFEASIBLE UNBOUNDED MAX_ITER TIME_LIMIT NUMERICAL_ERROR INTERRUPTED"
    )
    assert [s.name for s in nppro.Status] == status.split()
