"""``nppro.convex`` – convex QP and LP: the solver as users know it (MASTER_PLAN §3).

A **façade** over the modules of ``nppro`` that make up the convex layer today
(``api``, ``options``, ``presolve``). It exists so that code can already import from the
layer it belongs to; the top-level names (``from nppro import Solver``) keep working and are
the same objects.

Layering (MASTER_PLAN R1): ``convex`` imports from ``core`` and below, never from
``discrete``; ``tests/test_architecture.py`` enforces it.
"""

from nppro._compile import compile
from nppro.api import NodeState, Solver, solve_lp, solve_qp
from nppro.options import Options
from nppro.presolve import PresolvedProblem, PresolveOptions, PresolveStats, presolve
from nppro.problem import Problem
from nppro.result import Result, Status

__all__ = [
    "NodeState",
    "Options",
    "PresolveOptions",
    "PresolveStats",
    "PresolvedProblem",
    "Problem",
    "Result",
    "Solver",
    "Status",
    "compile",
    "presolve",
    "solve_lp",
    "solve_qp",
]
