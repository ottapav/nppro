"""Real problems from the qpbenchmark test sets (ROADMAP M7 item 1).

``tests/data/benchmarks/`` holds the small problems of the Maros–Mészáros, MPC and
free-for-all test sets with a reference optimal value (``benchmarks/make_regression_set.py``).
Each is solved at the two accuracies of qpbenchmark and judged as qpbenchmark judges it: the
absolute primal residual, dual residual and duality gap below the tolerance. The objective must
also match the reference.

Known failures are listed in ``XFAIL`` (strict: a fix that makes one pass must remove it).
With the JIT disabled (the coverage run) only the problems with ``n + m <= 40`` run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nppro import Options, Problem, Solver, Status, kkt_residuals

DATA = Path(__file__).parent / "data" / "benchmarks"
INDEX = json.loads((DATA / "index.json").read_text())
JIT_OFF = os.environ.get("NUMBA_DISABLE_JIT", "0") == "1"

# (problem, accuracy) pairs that do not pass. All four ask for an absolute duality gap or
# stationarity of 1e-9 where the problem's scale puts the rounding floor above it: objectives
# of 8e6 to 2.7e7 (QISRAEL, QPCBOEI2, QSCAGR7: a relative gap of 1e-16), entries of H up to
# 3e9 (ICULS0). The solver returns OPTIMAL_INACCURATE with the residuals at that floor.
# Not strict: at the floor, the outcome depends on the rounding of the platform (QISRAEL
# reaches 1e-9 on the Linux CI machines, not on others).
XFAIL: set[tuple[str, str]] = {
    ("ICULS0", "high"),
    ("QISRAEL", "high"),
    ("QPCBOEI2", "high"),
    ("QSCAGR7", "high"),
}
# Pairs whose outcome depends on the platform's rounding through the choice of DEPENDENT rows
# (ROADMAP M9 item 5): QADLITTL at 1e-9 ends with a gap of 2e-8 on macOS, 1e-10 on Linux.
PATH_SENSITIVE: set[tuple[str, str]] = {
    ("QADLITTL", "high"),
    # duality gap 1.2e-8 = stationarity 5.5e-10 (below 1e-9) times |x|: relative gap 5e-13
    # (objective scale 2.4e4); the face basis decides on which side of 1e-9 it ends
    ("QSHARE2B", "high"),
}

ACCURACY = {"mid": 1e-6, "high": 1e-9}


def load(name: str) -> tuple[Problem, float]:
    d = np.load(DATA / f"{name}.npz")
    m = d["A"].shape[0]
    problem = Problem(
        d["H"], d["f"], d["A"] if m else None, d["lb"], d["ub"],
        d["lbA"] if m else None, d["ubA"] if m else None,
    )  # fmt: skip
    return problem, float(d["obj"])


def benchmark_options(tol: float) -> Options:
    """The options a benchmark passes for an absolute tolerance ``tol``."""
    return Options(tol_primal=tol, tol_dual=tol, tol_rel=0.0)


def cases() -> list[Any]:
    out: list[Any] = []
    for name, info in sorted(INDEX.items()):
        for accuracy in ACCURACY:
            marks = []
            if (name, accuracy) in XFAIL:
                marks.append(pytest.mark.xfail(strict=False, reason="below the rounding floor"))
            if (name, accuracy) in PATH_SENSITIVE:
                marks.append(pytest.mark.xfail(strict=False, reason="path sensitive (M9 item 5)"))
            if JIT_OFF and info["n"] + info["m"] > 40:
                marks.append(pytest.mark.skip(reason="too slow without the JIT"))
            out.append(pytest.param(name, accuracy, marks=marks, id=f"{name}-{accuracy}"))
    return out


@pytest.mark.parametrize(("name", "accuracy"), cases())
def test_benchmark_problem(name: str, accuracy: str) -> None:
    problem, reference = load(name)
    tol = ACCURACY[accuracy]
    r = Solver(problem, benchmark_options(tol)).solve()
    assert r.status is Status.OPTIMAL, r.message
    k = kkt_residuals(problem, r.x, r.lam_x, r.lam_A)
    assert k.primal < tol
    assert k.stationarity < tol
    assert k.gap < tol
    assert abs(r.objective - reference) <= 1e-6 * max(1.0, abs(reference))


def test_the_work_of_a_restart_is_reported() -> None:
    # CVXQP3_S cycles in its first attempt and is solved after the restart (2026-12-09);
    # if a later change avoids the restart, pick another problem that restarts
    problem, reference = load("CVXQP3_S")
    r = Solver(problem, benchmark_options(ACCURACY["mid"])).solve()
    assert r.status is Status.OPTIMAL
    if r.restarts == 0:
        pytest.skip("CVXQP3_S no longer restarts")
    assert r.restarts == 1
    assert r.restart_iterations > r.iterations  # the discarded attempt did most of the work
