"""Real problems from the qpbenchmark test sets (docs/history.md M7 item 1).

``tests/data/benchmarks/`` holds the small problems of the Maros–Mészáros, MPC and
free-for-all test sets with a reference optimal value (``benchmarks/make_regression_set.py``).
Each is solved at the two accuracies of qpbenchmark and judged as qpbenchmark judges it: the
absolute primal residual, dual residual and duality gap below the tolerance. The objective must
also match the reference.

With the JIT disabled (the coverage run) only the problems with ``n + m <= 40`` run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inside import JIT
from nppro import Options, Problem, Solver, Status, kkt_residuals

DATA = Path(__file__).parent / "data" / "benchmarks"
INDEX = json.loads((DATA / "index.json").read_text())

# Problems that may miss an absolute 1e-9: the scale of the problem puts the rounding floor near or
# above it, so the platform decides. The solver returns SUBOPTIMAL with the residuals at that floor.
# Objectives are up to 2.7e7 (a relative gap of 1e-16), entries of H up to 3e9 (ICULS0).
AT_THE_FLOOR = {"ICULS0", "QADLITTL", "QISRAEL", "QPCBOEI2", "QSCAGR7", "QSHARE2B"}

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
            if not JIT and info["n"] + info["m"] > 40:
                marks.append(pytest.mark.skip(reason="too slow without the JIT"))
            out.append(pytest.param(name, accuracy, marks=marks, id=f"{name}-{accuracy}"))
    return out


@pytest.mark.parametrize(("name", "accuracy"), cases())
def test_benchmark_problem(name: str, accuracy: str) -> None:
    problem, reference = load(name)
    tol = ACCURACY[accuracy]
    r = Solver(problem, benchmark_options(tol)).solve()
    # at the rounding floor a platform may miss the tolerance: it has to say so then
    if accuracy == "high" and name in AT_THE_FLOOR:
        assert r.status in (Status.OPTIMAL, Status.SUBOPTIMAL), r.message
    else:
        assert r.status is Status.OPTIMAL, r.message
    if r.status is Status.OPTIMAL:
        k = kkt_residuals(problem, r.x, r.lam_x, r.lam_A)
        assert k.primal < tol
        assert k.stationarity < tol
        assert k.gap < tol
    assert abs(r.objective - reference) <= 1e-6 * max(1.0, abs(reference))
