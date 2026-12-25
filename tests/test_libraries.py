"""The harness of the QPLIB and MIPLIB challenge (``benchmarks/libraries.py``) on small files."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("highspy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import libraries  # type: ignore[import-not-found]

# max 3x + 2y + 5 − x² − xy − 2y² with x + y ≤ 4, x − y ≥ −1, 0 ≤ x ≤ 3, y free
QP = """Maximize
 obj: 3 x + 2 y + 5 + [ - 2 x ^2 - 2 x * y - 4 y ^2 ] / 2
Subject To
 c1: x + y <= 4
 c2: x - y >= -1
Bounds
 0 <= x <= 3
 y free
Generals
 x
End
"""
# a knapsack: max 5a + 4b + 3c, 2a + 3b + c ≤ 4; relaxation 29/3 (b = 1/3), integer 8
MIP = """Maximize
 obj: 5 a + 4 b + 3 c
Subject To
 c1: 2 a + 3 b + c <= 4
Binaries
 a b c
End
"""


def _file(folder: Path, text: str) -> str:
    path = folder / "p.lp"
    path.write_text(text)
    return str(path)


def test_a_maximization_with_a_quadratic_objective(tmp_path: Path) -> None:
    path = _file(tmp_path, QP)
    _, problem, integer, sign, offset = libraries.read(path)
    assert (sign, offset, integer.tolist()) == (-1.0, 5.0, [0])
    assert np.array_equal(problem.H.toarray(), [[2.0, 1.0], [1.0, 4.0]])
    own = libraries._nppro_relaxation(path, 10.0)
    ref = libraries._highs(path, 10.0, relax=True)
    # the stationary point (10/7, 1/7) is feasible: 5 + (3·10/7 + 2·1/7)/2
    assert own["objective"] == pytest.approx(5 + 16 / 7)
    assert libraries.judge_relaxation(own, ref) == "solved"


def test_a_mip_and_its_relaxation(tmp_path: Path) -> None:
    path = _file(tmp_path, MIP)
    assert libraries._nppro_relaxation(path, 10.0)["objective"] == pytest.approx(8 + 4 / 3)
    assert libraries._highs(path, 10.0, relax=True)["objective"] == pytest.approx(8 + 4 / 3)
    own = libraries._nppro_mip(path, 10.0)
    assert libraries.judge_mip(own, 8.0) == "solved"
    assert libraries.judge_mip(own, 9.0) == "wrong"
    assert libraries.judge_mip(own, None) == "wrong"


def test_the_verdicts() -> None:
    good: dict[str, Any] = {"status": "OPTIMAL", "objective": 1.0, "primal": 0.0, "gap": 0.0}
    judge = libraries.judge_relaxation
    assert judge(good, {"status": "OPTIMAL", "objective": 1.1}) == "wrong"
    assert judge(good, {"status": "TIME_LIMIT"}) == "solved"  # by its own duality gap
    assert judge(good | {"gap": 1e-3}, {"status": "TIME_LIMIT"}) == "inaccurate"
    assert judge(good | {"primal": 1e-3}, {"status": "OPTIMAL", "objective": 1.0}) == "inaccurate"
    assert judge({"status": "INFEASIBLE"}, {"status": "OPTIMAL", "objective": 1.0}) == "wrong"
    assert judge({"status": "MAX_ITER"}, {"status": "OPTIMAL", "objective": 1.0}) == "max_iter"


def test_the_instance_lists() -> None:
    for name, count in (("qplib", 36), ("miplib", 52)):
        library = libraries.instances(name)
        names = [i["name"] for i in library["instances"]]
        assert len(set(names)) == len(names) == count <= library["total"]
    assert all(i["type"][0] in "CD" for i in libraries.instances("qplib")["instances"])


def test_the_summary_counts_what_was_not_solved() -> None:
    rows = [
        {"name": "a", "n": 1, "m": 1, "verdict": "solved",
         "nppro": {"time": 1.0, "newton_solves": 3}, "highs": {"time": 2.0, "objective": 0.0}},
        {"name": "b", "n": 9, "m": 9, "verdict": "too_large"},
    ]  # fmt: skip
    text = libraries.summary("qplib", rows, 453, 36)
    assert "1 solved of 36 eligible (453 in the library)" in text
    assert "too large: 1" in text
    assert "0.50" in text
