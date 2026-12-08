# ruff: noqa: D103, E501
"""Load a Maros-Meszaros problem of the qpbenchmark test set as an nppro.Problem."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

from qpbenchmark import Problem as QBProblem  # noqa: E402
from testsets import _to_nppro  # noqa: E402

DATA = Path("/tmp/nppro_testsets/maros_meszaros_dense")  # written by benchmarks/testsets.py


def load(name: str):  # noqa: ANN201
    return _to_nppro(QBProblem.load(str(DATA / f"{name}.npz")))
