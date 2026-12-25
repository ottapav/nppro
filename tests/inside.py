"""The one place where tests reach into a solver: its engine state."""

from __future__ import annotations

from nppro import Solver
from nppro._engine_run import EngineRun


def engine_run(solver: Solver) -> EngineRun:
    """The workspace, scaled data, weights and output buffers of ``solver``."""
    return solver._eng
