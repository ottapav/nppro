"""The complete calls for a solve: compiled by numba, or the C++ port.

``NPPRO_BACKEND=cpp`` in the environment, read at import, takes the C++ core where the package
was built with it (docs/cpp-port.md); the default is ``numba``. Both give the same bits. The
setup has no choice yet: it is numba's.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from nppro.core import penalty, refinement, soft
from nppro.core.arrays import FloatArray
from nppro.core.measure import Measures, Output
from nppro.core.metric import Factor, Metric
from nppro.core.penalty import Penalties
from nppro.core.prox import Policy, Weights
from nppro.core.refinement import Counts, Report
from nppro.core.scaling import Scaling
from nppro.core.soft import SoftRows
from nppro.core.workspace import Params, Workspace

__all__ = ["BACKEND", "minimize_penalized", "minimize_refined", "minimize_soft"]

#: ``"numba"`` or ``"cpp"``.
BACKEND = os.environ.get("NPPRO_BACKEND", "numba")
if BACKEND not in ("numba", "cpp"):
    raise ImportError(f"NPPRO_BACKEND must be numba or cpp, not {BACKEND!r}")


def _load() -> Any:
    """Import the C++ core that fits the processor (``NPPRO_ISA=base``: the plain one)."""
    try:
        core = importlib.import_module("nppro.core._cpp_base")
    except ModuleNotFoundError as e:
        raise ImportError(
            "NPPRO_BACKEND=cpp, but this nppro was built without the C++ core: build it from "
            "source with NPPRO_CPP=1"
        ) from e
    if core.has_avx2() and os.environ.get("NPPRO_ISA") != "base":
        core = importlib.import_module("nppro.core._cpp_avx2")
    return core


_cpp = _load() if BACKEND == "cpp" else None


def _report(numbers: tuple[Any, ...]) -> Report:
    """Name the numbers that the C++ core returns."""
    code, q, has_cert, n = numbers
    return Report(code, Measures(*q), has_cert, Counts(*n))


def minimize_refined(
    H: Metric, H0: FloatArray, w: Workspace, weights: Weights, p: Params, max_iter: int,
    scaling: Scaling, out: Output, tol: float, rel: float,
) -> Report:  # fmt: skip
    """:func:`refinement.minimize_refined` in the chosen backend."""
    if _cpp is None:
        return refinement.minimize_refined(
            H, H0, w, weights, p, max_iter, scaling, out, tol, rel
        )  # fmt: skip
    return _report(_cpp.minimize_refined(H, w, weights, p, max_iter, scaling, out, tol, rel))


def minimize_penalized(
    H: Metric, H0: FloatArray, w: Workspace, P: Penalties, weights: Weights, p: Params,
    max_iter: int, scaling: Scaling, out: Output, tol: float, rel: float,
) -> tuple[Report, float]:  # fmt: skip
    """:func:`penalty.minimize` in the chosen backend."""
    if _cpp is None:
        return penalty.minimize(H, H0, w, P, weights, p, max_iter, scaling, out, tol, rel)
    report, shift = _cpp.minimize_penalized(
        H, w, P, weights, p, max_iter, scaling, out, tol, rel
    )  # fmt: skip
    return _report(report), shift


def minimize_soft(
    H: Factor, H0: FloatArray, w: Workspace, S: SoftRows, policy: Policy, p: Params,
    scaling: Scaling, out: Output, tol: float, rel: float, warm: bool,
) -> tuple[Report, Weights]:  # fmt: skip
    """:func:`soft.minimize` in the chosen backend."""
    if _cpp is None:
        return soft.minimize(H, H0, w, S, policy, p, scaling, out, tol, rel, warm)
    report, weights = _cpp.minimize_soft(H, w, S, policy, p, scaling, out, tol, rel, warm)
    return _report(report), Weights(*weights)
