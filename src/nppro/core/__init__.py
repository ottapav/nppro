"""``nppro.core`` – the shared computational layer (MASTER_PLAN §3, §4.2).

A **façade**: it re-exports the part of the implementation that builders of new drivers,
face implementations, bindings and modules (``nppro.discrete``) may rely on. Nothing has
moved: the code lives in the private package ``nppro._core`` and in the shared types of
``nppro`` (``Problem``, ``Result``, ``Status``). When the contract has survived the node-solve
study and ``nppro.discrete`` v0 (MASTER_PLAN E1–E2), ``_core`` becomes ``core`` and this file
disappears into it.

The contract is versioned by :data:`CORE_API_LEVEL` and may change in 0.x minor releases.
It is not the user API (that is :mod:`nppro.convex`); users import from ``nppro``.

Layering (MASTER_PLAN R1, R2): ``discrete`` → ``convex`` → ``core``. This package imports
nothing from ``convex`` or ``discrete``; ``tests/test_architecture.py`` enforces it.
"""

from nppro._core import (
    certificate,
    data,
    driver,
    engine,
    face,
    kernels,
    ldl,
    measure,
    metric,
    pairs,
    penalty,
    predict,
    presolve_map,
    propagate,
    prox,
    refinement,
    rows,
    rules,
    scaling,
    sensitivity,
    settings,
    setup,
    soft,
    start,
    workspace,
    wset,
)
from nppro._core.penalty import Penalties
from nppro._core.rows import RowFactor
from nppro._core.soft import SoftRows
from nppro._core.workspace import (
    DEPENDENT,
    FIXED,
    FREE,
    LOWER,
    UPPER,
    Params,
    Workspace,
)
from nppro.certificates import CertificateResiduals, certificate_residuals
from nppro.kkt import KKTResiduals, kkt_residuals
from nppro.problem import Problem, SparseInputWarning
from nppro.result import Result, Status

#: Version of the builders' contract of this package (0: façade over ``_core``, unstable).
CORE_API_LEVEL = 0

__all__ = [
    "CORE_API_LEVEL",
    "DEPENDENT",
    "FIXED",
    "FREE",
    "LOWER",
    "UPPER",
    "CertificateResiduals",
    "KKTResiduals",
    "Params",
    "Penalties",
    "Problem",
    "Result",
    "RowFactor",
    "SoftRows",
    "SparseInputWarning",
    "Status",
    "Workspace",
    "certificate",
    "certificate_residuals",
    "data",
    "driver",
    "engine",
    "face",
    "kernels",
    "kkt_residuals",
    "ldl",
    "measure",
    "metric",
    "pairs",
    "penalty",
    "predict",
    "presolve_map",
    "propagate",
    "prox",
    "refinement",
    "rows",
    "rules",
    "scaling",
    "sensitivity",
    "settings",
    "setup",
    "soft",
    "start",
    "workspace",
    "wset",
]
