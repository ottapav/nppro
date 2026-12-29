"""The choice of the compiled core: C++, or its reference in Python compiled by numba.

The C++ core is part of the package (docs/cpp-port.md). ``NPPRO_BACKEND=numba`` in the environment,
read at import, runs the reference instead, for development: both give the same bits.

The functions that Python calls are marked in the modules of the core (``jit_entry`` of
:mod:`nppro.core.jit`). With ``cpp`` each of them is the function of the same name in the port, and
numba is not imported.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

__all__ = ["BACKEND", "cpp"]

#: ``"cpp"`` or ``"numba"``.
BACKEND = os.environ.get("NPPRO_BACKEND", "cpp")
if BACKEND not in ("numba", "cpp"):
    raise ImportError(f"NPPRO_BACKEND must be cpp or numba, not {BACKEND!r}")


def _load() -> Any:
    """Import the C++ core that fits the processor (``NPPRO_ISA=base``: the plain one)."""
    try:
        core = importlib.import_module("nppro.core._cpp_base")
    except ModuleNotFoundError as e:
        raise ImportError(
            "this copy of nppro has no compiled core: install it with pip, which brings or "
            "builds one (docs/cpp-port.md)"
        ) from e
    if core.has_avx2() and os.environ.get("NPPRO_ISA") != "base":
        core = importlib.import_module("nppro.core._cpp_avx2")
    return core


#: The C++ core, with a submodule for each module of the reference; ``None`` for numba.
cpp = _load() if BACKEND == "cpp" else None
