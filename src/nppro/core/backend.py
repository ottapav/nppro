"""The choice of the compiled core: numba, or the C++ port.

``NPPRO_BACKEND=cpp`` in the environment, read at import, takes the C++ core where the package was
built with it (docs/cpp-port.md); the default is ``numba``. Both give the same bits.

The functions that Python calls are marked in the modules of the core (``jit_entry`` of
:mod:`nppro.core.jit`). With ``cpp`` each of them is the function of the same name in the port, and
numba is not imported.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

__all__ = ["BACKEND", "cpp"]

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


#: The C++ core, with a submodule for each module of the reference; ``None`` for numba.
cpp = _load() if BACKEND == "cpp" else None
