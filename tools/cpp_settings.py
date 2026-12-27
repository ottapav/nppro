"""Generate ``cpp/src/settings.hpp`` from ``nppro.core.settings``.

The numbers of the C++ port are those of the reference: ``tests/test_docs.py`` fails when the
header differs from what this script writes. After a change of ``settings.py`` run::

    python tools/cpp_settings.py --update

A table by precision becomes a variable template (``PROX_FLOOR<float>``), a tuple an array.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from nppro.core import settings

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "cpp" / "src" / "settings.hpp"
FIX = "tools/cpp_settings.py --update"

_TOP = """\
// Every threshold and internal limit of the solver: generated from nppro/core/settings.py, which
// gives the reasons, by tools/cpp_settings.py. Do not edit.
// clang-format off
#pragma once

#include <limits>
#include <type_traits>

#include "arrays.hpp"

namespace nppro::settings {

"""


def _literal(v: Any) -> str:
    if isinstance(v, int):
        return str(v)
    return repr(v) if math.isfinite(v) else "std::numeric_limits<double>::infinity()"


def _declare(name: str, values: Any, table: bool) -> str:
    """Declare one constant; ``values`` holds one value, or a pair (float, double) of a table."""
    cases = values if table else (values,)
    first = cases[0]
    size = f"[{len(first)}]" if isinstance(first, tuple) else ""
    kind = "Index" if isinstance(first, int) else "double"
    entries = [c if isinstance(c, tuple) else (c,) for c in cases]
    texts = [" : ".join(_literal(e) for e in entry) for entry in zip(*entries, strict=True)]
    if table:
        texts = [f"std::is_same_v<T, float> ? {t}" for t in texts]
    value = "{" + ", ".join(texts) + "}" if size else texts[0]
    template = "template <class T>\n" if table else ""
    return f"{template}inline constexpr {kind} {name}{size} = {value};\n"


def header() -> str:
    """Return the text of the header."""
    lines = []
    for name, v in vars(settings).items():
        if not name.isupper():
            continue
        table = isinstance(v, dict)
        lines.append(_declare(name, (v["float32"], v["float64"]) if table else v, table))
    return _TOP + "".join(lines) + "\n}  // namespace nppro::settings\n"


def main() -> int:
    """Check the header, or write it with ``--update``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true")
    if parser.parse_args().update:
        HEADER.write_text(header(), encoding="utf-8")
        return 0
    if HEADER.read_text(encoding="utf-8") != header():
        print(f"{HEADER.relative_to(ROOT)} is stale: run python {FIX}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
