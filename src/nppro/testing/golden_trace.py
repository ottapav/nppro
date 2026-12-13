"""Golden engine traces: the structure of every iteration of a corpus solve (MASTER_PLAN T3).

A C++ engine is first compared with the reference on the *path*: at every iteration the size
of the free set ``nF`` and of the row factor ``K`` must be the same, not only the final
answer. The reference prints one line per iteration when it is compiled with ``NPPRO_TRACE=1``
(which also turns the on-disk cache off, so a run compiles for about a minute). This module
runs a corpus problem in such a subprocess, parses ``iteration nF K`` and stores them as
``trace.json`` next to the problem artifact (:mod:`nppro.testing.golden`).

Only integers are recorded (floating-point columns differ in the last digits between
compilers; the acceptance classes of MASTER_PLAN §7.4 compare those with tolerances).

``python -m nppro.testing.golden_trace tests/golden/problems`` records every artifact that
has no ``trace.json``; ``--force`` records all again.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

__all__ = ["FORMAT", "check_trace", "record_trace", "run_trace"]

FORMAT = 1
_LINE = re.compile(r"^(\d+) nF (\d+) K (\d+) phi ")
_SCRIPT = (
    "import sys\n"
    "from nppro import Solver\n"
    "from nppro.testing.golden import read_problem\n"
    "problem, _, _ = read_problem(sys.argv[1])\n"
    "Solver(problem).solve()\n"
)


def run_trace(artifact: str | Path) -> list[list[int]]:
    """Solve the artifact's problem with the trace compiled in; return ``[iter, nF, K]`` rows."""
    env = dict(os.environ, NPPRO_TRACE="1", NUMBA_DISABLE_JIT="0")
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(artifact)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = []
    for line in done.stdout.splitlines():
        match = _LINE.match(line)
        if match:
            rows.append([int(g) for g in match.groups()])
    if not rows:
        raise RuntimeError("the trace is empty: was NPPRO_TRACE honored?")
    return rows


def record_trace(artifact: str | Path) -> Path:
    """Write ``trace.json`` into the artifact directory."""
    out = Path(artifact) / "trace.json"
    rows = run_trace(artifact)
    out.write_text(
        json.dumps({"format": FORMAT, "columns": ["iteration", "nF", "K"], "trace": rows}) + "\n",
        encoding="utf-8",
    )
    return out


def check_trace(artifact: str | Path) -> None:
    """Run the problem again and raise ``AssertionError`` at the first differing iteration."""
    recorded = json.loads((Path(artifact) / "trace.json").read_text(encoding="utf-8"))
    assert recorded["format"] == FORMAT
    rows = run_trace(artifact)
    for k, (want, got) in enumerate(zip(recorded["trace"], rows, strict=False)):
        assert want == got, f"row {k}: recorded {want}, got {got}"
    assert len(rows) == len(recorded["trace"]), (
        f"{len(rows)} iterations, recorded {len(recorded['trace'])}"
    )


if __name__ == "__main__":
    force = "--force" in sys.argv
    paths = [a for a in sys.argv[1:] if not a.startswith("--")] or ["tests/golden/problems"]
    for root in map(Path, paths):
        for artifact in sorted(p for p in root.iterdir() if p.is_dir()):
            if force or not (artifact / "trace.json").exists():
                print(record_trace(artifact))
