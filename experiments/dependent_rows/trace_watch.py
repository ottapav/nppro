# ruff: noqa: D103, E501, T201
"""NPPRO_TRACE=1: the watch releases and evidenced-insertion rejections, with iteration numbers."""

import contextlib
import io
import sys

import nppro
from load import load

name = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 40
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    r = nppro.Solver(load(name), nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0)).solve()
it = 0
shown = 0
for line in buf.getvalue().splitlines():
    t = line.split()
    if t and t[0].isdigit():
        it = int(t[0])
    if line.startswith(("WATCH", "ADD", "  engine", "phase I", "first attempt", "  release", "  step")) and shown < limit:
        if line.startswith(("  release", "  step")) and not any(k in line for k in ("WATCH",)):
            if shown and prev.startswith(("WATCH", "ADD")):
                print(f"   it {it:5d} {line.strip()[:120]}")
                shown += 1
            prev = line
            continue
        print(f"   it {it:5d} {line.strip()[:150]}")
        shown += 1
    prev = line
print(name, r.status.name)
