# ruff: noqa: D103, E501, T201
"""Run one problem with NPPRO_TRACE=1 and summarize the engine events (no per-iteration lines)."""

import collections
import contextlib
import io
import sys

import nppro
from load import load

name = sys.argv[1]
p = load(name)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    r = nppro.Solver(p, nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0)).solve()
lines = buf.getvalue().splitlines()
events = collections.Counter(l.strip() for l in lines if "engine:" in l or "attempt" in l or "phase I" in l)
print(name, r.status.name, "it", r.iterations, "|", r.message[:90])
for e, c in events.most_common(12):
    print(f"   {c:5d}  {e[:110]}")
