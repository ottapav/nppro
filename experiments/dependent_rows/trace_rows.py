# ruff: noqa: D103, E501, T201
"""NPPRO_TRACE=1: when and in which class rows first leave their bounds (ROWS lines)."""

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
print(name, r.status.name)
run = 0
shown = 0
prev_it = 10**9
for line in lines:
    if line.startswith("phase I:") or line.startswith("first attempt") or "engine:" in line:
        print("   ", line.strip()[:100])
        shown = 0
    if line.startswith("ROWS"):
        t = line.split()
        it = int(t[1])
        if it < prev_it:
            run += 1
            shown = 0
        prev_it = it
        if shown < 6:
            print(f"    run {run} it {it:5d}  inactive {float(t[3]):.1e} (row {t[4]})  factor {float(t[6]):.1e} (row {t[7]})  dependent {float(t[9]):.1e} (row {t[10]})  drift {float(t[12]):.1e}")
            shown += 1
