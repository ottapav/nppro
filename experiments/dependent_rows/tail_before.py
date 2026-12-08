# ruff: noqa: D103, E501, T201
"""NPPRO_TRACE=1: the trace lines just before the first occurrence of a pattern."""

import contextlib
import io
import sys

import nppro
from load import load

name, pattern, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    nppro.Solver(load(name), nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0)).solve()
lines = buf.getvalue().splitlines()
k = next(i for i, l in enumerate(lines) if pattern in l)
for l in lines[max(0, k - n): k + 1]:
    print(l[:170])
