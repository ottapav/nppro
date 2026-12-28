"""Temporary: solve roll3000 and report the path (modes: plain, perm<seed>, noise<seed>)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "benchmarks"))
import libraries as L
import nppro

lib = L.instances(L.SETS["miplib"])
path = L.fetch(lib["url"].format(name="roll3000"), Path("/tmp/libraries"))
Real, got = nppro.Problem, {}


def keep(*args):
    got["args"] = args
    return Real(*args)


nppro.Problem = keep
L.read(str(path))
nppro.Problem = Real
H, f, A, lb, ub, lbA, ubA = got["args"]
for mode in sys.argv[1:]:
    g, B, l, u, bl, bu = f, A, lb, ub, lbA, ubA
    if mode != "plain":
        rng = np.random.default_rng(int(mode[-1]))
        if mode.startswith("perm"):  # the same problem, rows and columns in another order
            r, c = rng.permutation(A.shape[0]), rng.permutation(A.shape[1])
            g, B, l, u, bl, bu = f[c], A[r][:, c], lb[c], ub[c], lbA[r], ubA[r]
        else:  # an objective that differs in the last digits
            g = f * (1 + 1e-13 * rng.standard_normal(f.size))
    r_ = Real(H, g, B, l, u, bl, bu)
    s = nppro.Solver(r_, nppro.Options(time_limit=300.0)).solve()
    print(f"RESULT {mode} {s.status.name} newton {s.events['newton_solves']} prediction "
          f"{s.events['prediction_solves']} phase1 {s.phase1_iterations} main {s.iterations} "
          f"obj {s.objective:.10g}", flush=True)
