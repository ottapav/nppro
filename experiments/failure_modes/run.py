"""Solve the families of generate.py and report failures, restarts and work per setting.

Usage: python run.py OUT.json [--seeds 40] [--n 30] [--m 40]
The nppro on the path is the one measured (PYTHONPATH selects a worktree).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from generate import problem

import nppro

SETTINGS: dict[str, dict[str, object]] = {"lp": {"rank": 0}, "psd": {"rank": 3}, "pd": {"rank": -1}}
for _metric, _rank in (("lp", 0), ("psd", 3), ("pd", -1)):
    for _d in (1e-2, 1e-3, 1e-4, 1e-5):
        SETTINGS[f"{_metric}+dep+par{_d:.0e}"] = {
            "rank": _rank, "dependent": 6, "parallel": 6, "delta": _d,
        }  # fmt: skip
for _d in (1e-2, 1e-3, 1e-4, 1e-5):
    SETTINGS[f"psd+dep+par{_d:.0e}r"] = {
        "rank": 3, "dependent": 6, "parallel": 6, "delta": _d, "along": "range",
    }  # fmt: skip


def main() -> None:
    """Run the settings and print one line each."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--rho", type=float, default=None, help="Options.prox_rho (both attempts)")
    a = ap.parse_args()
    rows = []
    for name, kw in SETTINGS.items():
        if a.only and name not in a.only:
            continue
        kw = dict(kw)
        if kw["rank"] == -1:  # positive definite
            kw["rank"] = a.n
        stat: dict[str, int] = {}
        restarts = 0
        work = []
        wrong = 0
        for s in range(a.seeds):
            p, sol = problem(a.n, a.m, seed=s, **kw)
            r = nppro.Solver(p, nppro.Options(prox_rho=a.rho)).solve()
            stat[r.status.name] = stat.get(r.status.name, 0) + 1
            restarts += r.restarts
            work.append(r.iterations + r.phase1_iterations + r.restart_iterations)
            if r.status.name == "OPTIMAL" and abs(r.objective - sol.objective) > 1e-6 * max(
                1.0, abs(sol.objective)
            ):
                wrong += 1
            rows.append({"setting": name, "seed": s, "status": r.status.name,
                         "restarts": r.restarts, "work": work[-1]})  # fmt: skip
        print(f"{name:18s} {stat} restarts {restarts:3d} wrong-objective {wrong} "
              f"work median {int(np.median(work))} max {max(work)}", flush=True)  # fmt: skip
    a.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
