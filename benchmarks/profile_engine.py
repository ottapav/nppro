"""Where does a solve spend its time? (docs/history.md M7, M8)

The reference in Python (``NPPRO_BACKEND=numba``, set here) carries its own timers, compiled in only
with ``NPPRO_PROFILE=1`` (``profile.timer_start``/``timer_stop``, a clock read in object mode, about
0.3 µs): the time and the number of calls of each part add up in ``Workspace.prof``. This driver
measures the real solve time in this process (no timers) and the breakdown in a child process built
with the timers, so the engine itself is the only description of what runs: there is no replay to
keep in step.

Usage::

    python benchmarks/profile_engine.py QUADCMPC1 QUADCMPC4      # problems saved as /tmp/s/NAME.npz
    python benchmarks/profile_engine.py --npz problem.npz

The npz holds the qpsolvers form ``P q G h A b lb ub`` (empty arrays for missing parts).
The timers cost about 1 µs per iteration in all.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPS = 7
os.environ["NPPRO_BACKEND"] = "numba"  # for this process and the child


def load(path: str) -> Any:
    """The problem of ``path`` as an :class:`nppro.Problem` (imported late: env first)."""
    from nppro import Problem

    d = np.load(path)
    P, q, G, h, A, b, lb, ub = (d[k] for k in ["P", "q", "G", "h", "A", "b", "lb", "ub"])
    rows = np.vstack([G, A]) if G.size + A.size else None
    lbA = np.concatenate([np.full(h.size, -np.inf), b]) if rows is not None else None
    ubA = np.concatenate([h, b]) if rows is not None else None
    return Problem(P, q, rows, lb if lb.size else None, ub if ub.size else None, lbA, ubA)


def run(path: str, profiled: bool) -> dict[str, Any]:
    """Solve ``REPS`` times from scratch; the median time and (with timers) the breakdown."""
    from nppro import Options
    from nppro.convex._reference import ReferenceSolver
    from nppro.core.profile import N_PARTS, PROFILE_PARTS

    problem = load(path)
    opts = Options()
    ReferenceSolver(problem, opts).solve()  # compile
    times, profs, result = [], [], None
    for _ in range(REPS):
        s = ReferenceSolver(problem, opts)
        t0 = time.perf_counter()
        result = s.solve()
        times.append(time.perf_counter() - t0)
        profs.append(s._eng.w.prof.copy())
    assert result is not None
    prof = np.median(np.array(profs), axis=0)
    return {
        "n": problem.n, "m": problem.m, "time": float(np.median(times)),
        "status": result.status.name, "iterations": result.iterations,
        "passes": result.outer_iterations, "phase1": result.phase1_iterations,
        "updates": result.updates, "refactorizations": result.refactorizations,
        "parts": {name: (float(prof[k]), int(prof[N_PARTS + k]))
                  for k, name in enumerate(PROFILE_PARTS)} if profiled else {},
    }  # fmt: skip


def report(name: str, path: str) -> None:
    plain = run(path, profiled=False)
    env = dict(os.environ, NPPRO_PROFILE="1")
    out = subprocess.run(
        [sys.executable, __file__, "--child", path], env=env, capture_output=True, text=True,
        check=True,
    )  # fmt: skip
    prof = json.loads(out.stdout.strip().splitlines()[-1])
    real = plain["time"]
    total = sum(t for t, _ in prof["parts"].values())
    print(
        f"\n== {name}: n={plain['n']} m={plain['m']} {plain['status']} iterations "
        f"{plain['iterations']} passes {plain['passes']} phase I {plain['phase1']} updates "
        f"{plain['updates']} rebuilds {plain['refactorizations']}"
    )
    print(
        f"   solve {real * 1e3:.3f} ms (median of {REPS}); with timers "
        f"{prof['time'] * 1e3:.3f} ms, timed parts {total * 1e3:.3f} ms"
    )
    print(f"   {'part':<14}{'ms':>10}{'share':>8}{'calls':>9}{'us/call':>10}")
    for part, (t, c) in sorted(prof["parts"].items(), key=lambda kv: -kv[1][0]):
        if c == 0:
            continue
        share = 100 * t / prof["time"]
        print(f"   {part:<14}{t * 1e3:10.3f}{share:7.1f}%{c:9d}{t / c * 1e6:10.2f}")
    rest = prof["time"] - total
    print(
        f"   {'untimed':<14}{rest * 1e3:10.3f}{100 * rest / prof['time']:7.1f}%"
        "   (Python wrapper, refinement checks, loop control)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--npz")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        print(json.dumps(run(args.child, profiled=True)))
        return
    if args.npz:
        report(args.npz, args.npz)
    for name in args.names:
        report(name, f"/tmp/s/{name}.npz")


if __name__ == "__main__":
    main()
