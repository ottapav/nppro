"""nppro against the active-set solvers DAQP and quadprog on the dense test sets (ROADMAP M8).

The *done when* of M8 compares, on the problems solved by both, the shifted geometric mean of
the run time of nppro with that of the fastest active-set solver. Each (problem, solver) pair
runs in its own process with a time limit; the time is the best of up to three calls after one
warm-up call (setup and solve, as the benchmark times a solver call). A problem counts as
solved when the primal residual, dual residual and duality gap of qpsolvers are below
``--tol``. nppro is called directly (``nppro.Problem`` as in ``testsets.py``) with absolute
tolerances ``--tol``; DAQP and quadprog through ``qpsolvers.solve_problem`` with their defaults.

Usage::

    python benchmarks/vs_active_set.py --set mpc=/path/to/mpc_qpbenchmark \\
        --set maros_meszaros_dense=/path/to/maros_meszaros_qpbenchmark --out results/vs.json

Needs the ``testsets`` dependency group and ``daqp``. Prints one line per problem and, per
test set, the ratios of the shifted geometric means (shift 10 s, the benchmark's, and 1 ms).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

SOLVERS = ("nppro", "daqp", "quadprog")
SHIFTS = (10.0, 1e-3)


def _call(problem: Any, solver: str, tol: float) -> tuple[float, float | None]:
    """One timed call: (seconds, largest residual or None when no solution)."""
    if solver == "nppro":
        import nppro
        from testsets import _to_nppro

        options = nppro.Options(tol_primal=tol, tol_dual=tol, tol_rel=0.0)
        t0 = time.perf_counter()
        r = nppro.Solver(_to_nppro(problem), options).solve()
        dt = time.perf_counter() - t0
        if r.status is not nppro.Status.OPTIMAL:
            return dt, None
        k = nppro.kkt_residuals(_to_nppro(problem), r.x, r.lam_x, r.lam_A)
        return dt, max(k.primal, k.stationarity, k.gap)
    import qpsolvers

    t0 = time.perf_counter()
    try:
        sol = qpsolvers.solve_problem(problem, solver=solver)
    except Exception:
        return time.perf_counter() - t0, None
    dt = time.perf_counter() - t0
    if not sol.found:
        return dt, None
    return dt, max(sol.primal_residual(), sol.dual_residual(), sol.duality_gap())


def _child(path: str, solver: str, tol: float, conn: Any) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from qpbenchmark import Problem

    problem = Problem.load(path)
    _call(problem, solver, tol)  # compile, warm the caches
    best, res = math.inf, None
    for _ in range(3):
        dt, res = _call(problem, solver, tol)
        best = min(best, dt)
        if dt > 1.0:
            break
    conn.send({"time": best, "res": res})


def run_one(path: str, solver: str, tol: float, limit: float) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(path, solver, tol, child))
    proc.start()
    proc.join(4 * limit + 30)
    if proc.is_alive():
        proc.kill()
        proc.join()
        return {"time": limit, "res": None, "status": "TIMEOUT"}
    if not parent.poll():
        return {"time": limit, "res": None, "status": f"CRASH({proc.exitcode})"}
    out = parent.recv() | {"status": "ok"}
    if out["time"] > limit:
        out |= {"status": "TIMEOUT", "res": None}
    return out


def shgeom(values: list[float], shift: float) -> float:
    return math.exp(sum(math.log(v + shift) for v in values) / len(values)) - shift


def _ok(r: dict[str, Any], tol: float) -> bool:
    return r["res"] is not None and r["res"] < tol


def summary(rows: dict[str, dict[str, Any]], tol: float) -> list[str]:
    solved = {s: {k for k, r in rows.items() if _ok(r[s], tol)} for s in SOLVERS}
    out = ["solved " + ", ".join(f"{s} {len(solved[s])}" for s in SOLVERS) + f" of {len(rows)}"]
    for other in SOLVERS[1:]:
        both = sorted(solved["nppro"] & solved[other])
        if not both:
            continue
        mine = [rows[k]["nppro"]["time"] for k in both]
        theirs = [rows[k][other]["time"] for k in both]
        ratios = ", ".join(
            f"shift {sh:g} s: {shgeom(mine, sh) / shgeom(theirs, sh):.2f}x" for sh in SHIFTS
        )
        out.append(f"nppro / {other} on {len(both)} solved by both: {ratios}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--set", action="append", required=True, metavar="NAME=REPO")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds per solve")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/nppro_testsets"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    from testsets import TEST_SETS

    results: dict[str, dict[str, Any]] = {}
    for item in args.set:
        name, _, repo = item.partition("=")
        sys.path.insert(0, str(Path(repo).resolve()))
        module, cls = TEST_SETS[name]
        cache = args.cache / name
        cache.mkdir(parents=True, exist_ok=True)
        rows = results.setdefault(name, {})
        for problem in getattr(importlib.import_module(module), cls)():
            path = cache / f"{problem.name}.npz"
            if not path.exists():
                problem.save(str(path))
            rows[problem.name] = {s: run_one(str(path), s, args.tol, args.timeout) for s in SOLVERS}
            cells = "  ".join(
                f"{s} {r['time'] * 1e3:10.3f} ms {'ok' if _ok(r, args.tol) else '--'}"
                for s, r in rows[problem.name].items()
            )
            print(f"{name:22s} {problem.name:12s} {cells}", flush=True)
            if args.out:
                args.out.write_text(json.dumps(results, indent=1))
        for line in summary(rows, args.tol):
            print(f"{name}: {line}", flush=True)


if __name__ == "__main__":
    main()
