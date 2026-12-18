"""Solve a qpbenchmark test set with nppro, OSQP, DAQP and quadprog (README figure, CI).

All solvers run on the same machine in the same job, one process per solve, so their times can
be compared problem by problem (``benchmarks/plot.py`` draws the performance profile).

* **nppro** is called as ``testsets.py`` calls it: directly, setup and solve timed together,
  after a first call that compiles. It counts as found only with status ``OPTIMAL``.
* **OSQP, DAQP, quadprog** go through ``qpsolvers.solve_problem`` with the settings
  qpbenchmark uses at this accuracy (``SolverSettings.set_eps_abs(tol)``, ``set_eps_rel(0)``,
  ``set_time_limit(timeout)``; quadprog has no settings). A first call on a two-variable QP
  loads the solver, then the problem is solved and timed once. Found is the solver's own
  verdict as qpsolvers reports it.

Every solver is judged by qpbenchmark's rule: found, and the absolute primal residual, dual
residual and duality gap of qpsolvers all below ``tol`` (``report.solved``). A solve longer than
``--timeout`` counts as not found.

Usage::

    python benchmarks/compare.py maros_meszaros_dense /path/to/maros_meszaros_qpbenchmark \\
        --tol 1e-9 --out results/compare_maros_meszaros_dense_1e-9.json
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import multiprocessing as mp
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
from report import solved
from testsets import TEST_SETS, run_one

OTHERS = ("osqp", "daqp", "quadprog")
SOLVERS = ("nppro", *OTHERS)


def _settings(solver: str, tol: float, timeout: float) -> dict[str, Any]:
    """qpbenchmark's settings of ``solver`` at absolute tolerance ``tol``."""
    from qpbenchmark.solver_settings import SolverSettings

    s = SolverSettings()
    s.set_eps_abs(tol)
    s.set_eps_rel(0.0)
    s.set_time_limit(timeout)
    return dict(s[solver])


def _child(path: str, solver: str, kwargs: dict[str, Any], conn: Any) -> None:
    """Solve one problem with one solver through qpsolvers and send the measures back."""
    import warnings

    import numpy as np
    import qpsolvers

    warnings.simplefilter("ignore")  # qpsolvers' notes on matrix conversions (timed, as there)
    from qpbenchmark import Problem

    problem = Problem.load(path)
    if solver in qpsolvers.sparse_solvers and solver not in qpsolvers.dense_solvers:
        problem = problem.to_sparse()  # not timed, as qpbenchmark does
    tiny = qpsolvers.Problem(np.eye(2), np.ones(2), G=np.ones((1, 2)), h=np.ones(1))
    out: dict[str, Any] = {"found": False}
    try:
        qpsolvers.solve_problem(tiny, solver=solver)  # load the solver: imports, first call
        t0 = time.perf_counter()
        sol = qpsolvers.solve_problem(problem, solver=solver, **kwargs)
        out["time"] = time.perf_counter() - t0
        out["found"] = bool(sol.found)
        if sol.found:
            out |= {"primal": float(sol.primal_residual()), "dual": float(sol.dual_residual()),
                    "gap": float(sol.duality_gap())}  # fmt: skip
    except Exception as e:  # a solver error is a failure of that solver on that problem
        out["status"] = type(e).__name__
    conn.send(out)


def run_other(path: str, solver: str, kwargs: dict[str, Any], timeout: float) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(path, solver, kwargs, child))
    proc.start()
    proc.join(timeout + 30)  # a solver without a time limit is stopped here
    if proc.is_alive():
        proc.kill()
        proc.join()
        return {"status": "TIMEOUT", "found": False}
    if not parent.poll():
        return {"status": f"CRASH({proc.exitcode})", "found": False}
    res: dict[str, Any] = parent.recv()
    if res.get("time", 0.0) > timeout:
        res |= {"status": "TIMEOUT", "found": False}
    return res


def _version(dist: str) -> str:
    if dist == "nppro":  # the package under test, which may run from the source tree
        import nppro

        return str(nppro.__version__)
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "?"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("test_set", choices=sorted(TEST_SETS))
    ap.add_argument("repo", type=Path, help="directory of the test-set repository")
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds per solve")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/nppro_testsets"))
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo.resolve()))
    module, cls = TEST_SETS[args.test_set]
    test_set = getattr(importlib.import_module(module), cls)()
    cache = args.cache / args.test_set
    cache.mkdir(parents=True, exist_ok=True)
    nppro_kwargs = {"tol_primal": args.tol, "tol_dual": args.tol, "tol_rel": 0.0,
                    "time_limit": args.timeout}  # fmt: skip
    settings = {s: _settings(s, args.tol, args.timeout) for s in OTHERS}

    rows = []
    for problem in test_set:
        if args.only and problem.name not in args.only:
            continue
        path = cache / f"{problem.name}.npz"
        if not path.exists():
            problem.save(str(path))
        n = problem.P.shape[0]
        m = sum(0 if M is None else M.shape[0] for M in (problem.G, problem.A))
        row: dict[str, Any] = {"name": problem.name, "n": n, "m": m}
        row["nppro"] = run_one(str(path), nppro_kwargs, args.timeout, False)
        for s in OTHERS:
            row[s] = run_other(str(path), s, settings[s], args.timeout)
        rows.append(row)
        cells = []
        for s in SOLVERS:
            r = row[s]
            t = f"{1e3 * r['time']:9.2f} ms" if "time" in r else " " * 12
            cells.append(f"{s} {t} {'+' if solved(r, args.tol) else '-'}")
        print(f"{problem.name:<12} " + " | ".join(cells), flush=True)

    print(f"\n{args.test_set}: {len(rows)} problems at {args.tol:.0e}")
    for s in SOLVERS:
        print(f"  {s:<9} solved {sum(solved(r[s], args.tol) for r in rows)}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "test_set": args.test_set,
                    "tol": args.tol,
                    "timeout": args.timeout,
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                    "machine": platform.processor() or platform.machine(),
                    "python": platform.python_version(),
                    "versions": {s: _version(s) for s in (*SOLVERS, "qpsolvers", "qpbenchmark")},
                    "solvers": list(SOLVERS),
                    "rows": rows,
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
