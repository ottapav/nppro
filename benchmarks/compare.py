"""Solve a qpbenchmark test set with nppro and other QP solvers (README figure, CI).

All solvers run on the same machine in the same job, one process per solve, so their times can
be compared problem by problem (``benchmarks/plot.py`` draws the performance profile).

* **nppro** is called as ``testsets.py`` calls it: directly, setup and solve timed together,
  after a first call, in which some solvers compile. It counts as found only with status
  ``OPTIMAL``.
* **The others** (``--solvers``; default OSQP, DAQP, quadprog; ``all`` for every solver that
  qpsolvers finds installed) go through ``qpsolvers.solve_problem`` with the settings
  qpbenchmark uses at this accuracy (``SolverSettings.set_eps_abs(tol)``, ``set_eps_rel(0)``,
  ``set_time_limit(timeout)``; some solvers have no time limit, and are stopped 30 s after
  it). A first call on a two-variable QP loads the solver, then the problem is solved and
  timed once. Found is the solver's own verdict as qpsolvers reports it. The JAX solvers run
  in 64-bit floats (``jax_enable_x64``; qpsolvers leaves JAX's 32-bit default).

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

DEFAULT = ("osqp", "daqp", "quadprog")
JAX = ("jaxopt_osqp", "qpax")
DIST = {"highs": "highspy", "proxqp": "proxsuite", "gurobi": "gurobipy", "jaxopt_osqp": "jaxopt",
        "sip": "sip-qp-python", "qpswift": "qpSWIFT", "mosek": "Mosek"}  # fmt: skip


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
    if solver in JAX:  # 64-bit floats: in JAX's default 32 bits no tolerance below ~1e-7 holds
        import jax

        jax.config.update("jax_enable_x64", True)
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
        return importlib.metadata.version(DIST.get(dist, dist))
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
    ap.add_argument("--solvers", nargs="*", default=list(DEFAULT),
                    help="solvers besides nppro, or 'all' (every one qpsolvers finds)")  # fmt: skip
    args = ap.parse_args()
    import qpsolvers

    others = tuple(
        s
        for s in (qpsolvers.available_solvers if args.solvers == ["all"] else args.solvers)
        if s != "nppro"
    )
    solvers = ("nppro", *others)

    sys.path.insert(0, str(args.repo.resolve()))
    module, cls = TEST_SETS[args.test_set]
    test_set = getattr(importlib.import_module(module), cls)()
    cache = args.cache / args.test_set
    cache.mkdir(parents=True, exist_ok=True)
    nppro_kwargs = {"tol_primal": args.tol, "tol_dual": args.tol, "tol_rel": 0.0,
                    "time_limit": args.timeout}  # fmt: skip
    settings = {s: _settings(s, args.tol, args.timeout) for s in others}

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
        for s in others:
            row[s] = run_other(str(path), s, settings[s], args.timeout)
        rows.append(row)
        cells = []
        for s in solvers:
            r = row[s]
            t = f"{1e3 * r['time']:9.2f} ms" if "time" in r else " " * 12
            cells.append(f"{s} {t} {'+' if solved(r, args.tol) else '-'}")
        print(f"{problem.name:<12} " + " | ".join(cells), flush=True)
        if args.out:  # after every problem: a long run keeps what it measured
            _write(args, solvers, rows)

    print(f"\n{args.test_set}: {len(rows)} problems at {args.tol:.0e}")
    for s in solvers:
        print(f"  {s:<12} solved {sum(solved(r[s], args.tol) for r in rows)}")
    if args.out:
        _write(args, solvers, rows)


def _write(args: argparse.Namespace, solvers: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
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
                "versions": {s: _version(s) for s in (*solvers, "qpsolvers", "qpbenchmark")},
                "solvers": list(solvers),
                "rows": rows,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
