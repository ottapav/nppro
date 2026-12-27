"""Run nppro on the qpbenchmark test sets and judge it like qpbenchmark does (docs/history.md M7).

Each problem runs in its own process with a wall-clock limit, so one slow or crashing problem
cannot stop the run. The result counts as *solved* at a tolerance ``tol`` when nppro reports
``OPTIMAL`` and the absolute primal residual, dual residual and duality gap computed by
qpsolvers (the measures of qpbenchmark) are all below ``tol``.

nppro is called directly (``nppro.Problem`` from the qpbenchmark problem, ``Solver``, setup
and solve timed together, as the benchmark times a solver call) and judged with
:func:`float64_measures`, the measures of qpsolvers in plain float64, which every solver of the
benchmark is judged by. The JSON also holds the accurate values of :func:`nppro.kkt_residuals`.
``--qpsolvers`` goes through ``qpsolvers.solve_problem`` instead (with a qpsolvers that has the
Python nppro interface). The wall-clock limit is also passed to the solver as
``Options.time_limit``.

Usage::

    python benchmarks/testsets.py maros_meszaros_dense /path/to/maros_meszaros_qpbenchmark
    python benchmarks/testsets.py mpc /path/to/mpc_qpbenchmark --timeout 60
    python benchmarks/testsets.py free_for_all_dense /path/to/free_for_all_qpbenchmark \\
        --tol 1e-9 --out results/ffa.json

``--tol`` sets ``tol_primal`` and ``tol_dual`` of nppro, with ``tol_rel=0`` (absolute, as the
benchmark measures; default: nppro's defaults). The table
reports the residuals against 1e-6 (mid accuracy) and 1e-9 (high accuracy) either way.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import multiprocessing as mp
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

# module and class of each test set in its repository
TEST_SETS = {
    "maros_meszaros_dense": ("maros_meszaros_dense", "MarosMeszarosDense"),
    "mpc": ("mpc_qpbenchmark", "MpcQpbenchmark"),
    "mpc_dense": ("mpc_qpbenchmark_dense", "MpcQpbenchmarkDense"),
    "free_for_all_dense": ("free_for_all_dense", "FreeForAllDense"),
}
LEVELS = (1e-6, 1e-9)


def _to_nppro(p: Any) -> Any:
    """qpbenchmark problem (P q G h A b lb ub) → :class:`nppro.Problem`."""
    import nppro

    n = p.P.shape[0]
    rows, lo, hi = [], [], []
    if p.G is not None:
        rows.append(np.asarray(p.G))
        lo.append(np.full(p.h.size, -np.inf))
        hi.append(np.asarray(p.h, dtype=float))
    if p.A is not None:
        rows.append(np.asarray(p.A))
        lo.append(np.asarray(p.b, dtype=float))
        hi.append(np.asarray(p.b, dtype=float))
    return nppro.Problem(
        np.asarray(p.P, dtype=float), np.asarray(p.q, dtype=float),
        np.vstack(rows) if rows else None,
        None if p.lb is None else np.asarray(p.lb, dtype=float),
        None if p.ub is None else np.asarray(p.ub, dtype=float),
        np.concatenate(lo) if lo else None, np.concatenate(hi) if hi else None,
    ) if n else None  # fmt: skip


def _child(path: str, kwargs: dict[str, Any], via_qpsolvers: bool, conn: Any) -> None:
    """Solve one problem (twice: the first call compiles) and send the measures back."""
    from qpbenchmark import Problem

    problem = Problem.load(path)
    if via_qpsolvers:
        import qpsolvers

        qpsolvers.solve_problem(problem, "nppro", **kwargs)
        t0 = time.perf_counter()
        sol = qpsolvers.solve_problem(problem, "nppro", **kwargs)
        wall = time.perf_counter() - t0
        out = {"status": sol.extras.get("status", "?"), "iter": int(sol.extras.get("iter", -1)),
               "time": wall, "found": bool(sol.found)}  # fmt: skip
        if sol.found:
            out |= {"primal": float(sol.primal_residual()), "dual": float(sol.dual_residual()),
                    "gap": float(sol.duality_gap())}  # fmt: skip
        conn.send(out)
        return
    import nppro

    options = nppro.Options(**kwargs)
    nppro.Solver(_to_nppro(problem), options).solve()
    t0 = time.perf_counter()
    r = nppro.Solver(_to_nppro(problem), options).solve()  # setup + solve, like the benchmark
    wall = time.perf_counter() - t0
    out = {"status": r.status.name, "iter": r.iterations, "time": wall,
           "found": r.status is nppro.Status.OPTIMAL, "phase1": r.phase1_iterations,
           "restart_iter": r.restart_iterations, "restarts": r.restarts,
           "work": r.iterations + r.phase1_iterations + r.restart_iterations}  # fmt: skip
    if out["found"] or r.status is nppro.Status.SUBOPTIMAL:  # a point to measure
        q = _to_nppro(problem)
        out |= float64_measures(q, r.x, r.lam_x, r.lam_A)
        k = nppro.kkt_residuals(q, r.x, r.lam_x, r.lam_A)
        out |= {"accurate": [k.primal, k.stationarity, k.gap]}
        out |= rounding_floors(q, r.x, r.lam_x, r.lam_A)
    conn.send(out)


def float64_measures(q: Any, x: Any, lam_x: Any, lam_a: Any) -> dict[str, float]:
    """The measures of qpbenchmark, in plain float64 as it computes them for every solver.

    ``nppro.kkt_residuals`` evaluates the same quantities accurately. A comparison with the
    published results of other solvers needs these, rounding errors included.
    """
    x, lam_x = np.asarray(x, dtype=float), np.asarray(lam_x, dtype=float)
    lam_a = np.asarray(lam_a, dtype=float) if q.m else np.zeros(0)
    A = np.asarray(q.A, dtype=float).reshape(q.m, q.n)
    hx = np.asarray(q.H, dtype=float) @ x if q.H is not None else np.zeros(q.n)
    f, y = np.asarray(q.f, dtype=float), A @ x
    gap, primal = float(x @ hx) + float(f @ x), 0.0
    for v, lam, lo, hi in ((x, lam_x, q.lb, q.ub), (y, lam_a, q.lbA, q.ubA)):
        primal = max(primal, float(np.max(np.maximum(lo - v, v - hi), initial=0.0)))
        low, up = np.isfinite(lo), np.isfinite(hi)
        gap += float(lo[low] @ np.minimum(lam, 0.0)[low]) + float(hi[up] @ np.maximum(lam, 0.0)[up])
    dual = float(np.max(np.abs(hx + f + lam_x + A.T @ lam_a), initial=0.0))
    return {"primal": primal, "dual": dual, "gap": abs(gap)}


def rounding_floors(q: Any, x: Any, lam_x: Any, lam_a: Any) -> dict[str, float]:
    """Bounds of the rounding error of the three measures, in float64 (``γ_k·Σ|terms|``).

    A measure within its floor of a level cannot be told from the level: whether the problem
    counts as solved there depends on the platform (``benchmarks/report.py``).
    """
    n, m = q.n, q.m
    eps = float(np.finfo(np.float64).eps)
    k = n + m + 2  # the most terms in one sum
    gamma = k * eps / (1.0 - k * eps)
    ax = np.abs(x)
    absA = np.abs(np.asarray(q.A, dtype=float))
    absH = np.abs(np.asarray(q.H, dtype=float)) if q.H is not None else np.zeros((n, n))
    absf = np.abs(np.asarray(q.f, dtype=float))
    la = np.abs(lam_a) if m else np.zeros(0)

    def bound_terms(mult: Any, lo: Any, hi: Any) -> float:
        lo_ = np.where(np.isfinite(lo), np.abs(lo), 0.0)
        hi_ = np.where(np.isfinite(hi), np.abs(hi), 0.0)
        return float(np.abs(mult) @ np.maximum(lo_, hi_))

    rows = absA @ ax if m else np.zeros(0)
    stat = absH @ ax + absf + np.abs(lam_x) + (absA.T @ la if m else 0.0)
    gap = float(ax @ (absH @ ax) + absf @ ax) + bound_terms(lam_x, q.lb, q.ub)
    if m:
        gap += bound_terms(lam_a, q.lbA, q.ubA)
    return {
        "primal_floor": gamma * float(rows.max(initial=0.0)),
        "dual_floor": gamma * float(stat.max(initial=0.0)),
        "gap_floor": gamma * gap,
    }


def _iters(r: dict[str, Any]) -> str:
    """``iterations`` of the last attempt, ``+N`` discarded by a restart (Phase I left out)."""
    it = str(r.get("iter", "-"))
    return it + (f"+{r['restart_iter']}" if r.get("restarts") else "")


def run_one(
    path: str, kwargs: dict[str, Any], timeout: float, via_qpsolvers: bool
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(path, kwargs, via_qpsolvers, child))
    proc.start()
    # compile + one solve: allow twice the limit plus the compile time of a fresh process
    proc.join(2 * timeout + 30)
    if proc.is_alive():
        proc.kill()
        proc.join()
        return {"status": "TIMEOUT", "found": False}
    if not parent.poll():
        return {"status": f"CRASH({proc.exitcode})", "found": False}
    res = parent.recv()
    if res["time"] > timeout:
        res["status"] = "TIMEOUT"
        res["found"] = False
    return res


def solved_at(r: dict[str, Any], tol: float) -> bool:
    return bool(r.get("found")) and max(r["primal"], r["dual"], r["gap"]) < tol


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("test_set", choices=sorted(TEST_SETS))
    ap.add_argument("repo", type=Path, help="directory of the test-set repository")
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds per solve")
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/nppro_testsets"))
    ap.add_argument("--qpsolvers", action="store_true", help="solve through qpsolvers")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                    help="further nppro options, e.g. --set refactor_every=100")  # fmt: skip
    ap.add_argument("--min-solved", type=int, default=None,
                    help="exit with an error if fewer problems are solved at 1e-6")  # fmt: skip
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo.resolve()))
    module, cls = TEST_SETS[args.test_set]
    test_set = getattr(importlib.import_module(module), cls)()
    kwargs: dict[str, Any] = (
        {} if args.tol is None else {"tol_primal": args.tol, "tol_dual": args.tol, "tol_rel": 0.0}
    )
    for item in args.set:
        name, _, value = item.partition("=")
        kwargs[name] = ast.literal_eval(value)
    cache = args.cache / args.test_set
    cache.mkdir(parents=True, exist_ok=True)

    import nppro

    nppro.compile()  # into the cache on disk: the first problem must not pay for it

    rows = []
    for problem in test_set:
        if args.only and problem.name not in args.only:
            continue
        path = cache / f"{problem.name}.npz"
        if not path.exists():
            problem.save(str(path))
        n = problem.P.shape[0]
        m = sum(0 if M is None else M.shape[0] for M in (problem.G, problem.A))
        r = run_one(str(path), kwargs, args.timeout, args.qpsolvers)
        r |= {"name": problem.name, "n": n, "m": m}
        rows.append(r)
        marks = "".join("+" if solved_at(r, t) else "-" for t in LEVELS)
        res = f"p {r['primal']:.1e} d {r['dual']:.1e} gap {r['gap']:.1e}" if r.get("found") else ""
        t = f"{r['time'] * 1e3:10.2f} ms" if "time" in r else " " * 13
        print(
            f"{problem.name:<12} n={n:<5} m={m:<5} {r['status']:<16} it={_iters(r):<12}"
            f"{t}  [{marks}]  {res}",
            flush=True,
        )
    total = len(rows)
    print(f"\n{args.test_set}: {total} problems, options {kwargs or 'default'}")
    for tol in LEVELS:
        ok = [r for r in rows if solved_at(r, tol)]
        times = [r["time"] for r in ok]
        gm = float(np.exp(np.mean(np.log(np.maximum(times, 1e-6))))) if times else float("nan")
        print(
            f"  solved at {tol:.0e}: {len(ok)}/{total} ({100 * len(ok) / max(total, 1):.0f} %),"
            f" geometric mean time of the solved {gm * 1e3:.2f} ms"
        )
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    print(f"  statuses: {statuses}")
    solved = sum(solved_at(r, 1e-6) for r in rows)
    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "test_set": args.test_set,
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                    "machine": platform.processor() or platform.machine(),
                    "options": kwargs,
                    "timeout": args.timeout,
                    "rows": rows,
                },
                indent=1,
            )
        )
    if args.min_solved is not None and solved < args.min_solved:
        raise SystemExit(f"{solved} problems solved at 1e-6, expected at least {args.min_solved}")


if __name__ == "__main__":
    main()
