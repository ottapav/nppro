"""Benchmark nppro against quadprog, HiGHS and OSQP on box-constrained QPs.

Usage::

    python benchmarks/run.py                       # default sizes, writes JSON
    python benchmarks/run.py --quick               # small sizes
    python benchmarks/run.py --out results/my.json

Every solver is warmed up once (nppro compiles on first use), then timed over
several repetitions (median reported). The accuracy columns are comparable
across solvers: relative objective gap to the best objective found, and the
largest bound violation.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import qpsolvers

import nppro
from nppro.testing import random_qp

Solve = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray | None]


# ----------------------------------------------------------------------------- problem families
def planted_box_qp(n: int, active: float, seed: int) -> dict[str, Any]:
    problem, _ = random_qp(n, 0, seed=seed, cond=1e3, active_fraction=active)
    assert problem.H is not None
    # writable C-contiguous copies: quadprog rejects the read-only arrays of `Problem`
    h, f, lb, ub = (
        np.array(v, dtype=np.float64) for v in (problem.H, problem.f, problem.lb, problem.ub)
    )
    return {"name": f"random n={n} active={active}", "H": h, "f": f, "lb": lb, "ub": ub}


def mpc_box_qp(horizon: int, nx: int, nu: int, seed: int) -> dict[str, Any]:
    """Condensed MPC with input bounds: ``min Σ xᵀQx + uᵀRu`` for ``x⁺ = Ax + Bu``."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((nx, nx))
    a *= 0.95 / max(abs(np.linalg.eigvals(a)))  # stable open loop
    b = rng.standard_normal((nx, nu))
    q, r = np.eye(nx), 0.1 * np.eye(nu)
    s_x = np.zeros((horizon * nx, nx))
    s_u = np.zeros((horizon * nx, horizon * nu))
    power = np.eye(nx)
    for i in range(horizon):
        power = a @ power
        s_x[i * nx : (i + 1) * nx] = power
        for j in range(i + 1):
            s_u[i * nx : (i + 1) * nx, j * nu : (j + 1) * nu] = np.linalg.matrix_power(a, i - j) @ b
    qbar = np.kron(np.eye(horizon), q)
    rbar = np.kron(np.eye(horizon), r)
    h = s_u.T @ qbar @ s_u + rbar
    x0 = 5.0 * rng.standard_normal(nx)
    f = s_u.T @ qbar @ s_x @ x0
    n = horizon * nu
    return {"name": f"mpc N={horizon} nx={nx} nu={nu} (n={n})", "H": 0.5 * (h + h.T), "f": f,
            "lb": np.full(n, -1.0), "ub": np.full(n, 1.0)}  # fmt: skip


# ----------------------------------------------------------------------------- solvers
def nppro_solve(h: np.ndarray, f: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray | None:
    r = nppro.solve_qp(h, f, lb=lb, ub=ub)
    return r.x if r.status is nppro.Status.OPTIMAL else None


def via_qpsolvers(name: str, **kwargs: Any) -> Solve:
    def solve(h: np.ndarray, f: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray | None:
        x = qpsolvers.solve_qp(h, f, lb=lb, ub=ub, solver=name, **kwargs)
        return None if x is None else np.asarray(x)

    return solve


SOLVERS: dict[str, Solve] = {
    "nppro": nppro_solve,
    "quadprog": via_qpsolvers("quadprog"),
    "highs": via_qpsolvers("highs"),
    "osqp": via_qpsolvers("osqp", eps_abs=1e-9, eps_rel=1e-9, max_iter=200_000),
}


# ----------------------------------------------------------------------------- driver
def objective(p: dict[str, Any], x: np.ndarray) -> float:
    return float(0.5 * x @ p["H"] @ x + p["f"] @ x)


def violation(p: dict[str, Any], x: np.ndarray) -> float:
    return float(max(np.max(p["lb"] - x), np.max(x - p["ub"]), 0.0))


def time_it(fn: Solve, p: dict[str, Any], repeats: int) -> tuple[float, np.ndarray | None]:
    x = fn(p["H"], p["f"], p["lb"], p["ub"])  # warm-up (and the answer)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(p["H"], p["f"], p["lb"], p["ub"])
        times.append(time.perf_counter() - t0)
    return statistics.median(times), x


def run(problems: list[dict[str, Any]], repeats: int) -> list[dict[str, Any]]:
    rows = []
    for p in problems:
        answers: dict[str, tuple[float, np.ndarray | None]] = {
            name: time_it(fn, p, repeats) for name, fn in SOLVERS.items()
        }
        best = min(objective(p, x) for _, x in answers.values() if x is not None)
        for name, (seconds, x) in answers.items():
            row: dict[str, Any] = {"problem": p["name"], "solver": name, "n": len(p["f"]),
                                   "time_s": seconds, "solved": x is not None}  # fmt: skip
            if x is not None:
                row["rel_obj_gap"] = (objective(p, x) - best) / max(1.0, abs(best))
                row["max_violation"] = violation(p, x)
            rows.append(row)
    return rows


def print_table(rows: list[dict[str, Any]]) -> None:
    solvers = list(SOLVERS)
    print(
        f"{'problem':44s}"
        + "".join(f"{s:>12s}" for s in solvers)
        + "   (median ms; gap>1e-6 marked *)"
    )
    for name in dict.fromkeys(r["problem"] for r in rows):
        line = f"{name:44s}"
        for s in solvers:
            r = next(r for r in rows if r["problem"] == name and r["solver"] == s)
            mark = "*" if (not r["solved"] or r.get("rel_obj_gap", 0.0) > 1e-6) else " "
            line += f"{r['time_s'] * 1e3:11.2f}{mark}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--quick", action="store_true", help="small sizes, few repetitions")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="JSON output path")
    args = parser.parse_args()

    sizes = [20, 50, 100] if args.quick else [50, 100, 200, 500]
    horizons = [10] if args.quick else [10, 25, 50, 100]
    repeats = args.repeats or (3 if args.quick else 7)
    problems = [planted_box_qp(n, a, seed=n) for n in sizes for a in (0.3, 0.7)]
    problems += [mpc_box_qp(hz, nx=4, nu=2, seed=hz) for hz in horizons]

    rows = run(problems, repeats)
    print_table(rows)

    out = args.out or Path(__file__).parent / "results" / f"box_qp_{datetime.now(UTC):%Y%m%d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "nppro": nppro.__version__,
        "repeats": repeats,
        "solvers": list(SOLVERS),
    }
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=2) + "\n")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
