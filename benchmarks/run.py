"""Benchmark nppro against quadprog, HiGHS and OSQP on box and affine QPs.

Usage::

    python benchmarks/run.py                       # default sizes, writes JSON
    python benchmarks/run.py --quick               # small sizes
    python benchmarks/run.py --out results/my.json

Every solver is warmed up once (nppro compiles on first use), then timed over
several repetitions (median reported). The accuracy columns are comparable
across solvers: relative objective gap to the best objective found, and the
largest constraint violation. Until the Phase I of milestone M4, nppro needs
a feasible start, so the affine problems are built with ``x0 = 0`` feasible.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import qpsolvers

import nppro
from nppro.testing import random_qp

Array = np.ndarray


@dataclass
class QP:
    """``min ½xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA`` with a feasible start ``x0``."""

    name: str
    H: Array
    f: Array
    lb: Array
    ub: Array
    A: Array | None = None
    lbA: Array | None = None
    ubA: Array | None = None

    @property
    def n(self) -> int:
        return len(self.f)

    def objective(self, x: Array) -> float:
        return float(0.5 * x @ self.H @ x + self.f @ x)

    def violation(self, x: Array) -> float:
        v = max(np.max(self.lb - x), np.max(x - self.ub), 0.0)
        if self.A is not None:
            y = self.A @ x
            v = max(v, np.max(self.lbA - y), np.max(y - self.ubA))
        return float(v)


Solve = Callable[[QP], Array | None]


# ----------------------------------------------------------------------------- problem families
def planted_box_qp(n: int, active: float, seed: int) -> QP:
    problem, _ = random_qp(n, 0, seed=seed, cond=1e3, active_fraction=active)
    # writable C-contiguous copies: quadprog rejects the read-only arrays of `Problem`
    h, f, lb, ub = (
        np.array(v, dtype=np.float64) for v in (problem.H, problem.f, problem.lb, problem.ub)
    )
    return QP(f"random box n={n} active={active}", h, f, lb, ub)


def mpc_qp(horizon: int, nx: int, nu: int, seed: int, state_bounds: bool) -> QP:
    """Condensed MPC for ``x⁺ = Ax + Bu``: input bounds, optionally state bounds.

    The cost tracks a reference outside the state bounds, so the bounds bind.
    State bounds are 1.5 times the free response, which keeps ``u = 0`` feasible.
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((nx, nx))
    a *= 0.95 / max(abs(np.linalg.eigvals(a)))  # stable open loop
    b = rng.standard_normal((nx, nu))
    s_x = np.zeros((horizon * nx, nx))
    s_u = np.zeros((horizon * nx, horizon * nu))
    power = np.eye(nx)
    for i in range(horizon):
        power = a @ power
        s_x[i * nx : (i + 1) * nx] = power
        for j in range(i + 1):
            s_u[i * nx : (i + 1) * nx, j * nu : (j + 1) * nu] = np.linalg.matrix_power(a, i - j) @ b
    x0 = 5.0 * rng.standard_normal(nx)
    free = s_x @ x0  # predicted states for u = 0
    n = horizon * nu
    qbar = np.eye(horizon * nx)
    h = s_u.T @ qbar @ s_u + 0.1 * np.eye(n)
    ref = np.zeros(horizon * nx)
    name = f"mpc N={horizon} nx={nx} nu={nu} (n={n})"
    if not state_bounds:
        f = s_u.T @ qbar @ (free - ref)
        return QP(name, 0.5 * (h + h.T), f, np.full(n, -1.0), np.full(n, 1.0))
    xmax = 1.5 * np.maximum(np.abs(free), 1.0)
    ref = 3.0 * xmax * np.sign(rng.standard_normal(horizon * nx))  # unreachable: bounds bind
    f = s_u.T @ qbar @ (free - ref)
    return QP(
        name + f" + {horizon * nx} state rows", 0.5 * (h + h.T), f, np.full(n, -1.0),
        np.full(n, 1.0), s_u, -xmax - free, xmax - free,
    )  # fmt: skip


# ----------------------------------------------------------------------------- solvers
def nppro_solve(p: QP) -> Array | None:
    r = nppro.solve_qp(p.H, p.f, p.A, p.lb, p.ub, p.lbA, p.ubA, x0=np.zeros(p.n))
    return r.x if r.status is nppro.Status.OPTIMAL else None


def via_qpsolvers(name: str, **kwargs: Any) -> Solve:
    def solve(p: QP) -> Array | None:
        g = h = None
        if p.A is not None:  # qpsolvers takes one-sided rows G x <= h
            g, h = np.vstack([p.A, -p.A]), np.concatenate([p.ubA, -p.lbA])
        x = qpsolvers.solve_qp(p.H, p.f, g, h, lb=p.lb, ub=p.ub, solver=name, **kwargs)
        return None if x is None else np.asarray(x)

    return solve


SOLVERS: dict[str, Solve] = {
    "nppro": nppro_solve,
    "quadprog": via_qpsolvers("quadprog"),
    "highs": via_qpsolvers("highs"),
    "osqp": via_qpsolvers("osqp", eps_abs=1e-9, eps_rel=1e-9, max_iter=200_000),
}


# ----------------------------------------------------------------------------- driver
def time_it(fn: Solve, p: QP, repeats: int) -> tuple[float, Array | None]:
    x = fn(p)  # warm-up (and the answer)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(p)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), x


def run(problems: list[QP], repeats: int) -> list[dict[str, Any]]:
    rows = []
    for p in problems:
        answers = {name: time_it(fn, p, repeats) for name, fn in SOLVERS.items()}
        best = min(p.objective(x) for _, x in answers.values() if x is not None)
        for name, (seconds, x) in answers.items():
            row: dict[str, Any] = {"problem": p.name, "solver": name, "n": p.n,
                                   "time_s": seconds, "solved": x is not None}  # fmt: skip
            if x is not None:
                row["rel_obj_gap"] = (p.objective(x) - best) / max(1.0, abs(best))
                row["max_violation"] = p.violation(x)
            rows.append(row)
    return rows


def print_table(rows: list[dict[str, Any]]) -> None:
    solvers = list(SOLVERS)
    print(
        f"{'problem':52s}"
        + "".join(f"{s:>12s}" for s in solvers)
        + "   (median ms; gap>1e-6 or violation>1e-6 marked *)"
    )
    for name in dict.fromkeys(r["problem"] for r in rows):
        line = f"{name:52s}"
        for s in solvers:
            r = next(r for r in rows if r["problem"] == name and r["solver"] == s)
            bad = (
                not r["solved"]
                or r.get("rel_obj_gap", 0.0) > 1e-6
                or r.get("max_violation", 0.0) > 1e-6
            )
            line += f"{r['time_s'] * 1e3:11.2f}{'*' if bad else ' '}"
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
    problems += [mpc_qp(hz, 4, 2, hz, state_bounds=False) for hz in horizons]
    problems += [mpc_qp(hz, 4, 2, hz, state_bounds=True) for hz in horizons]

    rows = run(problems, repeats)
    print_table(rows)

    out = args.out or Path(__file__).parent / "results" / f"qp_{datetime.now(UTC):%Y%m%d}.json"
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
