"""Choose the proximal weight of the semidefinite loop from data (ROADMAP §6.6, M5).

Usage::

    python benchmarks/prox_rho.py                  # 1500 float64 and 600 float32 problems
    python benchmarks/prox_rho.py --cases 200      # smaller
    python benchmarks/prox_rho.py --out results/prox_rho.json

For each weight, random semidefinite QPs (rank 0 … n−1, n ≤ 60, m ≤ 60, degenerate and
equality-constrained variants) with a planted optimal value are solved. A case counts as a
failure if the status is not ``OPTIMAL``, the KKT residual is above ``1e-6`` (``1e-2`` in
float32) relative to ``max(1, ‖f‖∞)``, or the objective misses the planted value.
Reported: failures by kind, mean and maximum number of proximal passes, mean engine iterations.
"""

from __future__ import annotations

import argparse
import collections
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from nppro import Options, Solver, Status, kkt_residuals
from nppro.testing import random_psd_qp

GRID = {
    np.float64: [1e-8, 1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2],
    np.float32: [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1],
}


def run(dtype: type, rho: float, cases: int) -> dict[str, object]:
    rng = np.random.default_rng(0)
    tol = 1e-6 if dtype is np.float64 else 1e-2
    failures: collections.Counter[str] = collections.Counter()
    passes: list[int] = []
    iters: list[int] = []
    for c in range(cases):
        n, m = int(rng.integers(2, 60)), int(rng.integers(0, 60))
        problem, planted = random_psd_qp(
            n,
            m,
            rank=int(rng.integers(0, n)),
            seed=c,
            active_fraction=float(rng.uniform(0.05, 0.9)),
            degenerate_fraction=float(rng.choice([0.0, 0.3])),
            equality_fraction=float(rng.choice([0.0, 0.2])),
            dtype=dtype,
        )
        r = Solver(problem, Options(prox_rho=rho)).solve()
        if r.status is not Status.OPTIMAL:
            failures[r.status.name] += 1
            continue
        scale = max(1.0, float(np.max(np.abs(problem.f))))
        k = kkt_residuals(problem, r.x, r.lam_x, r.lam_A)
        if k.max > tol * scale or abs(r.objective - planted.objective) > tol * (
            1.0 + abs(planted.objective)
        ):
            failures["WRONG"] += 1
        passes.append(r.outer_iterations)
        iters.append(r.iterations)
    return {
        "dtype": dtype.__name__,
        "prox_rho": rho,
        "cases": cases,
        "failures": dict(failures),
        "passes_mean": round(float(np.mean(passes)), 3) if passes else None,
        "passes_max": max(passes, default=0),
        "iterations_mean": round(float(np.mean(iters)), 2) if iters else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", type=int, default=1500, help="float64 cases (float32: 40%%)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rows = []
    for dtype, grid in GRID.items():
        cases = args.cases if dtype is np.float64 else max(1, round(0.4 * args.cases))
        for rho in grid:
            row = run(dtype, rho, cases)
            rows.append(row)
            print(row)
    out = (
        args.out or Path(__file__).parent / "results" / f"prox_rho_{datetime.now(UTC):%Y%m%d}.json"
    )
    out.write_text(json.dumps({"results": rows}, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
