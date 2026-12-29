"""What block changes of the working set are worth: the prediction switched on and off.

Random strictly convex QPs with dense rows ``|Ax| ≤ 1`` and bounds, cold start. ``on`` predicts
the working set (``Options.predict``, ``core/predict.py``), ``off`` runs the active-set
iterations alone: they change many bounds per Newton solve, but about one row. Other solvers
(through qpsolvers, if installed) see the same problems. Median over the problems of a size, and
the best of three runs of each.

Usage::

    python benchmarks/block_changes.py [--solvers daqp piqp quadprog]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from nppro import Options, Problem, Solver

SIZES = ((50, 100), (100, 100), (200, 10), (200, 300), (200, 1000), (400, 400))  # (n, m)


def problem(n: int, m: int, seed: int) -> Problem:
    """Hessian with condition 100, linear term that makes many constraints active."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    h = (q * np.geomspace(1.0, 100.0, n)) @ q.T
    return Problem(
        h, 20.0 * rng.normal(size=n), rng.normal(size=(m, n)), -2.0, 2.0, -np.ones(m), np.ones(m)
    )


def best_ms(run: Callable[[], object], repeats: int = 3) -> float:
    """Shortest wall time of ``run`` in milliseconds."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    return 1e3 * min(times)


def _other(solver: str, p: Any, q: Any, g: Any, h: Any, lb: Any, ub: Any) -> object:
    import qpsolvers

    return qpsolvers.solve_qp(p, q, g, h, lb=lb, ub=ub, solver=solver)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--solvers", nargs="*", default=["daqp", "piqp", "quadprog"])
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    others = args.solvers
    if others:
        import qpsolvers

        others = [s for s in others if s in qpsolvers.available_solvers]
    Solver(problem(5, 5, 0)).solve()  # loads the solver
    print(f"{'n':>4} {'m':>5} {'active':>6} | {'solves on':>9} {'off':>5} | {'ms on':>8} {'off':>8}"
          + "".join(f" {s:>9}" for s in others))  # fmt: skip
    for n, m in SIZES:
        rows = []
        for seed in range(args.seeds):
            p = problem(n, m, seed)
            on, off = Solver(p).solve().copy(), Solver(p, Options(predict=False)).solve().copy()
            assert abs(on.objective - off.objective) <= 1e-7 * (1.0 + abs(off.objective))
            assert on.working_set is not None
            row = [
                np.count_nonzero(on.working_set),
                on.iterations + on.events["prediction_solves"],
                off.iterations,
                best_ms(lambda p=p: Solver(p).solve()),  # type: ignore[misc]
                best_ms(lambda p=p: Solver(p, Options(predict=False)).solve()),  # type: ignore[misc]
            ]
            g, h = np.vstack([p.A, -p.A]), np.r_[p.ubA, -p.lbA]
            qp = tuple(np.array(a) for a in (p.H, p.f, g, h, p.lb, p.ub))  # writable (daqp)
            row += [best_ms(lambda s=s, qp=qp: _other(s, *qp)) for s in others]  # type: ignore[misc]
            rows.append(row)
        r = np.median(np.array(rows, dtype=float), axis=0)
        print(f"{n:4d} {m:5d} {r[0]:6.0f} | {r[1]:9.0f} {r[2]:5.0f} | {r[3]:8.2f} {r[4]:8.2f}"
              + "".join(f" {v:9.2f}" for v in r[5:]), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
