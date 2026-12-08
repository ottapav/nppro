# ruff: noqa: D103  (experiment script)
"""Solve a cached test set with one variant of the solver and write the measures as JSON.

    PYTHONPATH=VARIANT/src python experiments/face_refinement/run_variant.py SET OUT.json

``SET`` is a directory of ``.npz`` problems cached by ``benchmarks/testsets.py``.
Each problem is solved twice (the second solve is timed, setup included), at
``tol_primal = tol_dual = 1e-6`` absolute, and judged like the benchmark
(``kkt_residuals``). Face-solve statistics are read from ``Workspace.prof`` when the
variant records them.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import nppro
import testsets
from nppro._core.workspace import N_PARTS


def load(path: Path) -> nppro.Problem:
    d = np.load(path, allow_pickle=True)
    p = SimpleNamespace(
        **{k: (None if d[k].shape == () and d[k].dtype == object else d[k]) for k in d.files}
    )
    return testsets._to_nppro(p)


def main() -> None:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    names = sys.argv[3:]
    opts = nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0, time_limit=120.0)
    nppro.solve_qp(np.eye(2), np.ones(2))  # compile
    rows = []
    for path in sorted(folder.glob("*.npz")):
        if names and path.stem not in names:
            continue
        prob = load(path)
        nppro.Solver(prob, opts).solve()
        t0 = time.perf_counter()
        solver = nppro.Solver(prob, opts)
        r = solver.solve()
        wall = time.perf_counter() - t0
        row = {"name": path.stem, "n": prob.n, "m": prob.m, "status": r.status.name,
               "iter": r.iterations, "time": wall}  # fmt: skip
        if r.status is nppro.Status.OPTIMAL:
            k = nppro.kkt_residuals(prob, r.x, r.lam_x, r.lam_A)
            row |= {"primal": k.primal, "dual": k.stationarity, "gap": k.gap}
        prof = solver._w.prof
        if prof.shape[0] > 2 * N_PARTS:
            s = prof[2 * N_PARTS :]
            row["stats"] = {"solves": s[0], "mean_log_omega_before": s[1] / max(s[0], 1),
                            "max_omega_before": s[2], "mean_log_omega_after": s[3] / max(s[0], 1),
                            "max_omega_after": s[4], "max_rel_correction": s[6],
                            "mean_log_rel_correction": s[7] / max(s[0], 1)}  # fmt: skip
        rows.append(row)
        print(f"{path.stem:<12} {r.status.name:<16} it={r.iterations:<6} {wall * 1e3:9.2f} ms",
              row.get("stats", ""), flush=True)  # fmt: skip
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
