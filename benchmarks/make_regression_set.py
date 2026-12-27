"""Build the regression set of real problems in ``tests/data/benchmarks/`` (docs/history.md M7).

Takes the small problems of the qpbenchmark test sets (the failing and borderline ones, and a
few that pass as a control), converts them to the form of :class:`nppro.Problem` and stores
each as an npz together with a reference optimal value. The reference comes from Clarabel
(interior point) at tight tolerances and is checked against a second solver where one can
solve the problem.

Usage::

    python benchmarks/make_regression_set.py --maros /path/to/maros_meszaros_qpbenchmark \\
        --mpc /path/to/mpc_qpbenchmark --ffa /path/to/free_for_all_qpbenchmark
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import qpsolvers

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "benchmarks"

# Maros-Meszaros: every problem of the dense subset with n <= 150, and the PRIMALC problems
MAROS_MAX_N = 150
MAROS_EXTRA = {"PRIMALC1", "PRIMALC2"}
MPC = {"LIPMWALK0", "LIPMWALK3", "WHLIPBAL0"}
FFA = {"GNAR0", "DOCSLS", "ICULS0"}


def to_nppro(p: Any) -> dict[str, np.ndarray]:
    """``qpsolvers`` form (P q G h A b lb ub) to nppro form (H f A lb ub lbA ubA), dense."""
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
    A = np.vstack(rows) if rows else np.zeros((0, n))
    return {
        "H": np.asarray(p.P, dtype=float),
        "f": np.asarray(p.q, dtype=float),
        "A": A,
        "lb": np.full(n, -np.inf) if p.lb is None else np.asarray(p.lb, dtype=float),
        "ub": np.full(n, np.inf) if p.ub is None else np.asarray(p.ub, dtype=float),
        "lbA": np.concatenate(lo) if lo else np.zeros(0),
        "ubA": np.concatenate(hi) if hi else np.zeros(0),
    }


def reference(p: Any) -> tuple[float, dict[str, float]]:
    """Optimal value from Clarabel (else the first that succeeds), with the values of all."""
    values: dict[str, float] = {}
    tight = {
        "clarabel": {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10},
        "highs": {},
        "daqp": {},
    }
    for solver, kwargs in tight.items():
        try:
            sol = qpsolvers.solve_problem(p, solver, **kwargs)
        except Exception:
            continue
        if (
            sol.found
            and sol.x is not None
            and np.all(np.isfinite(sol.x))
            and max(sol.primal_residual(), sol.dual_residual(), sol.duality_gap()) < 1e-5
        ):
            values[solver] = float(0.5 * sol.x @ (p.P @ sol.x) + p.q @ sol.x)
    if not values:
        raise RuntimeError(f"{p.name}: no reference value")
    return values.get("clarabel", next(iter(values.values()))), values


def problems(args: argparse.Namespace) -> list[Any]:
    out = []
    for repo, module, cls, keep in (
        (args.maros, "maros_meszaros_dense", "MarosMeszarosDense", None),
        (args.mpc, "mpc_qpbenchmark", "MpcQpbenchmark", MPC),
        (args.ffa, "free_for_all_dense", "FreeForAllDense", FFA),
    ):
        sys.path.insert(0, str(repo.resolve()))
        test_set = getattr(importlib.import_module(module), cls)()
        for p in test_set:
            if keep is None:
                if p.P.shape[0] <= MAROS_MAX_N or p.name in MAROS_EXTRA:
                    out.append(p)
            elif p.name in keep:
                out.append(p.to_dense() if hasattr(p, "to_dense") else p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--maros", type=Path, required=True)
    ap.add_argument("--mpc", type=Path, required=True)
    ap.add_argument("--ffa", type=Path, required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    for p in sorted(problems(args), key=lambda q: q.name):
        data = to_nppro(p)
        obj, values = reference(p)
        np.savez_compressed(OUT / f"{p.name}.npz", **data, objective=np.array(obj))
        index[p.name] = {"n": int(data["H"].shape[0]), "m": int(data["A"].shape[0]),
                         "obj": obj, "references": values}  # fmt: skip
        spread = max(abs(v - obj) for v in values.values()) / max(1.0, abs(obj))
        print(f"{p.name:<10} n={data['H'].shape[0]:<4} m={data['A'].shape[0]:<4} obj={obj:.10g} "
              f"({', '.join(values)}; spread {spread:.1e})")  # fmt: skip
    (OUT / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
