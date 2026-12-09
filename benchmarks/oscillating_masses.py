"""Closed-loop MPC benchmark: oscillating masses (Wang & Boyd 2010), as in the NPPro paper.

Six unit masses in a row, joined by unit springs, the outer two also to the walls. Three
actuators exert a tension between masses 1–2, 3–4 and 5–6 (``|u| ≤ 0.5``); a uniform
disturbance in ``[−0.5, 0.5]`` acts on every displacement. The displacements are kept in
``[−4, 4]`` as soft constraints: for horizon ``N`` the condensed QP has ``9N`` variables
(``3N`` inputs, ``6N`` slacks ``s``) and ``6N`` rows ``−4 ≤ p_k + s_k ≤ 4``, with a
quadratic penalty on ``s`` — the sizes of Table 1 of the paper.

The controller runs in receding horizon for ``--steps`` sampling periods (``Ts = 0.5 s``)
from a random initial state, for each horizon and each state weight ``Q = q·I`` (``q = 1``
and an ill-conditioned ``q = 1e3``). Every solver sees the same sequence of states (the
plant is driven by NPPro's input; the others solve the same QPs). Reported per horizon:
maximum and mean iterations (where the solver reports them) and solve time, and the largest
relative objective difference to NPPro (a check that all solve the same problems).

NPPro runs warm (one ``Solver``, ``update`` of ``f`` and the row bounds per step, the
embedded use) and cold (a new problem every step, through qpsolvers like the others).
Times of the qpsolvers rows include its data conversion; OSQP, Clarabel and HiGHS get CSC
matrices built outside the timing.

Usage::

    python benchmarks/oscillating_masses.py                  # horizons 5..50, 1000 steps
    python benchmarks/oscillating_masses.py --quick          # horizons 5, 20; 100 steps
    python benchmarks/oscillating_masses.py --out results/oscillating_masses.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import qpsolvers
import scipy.sparse as sp
from scipy.linalg import expm

import nppro

TS = 0.5
U_MAX = 0.5
P_MAX = 4.0
W_MAX = 0.5
SLACK_WEIGHT = 100.0
PAIRS = ((0, 1), (2, 3), (4, 5))
OTHERS = ("daqp", "quadprog", "osqp", "clarabel", "highs")
SPARSE = ("osqp", "clarabel", "highs")  # given CSC matrices, built outside the timing


def plant() -> tuple[np.ndarray, np.ndarray]:
    """Discrete model ``x⁺ = Ad x + Bd u`` with ``x = [p; v]`` (displacements, velocities)."""
    k = 2.0 * np.eye(6) - np.eye(6, k=1) - np.eye(6, k=-1)
    f = np.zeros((6, 3))
    for j, (a, b) in enumerate(PAIRS):
        f[a, j], f[b, j] = 1.0, -1.0
    ac = np.block([[np.zeros((6, 6)), np.eye(6)], [-k, np.zeros((6, 6))]])
    bc = np.vstack([np.zeros((6, 3)), f])
    big = expm(np.block([[ac, bc], [np.zeros((3, 15))]]) * TS)
    return big[:12, :12], big[:12, 12:]


class Condensed:
    """The condensed QP of horizon ``N``: ``z = [u; s]``, data affine in the state ``x0``."""

    def __init__(self, n_hor: int, q: float) -> None:
        ad, bd = plant()
        nu, ns = 3 * n_hor, 6 * n_hor
        # x_k = Φ_k x0 + Γ_k u, k = 1..N
        phi = np.zeros((12 * n_hor, 12))
        gam = np.zeros((12 * n_hor, nu))
        ak = np.eye(12)
        for k in range(n_hor):
            ak = ad @ ak
            phi[12 * k : 12 * k + 12] = ak
            for j in range(k + 1):
                gam[12 * k : 12 * k + 12, 3 * j : 3 * j + 3] = (
                    np.linalg.matrix_power(ad, k - j) @ bd
                )
        sel = np.zeros((6 * n_hor, 12 * n_hor))  # displacements of every predicted state
        for k in range(n_hor):
            sel[6 * k : 6 * k + 6, 12 * k : 12 * k + 6] = np.eye(6)
        self.phi, self.gam = phi, gam
        self.cp, self.gp = sel @ phi, sel @ gam
        h = np.zeros((nu + ns, nu + ns))
        h[:nu, :nu] = 2.0 * (q * gam.T @ gam + np.eye(nu))
        h[nu:, nu:] = 2.0 * SLACK_WEIGHT * np.eye(ns)
        self.H = (h + h.T) / 2
        self.A = np.hstack([self.gp, np.eye(ns)])
        self.lb = np.r_[-U_MAX * np.ones(nu), -np.inf * np.ones(ns)]
        self.ub = np.r_[U_MAX * np.ones(nu), np.inf * np.ones(ns)]
        self.q, self.nu = q, nu

    def data(self, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linear term and row bounds for the state ``x0``."""
        f = np.r_[2.0 * self.q * self.gam.T @ (self.phi @ x0), np.zeros(self.A.shape[0])]
        p = self.cp @ x0
        return f, -P_MAX - p, P_MAX - p


def objective(H: np.ndarray, f: np.ndarray, z: np.ndarray) -> float:
    return float(0.5 * z @ H @ z + f @ z)


def _iterations(sol: qpsolvers.Solution, solver: str) -> float:
    ex = sol.extras or {}
    for key in ("iter", "iterations", "num_iter"):
        if key in ex:
            return float(np.ravel(ex[key])[0])  # quadprog: [iterations, deletions]
    info = ex.get("info")
    if info is not None:
        for key in ("iter", "iterations"):
            if hasattr(info, key):
                return float(getattr(info, key))
    return float("nan")


def run(n_hor: int, q: float, steps: int, solvers: tuple[str, ...], seed: int) -> dict[str, Any]:
    cq = Condensed(n_hor, q)
    ad, bd = plant()
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, 12) * np.r_[np.ones(6), np.zeros(6)]
    f, lbA, ubA = cq.data(x)
    warm = nppro.Solver(nppro.Problem(cq.H, f, cq.A, cq.lb, cq.ub, lbA, ubA))
    rows: dict[str, dict[str, list[float]]] = {
        s: {"iter": [], "time": [], "gap": [], "fail": []}
        for s in ("nppro (warm)", "nppro", *solvers)
    }
    G = np.vstack([cq.A, -cq.A])
    Hs, Gs = sp.csc_matrix(cq.H), sp.csc_matrix(G)
    for step in range(steps):
        f, lbA, ubA = cq.data(x)
        t0 = time.perf_counter()
        warm.update(f=f, lbA=lbA, ubA=ubA)
        r = warm.solve()
        t1 = time.perf_counter()
        ok = r.status is nppro.Status.OPTIMAL
        z = r.x.copy()
        ref = objective(cq.H, f, z)
        rec = rows["nppro (warm)"]
        rec["iter"].append(r.iterations)
        rec["time"].append(t1 - t0)
        rec["gap"].append(0.0)
        rec["fail"].append(0.0 if ok else 1.0)
        h = np.r_[ubA, -lbA]
        dense = qpsolvers.Problem(cq.H, f, G, h, lb=cq.lb, ub=cq.ub)
        sparse = qpsolvers.Problem(Hs, f, Gs, h, lb=cq.lb, ub=cq.ub)
        for s in ("nppro", *solvers):
            problem = sparse if s in SPARSE else dense
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t0 = time.perf_counter()
                sol = qpsolvers.solve_problem(problem, solver=s)
                t1 = time.perf_counter()
            rec = rows[s]
            rec["time"].append(t1 - t0)
            rec["iter"].append(_iterations(sol, s))
            if sol.found and sol.x is not None:
                rec["gap"].append(abs(objective(cq.H, f, sol.x) - ref) / max(1.0, abs(ref)))
                rec["fail"].append(0.0)
            else:
                rec["gap"].append(float("nan"))
                rec["fail"].append(1.0)
        # plant: first input of the plan, disturbance on the displacements
        w = np.r_[rng.uniform(-W_MAX, W_MAX, 6), np.zeros(6)]
        x = ad @ x + bd @ z[:3] + w
        del step
    out: dict[str, Any] = {"horizon": n_hor, "q": q, "n": cq.H.shape[0], "m": cq.A.shape[0]}
    out["cond_H"] = float(np.linalg.cond(cq.H))
    for s, rec in rows.items():
        it = np.array(rec["iter"], dtype=float)
        tm = np.array(rec["time"]) * 1e3
        gp = np.array(rec["gap"], dtype=float)
        out[s] = {
            "iter_max": float(np.nanmax(it)) if np.isfinite(it).any() else None,
            "iter_mean": float(np.nanmean(it)) if np.isfinite(it).any() else None,
            "time_max_ms": float(tm.max()),
            "time_mean_ms": float(tm.mean()),
            "gap_max": float(np.nanmax(gp)) if np.isfinite(gp).any() else None,
            "failures": int(sum(rec["fail"])),
        }
    return out


def _fmt(v: float | None, spec: str) -> str:
    return "—" if v is None else format(v, spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--horizons", type=int, nargs="*", default=list(range(5, 55, 5)))
    ap.add_argument("--q", type=float, nargs="*", default=[1.0, 1e3])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--solvers", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.quick:
        args.horizons, args.steps = [5, 20], 100
    solvers = tuple(
        s
        for s in (OTHERS if args.solvers is None else args.solvers)
        if s in qpsolvers.available_solvers and s != "nppro"
    )
    nppro.compile()
    run(5, 1.0, 3, solvers, args.seed)  # warm-up: first calls of every solver and code path
    results = []
    for q in args.q:
        for n_hor in args.horizons:
            res = run(n_hor, q, args.steps, solvers, args.seed)
            results.append(res)
            print(
                f"\nQ = {q:g}·I, N = {n_hor} (n = {res['n']}, m = {res['m']}, "
                f"cond H = {res['cond_H']:.3g})"
            )
            print(
                f"  {'solver':14s} {'iter max':>8s} {'iter mean':>9s} {'ms max':>9s} "
                f"{'ms mean':>9s} {'obj diff':>9s} {'fail':>5s}"
            )
            for s in ("nppro (warm)", "nppro", *solvers):
                r = res[s]
                print(
                    f"  {s:14s} {_fmt(r['iter_max'], '8.0f')} {_fmt(r['iter_mean'], '9.1f')} "
                    f"{r['time_max_ms']:9.3f} {r['time_mean_ms']:9.3f} "
                    f"{_fmt(r['gap_max'], '9.1e')} {r['failures']:5d}"
                )
    if args.out is not None:
        meta = {
            "date": datetime.now(UTC).isoformat(),
            "machine": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "nppro": nppro.__version__,
            "steps": args.steps,
            "seed": args.seed,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"meta": meta, "results": results}, indent=1))


if __name__ == "__main__":
    main()
