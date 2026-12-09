"""Solve the generated problems with the engine's trace on and record the flow of every solve.

Run under ``NPPRO_TRACE=1`` (the parent, :func:`main`, starts a child process with the trace
compiled in and its stdout in a file). Each solve is framed by markers; :func:`parse` turns
the trace between two markers into counts of the engine's events:

* runs (engine calls: Phase I, proximal passes, restarts) and iterations of all of them
  (``Result.iterations`` counts only the last attempt);
* releases: by proportioning (with the number freed), at a face minimizer, one at a time
  (LP, or Bland after a stall);
* steps: zero length, blocked with positive length, full Newton steps;
* undone releases: a zero-length step blocked by a constraint the preceding proportioning
  release freed, before any step of positive length (``hold`` in the trace);
* the largest stall count, and the engine's own failure messages.

Usage: python experiments/flow/run.py OUT.jsonl [--hold] [--per-family 40] [--seq-steps 60]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def child(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(HERE))
    import generate as gen

    import nppro

    libc = ctypes.CDLL(None)

    def mark(text: str) -> None:
        sys.stdout.flush()
        libc.fflush(None)
        os.write(1, f"\n@@@ {text}\n".encode())

    def record(tag: dict, qp, r) -> None:  # noqa: ANN001
        obj = float(r.objective) if r.x is not None else float("nan")
        k = nppro.kkt_residuals(
            nppro.Problem(qp.H, qp.f, qp.A, qp.lb, qp.ub, qp.lbA, qp.ubA), r.x, r.lam_x, r.lam_A
        )
        res = {**tag, "n": qp.H.shape[0], "m": qp.A.shape[0], **qp.info,
               "status": r.status.name, "iterations": r.iterations,
               "phase1": r.phase1_iterations, "passes": r.outer_iterations,
               "obj_err": abs(obj - qp.obj_star) / max(1.0, abs(qp.obj_star)),
               "primal": float(k.primal), "dual": float(k.stationarity), "gap": float(k.complementarity)}  # fmt: skip
        mark("END " + json.dumps(res))

    out_opts = nppro.Options(tol_primal=1e-9, tol_dual=1e-9, tol_rel=0.0)
    for fam in gen.FAMILIES:
        rng = np.random.default_rng(list(gen.FAMILIES).index(fam))
        for i in range(args.per_family):
            spec = gen.spec_of(fam, rng)
            qp = gen.build(spec, rng)
            mark("BEGIN")
            p = nppro.Problem(qp.H, qp.f, qp.A, qp.lb, qp.ub, qp.lbA, qp.ubA)
            r = nppro.Solver(p, out_opts).solve()
            record({"family": fam, "id": i, "mode": "cold"}, qp, r)
            # from a random corner of the box: many active bounds, many of them wrong
            x0 = np.where(np.isfinite(qp.lb) & np.isfinite(qp.ub),
                          np.where(rng.random(qp.lb.size) < 0.5, qp.lb, qp.ub), 0.0)  # fmt: skip
            mark("BEGIN")
            r = nppro.Solver(p, out_opts).solve(x0)
            record({"family": fam, "id": i, "mode": "corner"}, qp, r)
    for fam in ("plain", "illcond", "weak", "many_tight", "box_mmatrix", "box_mixed"):
        rng = np.random.default_rng(1000 + list(gen.FAMILIES).index(fam))
        for s in range(args.sequences):
            spec = gen.spec_of(fam, rng)
            seq = gen.sequence(spec, args.seq_steps, rng, drift=args.drift)
            q0 = seq[0]
            solver = nppro.Solver(
                nppro.Problem(q0.H, q0.f, q0.A, q0.lb, q0.ub, q0.lbA, q0.ubA), out_opts
            )
            for t, qp in enumerate(seq):
                solver.update(f=qp.f, lb=qp.lb, ub=qp.ub, lbA=qp.lbA, ubA=qp.ubA)
                mark("BEGIN")
                r = solver.solve()
                record({"family": fam, "id": s, "step": t, "mode": "warm"}, qp, r)
                mark("BEGIN")
                p = nppro.Problem(qp.H, qp.f, qp.A, qp.lb, qp.ub, qp.lbA, qp.ubA)
                rc = nppro.Solver(p, out_opts).solve()
                record({"family": fam, "id": s, "step": t, "mode": "cold-seq"}, qp, rc)


ITER = re.compile(r"^(\d+) nF (\d+) K (\d+) .*phi_ok (\w+)")
STEP = re.compile(r"^  step (\S+) alpha (\S+) blocking (-?\d+) stall (\d+)")


def parse(lines: list[str]) -> dict:
    ev = {"runs": 0, "iters": 0, "rel_prop": 0, "rel_prop_size": 0, "rel_min": 0,
          "rel_min_size": 0, "rel_one": 0, "zero": 0, "blocked": 0, "full": 0,
          "undone": 0, "undone_prop": 0, "undone_min": 0, "stall_max": 0, "restart": 0, "phase1_runs": 0, "messages": []}  # fmt: skip
    pending_release = False
    kind = None
    for ln in lines:
        m = ITER.match(ln)
        if m:
            ev["iters"] += 1
            if m.group(1) == "1":
                ev["runs"] += 1
            if pending_release:  # a release with no "released" line: one at a time
                ev["rel_one"] += 1
            pending_release = False
            continue
        if ln.startswith("  release "):
            pending_release = True
            continue
        if ln.startswith("  released "):
            pending_release = False
            kind = "prop" if "proportioning" in ln else "min"
            ev["rel_" + kind] += 1
            continue
        if ln.startswith("    ") and kind is not None and ln.strip().isdigit():
            ev["rel_" + kind + "_size"] += 1
            continue
        m = STEP.match(ln)
        if m:
            step, alpha = float(m.group(1)), float(m.group(2))
            ev["stall_max"] = max(ev["stall_max"], int(m.group(4)))
            if step == 0.0:
                ev["zero"] += 1
            elif alpha <= 1.0:
                ev["blocked"] += 1
            else:
                ev["full"] += 1
            continue
        if ln.startswith("  hold"):
            ev["undone"] += 1
        elif ln.startswith("  undone 1"):
            ev["undone_prop"] += 1
        elif ln.startswith("  undone 2"):
            ev["undone_min"] += 1
        elif ln.startswith("  engine:"):
            ev["messages"].append(ln.strip()[8:])
        elif ln.startswith("first attempt") and ln.split()[-1] == "2":
            ev["restart"] += 1
        elif ln.startswith("phase I:"):
            ev["phase1_runs"] += 1
    if pending_release:
        ev["rel_one"] += 1
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--hold", action="store_true", help="NPPRO_HOLD=1 (the experimental rule)")
    ap.add_argument("--per-family", type=int, default=40)
    ap.add_argument("--sequences", type=int, default=4)
    ap.add_argument("--seq-steps", type=int, default=60)
    ap.add_argument("--minmult", action="store_true", help="NPPRO_MINMULT=1")
    ap.add_argument("--drift", type=float, default=0.05)
    ap.add_argument("--child", action="store_true")
    args = ap.parse_args()
    if args.child:
        child(args)
        return
    trace = args.out.with_suffix(".trace")
    env = {
        **os.environ,
        "NPPRO_TRACE": "1",
        "NPPRO_HOLD": "1" if args.hold else "0",
        "NPPRO_MINMULT": "1" if args.minmult else "0",
    }
    cmd = [sys.executable, __file__, str(args.out), "--child", "--per-family",
           str(args.per_family), "--sequences", str(args.sequences), "--seq-steps",
           str(args.seq_steps), "--drift", str(args.drift)]  # fmt: skip
    with trace.open("w") as fh:
        subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
    rows, buf = [], []
    for ln in trace.read_text().splitlines():
        if ln.startswith("@@@ BEGIN"):
            buf = []
        elif ln.startswith("@@@ END "):
            rows.append({**json.loads(ln[8:]), **parse(buf)})
        else:
            buf.append(ln)
    with args.out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(rows)} solves -> {args.out}")


if __name__ == "__main__":
    main()
