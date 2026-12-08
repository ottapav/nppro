# ruff: noqa: D103, E501  (experiment script)
"""Compare variants written by run_variant.py.

    python experiments/face_refinement/compare.py OUTDIR BASE VARIANT [VARIANT ...]

Per test set: problems solved at 1e-6 (benchmark criterion), total iterations over
the problems that every variant solves, geometric mean time, the face-solve backward
errors, and the problems whose outcome differs from ``BASE``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

SETS = ("maros_meszaros_dense", "mpc", "free_for_all_dense")


def solved(r: dict) -> bool:
    return r["status"] == "OPTIMAL" and max(r["primal"], r["dual"], r["gap"]) < 1e-6


def main() -> None:
    out, base, variants = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    tags = [base, *variants]
    for s in SETS:
        data = {}
        for t in tags:
            p = out / f"{t}_{s}.json"
            if p.exists():
                data[t] = {r["name"]: r for r in json.loads(p.read_text())}
        if base not in data:
            continue
        names = sorted(data[base])
        common = [n for n in names if all(n in data[t] and solved(data[t][n]) for t in data)]
        print(f"== {s}: {len(names)} problems, {len(common)} solved by all")
        for t, rows in data.items():
            ok = [n for n in names if n in rows and solved(rows[n])]
            it = sum(rows[n]["iter"] for n in common)
            gm = math.exp(sum(math.log(rows[n]["time"]) for n in common) / max(len(common), 1))
            st = [rows[n].get("stats") for n in names if n in rows and rows[n].get("stats")]
            line = f"  {t:<5} solved {len(ok):>3}  iterations {it:>7}  gm time {gm * 1e3:8.3f} ms"
            if st:
                wb = max(x["max_omega_before"] for x in st)
                lb = sum(x["mean_log_omega_before"] * x["solves"] for x in st) / max(
                    sum(x["solves"] for x in st), 1
                )
                line += f"  omega before: mean 1e{lb:.1f} max {wb:.1e}"
                if any(x["max_omega_after"] > 0 for x in st):
                    wa = max(x["max_omega_after"] for x in st)
                    la = sum(x["mean_log_omega_after"] * x["solves"] for x in st) / max(
                        sum(x["solves"] for x in st), 1
                    )
                    line += f" | after: mean 1e{la:.1f} max {wa:.1e}"
            print(line)
        for t in data:
            if t == base:
                continue
            diff = []
            for n in names:
                a, b = data[base][n], data[t].get(n)
                if b is None:
                    continue
                if solved(a) != solved(b) or (
                    solved(a) and abs(a["iter"] - b["iter"]) > max(2, 0.1 * a["iter"])
                ):
                    diff.append(
                        f"{n}: {a['status'][:8]} it={a['iter']} -> {b['status'][:8]} it={b['iter']}"
                        + (" [solved]" if solved(b) else " [not solved]")
                    )
            if diff:
                print(f"  differences {base} -> {t}:")
                for d in diff:
                    print("    " + d)


if __name__ == "__main__":
    main()
