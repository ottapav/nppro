"""Summarize the flow records of run.py: per family, and warm versus cold in the sequences.

Usage: python experiments/flow/analyze.py BASE.jsonl [OTHER.jsonl]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: str) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines()]


def ok(r: dict) -> bool:
    return r["status"] == "OPTIMAL" and r["obj_err"] <= 1e-6


def table(rows: list[dict], key) -> None:  # noqa: ANN001
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    cols = ("solves", "fail", "it/tight", "it max", "restart", "zero%", "rel_prop", "size",
            "undone/prop", "undone/min", "rel_min", "rel_one", "stall>=20")  # fmt: skip
    print(" ".join(f"{c:>10s}" for c in ("group", *cols)))
    for g, rs in sorted(groups.items()):
        it = np.array([r["iters"] for r in rs], float)
        tight = np.array([max(r["n_tight"], 1) for r in rs], float)
        steps = sum(r["zero"] + r["blocked"] + r["full"] for r in rs)
        prop = sum(r["rel_prop"] for r in rs)
        vals = (len(rs), sum(not ok(r) for r in rs), np.mean(it / tight), it.max(),
                sum(r["restart"] for r in rs), 100 * sum(r["zero"] for r in rs) / max(steps, 1),
                prop / len(rs), sum(r["rel_prop_size"] for r in rs) / max(prop, 1),
                sum(r["undone_prop"] for r in rs) / max(prop, 1),
                sum(r["undone_min"] for r in rs) / max(sum(r["rel_min"] for r in rs), 1),
                sum(r["rel_min"] for r in rs) / len(rs), sum(r["rel_one"] for r in rs) / len(rs),
                sum(r["stall_max"] >= 20 for r in rs))  # fmt: skip
        print(f"{g:>10s} " + " ".join(f"{v:10.3g}" for v in vals))


def main() -> None:
    for path in sys.argv[1:]:
        rows = load(path)
        print(f"\n=== {path}: {len(rows)} solves")
        print("-- cold solves by family")
        table([r for r in rows if r["mode"] == "cold"], lambda r: r["family"])
        print("-- from a corner of the box, by family")
        table([r for r in rows if r["mode"] == "corner"], lambda r: r["family"])
        print("-- sequences: warm vs cold, by family")
        table(
            [r for r in rows if r["mode"] != "cold"],
            lambda r: f"{r['family'][-6:]}-{r['mode'][:4]}",
        )
        fails = [r for r in rows if not ok(r)]
        for r in fails[:15]:
            print("FAIL", {k: r[k] for k in ("family", "mode", "id", "status", "obj_err", "iters",
                                             "n", "m", "n_tight", "messages")})  # fmt: skip


if __name__ == "__main__":
    main()
