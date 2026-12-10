"""Attribute a traced run (NPPRO_TRACE=1 output on stdin) to the failure mechanisms of the README.

Counts, over the whole solve:
  exits        the engine's NUMERICAL_ERROR exits by kind (cycling, transition, row violation, ...)
  prove_loop   iterations with neither a step nor a release (a row proven, then rejected: A)
  zero_dep     zero steps blocked by a dependent active row that really moves (|A_j d| > 1e-8)
  churn        rows accepted under the evidenced floor and rejected again later (B)
Needs the trace lines of the branch failure-modes (blocker code/dep/dv, pivot decisions).
"""

from __future__ import annotations

import collections
import re
import sys


def attribute(lines: list[str]) -> dict[str, object]:
    """Count the events of the module docstring in the trace ``lines``."""
    exits: collections.Counter[str] = collections.Counter()
    prove_loop = zero = zero_dep = 0
    accepted_on_evidence: set[int] = set()
    churn_rows: collections.Counter[int] = collections.Counter()
    for i, line in enumerate(lines):
        if line.startswith("  engine:"):
            exits[line.split(":", 1)[1].strip().split(" ")[0]] += 1
        elif re.match(r"^\d+ nF", line):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if not nxt.startswith(
                ("  release", "  step", "  engine", "  pivot", "  prove", "  FACE")
            ) or nxt.startswith(("  prove", "  FACE")):
                prove_loop += 1
        elif line.startswith("  step 0.0"):
            zero += 1
            f = line.split()
            code, dep, dv = int(f[9]), int(f[11]), abs(float(f[15]))
            if code != 0 and dep >= 1 and dv > 1e-8:
                zero_dep += 1
        elif line.startswith("  pivot row"):
            f = line.split()
            row, dep, ok = int(f[2]), int(f[6]), f[12] == "True"
            if ok and dep == 2:
                accepted_on_evidence.add(row)
            elif not ok and dep in (0, 1) and row in accepted_on_evidence:
                churn_rows[row] += 1
    return {"exits": dict(exits), "prove_loop": prove_loop, "zero": zero, "zero_dep": zero_dep,
            "churn": sum(churn_rows.values()), "churn_rows": len(churn_rows)}  # fmt: skip


if __name__ == "__main__":
    print(attribute(sys.stdin.read().splitlines()))
