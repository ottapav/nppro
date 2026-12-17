"""Judge the test-set results against the baseline and write the README table (CI).

Reads ``RESULTS/<set>_<level>.json`` written by ``testsets.py`` (one run per set and level,
with ``--tol <level>``: absolute tolerances at the level they are judged at), and the
baseline ``benchmarks/results/baseline.json``: for each set and level, the problems solved.

* A problem solved in the baseline and certainly not solved now — a measure above the level by
  more than its rounding floor (``testsets.rounding_floors``) — is a **regression**: the exit
  status is 1. A loss within the rounding is reported, not failed: the verdict of the
  benchmark's measures depends on the platform there. So does nppro's own: a ``SUBOPTIMAL``
  point whose measures are within their floors of the level is undecidable too.
* A problem solved now and not in the baseline is reported; ``--update`` adds it to the
  baseline (a ratchet: once solved, a problem must stay solved). Nothing is updated when
  there is a regression.
* ``--update`` also rewrites the table between the markers in ``README.md`` when the solved
  sets changed (the provenance line alone does not cause a commit).
* ``--summary FILE`` appends a full report in Markdown (``$GITHUB_STEP_SUMMARY`` in CI).

A set or level missing from the baseline has no regression check; ``--update`` records it.

Usage::

    python benchmarks/report.py RESULTS [--update] [--summary FILE] [--commit SHA]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "benchmarks" / "results" / "baseline.json"
README = ROOT / "README.md"
START = "<!-- benchmarks:start -->"
END = "<!-- benchmarks:end -->"

SETS = {  # test set: name in the table
    "maros_meszaros_dense": "Maros–Mészáros (dense subset)",
    "mpc": "MPC",
    "free_for_all_dense": "Free-for-all (dense)",
}
LEVELS = ("1e-6", "1e-9")  # as in the file names and the --tol of each run


def solved(row: dict[str, Any], level: float) -> bool:
    """Solved as qpbenchmark judges it (``testsets.solved_at``)."""
    return bool(row.get("found")) and max(row["primal"], row["dual"], row["gap"]) < level


def certainly_unsolved(row: dict[str, Any], level: float) -> bool:
    """Unsolved whatever the rounding of the measures (``testsets.rounding_floors``).

    A measure that exceeds ``level`` by less than its rounding floor could be below it on
    another platform: such a problem is not a regression, it is reported as undecidable. That
    holds for a ``SUBOPTIMAL`` point too (its measures are recorded): nppro's own verdict at
    the level is as platform-dependent as the benchmark's.
    """
    if "primal" not in row:  # no point: not found at all, a timeout or a crash
        return True
    return any(
        row[name] - row.get(f"{name}_floor", 0.0) >= level for name in ("primal", "dual", "gap")
    )


def load(results: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """``{set: {level: {"rows": [...], "solved": set, "names": set}}}`` of the present files."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for name in SETS:
        for level in LEVELS:
            path = results / f"{name}_{level}.json"
            if not path.exists():
                continue
            rows = json.loads(path.read_text())["rows"]
            out.setdefault(name, {})[level] = {
                "rows": rows,
                "names": {r["name"] for r in rows},
                "solved": {r["name"] for r in rows if solved(r, float(level))},
            }
    return out


def geometric_mean_ms(rows: list[dict[str, Any]], names: set[str]) -> float:
    """Geometric mean time of the solves of ``names``, in milliseconds."""
    times = [max(r["time"], 1e-6) for r in rows if r["name"] in names]
    return 1e3 * math.exp(sum(math.log(t) for t in times) / len(times)) if times else math.nan


def compare(
    now: dict[str, dict[str, dict[str, Any]]], base: dict[str, Any]
) -> tuple[list[str], list[str], list[str]]:
    """Return the regressions, the undecidable losses and the new solves (``set level problem``).

    A problem of the baseline not solved now is a regression if it is
    :func:`certainly_unsolved` (or missing), and undecidable otherwise.
    """
    lost: list[str] = []
    undecided: list[str] = []
    gained: list[str] = []
    for name, levels in now.items():
        for level, res in levels.items():
            before = base.get(name, {}).get(level)
            if before is None:
                continue
            prev = set(before["solved"])
            rows = {r["name"]: r for r in res["rows"]}
            for p in sorted(prev - res["solved"]):
                row = rows.get(p)
                line = f"{SETS[name]} {level} {p} ({row['status'] if row else 'MISSING'})"
                if row is None or certainly_unsolved(row, float(level)):
                    lost.append(line)
                else:
                    undecided.append(line + ", within the rounding of the measures")
            gained += [f"{SETS[name]} {level} {p}" for p in sorted(res["solved"] - prev)]
    return lost, undecided, gained


def table(now: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    """The README table rows (no provenance: they change only when the results do)."""
    lines = [
        "| Test set | Problems | Solved at 1e-6 | Solved at 1e-9 | Unsolved at 1e-6 |",
        "|---|---|---|---|---|",
    ]
    for name, label in SETS.items():
        levels = now.get(name, {})
        if "1e-6" not in levels:
            continue
        total = len(levels["1e-6"]["names"])
        cells = [str(len(levels[lv]["solved"])) if lv in levels else "–" for lv in LEVELS]
        unsolved = sorted(levels["1e-6"]["names"] - levels["1e-6"]["solved"])
        lines.append(
            f"| {label} | {total} | {cells[0]} | {cells[1]} | {', '.join(unsolved) or '–'} |"
        )
    return lines


def readme_block(rows: list[str], commit: str, version: str) -> str:
    """The text between the markers: the table and how it was measured."""
    date = datetime.now(UTC).date().isoformat()
    at = f" at `{commit[:7]}`" if commit else ""
    return "\n".join(
        [
            START,
            *rows,
            "",
            f"Measured on {date}{at} (nppro {version}): each set is solved twice, with",
            "`tol_primal = tol_dual` equal to the level and `tol_rel = 0`, and judged by the",
            "benchmark's absolute primal, dual and gap measures. A problem solved once must",
            "stay solved: CI fails on a regression (`benchmarks/report.py`).",
            END,
        ]
    )


def update_readme(rows: list[str], commit: str, version: str) -> bool:
    """Rewrite the block when its table differs; return whether the README changed."""
    text = README.read_text()
    match = re.search(re.escape(START) + r"(.*?)" + re.escape(END), text, re.S)
    if match is None:
        raise SystemExit(f"README.md has no {START} … {END} block")
    if "\n".join(rows) in match.group(1):
        return False
    README.write_text(
        text[: match.start()] + readme_block(rows, commit, version) + text[match.end() :]
    )
    return True


def summary(
    now: dict[str, dict[str, dict[str, Any]]],
    lost: list[str],
    undecided: list[str],
    gained: list[str],
) -> str:
    """A Markdown report of every set and level, the regressions and the new solves."""
    out = ["## Test sets", ""]
    out += ["Solved within rounding: solved, but a measure's rounding floor reaches the level, so"]
    out += ["only a loss beyond the floor (or of the status) would fail the job.", ""]
    out += [
        "| Test set | Level | Solved | Solved within rounding | Geometric mean time | Statuses |"
    ]
    out += ["|---|---|---|---|---|---|"]
    for name, levels in now.items():
        for level, res in levels.items():
            statuses: dict[str, int] = {}
            for r in res["rows"]:
                statuses[r["status"]] = statuses.get(r["status"], 0) + 1
            gm = geometric_mean_ms(res["rows"], res["solved"])
            weak = sum(
                max(r.get(f"{x}_floor", 0.0) for x in ("primal", "dual", "gap")) >= float(level)
                for r in res["rows"]
                if r["name"] in res["solved"]
            )
            out.append(
                f"| {SETS[name]} | {level} | {len(res['solved'])}/{len(res['names'])} | {weak} "
                f"| {gm:.2f} ms | {', '.join(f'{k} {v}' for k, v in sorted(statuses.items()))} |"
            )
    out += ["", f"**Regressions:** {len(lost)}", *[f"- {x}" for x in lost]]
    out += ["", f"**Lost within rounding (not failed):** {len(undecided)}"]
    out += [f"- {x}" for x in undecided]
    out += ["", f"**New solves:** {len(gained)}", *[f"- {x}" for x in gained], ""]
    return "\n".join(out)


def main() -> None:
    """Compare, report, and with ``--update`` record the results."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--update", action="store_true", help="update the baseline and README.md")
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--commit", default="", help="commit the results were measured at")
    args = ap.parse_args()

    now = load(args.results)
    if not now:
        raise SystemExit(f"no results in {args.results}")
    base: dict[str, Any] = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    lost, undecided, gained = compare(now, base)
    report = summary(now, lost, undecided, gained)
    print(report)
    if args.summary:
        with args.summary.open("a") as f:
            f.write(report)
    if lost:
        sys.exit(f"{len(lost)} regression(s): problems solved in the baseline are not solved now")
    if args.update:
        for name, levels in now.items():
            for level, res in levels.items():
                entry = base.setdefault(name, {}).setdefault(level, {"solved": []})
                entry["solved"] = sorted(set(entry["solved"]) | res["solved"])
                entry["problems"] = len(res["names"])
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(base, indent=1, sort_keys=True) + "\n")
        sys.path.insert(0, str(ROOT / "src"))
        import nppro

        changed = update_readme(table(now), args.commit, nppro.__version__)
        print(f"README.md {'updated' if changed else 'unchanged'}")


if __name__ == "__main__":
    main()
