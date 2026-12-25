"""Record the QPLIB and MIPLIB results and write their tables in docs/benchmarks.md (CI).

Reads ``RESULTS/<suite>.json`` written by ``libraries.py`` and keeps the verdicts and times in
``benchmarks/results/libraries.json``, each suite with its date and commit. The tables are made
from that file alone: a suite that did not run, or could not download anything, keeps its last
results. Nothing is a regression here, and what is not solved is counted with its reason.

Usage::

    python benchmarks/library_report.py RESULTS [--commit SHA] [--summary FILE]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "benchmarks" / "results" / "libraries.json"
DOC = ROOT / "docs" / "benchmarks.md"
START = "<!-- libraries:start -->"
END = "<!-- libraries:end -->"
SUITES = {
    "qplib": "QPLIB, relaxations included",
    "miplib": "MIPLIB relaxations",
    "miplib-mip": "MIPLIB with integrality",
}
NOT_TRIED = ("too_large", "no_data")

Rows = list[dict[str, Any]]


def condense(result: dict[str, Any], commit: str) -> dict[str, Any]:
    """The part of a result file that is recorded."""
    rows = []
    for r in result["rows"]:
        row = {k: r[k] for k in ("name", "n", "m", "type", "status", "verdict") if k in r}
        for solver in ("nppro", "highs"):
            if "time" in r.get(solver, {}):
                row[solver] = float(f"{r[solver]['time']:.3g}")
        if "best_known" in r and "objective" in r.get("nppro", {}):
            row |= {"objective": r["nppro"]["objective"], "best_known": r["best_known"]}
        row["reference"] = r.get("highs", {}).get("status", "")
        rows.append(row)
    keep = ("date", "version", "timeout", "total", "statuses")
    return {k: result[k] for k in keep} | {"commit": commit[:7], "rows": rows}


def count(rows: Rows) -> tuple[int, int, int]:
    """(rows, attempted, solved)."""
    tried = [r for r in rows if r["verdict"] not in NOT_TRIED]
    return len(rows), len(tried), sum(r["verdict"] == "solved" for r in tried)


def table(head: str, lines: list[tuple[Any, ...]]) -> list[str]:
    """A Markdown table; the first column is text."""
    columns = head.split(" | ")
    out = [f"| {head} |", "|---|" + "---:|" * (len(columns) - 1)]
    return out + ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]


def qplib(entry: dict[str, Any]) -> list[str]:
    """The table by problem class: only a continuous problem is solved as it is stated."""
    rows = entry["rows"]
    real = [r for r in rows if r["type"][1] == "C"]
    mixed = [r for r in rows if r["type"][1] != "C"]
    a, b = count(real), count(mixed)
    outside = entry["total"] - len(rows)
    out = [f"**QPLIB** (all {entry['total']} instances)", ""]
    out += table("Instances | In the library | Attempted | Solved", [
        ("Convex, linear constraints, continuous: solved as stated", *a),
        ("The same with integer variables: only the relaxation is solved", *b),
        ("Nonconvex, or with quadratic constraints: not a problem for NPPro", outside, 0, 0),
    ])  # fmt: skip
    known = [r for r in real if r["verdict"] == "solved" and "best_known" in r]
    if known:
        gaps = [
            abs(r["objective"] - r["best_known"])
            / max(1.0, abs(r["objective"]), abs(r["best_known"]))
            for r in known
        ]
        out += [
            "",
            "QPLIB does not say which instances are open; it gives the objective of the best "
            f"point it knows. On the {len(known)} continuous instances solved, NPPro's "
            f"objective differs from it by at most {max(gaps):.0e} (relative).",
        ]
    return out


def miplib(relaxed: dict[str, Any], mip: dict[str, Any]) -> list[str]:
    """The table by the status that MIPLIB gives an instance."""
    lines = []
    for status, total in relaxed["statuses"].items():
        lp = count([r for r in relaxed["rows"] if r["status"] == status])
        ip = count([r for r in mip["rows"] if r["status"] == status])
        lines.append((status, total, *lp[1:], *ip[1:]))
    lines.append(("**Total**", *[sum(x) for x in list(zip(*lines, strict=True))[1:]]))
    head = (
        "Status | In the library | Relaxation attempted | Relaxation solved "
        "| With integrality attempted | Solved to the known optimum"
    )
    title = "**MIPLIB 2017** (benchmark set, by the status that MIPLIB gives an instance)"
    return [title, "", *table(head, lines)]


def ratio(rows: Rows) -> str:
    """Time of nppro over HiGHS on the problems that both solved."""
    both = [r for r in rows if r["verdict"] == "solved" and r["reference"] == "OPTIMAL"]
    if not both:
        return ""
    logs = [math.log(max(r["nppro"], 1e-4) / max(r["highs"], 1e-4)) for r in both]
    mean = math.exp(sum(logs) / len(logs))  # geometric
    return f", {mean:.2g} times the time of HiGHS on the {len(both)} both solve"


def reasons(rows: Rows) -> str:
    """The unsolved problems by reason: names, or a count of those not attempted."""
    groups: dict[str, list[str]] = {}
    for r in rows:
        if r["verdict"] != "solved":
            groups.setdefault(r["verdict"], []).append(r["name"].removeprefix("QPLIB_"))
    return "; ".join(
        f"{k.replace('_', ' ')}: {len(v) if k in NOT_TRIED or len(v) > 8 else ', '.join(v)}"
        for k, v in sorted(groups.items())
    )


def block(record: dict[str, Any]) -> str:
    """The text between the markers."""
    out: list[str] = []
    if "qplib" in record:
        out += [*qplib(record["qplib"]), ""]
    if "miplib" in record and "miplib-mip" in record:
        out += [*miplib(record["miplib"], record["miplib-mip"]), ""]
    for suite, name in SUITES.items():
        if suite not in record:
            continue
        e = record[suite]
        _, tried, solved = count(e["rows"])
        speed = ratio(e["rows"]) if suite != "miplib-mip" else ""
        at = f" at `{e['commit']}`" if e["commit"] else ""
        out.append(
            f"- {name}: {solved} of {tried} attempted solved{speed}. "
            f"Not solved: {reasons(e['rows']) or 'none'}. "
            f"Time limit {e['timeout']:.0f} s; {e['date'][:10]}{at} (nppro {e['version']})."
        )
    return "\n".join([START, *out, END])


def update(text: str, new: str) -> str:
    """``text`` with the block between the markers replaced."""
    match = re.search(re.escape(START) + r".*?" + re.escape(END), text, re.S)
    if match is None:
        raise SystemExit(f"no {START} … {END} block")
    return text[: match.start()] + new + text[match.end() :]


def main() -> None:
    """Record the results that are there, then write the tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--commit", default="", help="commit the results were measured at")
    ap.add_argument("--summary", type=Path, help="append the tables to this Markdown file")
    args = ap.parse_args()
    record: dict[str, Any] = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    for suite in SUITES:
        path = args.results / f"{suite}.json"
        result = json.loads(path.read_text()) if path.exists() else {"rows": []}
        if all(r["verdict"] in NOT_TRIED for r in result["rows"]):
            print(f"{suite}: no results, the last ones are kept")
            continue
        record[suite] = condense(result, args.commit)
    RECORD.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    new = block(record)
    DOC.write_text(update(DOC.read_text(), new))
    print(new)
    if args.summary:
        with args.summary.open("a") as f:
            f.write(f"## QPLIB and MIPLIB 2017\n\n{new}\n")


if __name__ == "__main__":
    main()
