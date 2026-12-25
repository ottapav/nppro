"""Challenge nppro with QPLIB and MIPLIB 2017 (one process per problem, checked against HiGHS).

These libraries are not made for a dense convex solver. That is the point: they show how far it
reaches. What nppro does not solve is counted, with the reason, never left out.

* ``qplib``: the QPLIB instances with a convex objective and linear constraints, integrality
  dropped (``library_instances.json``; the other instances are outside the problem class).
* ``miplib``: the LP relaxations of the MIPLIB 2017 benchmark set, of the instances with at most
  3000 variables and 3000 constraints. The larger ones count as not attempted.
* ``miplib-mip``: the same instances with integrality, by ``nppro.discrete.branch_and_bound``, a
  reference tree search without cuts, heuristics or presolve. It is no MIP solver: this is the
  yardstick for one.

A relaxation counts as *solved* if nppro reports ``OPTIMAL``, the point violates no constraint by
more than ``1e-6``, and the objective agrees with that of HiGHS to a relative ``1e-6``; without a
HiGHS result, if the relative duality gap is below ``1e-6``. A MIP counts as solved if the
objective agrees with the published optimum. *Wrong* is a claim of optimality or infeasibility
that the reference contradicts. Both solvers run on one thread; the time is setup plus solve,
after a first solve that compiles. HiGHS also reads the files, for both solvers.

MIPLIB calls an instance *easy*, *hard* or *open* (no proven optimum yet). QPLIB gives no status,
only the objective of the best point it knows. Both are read from the sites at every run and
recorded with the results; ``library_report.py`` writes the tables of ``docs/benchmarks.md``.

Usage::

    python benchmarks/libraries.py qplib --data /tmp/libraries --out results/qplib.json
    python benchmarks/libraries.py miplib --data /tmp/libraries --timeout 60
    python benchmarks/libraries.py miplib-mip --max-n 300

The files are downloaded from the official sites into ``--data`` if they are not there.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing as mp
import platform
import re
import time
import urllib.request
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SETS = {"qplib": "qplib", "miplib": "miplib", "miplib-mip": "miplib"}
COMPILE = 1800.0  # seconds allowed for the first run, which compiles the solver
STATUSES = ("easy", "hard", "open")  # of MIPLIB
AGREE = 1e-6  # relative difference of two objectives, and absolute violation of a constraint


def instances(library: str) -> dict[str, Any]:
    """The entry of ``library`` (``qplib`` or ``miplib``) in ``library_instances.json``."""
    out: dict[str, Any] = json.loads((HERE / "library_instances.json").read_text())[library]
    return out


def fetch(url: str, folder: Path) -> Path:
    """Download ``url`` into ``folder`` unless it is there."""
    path = folder / url.rsplit("/", 1)[1]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=120) as r:
            part.write_bytes(r.read())
        part.rename(path)
    return path


def parse_statuses(page: str) -> dict[str, str]:
    """``{instance: easy | hard | open}`` of a MIPLIB table: the first two cells of its rows."""
    out = {}
    for row in re.findall(r"<tr.*?</tr>", page, re.S | re.I):
        cells = [
            re.sub(r"<[^>]+>", "", c).strip()
            for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S | re.I)
        ]
        if len(cells) > 1 and cells[1].lower() in STATUSES:
            out[cells[0]] = cells[1].lower()
    return out


def parse_objectives(text: str) -> dict[str, float]:
    """``{instance: objective}`` of a ``.solu`` file (``=best= name value``, by lines)."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(?:=\w+=\s+)?(\S+)\s+(\S+)\s*$", line)
        if m:
            with contextlib.suppress(ValueError):
                out[m[1]] = float(m[2])
    return out


def published(library: dict[str, Any], parse: Any) -> dict[str, Any]:
    """What the site of ``library`` says about its instances today; empty if it cannot be read."""
    try:
        with urllib.request.urlopen(library["published"], timeout=120) as r:
            text = r.read().decode("utf-8", "replace")
    except OSError as e:
        print(f"cannot read {library['published']}: {e}", flush=True)
        return {}
    out: dict[str, Any] = parse(text)
    if not out:
        print(f"nothing found in {library['published']}: {text[:300]!r}", flush=True)
    return out


def read(path: str) -> tuple[Any, Any, Any, float, float]:
    """Read an LP or MPS file with HiGHS.

    Returns ``(highs, problem, integer, sign, offset)``: the ``nppro.Problem`` of the relaxation,
    to minimize (its objective times ``sign`` plus ``offset`` is that of the file), and the
    indices of the integer variables.
    """
    import highspy
    import scipy.sparse as sp

    import nppro

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    if h.readModel(path) == highspy.HighsStatus.kError:  # a warning is no reason to stop
        raise ValueError(f"HiGHS cannot read {path}")
    model = h.getModel()
    lp, q = model.lp_, model.hessian_
    n, m = lp.num_col_, lp.num_row_
    sign = -1.0 if lp.sense_ == highspy.ObjSense.kMaximize else 1.0
    a = lp.a_matrix_
    kind = sp.csr_array if a.format_ == highspy.MatrixFormat.kRowwise else sp.csc_array
    A = sp.csr_array(
        kind((np.array(a.value_), np.array(a.index_), np.array(a.start_)), shape=(m, n))
    )
    H = None
    if q.dim_ > 0 and len(q.value_) > 0:
        low = sp.csc_array(
            (np.array(q.value_), np.array(q.index_), np.array(q.start_)), shape=(n, n)
        )
        H = sp.csr_array(low + low.T - sp.diags_array(low.diagonal())) * sign  # one triangle given

    def bound(v: Any) -> Any:
        v = np.array(v, dtype=float)
        return np.where(np.abs(v) >= 1e20, np.copysign(np.inf, v), v)

    problem = nppro.Problem(
        H, sign * np.array(lp.col_cost_, dtype=float), A if m else None,
        bound(lp.col_lower_), bound(lp.col_upper_),
        bound(lp.row_lower_) if m else None, bound(lp.row_upper_) if m else None,
    )  # fmt: skip
    kinds = list(lp.integrality_)
    integer = np.array(
        [i for i, k in enumerate(kinds) if k != highspy.HighsVarType.kContinuous], dtype=np.intp
    )
    h.setOptionValue("threads", 1)
    return h, problem, integer, sign, float(lp.offset_)


def workspace_gb(n: int, m: int) -> float:
    """Memory of the dense factors, in GB (``A`` and ``H`` are held sparse)."""
    from nppro._core.workspace import Workspace

    return Workspace.nbytes(n, m, dense_a=False) / 1e9


def _nppro_relaxation(path: str, timeout: float) -> dict[str, Any]:
    import nppro

    _, problem, _, sign, offset = read(path)
    options = nppro.Options(time_limit=timeout)
    small = nppro.Problem(
        None if problem.H is None else np.eye(2), [1.0, 1.0], [[1.0, 1.0]], lb=0.0, lbA=1.0
    )
    nppro.Solver(small, options).solve()
    first = nppro.Options(time_limit=timeout, max_iter=1)
    nppro.Solver(problem, first).solve()  # compiles for this storage
    t0 = time.perf_counter()
    r = nppro.Solver(problem, options).solve()
    out: dict[str, Any] = {"time": time.perf_counter() - t0, "status": r.status.name}
    out["newton_solves"] = r.events["newton_solves"]
    out["work"] = {"prediction": r.events["prediction_solves"], "phase1": r.phase1_iterations,
                   "main": r.iterations, "discarded": r.restart_iterations}  # fmt: skip
    if r.status in (nppro.Status.OPTIMAL, nppro.Status.SUBOPTIMAL):
        k = nppro.kkt_residuals(problem, r.x, r.lam_x, r.lam_A)
        out |= {"objective": sign * r.objective + offset, "primal": k.primal,
                "dual": k.stationarity, "gap": k.gap}  # fmt: skip
    return out


def _nppro_mip(path: str, timeout: float, nodes: int = 10**9) -> dict[str, Any]:
    from nppro.discrete.tree import TreeRules, branch_and_bound

    _, problem, integer, sign, offset = read(path)
    rules = TreeRules(branching="most_fractional", node_limit=nodes)
    t0 = time.perf_counter()
    r = branch_and_bound(problem, integer, rules)  # the time limit kills the process
    out: dict[str, Any] = {"time": time.perf_counter() - t0, "status": r.status.upper()}
    out["nodes"] = r.nodes
    if r.x is not None:
        out["objective"] = sign * r.objective + offset
    return out


def _highs(path: str, timeout: float, relax: bool) -> dict[str, Any]:
    import highspy

    h = read(path)[0]
    if relax:
        n = h.getNumCol()
        h.changeColsIntegrality(
            n, np.arange(n, dtype=np.int32), np.array([highspy.HighsVarType.kContinuous] * n)
        )
    h.setOptionValue("time_limit", timeout)
    t0 = time.perf_counter()
    h.run()
    status = h.modelStatusToString(h.getModelStatus()).upper().replace(" ", "_")
    out: dict[str, Any] = {"time": time.perf_counter() - t0, "status": status}
    if status == "OPTIMAL":
        out["objective"] = h.getInfo().objective_function_value
    return out


def _child(job: str, path: str, timeout: float, conn: Any) -> None:
    try:
        run = {"relaxation": _nppro_relaxation, "mip": _nppro_mip}
        if job == "mip-compile":
            out = _nppro_mip(path, timeout, nodes=5)
        elif job in run:
            out = run[job](path, timeout)
        else:
            out = _highs(path, timeout, job == "highs-relaxation")
    except Exception as e:  # recorded, so that one problem cannot stop the run
        out = {"status": "ERROR", "message": f"{type(e).__name__}: {e}"[:200]}
    conn.send(out)


def run(job: str, path: Path, timeout: float, grace: float) -> dict[str, Any]:
    """Run ``job`` in a process of its own; killed ``grace`` seconds after the time limit."""
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(job, str(path), timeout, child))
    proc.start()
    child.close()
    try:
        out: dict[str, Any] = (
            parent.recv() if parent.poll(timeout + grace) else {"status": "TIME_LIMIT"}
        )
    except EOFError:
        out = {"status": "CRASH"}
    if proc.is_alive():
        proc.join(5)
        proc.kill()
    proc.join()
    return out


def agree(a: float, b: float) -> bool:
    return abs(a - b) <= AGREE * max(1.0, abs(a), abs(b))


def judge_relaxation(own: dict[str, Any], ref: dict[str, Any]) -> str:
    """``solved``, ``wrong`` or the reason why not."""
    status = str(own["status"])
    if status in ("INFEASIBLE", "UNBOUNDED"):
        if ref["status"] == status or (
            status == "INFEASIBLE" and ref["status"].endswith("INFEASIBLE")
        ):
            return "solved"
        return "wrong" if ref["status"] == "OPTIMAL" else status.lower()
    if status != "OPTIMAL":
        return status.lower()
    if own["primal"] > AGREE:
        return "inaccurate"
    if "objective" in ref:
        return "solved" if agree(own["objective"], ref["objective"]) else "wrong"
    return "solved" if own["gap"] <= AGREE * max(1.0, abs(own["objective"])) else "inaccurate"


def judge_mip(own: dict[str, Any], optimum: float | None) -> str:
    """As :func:`judge_relaxation`, against the published optimum (``None``: infeasible)."""
    status = str(own["status"])
    if status == "INFEASIBLE":
        return "solved" if optimum is None else "wrong"
    if status != "OPTIMAL":
        return status.lower()
    return "solved" if optimum is not None and agree(own["objective"], optimum) else "wrong"


def summary(name: str, rows: list[dict[str, Any]], total: int, eligible: int) -> str:
    """Markdown: the counts, then one line per problem."""
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    both = [r for r in rows if r["verdict"] == "solved" and "objective" in r.get("highs", {})]
    lines = [
        f"### {name}", "",
        f"{counts.get('solved', 0)} solved of {eligible} eligible ({total} in the library). "
        + ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in sorted(counts.items())) + ".",
    ]  # fmt: skip
    if both:
        ratio = math.exp(
            sum(
                math.log(max(r["nppro"]["time"], 1e-4) / max(r["highs"]["time"], 1e-4))
                for r in both
            )
            / len(both)
        )
        lines += ["", f"Time of nppro over HiGHS on the {len(both)} solved by both "
                  f"(geometric mean, at least 0.1 ms each): {ratio:.2f}."]  # fmt: skip
    lines += ["", "| Problem | n | m | nppro | time [s] | work | HiGHS | time [s] |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        a, b = r.get("nppro", {}), r.get("highs", {})
        work = a.get("newton_solves", a.get("nodes", ""))
        lines.append(
            f"| {r['name']} | {r['n']} | {r['m']} | {r['verdict'].replace('_', ' ')} "
            f"| {_seconds(a)} | {work} | {str(b.get('status', '')).lower().replace('_', ' ')} "
            f"| {_seconds(b)} |"
        )
    return "\n".join(lines) + "\n"


def _seconds(r: dict[str, Any]) -> str:
    return f"{r['time']:.3g}" if "time" in r else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("suite", choices=sorted(SETS))
    ap.add_argument("--data", type=Path, default=Path("/tmp/libraries"))
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-gb", type=float, default=3.0, help="memory limit of the dense factors")
    ap.add_argument("--max-n", type=int, default=None, help="skip problems with more variables")
    ap.add_argument("--only", nargs="*", help="names of problems")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--summary", type=Path, help="append the table to this Markdown file")
    args = ap.parse_args()
    library = instances(SETS[args.suite])
    mip = args.suite == "miplib-mip"
    now = published(library, parse_statuses if args.suite != "qplib" else parse_objectives)
    statuses = library.get("statuses")
    if statuses is not None and len(now) == library["total"]:  # else the recorded ones
        statuses = {s: list(now.values()).count(s) for s in STATUSES}
    compiled = False
    rows: list[dict[str, Any]] = []
    for item in library["instances"]:
        if args.only and item["name"] not in args.only:
            continue
        row = {k: item[k] for k in ("name", "n", "m", "type", "status") if k in item}
        if item["name"] in now:
            row["status" if statuses is not None else "best_known"] = now[item["name"]]
        rows.append(row)
        if workspace_gb(item["n"], item["m"]) > args.max_gb or (
            args.max_n is not None and item["n"] > args.max_n
        ):
            row["verdict"] = "too_large"
            continue
        try:
            path = fetch(library["url"].format(name=item["name"]), args.data / SETS[args.suite])
        except OSError as e:
            row |= {"verdict": "no_data", "message": str(e)[:200]}
            print(f"{item['name']:24s} no data: {e}", flush=True)
            continue
        if not compiled:  # numba's cache is empty on a new machine: compile outside the clock
            t0 = time.perf_counter()
            run("mip-compile" if mip else "relaxation", path, min(args.timeout, 5.0), COMPILE)
            print(f"compiled in {time.perf_counter() - t0:.0f} s", flush=True)
            compiled = True
        # a MIP has no time limit inside the search: it is stopped after the compile time
        row["nppro"] = run("mip" if mip else "relaxation", path, args.timeout, 60 if mip else 120)
        row["highs"] = run("highs" if mip else "highs-relaxation", path, args.timeout, 60)
        row["verdict"] = (
            judge_mip(row["nppro"], item["optimum"])
            if mip
            else judge_relaxation(row["nppro"], row["highs"])
        )
        print(f"{item['name']:24s} n {item['n']:5d} m {item['m']:5d}  {row['verdict']:14s} "
              f"nppro {row['nppro']}  HiGHS {row['highs']}", flush=True)  # fmt: skip
    text = summary(args.suite, rows, library["total"], len(library["instances"]))
    print(text)
    if args.summary:
        with args.summary.open("a") as f:
            f.write(text + "\n")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "suite": args.suite, "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "version": metadata.version("nppro"), "timeout": args.timeout,
            "machine": platform.processor() or platform.machine(),
            "total": library["total"], "statuses": statuses, "rows": rows}, indent=1))  # fmt: skip
    if any(r["verdict"] == "wrong" for r in rows):
        raise SystemExit(
            "wrong results: " + ", ".join(r["name"] for r in rows if r["verdict"] == "wrong")
        )
    if rows and all(r["verdict"] == "no_data" for r in rows):
        raise SystemExit("no problem could be downloaded")


if __name__ == "__main__":
    main()
