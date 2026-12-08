# ruff: noqa: D103, E501, T201
"""NPPRO_CHECK=1: run every problem of a cached test set and tally the invariant violations.

Usage: NPPRO_CHECK=1 python check_all.py SET [NAME ...]   (SET: maros_meszaros_dense, mpc, ...)
All problems in this process (compiled once; time limit 60 s each); per problem the kinds violated, the number of
iterations with a violation, the first iteration and the largest value.
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

CACHE = Path("/tmp/nppro_testsets")


def child(path: str, conn) -> None:  # noqa: ANN001
    import contextlib
    import io

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import nppro
    from qpbenchmark import Problem as QB
    from testsets import _to_nppro

    from nppro._core.invariants import KINDS

    p = _to_nppro(QB.load(path))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = nppro.Solver(p, nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0, time_limit=110)).solve()
    out: dict = {"status": r.status.name}
    for line in buf.getvalue().splitlines():
        if line.startswith("CHECK"):
            _, it, kind, cnt, worst, arg = line.split()
            k = KINDS[int(kind)]
            e = out.setdefault(k, {"iters": 0, "first": int(it), "worst": 0.0, "arg": -1})
            e["iters"] += 1
            if float(worst) > e["worst"]:
                e["worst"], e["arg"] = float(worst), int(arg)
    conn.send(out)


def main() -> None:
    import contextlib
    import io

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import nppro
    from qpbenchmark import Problem as QB
    from testsets import _to_nppro

    from nppro._core.invariants import KINDS

    test_set, names = sys.argv[1], sys.argv[2:]
    files = sorted((CACHE / test_set).glob("*.npz"))
    res = {}
    for f in files:
        if names and f.stem not in names:
            continue
        p = _to_nppro(QB.load(str(f)))
        if p is None:
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = nppro.Solver(p, nppro.Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0, time_limit=60)).solve()
        out: dict = {"status": r.status.name}
        for line in buf.getvalue().splitlines():
            if line.startswith("CHECK"):
                _, it, kind, cnt, worst, arg = line.split()
                k = KINDS[int(kind)]
                e = out.setdefault(k, {"iters": 0, "first": int(it), "worst": 0.0, "arg": -1})
                e["iters"] += 1
                if float(worst) > e["worst"]:
                    e["worst"], e["arg"] = float(worst), int(arg)
        res[f.stem] = out
        kinds = {k: v for k, v in out.items() if k != "status"}
        print(f"{f.stem:<10} {out['status']:<20} " + "  ".join(f"{k}:{v['iters']}it@{v['first']} max {v['worst']:.1e} (j {v['arg']})" for k, v in kinds.items()), flush=True)
    Path(f"/tmp/res/check_{test_set}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
