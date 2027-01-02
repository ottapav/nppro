"""Every setting on trial (MASTER_PLAN §0.3, step 4): change one at a time and solve fixed cases.

Needs a build whose settings can be changed, which is never that of a release::

    pip install . -C cmake.define.NPPRO_SWEEP=ON
    python benchmarks/sweep.py --out sweep.json

Each setting of ``nppro.core.settings`` is multiplied by 0.1 and by 10 (a count moves by at least
one) and the cases are solved again in a process of their own, which may crash or run too long
without stopping the others. Reported for each: the results lost and won against the defaults, the
solves whose work changed, and the Newton solves in total. A result is kept if the status is the
same and, where it is ``OPTIMAL``, the objective too.

``--tests`` asks the test suite instead: it runs it with each setting changed and reports the
first test that fails (needs pytest in the same environment). The tests that only compare the
C++ core with the Python reference are left out, as the reference does not get the change.

``--mat DIR`` adds the problems of a directory of Maros-Meszaros ``.mat`` files with at most
``--mat-size`` variables and rows, each as a QP and as an LP. They need scipy.

The time ratio matters for the settings that only steer speed; it is noisy below about 10 %.

Settings that only the front end in Python reads are changed there; a solve that does not go
through them does not notice.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import nppro
from nppro.core import settings

ROOT = Path(__file__).resolve().parent.parent
from sweep_cases import FAMILIES, _answer, solve  # noqa: E402


def solve_mat(path: str, lp: bool) -> list[Any]:
    """Solve one ``.mat`` problem: ``[status, objective, Newton solves]``."""
    import scipy.io

    m = scipy.io.loadmat(path)
    low, up = (np.where(np.abs(v) > 9e19, np.sign(v) * np.inf, v).astype(float).ravel()
               for v in (m["l"], m["u"]))  # fmt: skip
    f = m["q"].astype(float).ravel()
    n = f.size
    A = m["A"].toarray().astype(float)[:-n]  # the last n rows are the bounds
    H = None if lp else m["P"].toarray().astype(float)
    problem = nppro.Problem(H, f, A, low[-n:], up[-n:], low[:-n], up[:-n])
    r = nppro.Solver(problem, nppro.Options(time_limit=20.0)).solve()
    return _answer(r)


def mat_cases(directory: Path, size: int) -> list[tuple[str, str]]:
    import scipy.io

    out = []
    for path in sorted(directory.glob("*.mat")):
        shape = next(s for name, s, _ in scipy.io.whosmat(path) if name == "A")
        if shape[1] <= size and shape[0] - shape[1] <= size:
            out += [("qp", str(path)), ("lp", str(path))]
    return out


FACTORS = (0.1, 10.0)
#: A result that changed more than this, relative, is another one.
OBJECTIVE_RTOL = 1e-6
NAMES = tuple(n for n in vars(settings) if n.isupper() and n != "INF")


def change(name: str, factor: float) -> None:
    """Multiply the setting ``name`` in the C++ core and in Python."""
    from nppro.core.backend import cpp

    if not hasattr(cpp, "scale_setting"):
        raise SystemExit("build with -C cmake.define.NPPRO_SWEEP=ON")
    cpp.scale_setting(name, factor)

    def scaled(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: scaled(x) for k, x in v.items()}
        if isinstance(v, tuple):
            return tuple(scaled(x) for x in v)
        return max(0, round(v * factor)) if isinstance(v, int) else v * factor

    old = getattr(settings, name)
    new = scaled(old)
    setattr(settings, name, new)
    if os.environ.get("NUMBA_DISABLE_JIT") == "1":  # the reference too: it reads its globals
        for module in list(sys.modules.values()):
            if module.__name__.startswith("nppro.") and getattr(module, name, None) is old:
                setattr(module, name, new)


def run_cases(cases: list[tuple[str, Any]]) -> list[list[Any]]:
    """Solve the cases with the settings as they are: ``[status, objective, Newton solves, s]``."""
    out = []
    for family, seed in cases:
        started = time.perf_counter()
        try:
            got = solve_mat(seed, family == "lp") if isinstance(seed, str) else solve(family, seed)
        except (ValueError, ArithmeticError) as refused:
            got = [type(refused).__name__, 0.0, 0]
        out.append([*got, time.perf_counter() - started])
    return out


def child(args: list[str], timeout: float) -> list[list[Any]] | str:
    """Run this script as a worker; return its results, or how it failed."""
    name, factor, cases = args
    cmd = [sys.executable, __file__, "--worker", name, factor]
    try:
        done = subprocess.run(cmd, input=cases, capture_output=True, text=True, timeout=timeout,
                              check=False)  # fmt: skip
    except subprocess.TimeoutExpired:
        return "timeout"
    if done.returncode != 0:
        return f"crash ({done.returncode})"
    result: list[list[Any]] = json.loads(done.stdout)
    return result


#: Tests that only read the sources, or are slow and ask nothing of a setting.
NOT_ASKED = ("test_golden", "test_backend", "test_architecture", "test_docs", "test_examples",
             "test_translation_lint")  # fmt: skip


def run_tests(name: str, factor: float, *what: str, consistent: bool = False) -> str | None:
    """Run the suite (or ``what``) with one setting changed: the first failing test, or ``None``.

    ``consistent``: with numba compiling nothing, so that the Python reference gets the change
    too and a test that compares the two cores does not fail for that alone.
    """
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-n", "2", "-p", "no:cacheprovider",
           "--color=no", *(what or (f"--ignore=tests/{t}.py" for t in NOT_ASKED))]  # fmt: skip
    env = os.environ | ({"NPPRO_SCALE": f"{name}:{factor}"} if name != "-" else {})
    if consistent:
        env["NUMBA_DISABLE_JIT"] = "1"
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
    try:
        out, _ = proc.communicate(timeout=300.0)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)  # the workers of pytest-xdist too
        proc.communicate()
        return "timeout"
    if proc.returncode == 0:
        return None
    failed = re.search(r"^(?:FAILED|ERROR) (\S+)", out, re.MULTILINE)
    return failed.group(1) if failed else f"pytest ended with {proc.returncode}"


def find_test(name: str) -> str | None:
    """A test that fails with the setting changed, and still does when both cores have it."""
    for factor in FACTORS:
        false: list[str] = []
        skipped = [f"--ignore=tests/{t}.py" for t in NOT_ASKED]
        while (test := run_tests(name, factor, *skipped, *false)) is not None:
            if "::" not in test or run_tests(name, factor, test, consistent=True) is not None:
                return f"x{factor}: {test}"
            false.append(f"--deselect={test}")
    # the tests written for single settings, some of which read the reference
    for factor in FACTORS:
        if (test := run_tests(name, factor, "tests/test_settings.py", consistent=True)) is not None:
            return f"x{factor}: {test}"
    return None


def ask_tests(names: tuple[str, ...], out: Path | None) -> int:
    """For each setting, find a test that fails when it is changed; list those without one."""
    if (broken := run_tests("-", 1.0)) is not None:
        raise SystemExit(f"the tests fail with the defaults: {broken}")
    witness: dict[str, str] = {}
    for name in names:
        if (test := find_test(name)) is not None:
            witness[name] = test
        print(f"{name:<24}{witness.get(name, '-')}", flush=True)
    if out:
        out.write_text(json.dumps(witness, indent=1) + "\n")
    print(f"no test notices: {[n for n in names if n not in witness] or 'none'}")
    return int(len(witness) < len(names))


def same(a: list[Any], b: list[Any]) -> bool:
    """Whether the result ``b`` is the result ``a``."""
    if a[0] != b[0]:
        return False
    return a[0] != "OPTIMAL" or abs(a[1] - b[1]) <= OBJECTIVE_RTOL * max(1.0, abs(a[1]))


def solved(r: list[Any]) -> bool:
    return r[0] in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seeds", type=int, default=150, help="cases of each family")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=None, help="these settings")
    ap.add_argument("--mat", type=Path, default=None, help="a directory of .mat problems")
    ap.add_argument("--mat-size", type=int, default=1000)
    ap.add_argument("--tests", action="store_true", help="find a failing test per setting")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--worker", nargs=2, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    warnings.simplefilter("ignore")

    if args.worker:
        name, factor = args.worker[0], float(args.worker[1])
        cases = json.load(sys.stdin)
        if name != "-":
            change(name, factor)
        json.dump(run_cases([(f, s) for f, s in cases]), sys.stdout)
        return 0

    limit = 900.0

    if args.tests:
        return ask_tests(tuple(args.only or NAMES), args.out)

    def worker(name: str, factor: float, cases: list[tuple[str, int]]) -> Any:
        got = child([name, str(factor), json.dumps(cases)], limit)
        print(f"{name} x{factor}: {got if isinstance(got, str) else 'done'}", file=sys.stderr)
        return got

    cases: list[tuple[str, Any]] = [(f, s) for f in FAMILIES for s in range(args.seeds)]
    if args.mat:
        cases += mat_cases(args.mat, args.mat_size)
    started = time.monotonic()
    base = worker("-", 1.0, cases)
    if isinstance(base, str):
        raise SystemExit(f"the defaults: {base}")
    # a trial that takes far longer than the defaults does not end: give it up
    limit = max(30.0, 5 * (time.monotonic() - started))
    trials = [(n, f) for n in (args.only or NAMES) for f in FACTORS]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda t: worker(t[0], t[1], cases), trials))

    total = sum(r[2] for r in base)
    rows = []
    print(f"{len(cases)} cases, {sum(map(solved, base))} solved, {total} Newton solves")
    print(
        f"{'setting':<24}{'factor':>7}{'lost':>6}{'won':>6}{'changed':>8}{'solves':>8}{'time':>7}"
    )
    for (name, factor), got in zip(trials, results, strict=True):
        if isinstance(got, str):
            print(f"{name:<24}{factor:>7}  {got}")
            rows.append({"setting": name, "factor": factor, "failed": got})
            continue
        lost = [i for i, (a, b) in enumerate(zip(base, got, strict=True))
                if solved(a) and not same(a, b)]  # fmt: skip
        won = sum(not solved(a) and solved(b) for a, b in zip(base, got, strict=True))
        changed = sum(a[2] != b[2] or not same(a, b) for a, b in zip(base, got, strict=True))
        ratio = sum(r[2] for r in got) / max(total, 1)
        spent = sum(r[3] for r in got) / max(sum(r[3] for r in base), 1e-9)
        print(f"{name:<24}{factor:>7}{len(lost):>6}{won:>6}{changed:>8}{ratio:>8.3f}{spent:>7.2f}",
              flush=True)  # fmt: skip
        rows.append({"setting": name, "factor": factor, "lost": len(lost), "won": won,
                     "changed": changed, "solves": ratio, "time": spent,
                     "lost_cases": [list(cases[i]) for i in lost[:50]]})  # fmt: skip
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
