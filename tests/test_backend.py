"""The C++ core against its reference compiled by numba, and its binding.

The whole suite runs on the C++ core. Here is what that does not show: that both give the same
bits (these tests need ``NPPRO_BACKEND=numba``: the job ``reference`` in CI), that nothing is left
to numba, and what the binding does with arrays it cannot work in and with an exception during a
solve.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
import pytest

from golden_calls import Call, arguments, read
from inside import PARTS
from nppro import Options, Problem, Result, Solver, Status, presolve
from nppro.convex._reference import ReferenceSolver
from nppro.convex.problem import sparse_copy
from nppro.core import face, penalty, refinement, soft
from nppro.core.soft import SoftRows
from nppro.core.workspace import INTERRUPT
from nppro.testing import random_lp, random_qp

against_numba = pytest.mark.skipif(not PARTS, reason="needs NPPRO_BACKEND=numba")
MODULES = ["_cpp_base", "_cpp_avx2"]
CALLS = Path(__file__).parent / "golden" / "calls"
SOLVES = read(CALLS / "solve.json")
#: (Not the soft fit in single precision, for which numba would compile the whole loop once more.)
RECORDED = [
    c
    for name in ("solve", "penalty", "soft")
    for c in read(CALLS / f"{name}.json")
    if name != "soft" or c["name"] != "free_float32"
]


def _module(name: str) -> Any:
    if importlib.util.find_spec(f"nppro.core.{name}") is None:
        pytest.skip("built for one instruction set only")
    if name == "_cpp_avx2" and not _module("_cpp_base").has_avx2():
        pytest.skip("this processor has no AVX2")
    module = importlib.import_module(f"nppro.core.{name}")
    if not hasattr(module, "refinement"):
        pytest.skip("built without the functions of the reference")
    return module


def _python(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, **env}, capture_output=True, text=True,
        check=False,
    )  # fmt: skip


def test_an_unknown_backend_is_refused() -> None:
    out = _python("import nppro", NPPRO_BACKEND="fortran")
    assert "NPPRO_BACKEND must be cpp or numba" in out.stderr


def test_a_missing_cpp_core_is_explained() -> None:
    hide = "import sys; sys.modules['nppro.core._cpp_base'] = None; import nppro"
    assert "no compiled core" in _python(hide, NPPRO_BACKEND="cpp").stderr


def test_what_only_the_reference_has_is_refused() -> None:
    out = _python("import nppro", NPPRO_BACKEND="cpp", NPPRO_TRACE="1")
    assert "need NPPRO_BACKEND=numba" in out.stderr


def test_the_environment_chooses_the_core() -> None:
    show = "from nppro.core.backend import BACKEND, cpp; print(BACKEND, cpp and cpp.__name__)"
    assert _python(show, NPPRO_BACKEND="numba").stdout.split() == ["numba", "None"]
    default = "from nppro.core.backend import BACKEND; print(BACKEND)"
    environment = {k: v for k, v in os.environ.items() if k != "NPPRO_BACKEND"}
    default_core = subprocess.check_output([sys.executable, "-c", default], env=environment)
    assert default_core.split() == [b"cpp"]
    best = "_cpp_avx2" if _module("_cpp_base").has_avx2() else "_cpp_base"
    for isa, name in (("", best), ("base", "_cpp_base")):
        out = _python(show, NPPRO_BACKEND="cpp", NPPRO_ISA=isa).stdout.split()
        assert out == ["cpp", f"nppro.core.{name}"]


#: Runs everything the package calls, then checks that numba is not there and that no loop of the
#: reference ran in Python instead.
NO_LOOP = """
import ast, sys
from pathlib import Path
import nppro, nppro.core, all_paths

loops = set()
for path in Path(nppro.core.__file__).parent.glob("*.py"):
    for f in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(f, ast.FunctionDef) and f.decorator_list:
            marks = {getattr(d, "id", "") for d in f.decorator_list}
            if marks & {"jit", "jit_inline", "jit_entry"}:
                if any(isinstance(x, (ast.For, ast.While)) for x in ast.walk(f)):
                    loops.add((str(path), f.name))
assert len(loops) > 100
ran = set()

def watch(frame, event, arg):
    code = frame.f_code
    if event == "call" and (code.co_filename, code.co_name) in loops:
        ran.add(code.co_name)

sys.setprofile(watch)
all_paths.solve_all_paths(sparse=True)
sys.setprofile(None)
print(sorted(ran), "numba" in sys.modules)
"""


def test_the_cpp_core_leaves_nothing_to_numba_or_python() -> None:
    out = _python(NO_LOOP, NPPRO_BACKEND="cpp", PYTHONPATH=str(Path(__file__).parent))
    assert out.stdout.split() == ["[]", "False"], out.stderr


def _call(module: Any, args: dict[str, Any]) -> Any:
    """Make the call in the C++ core."""
    if "S" in args:
        return module.soft.minimize(*args.values())
    if "P" in args:
        return module.penalty.minimize(*args.values())
    return module.refinement.minimize_refined(*args.values())


@against_numba
@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("call", RECORDED, ids=lambda c: f"{c['function']}-{c['name']}")
def test_both_backends_give_the_same_bits(call: Call, name: str) -> None:
    ours, theirs = arguments(call), arguments(call)
    reference = (
        soft.minimize if "S" in ours
        else penalty.minimize if "P" in ours
        else refinement.minimize_refined
    )  # fmt: skip
    assert _call(_module(name), ours) == reference(*theirs.values())
    for a, b in zip(ours["out"], theirs["out"], strict=True):
        assert a.tobytes() == b.tobytes()
    for buffer in ("fbuf", "ibuf", "bbuf", "cnt"):
        assert getattr(ours["w"], buffer).tobytes() == getattr(theirs["w"], buffer).tobytes()
    if "S" in ours:
        for name in SoftRows._fields:
            a, b = getattr(ours["S"], name), getattr(theirs["S"], name)
            assert not isinstance(a, np.ndarray) or a.tobytes() == b.tobytes()


def history() -> list[str]:
    """Do everything a solver can do, on a few problems, and return the bits of all results."""
    bits: list[str] = []

    def keep(*arrays: Any) -> None:
        bits.extend(np.asarray(a).tobytes().hex() for a in arrays)

    def solve(s: Solver) -> Result:
        r = s.solve()
        keep(r.status.value, r.objective, r.x, r.lam_x, r.lam_A, r.working_set)
        return r

    rng = np.random.default_rng(5)
    n = 12
    size = 10.0 ** rng.uniform(-3, 3, n)  # there is something to scale
    for dtype, sparse in ((np.float64, False), (np.float64, True), (np.float32, False)):
        q, _ = random_qp(n, 8, seed=3, dtype=dtype)
        assert isinstance(q.H, np.ndarray) and isinstance(q.A, np.ndarray)
        # for presolve: a row with one entry, a parallel and an empty one
        A = np.vstack([q.A, 2.0 * np.eye(n)[:1], -3.0 * q.A[:1], np.zeros((1, n))]) * size
        p = Problem(
            q.H * size * size[:, None], q.f * size, A, q.lb / size, q.ub / size,
            lbA=np.r_[q.lbA, -1.0, -np.inf, 0.0], ubA=np.r_[q.ubA, 1.0, np.inf, 0.0], dtype=dtype,
        )  # fmt: skip
        p = sparse_copy(p) if sparse else p
        for s in (Solver(p), Solver(presolve(p))):
            solve(s)
            solve(s.update(f=0.5 * q.f * size))
            lb, ub = q.lb / size, q.ub / size
            lb[0], ub[0] = 2.0 / size[0], 3.0 / size[0]  # against the row with one entry
            r = solve(s.update(lb=lb, ub=ub))
            assert r.status is Status.INFEASIBLE
            keep(r.certificate)
        if dtype is np.float64:
            s = Solver(p)
            solve(s)
            g = s.gradient(rng.standard_normal(n))
            keep(g.f, g.lb, g.ub, g.lbA, g.ubA)
        if not sparse:
            solve(Solver(p).update_hessian(rng.standard_normal((2, n)), [1.0, 0.5]))
            C, d = rng.standard_normal((30, n)), rng.standard_normal(30)
            s = Solver(Problem(None, np.zeros(n), lb=-0.1, ub=0.1, C=C, d=d, dtype=dtype))
            solve(s)
            solve(s.update(d=2.0 * d))
            solve(s.add_rows(C[:3], d[:3]))
            solve(s.remove_rows(C[5:6], d[5:6]))
    return bits


@against_numba
def test_everything_around_a_solve_gives_the_same_bits() -> None:
    code = "import json, test_backend; print(json.dumps(test_backend.history()))"
    out = _python(code, NPPRO_BACKEND="cpp", PYTHONPATH=str(Path(__file__).parent))
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == history()


def test_an_array_that_the_core_cannot_work_in_is_refused() -> None:
    # a silent copy would lose the result
    module, call = _module("_cpp_base"), SOLVES[0]
    args = arguments(call)
    x = args["out"].x
    frozen = x.copy()
    frozen.flags.writeable = False
    for bad in (x.astype(np.float32), np.zeros(2 * x.size)[::2], frozen):
        with pytest.raises(TypeError, match="array"):
            _call(module, {**args, "out": args["out"]._replace(x=bad)})
    with pytest.raises(TypeError, match="fields"):
        _call(module, {**args, "p": args["p"][:-1]})


@pytest.mark.skipif(sys.platform == "win32", reason="no timer signals")
def test_an_exception_during_a_solve_stops_it_and_is_passed_on() -> None:
    def handler(signum: int, frame: FrameType | None) -> None:
        raise RuntimeError("from the handler")

    module = _module("_cpp_base")
    e = ReferenceSolver(random_lp(300, 400, seed=2)[0], Options(predict=False))._eng
    p = e.params._replace(interruptible=True)
    args = (e.H, e.H0, e.w, e.weights, p, e.max_iter, e.scaling, e.raw, e.wanted)
    start = time.perf_counter()
    module.refinement.minimize_refined(*args)
    delay = (time.perf_counter() - start) / 4
    previous = signal.signal(signal.SIGALRM, handler)
    try:
        # the first solve is the slower one: where the next ends before the timer, set it sooner
        for _ in range(8):
            e.w.x[:] = 0.0
            e.w.cnt[INTERRUPT] = 0
            face.invalidate(e.w)
            try:
                signal.setitimer(signal.ITIMER_REAL, delay)
                module.refinement.minimize_refined(*args)
            except RuntimeError as raised:
                message = str(raised)
                break
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            delay /= 2
        else:
            pytest.fail("no solve was stopped")
        assert message == "from the handler"
    finally:
        signal.signal(signal.SIGALRM, previous)
    assert e.w.cnt[INTERRUPT] == 1  # it was the solve that ran the handler, and it ended there
