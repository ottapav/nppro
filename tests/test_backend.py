"""The choice between numba and the C++ core, and the binding of the latter.

Where the package is built with the C++ core, the whole suite can run on it (``NPPRO_BACKEND=cpp``,
the job ``python-cpp`` in CI). Here is what that does not show: that both backends give the same
bits, and what the binding does with arrays it cannot work in and with an exception during a solve.
"""

from __future__ import annotations

import importlib.util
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

from golden_calls import Call, decode, read
from inside import JIT
from nppro import Options, Solver
from nppro.core import face, penalty, refinement, soft
from nppro.core.backend import _report
from nppro.core.prox import Weights
from nppro.core.soft import SoftRows
from nppro.core.workspace import INTERRUPT
from nppro.testing import random_lp

BUILT = importlib.util.find_spec("nppro.core._cpp_base") is not None
needs_cpp = pytest.mark.skipif(not BUILT, reason="the package is built without the C++ core")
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
    return importlib.import_module(f"nppro.core.{name}")


def _python(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, **env}, capture_output=True, text=True,
        check=False,
    )  # fmt: skip


def test_an_unknown_backend_is_refused() -> None:
    out = _python("import nppro", NPPRO_BACKEND="fortran")
    assert "NPPRO_BACKEND must be numba or cpp" in out.stderr


@pytest.mark.skipif(BUILT, reason="the package is built with the C++ core")
def test_a_missing_cpp_core_is_explained() -> None:
    assert "NPPRO_CPP=1" in _python("import nppro", NPPRO_BACKEND="cpp").stderr


@needs_cpp
def test_the_environment_chooses_the_core() -> None:
    show = "from nppro.core.backend import BACKEND, _cpp; print(BACKEND, _cpp and _cpp.__name__)"
    assert _python(show, NPPRO_BACKEND="numba").stdout.split() == ["numba", "None"]
    best = "_cpp_avx2" if _module("_cpp_base").has_avx2() else "_cpp_base"
    for isa, name in (("", best), ("base", "_cpp_base")):
        out = _python(show, NPPRO_BACKEND="cpp", NPPRO_ISA=isa).stdout.split()
        assert out == ["cpp", f"nppro.core.{name}"]


def _arguments(call: Call) -> dict[str, Any]:
    return {k: decode(v) for k, v in call["args"].items()}


def _call(module: Any, args: dict[str, Any]) -> Any:
    """Make the call in the C++ core; return what the reference returns."""
    given = [v for k, v in args.items() if k != "H0"]
    if "S" in args:
        numbers, weights = module.minimize_soft(*given)
        return _report(numbers), Weights(*weights)
    if "P" in args:
        numbers, shift = module.minimize_penalized(*given)
        return _report(numbers), shift
    return _report(module.minimize_refined(*given))


@needs_cpp
@pytest.mark.skipif(not JIT, reason="the compiled code is the reference")
@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("call", RECORDED, ids=lambda c: f"{c['function']}-{c['name']}")
def test_both_backends_give_the_same_bits(call: Call, name: str) -> None:
    ours, theirs = _arguments(call), _arguments(call)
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


@needs_cpp
def test_an_array_that_the_core_cannot_work_in_is_refused() -> None:
    # a silent copy would lose the result
    module, call = _module("_cpp_base"), SOLVES[0]
    args = _arguments(call)
    x = args["out"].x
    frozen = x.copy()
    frozen.flags.writeable = False
    for bad in (x.astype(np.float32), np.zeros(2 * x.size)[::2], frozen):
        with pytest.raises((TypeError, RuntimeError)):
            _call(module, {**args, "out": args["out"]._replace(x=bad)})
    with pytest.raises(TypeError, match="fields"):
        _call(module, {**args, "p": args["p"][:-1]})


@needs_cpp
@pytest.mark.skipif(sys.platform == "win32", reason="no timer signals")
def test_an_exception_during_a_solve_stops_it_and_is_passed_on() -> None:
    def handler(signum: int, frame: FrameType | None) -> None:
        raise RuntimeError("from the handler")

    module = _module("_cpp_base")
    e = Solver(random_lp(300, 400, seed=2)[0], Options(predict=False))._eng
    p = e.params._replace(interruptible=True)
    args = (e.H, e.w, e.weights, p, e.max_iter, e.scaling, e.raw, *e.tol_user)
    start = time.perf_counter()
    module.minimize_refined(*args)
    duration = time.perf_counter() - start
    e.w.x[:] = 0.0
    face.invalidate(e.w)
    previous = signal.signal(signal.SIGALRM, handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, duration / 4)
        with pytest.raises(RuntimeError, match="from the handler"):
            module.minimize_refined(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)
    assert e.w.cnt[INTERRUPT] == 1  # it was the solve that ran the handler, and it ended there
