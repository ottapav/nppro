"""Golden artifacts (MASTER_PLAN §7.4): the writer, the reader and the committed corpus.

The corpus in ``tests/golden/problems`` is what a C++ implementation is tested against: the
same data, the recorded status, objective, solution, multipliers and iteration count. Here
the Python/numba reference is held to its own record, so a change of behavior is a visible
decision (regenerate the corpus with ``python -m nppro.testing.golden tests/golden/problems``).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nppro import Problem, Result, Solver, Status
from nppro.core import engine
from nppro.testing import random_qp
from nppro.testing.golden import ENGINE_ONLY, FORMAT, make_corpus, read_problem, write_problem
from nppro.testing.golden_calls import Call, decode
from nppro.testing.golden_calls import read as read_calls
from nppro.testing.golden_calls import replay as replay_call

CORPUS = Path(__file__).parent / "golden" / "problems"
NAMES = sorted(p.name for p in CORPUS.iterdir() if p.is_dir()) if CORPUS.exists() else []


def _solve(problem: Problem) -> Result:
    return Solver(problem, ENGINE_ONLY).solve().copy()


def test_round_trip_is_bitwise(tmp_path: Path) -> None:
    problem, _ = random_qp(10, 5, seed=3, infinite_fraction=0.5)
    result = _solve(problem)
    path = write_problem(tmp_path, "case", problem, result)
    back, manifest, expected = read_problem(path)
    assert manifest["format"] == FORMAT
    assert manifest["status"] == "OPTIMAL"
    for name in ("H", "f", "A", "lb", "ub", "lbA", "ubA"):
        assert np.array_equal(getattr(back, name), getattr(problem, name)), name
    assert np.array_equal(expected["x"], result.x)
    assert np.array_equal(_solve(back).x, result.x)  # deterministic


def test_files_are_plain_little_endian_arrays(tmp_path: Path) -> None:
    problem, _ = random_qp(6, 3, seed=1)
    path = write_problem(tmp_path, "c", problem, _solve(problem))
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    n, m = manifest["n"], manifest["m"]
    assert (path / manifest["files"]["H"]).stat().st_size == 8 * n * n
    assert (path / manifest["files"]["A"]).stat().st_size == 8 * m * n
    assert (path / manifest["files"]["ws"]).stat().st_size == n + m


def test_unknown_format_is_rejected(tmp_path: Path) -> None:
    problem, _ = random_qp(5, 2, seed=1)
    path = write_problem(tmp_path, "c", problem, _solve(problem))
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    manifest["format"] = FORMAT + 1
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="format"):
        read_problem(path)


def test_make_corpus_is_deterministic(tmp_path: Path) -> None:
    first = make_corpus(tmp_path / "a")
    second = make_corpus(tmp_path / "b")
    assert [p.name for p in first] == [p.name for p in second]
    for a, b in zip(first, second, strict=True):
        ma = json.loads((a / "manifest.json").read_text(encoding="utf-8"))
        mb = json.loads((b / "manifest.json").read_text(encoding="utf-8"))
        assert ma == mb
        assert (a / "x.bin").read_bytes() == (b / "x.bin").read_bytes()


def test_the_corpus_exists() -> None:
    assert len(NAMES) >= 10
    assert {"fit_20x8", "soft_20x8", "penalties_8_4"} <= set(NAMES)  # the loops around the engine


@pytest.mark.parametrize("name", NAMES)
def test_reference_matches_its_record(name: str) -> None:
    problem, manifest, expected = read_problem(CORPUS / name)
    result = _solve(problem)
    assert result.status is Status[manifest["status"]]
    scale = max(1.0, abs(manifest["objective"]))
    assert abs(result.objective - manifest["objective"]) <= 1e-7 * scale
    np.testing.assert_allclose(result.x, expected["x"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(result.lam_x, expected["lam_x"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(result.lam_A, expected["lam_A"], atol=1e-5, rtol=1e-5)
    recorded = manifest["iterations"]
    assert abs(result.iterations - recorded) <= max(3, 0.3 * recorded)


# ------------------------------------------------------------------ face sequences and traces
FACE = Path(__file__).parent / "golden" / "face"
FACE_NAMES = sorted(p.name for p in FACE.iterdir() if p.is_dir()) if FACE.exists() else []


def test_the_face_corpus_exists() -> None:
    assert len(FACE_NAMES) >= 4


@pytest.mark.parametrize("name", FACE_NAMES)
def test_a_recorded_face_sequence_replays_bitwise(name: str) -> None:
    from nppro.testing.golden_face import read_face_sequence, replay

    assert replay(FACE / name) == len(read_face_sequence(FACE / name)[2]["ops"])


def test_the_face_corpus_covers_every_operation_and_a_failure() -> None:
    from nppro.testing.golden_face import read_face_sequence

    seen: set[tuple[str, int]] = set()
    for name in FACE_NAMES:
        seen |= {(o["op"], o["code"]) for o in read_face_sequence(FACE / name)[2]["ops"]}
    for op in ("reset", "fix", "free", "add", "remove", "solve"):
        assert (op, 0) in seen, op  # the success path of each operation
    assert any(code != 0 for _, code in seen), "no failure code is recorded"


def test_generated_sequences_are_deterministic(tmp_path: Path) -> None:
    from nppro.testing.golden_face import generate

    assert generate(5, 8, 5, True, 30) == generate(5, 8, 5, True, 30)


TRACED = [name for name in NAMES if (CORPUS / name / "trace.json").exists()]


@pytest.mark.parametrize("name", TRACED)
def test_recorded_trace_is_consistent_with_the_manifest(name: str) -> None:
    manifest = json.loads((CORPUS / name / "manifest.json").read_text(encoding="utf-8"))
    trace = json.loads((CORPUS / name / "trace.json").read_text(encoding="utf-8"))["trace"]
    assert trace and len(TRACED) >= 7
    for it, nf, kk in trace:
        assert 0 <= it <= manifest["iterations"]
        assert 0 <= nf <= manifest["n"] + 1 and 0 <= kk <= manifest["m"]


@pytest.mark.skipif(
    os.environ.get("NPPRO_GOLDEN_TRACE") != "1",
    reason="compiles the reference with the trace in (about a minute per problem): "
    "set NPPRO_GOLDEN_TRACE=1",
)
@pytest.mark.parametrize("name", TRACED)
def test_trace_replays(name: str) -> None:
    from nppro.testing.golden_trace import check_trace

    check_trace(CORPUS / name)


# ------------------------------------------------------------------ calls: kernels and solves
CALLS = Path(__file__).parent / "golden" / "calls"
KERNELS = [c for t in ("float64", "float32") for c in read_calls(CALLS / f"kernels_{t}.json")]
SOLVES = read_calls(CALLS / "solve.json")
PENALIZED = read_calls(CALLS / "penalty.json")
SOFT = read_calls(CALLS / "soft.json")


def _name(call: Call) -> str:
    return str(call["name"])


def _dtype(call: Call) -> str:
    """The precision of a call to a kernel (of its first array)."""
    arrays = [a for a in call["args"].values() if isinstance(a, dict)]
    return str(arrays[0]["dtype"]) if arrays else "any"


def test_every_kernel_is_recorded() -> None:
    from nppro.core import kernels

    source = ast.parse(Path(str(kernels.__file__)).read_text(encoding="utf-8"))
    functions = {f.name for f in source.body if isinstance(f, ast.FunctionDef)}
    functions = {name for name in functions if not name.startswith("_")}  # not parts of a kernel
    assert {c["function"].split(".")[1] for c in KERNELS} == functions


@pytest.mark.parametrize("call", KERNELS, ids=lambda c: f"{_name(c)}_{_dtype(c)}")
def test_a_kernel_gives_the_recorded_bits(call: Call) -> None:
    """Acceptance class A: the same arithmetic in the same order."""
    if _dtype(call) == "float32" and os.environ.get("NUMBA_DISABLE_JIT") == "1":
        pytest.skip("NumPy keeps float32 where the compiled code widens")
    assert replay_call(call) == call


def test_the_solves_cover_the_storages_the_precisions_and_the_ends() -> None:
    def metric(c: Call) -> str:
        H = c["args"]["H"]
        if "struct" in H:
            return str(H["struct"])
        return "none" if H["shape"][0] == 0 else "array"

    assert {metric(c) for c in SOLVES} == {"none", "array", "Csr", "Factor"}
    assert {c["args"]["w"]["fields"]["A"].get("struct", "array") for c in SOLVES} == {
        "array",
        "Csr",
    }
    assert {c["args"]["w"]["fields"]["f"]["dtype"] for c in SOLVES} == {"float64", "float32"}
    codes = {c["returns"]["fields"]["code"] for c in SOLVES}
    assert codes >= {engine.OPTIMAL, engine.SUBOPTIMAL, engine.MAX_ITER, engine.INFEASIBLE,
                     engine.UNBOUNDED}  # fmt: skip


def test_the_penalized_solves_cover_the_ends() -> None:
    codes = {c["returns"][0]["fields"]["code"] for c in PENALIZED}
    assert codes >= {engine.OPTIMAL, engine.MAX_ITER, engine.INFEASIBLE, engine.UNBOUNDED}


def test_the_soft_solves_cover_the_ends() -> None:
    codes = {c["returns"]["fields"]["code"] for c in SOFT}
    assert codes >= {engine.OPTIMAL, engine.MAX_ITER, engine.INFEASIBLE, engine.UNBOUNDED}


def _report(call: Call) -> tuple[dict[str, Any], float]:
    """The report of a call that solves a problem, and the constant of the penalties (or 0)."""
    returns = call["returns"]
    report, shift = returns if isinstance(returns, list) else (returns, 0.0)
    return report["fields"], shift


@pytest.mark.parametrize(
    "call", SOLVES + PENALIZED + SOFT, ids=lambda c: f"{c['function']}-{_name(c)}"
)
def test_a_solve_takes_the_recorded_path(call: Call) -> None:
    """Acceptance class C: the same verdict, working set and counts, the numbers to rounding."""
    got = replay_call(call)
    (want, shift), (have, got_shift) = _report(call), _report(got)
    assert (have["code"], have["has_cert"]) == (want["code"], want["has_cert"])
    assert have["counts"] == want["counts"]
    assert got["after"]["w"] == call["after"]["w"]
    if "S" in call["after"]:  # the soft rows that are fitted, and their targets
        assert got["after"]["S"]["active"] == call["after"]["S"]["active"]
        assert got["after"]["S"]["target"] == call["after"]["S"]["target"]
    digits = 1e-9 if call["args"]["w"]["fields"]["f"]["dtype"] == "float64" else 1e-3
    out, expected = decode(got["after"]["out"]), decode(call["after"]["out"])
    for name in ("x", "lam_x", "lam_A", "cert"):
        a, b = getattr(out, name), getattr(expected, name)
        size = max(1.0, float(np.max(np.abs(b), initial=0.0)))
        np.testing.assert_allclose(a, b, atol=digits * size, rtol=0.0, err_msg=name)
    objective = decode(want["measures"]).objective + shift
    assert decode(have["measures"]).objective + got_shift == pytest.approx(
        objective, rel=digits, abs=digits
    )


def test_the_format_of_the_calls_holds_every_value() -> None:
    from nppro.testing.golden_calls import encode

    x = np.array([[0.1, np.inf], [-np.inf, 5e-324]])
    back = decode(json.loads(json.dumps(encode(x))))
    assert back.dtype == x.dtype
    np.testing.assert_array_equal(back, x)
    w = np.array([1, -(2**31)], dtype=np.int32)
    np.testing.assert_array_equal(decode(encode(w)), w)


def test_an_unknown_format_of_calls_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "c.json").write_text('{"format": 99, "calls": []}')
    with pytest.raises(ValueError, match="format"):
        read_calls(tmp_path / "c.json")
