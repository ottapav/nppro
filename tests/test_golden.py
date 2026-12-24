"""Golden artifacts (MASTER_PLAN §7.4): the writer, the reader and the committed corpus.

The corpus in ``tests/golden/problems`` is what a C++ implementation is tested against: the
same data, the recorded status, objective, solution, multipliers and iteration count. Here
the Python/numba reference is held to its own record, so a change of behavior is a visible
decision (regenerate the corpus with ``python -m nppro.testing.golden tests/golden/problems``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from nppro import Problem, Result, Solver, Status
from nppro.testing import random_qp
from nppro.testing.golden import ENGINE_ONLY, FORMAT, make_corpus, read_problem, write_problem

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
    assert len(NAMES) >= 7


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


@pytest.mark.parametrize("name", NAMES)
def test_recorded_trace_is_consistent_with_the_manifest(name: str) -> None:
    manifest = json.loads((CORPUS / name / "manifest.json").read_text(encoding="utf-8"))
    trace = json.loads((CORPUS / name / "trace.json").read_text(encoding="utf-8"))["trace"]
    assert trace
    for it, nf, kk in trace:
        assert 0 <= it <= manifest["iterations"]
        assert 0 <= nf <= manifest["n"] + 1 and 0 <= kk <= manifest["m"]


@pytest.mark.skipif(
    os.environ.get("NPPRO_GOLDEN_TRACE") != "1",
    reason="compiles the reference with the trace in (about a minute per problem): "
    "set NPPRO_GOLDEN_TRACE=1",
)
@pytest.mark.parametrize("name", NAMES)
def test_trace_replays(name: str) -> None:
    from nppro.testing.golden_trace import check_trace

    check_trace(CORPUS / name)
