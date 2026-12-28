"""Golden artifacts: problems with recorded results, in a format a C++ test can read.

The Python/numba implementation is the reference of the C++ translation (MASTER_PLAN §7.4).
An artifact is a directory with raw little-endian arrays, row-major, one file each, and a
``manifest.json`` that names them and records the outcome of the reference solve. A reader
needs no numpy: the manifest gives the sizes and the dtype, the files are plain arrays.

Files: ``H.bin`` (n×n, absent for an LP), ``f.bin``, ``A.bin`` (m×n), ``lb.bin``, ``ub.bin``,
``lbA.bin``, ``ubA.bin`` (the data); instead of ``H`` for least squares ``C.bin`` (mc×n) with
``d.bin`` or the ranges ``lbC.bin``, ``ubC.bin`` and the largest forces ``wC.bin``; for
penalized bounds the weights ``wx.bin``, ``wA.bin``; and ``x.bin``, ``lam_x.bin``, ``lam_A.bin``,
``ws.bin`` (int8) (the result). ``manifest.json``: ``format``, ``name``, ``n``, ``m``,
``dtype``, ``status``, ``objective``, ``iterations``, ``phase1_iterations``, ``updates``,
``refactorizations``, ``stats`` and the ``nppro`` version.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from nppro import __version__
from nppro.convex.api import Solver
from nppro.convex.options import Options
from nppro.convex.problem import Problem
from nppro.convex.result import STAT_NAMES, Result, Status
from nppro.testing import random_lp, random_psd_qp, random_qp

__all__ = ["ENGINE_ONLY", "FORMAT", "make_corpus", "read_problem", "write_problem"]

FORMAT = 1
# the record is that of the active-set method itself: from the start point, no prediction
ENGINE_ONLY = Options(predict=False)

_DATA = ("H", "f", "A", "lb", "ub", "lbA", "ubA")
_OPTIONAL = ("C", "d", "lbC", "ubC", "wC", "wx", "wA")


def write_problem(directory: str | Path, name: str, problem: Problem, result: Result) -> Path:
    """Write ``problem`` and the reference ``result`` as the artifact ``directory/name``."""
    out = Path(directory) / name
    out.mkdir(parents=True, exist_ok=True)
    dt = problem.dtype
    files: dict[str, str] = {}

    def dump(key: str, array: np.ndarray, dtype: Any) -> None:
        np.ascontiguousarray(array, dtype=np.dtype(dtype).newbyteorder("<")).tofile(
            out / f"{key}.bin"
        )
        files[key] = f"{key}.bin"

    for key in _DATA + _OPTIONAL:
        value = getattr(problem, key)
        if value is not None and not (key == "H" and problem.C is not None):  # CᵀC is no data
            dump(key, value, dt)
    dump("x", result.x, dt)
    dump("lam_x", result.lam_x, dt)
    dump("lam_A", result.lam_A, dt)
    if result.working_set is not None:
        dump("ws", result.working_set, np.int8)
    manifest = {
        "format": FORMAT,
        "name": name,
        "nppro": __version__,
        "n": problem.n,
        "m": problem.m,
        "dtype": np.dtype(dt).name,
        "files": files,
        "status": result.status.name,
        "objective": float(result.objective),
        "iterations": result.iterations,
        "phase1_iterations": result.phase1_iterations,
        "updates": result.updates,
        "refactorizations": result.refactorizations,
        "stats": result.events,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def read_problem(path: str | Path) -> tuple[Problem, dict[str, Any], dict[str, np.ndarray]]:
    """Read an artifact: the problem, its manifest and the recorded ``x``, ``lam_x``, ``lam_A``."""
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != FORMAT:
        raise ValueError(f"unknown golden format {manifest['format']}")
    dt = np.dtype(manifest["dtype"])
    n, m = manifest["n"], manifest["m"]
    files = manifest["files"]

    def load(key: str, shape: tuple[int, ...], dtype: Any = dt) -> np.ndarray:
        raw = np.fromfile(root / files[key], dtype=np.dtype(dtype).newbyteorder("<"))
        return raw.astype(dtype).reshape(shape)

    shapes: dict[str, tuple[int, ...]] = {
        "H": (n, n), "C": (-1, n), "d": (-1,), "lbC": (-1,), "ubC": (-1,), "wC": (-1,),
        "wx": (n,), "wA": (m,),
    }  # fmt: skip
    given = {key: load(key, shape) for key, shape in shapes.items() if key in files}
    problem = Problem(
        given.pop("H", None), load("f", (n,)), load("A", (m, n)), load("lb", (n,)),
        load("ub", (n,)), load("lbA", (m,)), load("ubA", (m,)), dtype=dt.type, **given,
    )  # fmt: skip
    expected = {
        "x": load("x", (n,)),
        "lam_x": load("lam_x", (n,)),
        "lam_A": load("lam_A", (m,)),
    }
    return problem, manifest, expected


def make_corpus(directory: str | Path) -> list[Path]:
    """Write the small reference corpus: planted QP, semidefinite QP, LP and degenerate cases."""
    cases = {
        "qp_12_6": random_qp(12, 6, seed=11),
        "qp_30_20_eq": random_qp(30, 20, seed=12, equality_fraction=0.2),
        "qp_25_15_degenerate": random_qp(25, 15, seed=13, degenerate_fraction=0.3),
        "qp_20_10_illcond": random_qp(20, 10, seed=14, cond=1e6),
        "psd_20_10_rank12": random_psd_qp(20, 10, rank=12, seed=15),
        "lp_15_9": random_lp(15, 9, seed=16),
        "lp_25_18": random_lp(25, 18, seed=17),
    }
    problems = {name: problem for name, (problem, _) in cases.items()} | _families()
    paths = []
    for name, problem in problems.items():
        result = _solve(problem)
        paths.append(write_problem(directory, name, problem, result))
    return paths


def _families() -> dict[str, Problem]:
    """Return a least-squares fit, soft rows and penalized bounds: the loops around the engine."""
    rng = np.random.default_rng(18)
    n, mc = 8, 20
    C, d, f = rng.standard_normal((mc, n)), 2.0 * rng.standard_normal(mc), rng.standard_normal(n)
    A = rng.standard_normal((4, n))
    box = 0.3 + rng.random(n)
    H = C.T @ C / mc
    return {
        "fit_20x8": Problem(None, f, A, -box, box, lbA=-0.5, ubA=0.5, C=C, d=d),
        "soft_20x8": Problem(None, f, A, -box, box, lbA=-0.5, ubA=0.5, C=C, lbC=d - 0.5, ubC=d + 1),
        "robust_20x8": Problem(None, f, A, -box, box, lbA=-0.5, ubA=0.5, C=C, d=d, wC=0.8),
        "penalties_8_4": Problem(H, 2.0 * f, A, -box, box, lbA=-0.1, ubA=0.1,
                                 wx=np.where(np.arange(n) % 2 == 0, 0.5, np.inf), wA=0.2),
    }  # fmt: skip


def _solve(problem: Problem) -> Result:
    result = Solver(problem, ENGINE_ONLY).solve().copy()
    if result.status is not Status.OPTIMAL:
        raise RuntimeError(f"reference solve did not reach OPTIMAL: {result.status}")
    return result


assert len(STAT_NAMES) == 6  # the manifest records Result.events by these names


if __name__ == "__main__":
    target = Path(__file__).parent / "golden" / "problems"
    for written in make_corpus(target):
        print(written)
