"""Golden artifacts of the face factor: recorded operation sequences (MASTER_PLAN §7.4, T1).

The face factor is the part of the solver a C++ port reproduces first (translation step T1,
bitwise on the kernels it is built from). An artifact is a directory with ``H.bin`` and
``A.bin`` (raw little-endian float64, ``A`` is ``m × (n+1)``: the last column is the Phase I
column ``κ``), and ``ops.json``: the sequence of operations applied to a freshly allocated
workspace with the codes the reference returned and, after every ``solve``, the direction,
its image under the metric and the multipliers as exact decimal ``repr`` of the floats.

Operations (one dict each, ``"op"`` and the arguments):

* ``reset``  – rebuild the factor of the working set;
* ``fix i`` / ``free i`` – remove or add variable ``i`` of the free set;
* ``add j`` / ``remove j`` – add or remove constraint row ``j``;
* ``solve g`` – the Newton direction for the gradient ``g`` (length ``n+1``).

``generate`` draws a valid random sequence from the live face (it only proposes operations
that apply), ``replay`` runs an artifact again and checks every recorded value bitwise.
It uses :mod:`nppro.core` only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from nppro.core import FIXED, FREE, LOWER, Workspace, face, workspace, wset

NF, K = workspace.NF, workspace.K

__all__ = ["generate", "make_face_corpus", "read_face_sequence", "replay", "write_face_sequence"]

FORMAT = 1
TAU = 1e-4
DEP_NONE_CODE = 0


class _Face:
    """A workspace, its data and the operations of the contract (float64)."""

    def __init__(self, H: np.ndarray | None, A: np.ndarray) -> None:
        m, n1 = A.shape
        self.n1 = n1
        self.m = m
        self.w = Workspace.allocate(n1 - 1, m, np.float64)
        assert isinstance(self.w.A, np.ndarray)
        self.w.A[:] = A
        self.hm = H is not None
        self.H = np.zeros((0, 0)) if H is None else np.ascontiguousarray(H, dtype=np.float64)
        if self.hm:
            self.w.ws[n1 - 1] = FIXED  # κ is never free with the H metric

    def free_set(self) -> list[int]:
        return sorted(int(self.w.perm[r]) for r in range(int(self.w.cnt[NF])))

    def row_set(self) -> list[int]:
        return sorted(int(self.w.rows[q]) for q in range(int(self.w.cnt[K])))

    def apply(self, op: dict[str, Any]) -> int:
        w, A, H = self.w, self.w.A, self.H
        kind = op["op"]
        if kind == "reset":
            return int(face.reset(H, A, w, 0.0, TAU))
        if kind == "fix":
            w.ws[op["i"]] = LOWER
            return int(face.fix_var(H, w, op["i"], TAU))
        if kind == "free":
            w.ws[op["i"]] = FREE
            return int(face.free_var(H, A, w, op["i"], 0.0))
        if kind == "add":
            wset.set_code(w, self.n1 + op["j"], wset.TO_UPPER)
            face._add_rows(A, w, TAU, self.hm, face.ROWS_NEW, 1, face.NO_COUNT)
            if w.rpos[op["j"]] < 0:
                return int(face.DEPENDENT)
            face._count(w)
            return int(face.OK)
        if kind == "remove":
            if w.rpos[op["j"]] < 0:
                return int(face.INVALID)
            w.ws[self.n1 + op["j"]] = FREE
            face.remove_rows(w)
            return int(face.OK)
        if kind == "solve":
            w.g[:] = np.asarray(op["g"], dtype=np.float64)
            face.newton_direction(H, A, w)
            return int(face.OK)
        raise ValueError(f"unknown operation {kind!r}")

    def solution(self) -> dict[str, list[list[float]]]:
        w = self.w
        nf, kk = int(w.cnt[NF]), int(w.cnt[K])
        return {
            "d": [[int(w.perm[r]), float(w.d[r])] for r in range(nf)],
            "hd": [[int(w.perm[r]), float(w.hd[r])] for r in range(nf)],
            "lam": [[int(w.rows[q]), float(w.lam[q])] for q in range(kk)],
        }


def _data(seed: int, n: int, m: int, hmetric: bool) -> tuple[np.ndarray | None, np.ndarray]:
    rng = np.random.default_rng(seed)
    H = None
    if hmetric:
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        H = np.asarray((q * np.exp(rng.uniform(0.0, np.log(30.0), n))) @ q.T)
        H = 0.5 * (H + H.T)
    A = rng.standard_normal((m, n + 1))
    for j in range(2, m, 4):  # some rows are combinations of earlier ones: DEPENDENT paths
        A[j] = rng.standard_normal(j) @ A[:j]
    return H, A


def generate(seed: int, n: int, m: int, hmetric: bool, steps: int) -> dict[str, Any]:
    """Draw a valid random sequence and record what the face returns."""
    H, A = _data(seed, n, m, hmetric)
    rng = np.random.default_rng(seed + 1)
    f = _Face(H, A)
    ops: list[dict[str, Any]] = []

    def run(op: dict[str, Any]) -> None:
        op["code"] = f.apply(op)
        if op["op"] == "solve":
            op.update(f.solution())
        ops.append(op)
        if op["code"] == int(face.BREAKDOWN):  # an update broke down: rebuild, as the engine does
            run({"op": "reset"})

    run({"op": "reset"})
    top = n if hmetric else n + 1
    for _ in range(steps):
        free = f.free_set()
        rows = f.row_set()
        pool = [("fix", i) for i in free] + [("free", i) for i in range(top) if i not in free]
        pool += [("add", j) for j in range(m) if f.w.ws[f.n1 + j] == FREE]
        pool += [("remove", j) for j in rows]
        if rng.random() < 0.3 or not pool:
            g = rng.standard_normal(n + 1)
            g[n] = 0.0
            run({"op": "solve", "g": [float(v) for v in g]})
            continue
        kind, idx = pool[int(rng.integers(len(pool)))]
        run({"op": kind, "i" if kind in ("fix", "free") else "j": idx})
        if kind == "free":  # dependent rows may become independent: release them, as the engine
            for j in range(m):
                if f.w.rpos[j] < 0 and f.w.ws[f.n1 + j] in (LOWER, FIXED, 1):
                    f.w.ws[f.n1 + j] = FREE
    return {"format": FORMAT, "seed": seed, "n": n, "m": m, "hmetric": hmetric, "ops": ops}


def write_face_sequence(directory: str | Path, name: str, seq: dict[str, Any]) -> Path:
    """Write ``seq`` (from :func:`generate`) as the artifact ``directory/name``."""
    out = Path(directory) / name
    out.mkdir(parents=True, exist_ok=True)
    H, A = _data(seq["seed"], seq["n"], seq["m"], seq["hmetric"])
    if H is not None:
        np.ascontiguousarray(H, dtype="<f8").tofile(out / "H.bin")
    np.ascontiguousarray(A, dtype="<f8").tofile(out / "A.bin")
    (out / "ops.json").write_text(json.dumps(seq, indent=1) + "\n", encoding="utf-8")
    return out


def read_face_sequence(path: str | Path) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
    """Read an artifact: ``H`` (or ``None``), ``A`` and the recorded sequence."""
    root = Path(path)
    seq = json.loads((root / "ops.json").read_text(encoding="utf-8"))
    if seq["format"] != FORMAT:
        raise ValueError(f"unknown golden face format {seq['format']}")
    n, m = seq["n"], seq["m"]
    A = np.fromfile(root / "A.bin", dtype="<f8").reshape(m, n + 1)
    H = np.fromfile(root / "H.bin", dtype="<f8").reshape(n, n) if seq["hmetric"] else None
    return H, A, seq


def replay(path: str | Path) -> int:
    """Run an artifact again; raise ``AssertionError`` at the first value that differs."""
    H, A, seq = read_face_sequence(path)
    f = _Face(H, A)
    for k, op in enumerate(seq["ops"]):
        rec = {key: v for key, v in op.items() if key not in ("code", "d", "hd", "lam")}
        code = f.apply(rec)
        assert code == op["code"], f"op {k} {rec['op']}: code {code} != {op['code']}"
        if op["op"] == "solve":
            got = f.solution()
            for key in ("d", "hd", "lam"):
                assert got[key] == op[key], f"op {k} solve: {key} differs"
    return len(seq["ops"])


def make_face_corpus(directory: str | Path) -> list[Path]:
    """Write the small corpus: with and without the ``H`` metric, with dependent rows."""
    cases = [
        ("face_h_8_5", 21, 8, 5, True, 60),
        ("face_h_12_8", 22, 12, 8, True, 80),
        ("face_id_8_5", 23, 8, 5, False, 60),
        ("face_id_12_7", 24, 12, 7, False, 80),
    ]
    return [
        write_face_sequence(directory, name, generate(seed, n, m, hm, steps))
        for name, seed, n, m, hm, steps in cases
    ]


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "tests/golden/face"
    for written in make_face_corpus(target):
        print(written)
