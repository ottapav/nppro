"""Scaling, the map of presolve and the derivatives of the C++ port against the reference.

Random arguments in every storage and both precisions; every array, scratch included, must have the
same bits. How to run it: ``cpp_core.py``.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cpp_core import EACH, Draw, check, library, require_build, sparse, symmetric
from nppro import Problem
from nppro.convex._reference import ReferenceSolver as Solver
from nppro.convex.problem import sparse_copy
from nppro.core import metric, presolve_map, scaling, sensitivity
from nppro.core.arrays import DType, FloatArray
from nppro.core.presolve_map import EMPTY, KEPT, SINGLE, MapState, PresolveMap
from nppro.core.workspace import Workspace
from nppro.testing import random_lp, random_psd_qp, random_qp

require_build()

BOTH = pytest.mark.parametrize("dtype", [np.float32, np.float64])


# --------------------------------------------------------------------------------- the scaling
@EACH
@BOTH
def test_the_scaling(path: Path, dtype: DType) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(11), dtype)
    for _ in range(60):
        n, m = draw.size(1, 25), draw.size(0, 20)
        spread = float(draw.rng.choice([0.0, 2.0, 14.0]))  # decades, from none to clipped
        left, right = (10.0 ** (spread * draw.rng.uniform(-1.0, 1.0, k)) for k in (m, n))
        A: FloatArray = (left[:, None] * draw(m, n) * right).astype(dtype)
        H: FloatArray = (right[:, None] * symmetric(draw, n, n) * right).astype(dtype)
        f = draw(n) * dtype(draw.rng.choice([0.0, 1.0, 1e8]))
        thin = draw.rng.random((n, n)) < 0.3
        for h in (np.zeros((0, 0), dtype), H, sparse(H * (thin & thin.T), kappa=False)):
            for a in (A, sparse(A * (draw.rng.random((m, n)) < 0.3), kappa=False)):
                arrays = (np.ones(n), np.ones(m), np.zeros(n), np.zeros(m))
                check(lib, scaling, "_compute", (h, a, f, *arrays))
        D, E = (np.exp2(draw.rng.integers(-9, 9, k), dtype=dtype) for k in (n, m))
        check(lib, scaling, "apply_bounds", (D, E, draw(n), draw(n), draw(m), draw(m)))


@EACH
def test_the_nearest_power_of_two(path: Path) -> None:
    lib = library(path)
    middle = 2.0 ** (np.arange(-45, 46) + 0.5)
    for f in (middle, np.nextafter(middle, 0.0), np.nextafter(middle, np.inf)):
        for v in f:  # an LP without rows: only the cost is scaled, by the size of f
            arrays = (np.ones(1), np.ones(0), np.zeros(1), np.zeros(0))
            args = (np.zeros((0, 0)), np.zeros((0, 1)), np.array([v]), *arrays)
            check(lib, scaling, "_compute", args)


# --------------------------------------------------------------------------- the presolve map
def _map(draw: Draw, n: int, m: int, mr: int) -> PresolveMap:
    kinds = [EMPTY, SINGLE, KEPT] if mr else [EMPTY, SINGLE]
    kind = draw.rng.choice(kinds, m, p=[0.1, 0.4, 0.5] if mr else [0.2, 0.8]).astype(np.int8)
    target = np.where(kind == KEPT, draw.rng.integers(0, max(mr, 1), m), draw.rng.integers(0, n, m))
    scale = draw.rng.choice([1.0, -1.0, 0.5, -3.0, 0.7], m)
    return PresolveMap(kind, target.astype(np.int32), scale.astype(draw.dtype))


def _bounds(draw: Draw, k: int, near: float) -> tuple[FloatArray, FloatArray]:
    """Bounds from a small set of numbers, so that many are equal, and some cross by a little."""
    lo = draw.rng.integers(-3, 3, k) - near * draw.rng.random(k)
    hi = lo + draw.rng.integers(0, 4, k)
    lo[draw.rng.random(k) < 0.2] = -np.inf
    hi[draw.rng.random(k) < 0.2] = np.inf
    return lo.astype(draw.dtype), hi.astype(draw.dtype)


@EACH
@BOTH
def test_the_map_of_presolve(path: Path, dtype: DType) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(12), dtype)
    outcomes: Counter[int] = Counter()
    codes: Counter[int] = Counter()
    violated = 0
    for _ in range(3000):
        n, m, mr = draw.size(1, 6), draw.size(0, 7), draw.size(0, 4)
        pm = _map(draw, n, m, mr)
        ms = MapState(*(draw.rng.integers(-1, m + 1, k).astype(np.int32) for k in (n, n, mr, mr)))
        near = float(draw.rng.choice([0.0, 1e-7, 0.1]))
        lb, ub = _bounds(draw, n, near)
        lbA, ubA = _bounds(draw, m, near)
        if draw.rng.random() < 0.02:
            lb[0], ub[0] = 1.0, 0.0
        if m and draw.rng.random() < 0.02:
            lbA[0], ubA[0] = 1.0, 0.0
        original = (lb, ub, lbA, ubA)
        reduced = (draw(n), draw(n), draw(mr), draw(mr))
        tol = float(draw.rng.choice([1e-9, 1e-6, 0.3]))
        check(lib, presolve_map, "apply", (pm, ms, *original, *reduced, tol))
        outcome, index = presolve_map.apply(pm, ms, *original, *reduced, tol)
        outcomes[outcome] += 1
        if outcome != presolve_map.OK:
            check(lib, presolve_map, "farkas", (pm, ms, lbA, outcome, index, n, draw(n + m)))
            continue
        vx, vy, x, y = draw(n), draw(mr), draw(n), draw(m)
        check(lib, presolve_map, "postsolve_dual", (pm, ms, vx, vy, x, y))
        check(lib, presolve_map, "postsolve_ray", (pm, vx, vy, x, y))
        D, E = (np.exp2(draw.rng.integers(-3, 3, k), dtype=dtype) for k in (n, mr))
        for thin in (False, True):
            rows = draw(mr, n + 1)
            w = Workspace.allocate(n, mr, dtype, dense_a=not thin)
            if isinstance(w.A, np.ndarray) and not thin:
                w.A[:] = rows
            else:
                w = w._replace(A=sparse(rows, kappa=True))
            w.x[:] = draw(n + 1)
            scale = scaling.Scaling(D, E, 0.5)
            found = check(lib, presolve_map, "postsolve_primal", (pm, w, scale, *original))
            violated += found[0] > 0.0
        ws = draw.rng.choice([0, -1, 1, 2], n + 1 + mr).astype(np.int8)
        dep = draw.rng.integers(0, 6, mr).astype(np.int8)
        out = np.zeros(n + m, np.int8)
        check(lib, presolve_map, "postsolve_ws", (pm, ms, *original, ws, dep, n + 1, out))
        presolve_map.postsolve_ws(pm, ms, *original, ws, dep, n + 1, out)
        codes.update(out[n:].tolist())
    assert set(outcomes) == {0, 1, 2, 3, 4}
    assert set(codes) == {0, -1, 1, 2, 3}
    assert violated > 1000


# ----------------------------------------------------------------------------- the derivatives
def _problem(draw: Draw, storage: str) -> Problem:
    n, m = draw.size(2, 25), draw.size(1, 20)
    seed = draw.size(0, 10**6)
    if storage == "fit":
        C, d = draw(draw.size(1, 40), n), None
        d = draw(C.shape[0])
        return Problem(None, draw(n), draw(m, n), -1.0, 1.0, lbA=-1.0, ubA=1.0, C=C, d=d,
                       dtype=draw.dtype)  # fmt: skip
    kind = draw.rng.random()
    if kind < 0.4:  # a proximal loop
        problem, _ = random_psd_qp(n, m, rank=n // 2, seed=seed, dtype=draw.dtype)
    else:
        make: Any = random_lp if kind < 0.6 else random_qp
        problem, _ = make(n, m, seed=seed, dtype=draw.dtype)
    return sparse_copy(problem) if storage == "sparse" else problem


@EACH
@pytest.mark.parametrize(  # not all six: numba takes a while for each
    ("dtype", "storage"),
    [(np.float64, "dense"), (np.float32, "dense"), (np.float64, "sparse"), (np.float32, "fit")],
)
def test_the_derivatives(path: Path, dtype: DType, storage: str) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(13), dtype)
    ends: Counter[str] = Counter()
    for _ in range(60):
        solver = Solver(_problem(draw, storage))
        solver.solve()
        e = solver._eng
        w, n1, m = e.w, e.w.x.size, e.w.y.size
        if draw.rng.random() < 0.3:  # another face, also one without a solution
            some = np.flatnonzero(draw.rng.random(n1 + m) < 0.2)
            w.ws[some[some != n1 - 1]] = draw.rng.choice([0, -1, 1])
        elif draw.rng.random() < 0.1:
            w.ws[n1 - 1] = 0  # κ is not in H: there is no factor
        b, r = draw(n1), draw(m)
        b[-1] = 0.0
        if draw.rng.random() < 0.1:
            b[:], r[:] = 0.0, 0.0
        scratch = (draw(n1), draw(m), draw(n1), draw(m), draw(n1 + m))
        args = (e.H, w, float(e.weights.first), b, r, *scratch)
        residual = check(lib, sensitivity, "solve_face", args)
        ends["none" if residual < 0 else "zero" if residual == 0 else "solved"] += 1
        ends["refined"] += metric.rows(e.H) > 0
        products = (e.H, w.A, draw(n1), draw(m), draw(n1), draw(m))
        check(lib, sensitivity, "_add_products", products)
    assert all(ends[k] for k in ("none", "zero", "solved", "refined")), ends
