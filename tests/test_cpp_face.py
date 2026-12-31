"""The workspace, the face factor and the sparse factor of the C++ port against the reference.

Random sequences of operations on random faces, in every storage of ``H`` and ``A`` and in both
precisions. After each operation every buffer of the workspace, scratch included, must have the same
bits. How to run it: ``cpp_core.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cpp_core import EACH, Draw, call, check, library, metrics, require_build, sparse
from nppro.core import data, face, ldl, metric, workspace, wset
from nppro.core.arrays import DType, FloatArray
from nppro.core.data import Csr
from nppro.core.metric import Metric
from nppro.core.workspace import FIXED, FREE, LOWER, UPPER, Workspace

require_build()

ROUNDS = 12
STEPS = 10
CHANGES = {"reset", "transition", "fix_var", "free_var", "change_metric"}

BOTH = pytest.mark.parametrize("dtype", [np.float32, np.float64])


# ------------------------------------------------------------------------------ the workspace
@EACH
def test_the_port_finds_the_arrays_where_the_reference_has_them(path: Path) -> None:
    lib = library(path)
    out = np.zeros(80, dtype=np.int64)
    for n, m in ((0, 0), (1, 0), (3, 5), (40, 7), (7, 50), (60, 60)):
        for dense in (True, False):
            call(lib, "workspace.counts", (n, m, dense, out))
            assert tuple(out[:3]) == workspace._counts(n, m, dense), (n, m, dense)
            w = Workspace.allocate(n, m, dense_a=dense)
            if not dense:
                w = w._replace(A=sparse(np.ones((m, n + 1)), kappa=True))
            call(lib, "workspace.addresses", (w, out))
            views = {**w._asdict(), "A": data.values(w.A)}
            for name in ("prof", "plan", "fbuf", "ibuf", "bbuf"):
                del views[name]
            for at, (name, a) in zip(out, views.items(), strict=False):
                assert a.size == 0 or at == a.ctypes.data, (n, m, dense, name)


# ----------------------------------------------------------------------------- the working set
@EACH
@BOTH
def test_the_working_set(path: Path, dtype: DType) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(3), dtype)
    w = Workspace.allocate(6, 4, dtype)
    w.lo[:], w.hi[:] = -1.0, 1.0
    w.lo[[2, 8]] = 1.0  # equalities
    for k in range(w.ws.size):
        for code in (FREE, LOWER, UPPER, FIXED):
            check(lib, wset, "set_code", (w, k, code))
            check(lib, wset, "relabel", (w, k, code))
    for code in (FREE, LOWER, UPPER, FIXED):
        for dep in range(4):
            check(lib, wset, "public_code", (code, dep))
    for _ in range(200):
        lo, hi = sorted(draw(2))
        near = float(draw.rng.choice([0.0, 1e-9, 1e-3, -1e-3]))
        value = draw.dtype([lo, hi, draw(1)[0]][draw.size(0, 3)] + near)
        lo = lo if draw.rng.random() < 0.8 else dtype(-np.inf)
        hi = hi if draw.rng.random() < 0.8 else dtype(np.inf)
        tol = float(draw.rng.choice([1e-2, 1e-6]))
        check(lib, wset, "margin", (tol, lo if np.isfinite(lo) else value))
        check(lib, wset, "toward", (value, lo, hi, draw(1)[0], tol))
        check(lib, wset, "at_bound", (value, lo, hi, tol))


# ---------------------------------------------------------------------------- the face factor
def _rows(draw: Draw, m: int, n1: int) -> FloatArray:
    """Rows of ``A``, some of them in the span of the others, by anything down to rounding."""
    A = draw(m, n1)
    for j in range(1, m):
        if draw.rng.random() < 0.25:
            mix = draw.rng.standard_normal(j) * (draw.rng.random(j) < 0.3)
            A[j] = mix @ A[:j] + 10.0 ** draw.rng.uniform(-18, 0) * draw(n1)
    return A


def _problem(draw: Draw, H: Metric, n: int, by_rows: bool) -> Workspace:
    m = draw.size(1, 45)
    A = _rows(draw, m, n + 1)
    if by_rows:
        A *= draw.rng.random(A.shape) < 0.4
        w = Workspace.allocate(n, m, draw.dtype, dense_a=False)._replace(A=sparse(A, kappa=True))
    else:
        w = Workspace.allocate(n, m, draw.dtype)
        w.A_dense[:] = A
    w.x[:] = draw(n + 1)
    y = A @ w.x
    w.lo[:] = -abs(draw(w.lo.size)) - 0.1
    w.hi[:] = abs(draw(w.hi.size)) + 0.1
    w.lbA[:] = y + 0.01 * draw(m)  # so near that restore clips no variable for good
    w.ubA[:] = w.lbA + abs(draw(m))  # some are equalities
    w.y[:] = y
    if metric.rows(H) > 0:
        wset.set_code(w, n, FIXED)  # κ is not in H
    return w


def _change(draw: Draw, w: Workspace, share: float, kappa: bool) -> None:
    """Give a share of the constraints a new code; some rows get a history of dependence."""
    n1, m = w.x.size, w.y.size
    for k in np.flatnonzero(draw.rng.random(n1 + m) < share):
        if k == n1 - 1 and not kappa:
            continue
        free = draw.rng.random() < (0.7 if k < n1 else 0.4)
        wset.set_code(w, int(k), FREE if free else int(draw.rng.choice([LOWER, UPPER])))
    for j in range(m):
        if w.ws[n1 + j] != FREE and w.rpos[j] < 0 and draw.rng.random() < 0.3:
            w.dep[j] = draw.rng.integers(0, 4)


def _operations(draw: Draw, H: Metric, w: Workspace) -> Iterator[tuple[str, tuple[Any, ...]]]:
    """Operations that apply to the state ``w`` when they are drawn."""
    identity = metric.rows(H) == 0
    n1 = w.x.size
    rho = float(draw.rng.choice([0.0, 1e-6, 0.3]))
    _change(draw, w, 0.5, identity)
    yield "reset", (H, w.A, w, rho)
    for _ in range(STEPS):
        w.g[:] = draw(n1)
        yield "reduced_gradient", (w.A, w)  # a new gradient with the multipliers of the last solve
        yield "newton_direction", (H, w.A, w)
        yield "correction", (H, w.A, w)
        yield "shift", (w, float(draw.rng.choice([1.0, 0.3, 1e-3])))
        w.tmp[:] = 0.5 * w.g
        yield "correct_multipliers", (H, w)
        if w.cnt[workspace.K] > 0 and draw.rng.random() < 0.1:
            w.RS[0, 0] *= 0.01  # the factor does not fit its rows any more
            yield "newton_direction", (H, w.A, w)
            yield "reset", (H, w.A, w, rho)
        kind = draw.rng.random()
        if kind < 0.6:  # few changes: updates; many: a rebuild
            _change(draw, w, float(draw.rng.choice([0.03, 0.08, 0.5])), identity)
            yield "transition", (H, w.A, w, rho)
        elif kind < 0.7:
            w.ws[n1:][draw.rng.random(w.y.size) < 0.3] = FREE
            yield "remove_rows", (w,)
        elif kind < 0.8:
            i = draw.size(-1, n1 + 1)
            if 0 <= i < n1:
                w.ws[i] = LOWER
            yield "fix_var", (H, w, i)
        elif kind < 0.9:
            i = draw.size(-1, n1 + 1)
            if 0 <= i < n1 - 1:
                w.ws[i] = FREE
            yield "free_var", (H, w.A, w, i, rho)
        elif not identity:
            weight = float(draw.rng.choice([0.5, -1e-3, -0.5]))
            yield "change_metric", (w, draw(n1), weight)
            yield "invalidate", (w,)
        yield "forget_measured", (w,)
    if not identity:  # κ is not in H
        w.ws[n1 - 1] = FREE
        yield "reset", (H, w.A, w, rho)


@EACH
@BOTH
def test_the_face_factor(path: Path, dtype: DType) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(17), dtype)
    seen: dict[str, set[Any]] = {}
    for _ in range(ROUNDS):
        n = draw.size(1, 30)
        empty = np.zeros((0, 0), dtype=dtype)
        for H, size in [*metrics(draw), (empty, n)]:
            for by_rows in (False, True):
                w = _problem(draw, H, size, by_rows)
                for name, args in _operations(draw, H, w):
                    returned = check(lib, face, name, args)
                    getattr(face, name)(*args)  # on to the next state
                    if returned == face.BREAKDOWN and name in CHANGES:
                        face.invalidate(w)  # as a caller does before it goes on
                    seen.setdefault(name, set()).add(returned)
    public = {
        name
        for name, f in vars(face).items()
        if hasattr(f, "py_func") and f.__module__ == face.__name__ and not name.startswith("_")
    }
    assert public - {"row_active", "wants_factor"} == set(seen)  # those are parts of the others
    assert seen["reset"] == {face.OK, face.BREAKDOWN, face.INVALID}
    assert seen["fix_var"] | seen["free_var"] == {face.OK, face.BREAKDOWN, face.INVALID}
    assert seen["change_metric"] == {face.OK, face.BREAKDOWN}
    assert seen["correction"] >= {face.ON_ROWS, face.STEP}
    assert seen["newton_direction"] == {False, True}  # some factors do not fit their rows any more


# --------------------------------------------------------------------------- the sparse factor
def _patterns(draw: Draw) -> Iterator[tuple[FloatArray | Csr, FloatArray | Csr, int, int]]:
    """``H`` and ``A`` with few entries, dense and by compressed rows; also ``H = 0``."""
    n, m = draw.size(8, 70), draw.size(4, 60)
    share = float(draw.rng.choice([0.02, 0.05, 0.1]))
    half = draw(n, n) * (draw.rng.random((n, n)) < share / 2)
    H = np.asarray(half + half.T + np.diag(3.0 + abs(half + half.T).sum(1)), dtype=draw.dtype)
    A = np.asarray(draw(m, n + 1) * (draw.rng.random((m, n + 1)) < share), dtype=draw.dtype)
    A[np.arange(m), draw.rng.integers(0, n, m)] = 1.0
    A[:, n] = 0.0
    yield H, A, n, m
    yield sparse(H, kappa=False), sparse(A, kappa=True), n, m
    yield H, sparse(A, kappa=True), n, m
    yield np.zeros((0, 0), dtype=draw.dtype), A, n, m


@EACH
@BOTH
def test_the_sparse_factor(path: Path, dtype: DType) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(29), dtype)
    solved = []
    for _ in range(ROUNDS):
        for H, A, n, m in _patterns(draw):
            nh = metric.rows(H)
            N = n + m
            size, start = np.zeros(N, dtype=np.int64), np.zeros(N, dtype=np.int64)
            total = int(check(lib, ldl, "_count", (H, A, nh, n, m, size)))
            ldl._count(H, A, nh, n, m, size)
            room = draw.size(0, total + 1)  # with little of it, the lists are compressed
            adj = np.zeros(total + room + N, dtype=np.int32)
            check(lib, ldl, "_fill", (H, A, nh, n, m, start, size, adj))
            ldl._fill(H, A, nh, n, m, start, size, adj)
            gone = size * (draw.rng.random(N) < 0.7)
            scratch = np.zeros(8 * N, dtype=np.int64)
            check(lib, ldl, "_compress", (N, start, gone, adj, scratch[:N], total))
            order = np.zeros(N, dtype=np.int32)
            graph = (N, start.copy(), size.copy(), adj.copy(), total, order, scratch)
            check(lib, ldl, "_minimum_degree", graph)
            ldl._minimum_degree(*graph)
            rank, parent, flag, column = (np.zeros(N, dtype=np.int32) for _ in range(4))
            for most in (1e9, float(N)):
                nodes = (start, size, adj, order, rank, parent, flag, column, most)
                check(lib, ldl, "_tree", nodes)

            W = np.zeros((n + 1, n + 1 + 4 * N), dtype=dtype)
            plan = ldl.make_plan(H, A, n, W.size)
            if plan.size == 0:
                continue
            P = ldl._views(plan)
            rank[P.node] = np.arange(N)
            check(lib, ldl, "_place", (H, A, nh, n, m, rank, P))
            for _ in range(10):
                rho = float(draw.rng.choice([1e-12, 1e-8, 1e-3, 1.0]))
                sig = np.asarray(10.0 ** draw.rng.uniform(-2, draw.size(3, 14), m), dtype=dtype)
                active = np.asarray(draw.rng.random(m) < 0.6, dtype=dtype)
                free = np.asarray(draw.rng.random(n + 1) < 0.8, dtype=dtype)
                system = (H, A, W, plan, rho, sig, active, draw(n + 1), free)
                solved.append(check(lib, ldl, "newton", system))
    assert sum(solved) > len(solved) / 2
    assert dtype is np.float64 or not all(solved)  # some break down in single precision
