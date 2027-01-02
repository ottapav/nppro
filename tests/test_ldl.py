"""The sparse Newton system of the prediction (``core/ldl.py``)."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from nppro import Options, Problem, Status, kkt_residuals
from nppro.convex._reference import ReferenceSolver as Solver
from nppro.core import data, ldl
from nppro.core.arrays import FloatArray


def _random(rng: np.random.Generator, m: int, n: int, density: float) -> FloatArray:
    out: FloatArray = np.where(rng.random((m, n)) < density, rng.normal(size=(m, n)), 0.0)
    return out


def _csr(M: FloatArray, kappa: bool) -> data.Csr:
    S = sp.csr_array(M)
    return data.from_rows(
        S.indptr.astype(np.int64), S.indices.astype(np.int64), S.data, M.shape[1], kappa
    )


def _system(seed: int, n: int, m: int, dtype: Any, qp: bool) -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    B = _random(rng, n, n, 1.5 / n)
    H = (B @ B.T).astype(dtype) if qp else np.zeros((0, 0), dtype)
    return H, _random(rng, m, n, 3.0 / n).astype(dtype)


def _graph(A: FloatArray) -> tuple[int, Any, Any, Any]:
    m, n = A.shape
    size, start = np.zeros(n + m, np.int64), np.zeros(n + m, np.int64)
    H = np.zeros((0, 0))
    A1 = np.hstack([A, np.zeros((m, 1))])
    total = int(ldl._count(H, A1, 0, n, m, size))
    adj = np.zeros(total + n + m, np.int32)  # the least room: the lists are moved together often
    ldl._fill(H, A1, 0, n, m, start, size, adj)
    return total, start, size, adj


@pytest.fixture
def always_sparse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a plan whenever it fits into the memory."""
    monkeypatch.setattr(ldl, "LDL_ENTRY_COST", 1e-3)


@pytest.mark.parametrize("seed", range(5))
def test_the_ordering_and_the_size_of_the_factor(seed: int) -> None:
    n, m = 70, 50
    A = _system(seed, n, m, np.float64, False)[1]
    N = n + m
    total, start, size, adj = _graph(A)
    order = np.zeros(N, np.int32)
    work = np.zeros(8 * N, np.int64)
    ldl._minimum_degree(N, start.copy(), size.copy(), adj.copy(), total, order, work)
    assert sorted(order.tolist()) == list(range(N))

    at, parent, flag, column = (np.zeros(N, np.int32) for _ in range(4))
    cost = ldl._tree(start, size, adj, order, at, parent, flag, column, np.inf)
    K = np.block([[np.eye(n), A.T], [A, -np.eye(m)]])
    filled = K[np.ix_(order, order)] != 0.0  # elimination on the pattern, node by node
    natural = K != 0.0
    for t in range(N):
        for pattern in (filled, natural):
            below = np.flatnonzero(pattern[t, t + 1 :]) + t + 1
            pattern[np.ix_(below, below)] = True
        assert column[t] == np.count_nonzero(filled[t, t + 1 :])
    assert cost == float(np.sum(column.astype(float) ** 2))
    assert column.sum() < 0.7 * np.count_nonzero(np.triu(natural, 1))
    limited = ldl._tree(start, size, adj, order, at, parent, flag, column, 3.0)
    assert limited == np.inf


@pytest.mark.usefixtures("always_sparse")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("qp", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_the_step_is_that_of_the_dense_matrix(seed: int, qp: bool, dtype: Any) -> None:
    n, m = 90, 60
    H, A = _system(seed, n, m, dtype, qp)
    rng = np.random.default_rng(100 + seed)
    W = np.zeros((n + 1, n + 1 + m), dtype)
    free = np.append(rng.random(n) < 0.7, False).astype(dtype)
    active = (rng.random(m) < 0.6).astype(dtype)
    g, sig = rng.normal(size=n + 1).astype(dtype), rng.uniform(1.0, 50.0, m).astype(dtype)
    steps = []
    for sparse in (False, True):
        M = _csr(H, False) if sparse and qp else H
        R = _csr(A, True) if sparse else np.hstack([A, np.zeros((m, 1), dtype)])
        plan = ldl.make_plan(M, R, n, W.size)
        assert plan.size > 0
        d = free.copy()
        assert ldl.newton(M, R, W, plan, 0.1, sig, active, g, d)
        steps.append(d)
    assert np.array_equal(steps[0], steps[1])  # the same operations in both storages
    F = np.flatnonzero(free)
    K = 0.1 * np.eye(n) + (A.T.astype(float) * (sig * active)) @ A
    if qp:
        K += H
    exact = np.zeros(n + 1)
    exact[F] = np.linalg.solve(K[np.ix_(F, F)], -g[F].astype(float))
    close = 1e-12 if dtype is np.float64 else 1e-4
    np.testing.assert_allclose(steps[0], exact, atol=close * np.abs(exact).max())


@pytest.mark.usefixtures("always_sparse")
def test_a_small_weight_next_to_a_large_penalty_costs_no_digits() -> None:
    n, m = 90, 60
    H, A = _system(3, n, m, np.float64, False)
    A1 = np.hstack([A, np.zeros((m, 1))])
    W = np.zeros((n + 1, n + 1 + m))
    plan = ldl.make_plan(H, A1, n, W.size)
    d = np.append(np.ones(n), 0.0)
    rho, sig = 1e-7, np.full(m, 1e4)
    g = np.append(A.T @ np.linspace(1.0, 2.0, m), 0.0)
    assert ldl.newton(H, A1, W, plan, rho, sig, np.ones(m), g, d)
    nu = sig * (A @ d[:n])
    left = np.abs(g[:n] + rho * d[:n] + A.T @ nu)
    size = np.abs(g[:n]) + rho * np.abs(d[:n]) + np.abs(A.T) @ (sig * (np.abs(A) @ np.abs(d[:n])))
    assert np.all(left <= 1e-14 * size)


@pytest.mark.usefixtures("always_sparse")
def test_an_indefinite_matrix_is_reported() -> None:
    n, m = 90, 60
    H, A = _system(1, n, m, np.float64, True)
    H = H - 100.0 * np.eye(n)
    A1 = np.hstack([A, np.zeros((m, 1))])
    W = np.zeros((n + 1, n + 1 + m))
    plan = ldl.make_plan(H, A1, n, W.size)
    d = np.append(np.ones(n), 0.0)
    assert not ldl.newton(H, A1, W, plan, 0.1, np.ones(m), np.zeros(m), np.ones(n + 1), d)


def test_the_choice_between_sparse_and_dense() -> None:
    n, m = 200, 100
    H, A = np.eye(n), _system(0, n, m, np.float64, False)[1]
    A1 = np.hstack([A, np.zeros((m, 1))])
    room = (n + 1) * (n + 1 + m)
    plan = ldl.make_plan(H, A1, n, room)
    assert plan[1] + ldl.NODE_VECTORS * (n + m) <= room
    assert plan.size == ldl.HEADER + ldl.NODE_ARRAYS * (n + m) + 1 + plan[1] + 2 * plan[2]
    assert ldl.make_plan(H, A1, n, int(plan[1])).size == 0  # no room for the vectors
    assert ldl.make_plan(H, np.ones((m, n + 1)), n, room).size == 0  # dense rows
    assert ldl.make_plan(np.ones((n, n)), A1, n, room).size == 0  # a dense H
    assert ldl.make_plan(H, A1[:0], n, room).size == 0  # no rows: nothing to predict


# ------------------------------------------------------------------ whole solves
def _problem(seed: int, qp: bool, n: int = 120, m: int = 80) -> Problem:
    """A feasible sparse problem with many active rows; dense storage."""
    rng = np.random.default_rng(seed)
    A = _random(rng, m, n, 4.0 / n)
    x = rng.uniform(-1.0, 1.0, n)
    H = np.diag(rng.uniform(0.5, 2.0, n)) if qp else None
    y = A @ x
    return Problem(H, 5.0 * rng.normal(size=n), A, -2.0, 2.0, y - 0.1, y + 0.1)


@pytest.mark.parametrize("qp", [False, True])
@pytest.mark.parametrize("seed", range(2))
def test_solves_agree_with_the_dense_matrix(
    seed: int, qp: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _problem(seed, qp)
    sparse = Solver(p)
    assert sparse._eng.w.plan.size > 0
    assert Solver(p, Options(predict=False))._eng.w.plan.size == 0
    monkeypatch.setattr(ldl, "LDL_ENTRY_COST", 1e9)
    dense = Solver(p)
    assert dense._eng.w.plan.size == 0
    a, b = sparse.solve(), dense.solve()
    assert a.status is b.status is Status.OPTIMAL
    assert a.objective == pytest.approx(b.objective, rel=1e-9)
    assert kkt_residuals(p, a.x, a.lam_x, a.lam_A).max < 1e-8
    assert a.events["prediction_solves"] > 0
    assert sparse.memory_footprint - dense.memory_footprint == sparse._eng.w.plan.nbytes


def test_the_plan_follows_new_matrices_and_copies() -> None:
    p, q = _problem(0, True), _problem(1, True)
    s = Solver(p)
    old = s._eng.w.plan
    s.solve()
    fork, loaded = s.fork(), pickle.loads(pickle.dumps(s))
    for other in (fork, loaded):
        assert np.array_equal(ldl._views(other._eng.w.plan).node, ldl._views(old).node)
        assert not np.shares_memory(other._eng.w.plan, old)
        r = other.update(f=q.f).solve()
        assert r.objective == pytest.approx(
            Solver(Problem(p.H, q.f, p.A, p.lb, p.ub, p.lbA, p.ubA)).solve().objective
        )
    s.update(A=q.A, H=q.H, f=q.f, lbA=q.lbA, ubA=q.ubA)  # other nonzeros
    assert not np.array_equal(s._eng.w.plan, old)
    r = s.solve()
    assert r.status is Status.OPTIMAL
    assert r.objective == pytest.approx(Solver(q).solve().objective, rel=1e-9)
    s.update_hessian(np.ones(p.n))  # H is full now
    assert s._eng.w.plan.size == 0
    assert s.solve().status is Status.OPTIMAL
