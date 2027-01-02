"""New matrices in a solver: ``update(H=…, A=…)`` and low-rank changes, ``update_hessian``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import nppro
from inside import engine_run
from nppro import CsrMatrix, Options, Problem, Solver, Status, presolve
from nppro.convex._reference import ReferenceSolver
from nppro.core import face
from nppro.core.workspace import NF, K
from nppro.testing import random_qp


def _data(seed: int, n: int = 25, m: int = 15) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, n))
    a = rng.normal(size=(m, n))
    x = rng.normal(size=n)
    return {
        "H": q @ q.T / n + 0.2 * np.eye(n), "f": 3.0 * rng.normal(size=n), "A": a,
        "lb": x - 0.5, "ub": x + 0.5, "lbA": a @ x - 0.3, "ubA": a @ x + 0.3,
    }  # fmt: skip


def _same(solver: Solver, data: dict[str, Any], tol: float = 1e-7) -> nppro.Result:
    r = solver.solve()
    ref = Solver(Problem(**data)).solve()
    assert r.status is ref.status is Status.OPTIMAL, r.message
    np.testing.assert_allclose(r.x, ref.x, atol=tol)
    np.testing.assert_allclose(r.lam_A, ref.lam_A, atol=100 * tol)
    assert r.objective == pytest.approx(ref.objective, abs=1e-7 * (1 + abs(ref.objective)))
    return r


# ------------------------------------------------------------------ whole matrices
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_new_matrices_give_the_solution_of_a_new_solver(seed: int, sparse: bool) -> None:
    """An SQP-like sequence: ``H``, ``A`` and the bounds change a little at every step."""
    data, rng = _data(seed), np.random.default_rng(seed)

    def store(a: Any) -> Any:
        return CsrMatrix.from_dense(a) if sparse else a

    solver = Solver(Problem(**{**data, "H": store(data["H"]), "A": store(data["A"])}))
    solver.solve()
    for _ in range(5):
        q = 0.1 * rng.normal(size=(25, 3))
        da = 0.05 * rng.normal(size=(15, 25))
        data = {**data, "H": data["H"] + q @ q.T, "A": data["A"] + da}
        data["f"] = data["f"] + 0.1 * rng.normal(size=25)
        solver.update(H=store(data["H"]), A=store(data["A"]), f=data["f"])
        if Solver(Problem(**data)).solve().status is not Status.OPTIMAL:
            break
        r = _same(solver, data)
        assert r.phase1_iterations == 0


def test_an_lp_takes_a_new_a() -> None:
    lp: dict[str, Any] = {
        "H": None,
        "f": [-1.0, -1.0],
        "A": [[1.0, 2.0]],
        "lb": 0.0,
        "ub": 3.0,
        "ubA": 4.0,
    }
    solver = Solver(Problem(**lp))
    solver.solve()
    np.testing.assert_allclose(solver.update(A=[[2.0, 1.0]]).solve().x, [0.5, 3.0], atol=1e-9)
    with pytest.raises(ValueError, match="LP"):
        solver.update(H=np.eye(2))


def test_a_semidefinite_h_and_back() -> None:
    data = _data(1)
    solver = Solver(Problem(**data))
    solver.solve()
    flat = data["H"].copy()
    flat[:3], flat[:, :3] = 0.0, 0.0
    r = solver.update(H=flat).solve()
    ref = Solver(Problem(**{**data, "H": flat})).solve()
    assert r.status is ref.status is Status.OPTIMAL
    assert r.outer_iterations > 1
    assert r.objective == pytest.approx(ref.objective, abs=1e-6)
    r = solver.update(H=data["H"]).solve()
    assert r.outer_iterations == 1
    _same(solver, data)


@pytest.mark.parametrize("sparse", [False, True])
def test_a_zero_h_and_back(sparse: bool) -> None:
    """``H = 0`` is an LP (it was ignored up to 2.0.0), and the solver still takes another ``H``."""
    data = _data(4)

    def store(a: Any) -> Any:
        return CsrMatrix.from_dense(a) if sparse else a

    solver = Solver(Problem(**{**data, "H": store(data["H"])}))
    first = solver.solve().objective
    r = solver.update(H=store(0.0 * data["H"])).solve()
    linear: dict[str, Any] = {**data, "H": None}
    lp = Solver(Problem(**linear)).solve()
    assert r.status is lp.status is Status.OPTIMAL
    assert r.objective == pytest.approx(lp.objective, abs=1e-8)
    assert abs(r.objective - first) > 1e-3
    _same(solver.fork(), linear)
    if not sparse:
        v = np.ones(25)
        semidefinite = solver.fork().update_hessian(v).solve()
        ref = Solver(Problem(**{**data, "H": np.outer(v, v)})).solve()
        assert semidefinite.objective == pytest.approx(ref.objective, abs=1e-6)
        wide: dict[str, Any] = {**linear, "lb": -9.0, "ub": 9.0, "f": np.zeros(25)}
        wide |= {"A": np.zeros((0, 25)), "lbA": None, "ubA": None}
        free = Solver(Problem(**{**wide, "H": np.eye(25)}))
        free.update(H=0.0 * np.eye(25)).solve()  # all variables are free: the factor holds them
        free.update_hessian(np.eye(25)).update(f=data["f"])
        np.testing.assert_allclose(free.solve().x, np.clip(-data["f"], -9.0, 9.0), atol=1e-9)
    _same(solver.update(H=store(data["H"])), data)


def test_bad_matrices_change_nothing() -> None:
    data = _data(2)
    solver = Solver(Problem(**data))
    x = solver.solve().x.copy()
    a, h = data["A"], data["H"]
    for change, match in (
        ({"H": -h}, "semidefinite"), ({"A": a[:3]}, "rows"), ({"H": h[:3, :3]}, "shape"),
        ({"H": CsrMatrix.from_dense(h)}, "stay dense"), ({"A": CsrMatrix.from_dense(a)}, "stay"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            solver.update(**change)
        np.testing.assert_allclose(solver.solve().x, x, atol=1e-9)
    reduced = Solver(presolve(Problem(**data)))
    with pytest.raises(ValueError, match="presolved"):
        reduced.update(H=h)
    fit = Solver(Problem(None, np.zeros(2), C=np.eye(2), d=[1.0, 2.0]))
    with pytest.raises(ValueError, match="add_rows"):
        fit.update(H=np.eye(2))
    with pytest.raises(ValueError, match="add_rows"):
        fit.update_hessian([1.0, 0.0])


def test_a_fork_keeps_its_own_h_and_checkpoints_know_a() -> None:
    data = _data(3)
    solver = Solver(Problem(**data)).reserve_checkpoints(1)
    solver.solve()
    solver.checkpoint(0)
    other = solver.fork()
    v = np.ones(25)
    solver.update_hessian(v)
    _same(other, data)
    solver.rollback(0)  # the state of the checkpoint with the new H
    _same(solver, {**data, "H": data["H"] + np.outer(v, v)})
    solver.update(A=data["A"] * 1.01)
    with pytest.raises(ValueError, match="A changed"):
        solver.rollback(0)


# ------------------------------------------------------------------ low rank
@pytest.mark.parametrize("seed", range(8))
def test_the_face_factor_follows_the_change_of_h(seed: int) -> None:
    solver, rng = ReferenceSolver(Problem(**_data(seed))), np.random.default_rng(seed)
    solver.solve()
    w = engine_run(solver).w
    nF, kk = int(w.cnt[NF]), int(w.cnt[K])
    assert nF > kk > 0
    v = rng.normal(size=(3, 25))
    g = np.array([1.5, -0.02, 0.7])
    solver.update_hessian(v, g)
    assert (w.cnt[NF], w.cnt[K]) == (nF, kk)  # updated, not dropped
    n1 = w.x.size
    U = np.triu(w.W[:nF, :nF], 1) + np.eye(nF)
    D = np.diag(np.diag(w.W[:nF, :nF]))
    X = w.W[:nF, n1 : n1 + kk]
    S = np.triu(w.RS[:kk, :kk], 1) + np.eye(kk)
    free, rows = w.perm[:nF], w.rows[:kk]
    H = engine_run(solver).H
    assert isinstance(H, np.ndarray)
    np.testing.assert_allclose(U.T @ D @ U, H[np.ix_(free, free)], atol=1e-12)
    np.testing.assert_allclose(U.T @ D @ X, w.A_dense[np.ix_(rows, free)].T, atol=1e-12)
    schur = S.T @ np.diag(np.diag(w.RS[:kk, :kk])) @ S
    np.testing.assert_allclose(schur, X.T @ D @ X, atol=1e-10 * np.abs(schur).max())


@pytest.mark.parametrize("seed", range(5))
def test_quasi_newton_sequence_needs_no_rebuild(seed: int) -> None:
    """BFGS terms (one added, one taken away) with a warm start after each."""
    data, rng = _data(seed), np.random.default_rng(seed)
    target = _data(seed + 100)["H"]
    solver = Solver(Problem(**data))
    solver.solve()
    rebuilds = 0
    for _ in range(12):
        s = rng.normal(size=25)
        y, hs = target @ s, data["H"] @ s
        v, g = np.array([y, hs]), np.array([1.0 / (y @ s), -1.0 / (s @ hs)])
        data["H"] = data["H"] + (v.T * g) @ v
        data["H"] = 0.5 * (data["H"] + data["H"].T)
        r = _same(solver.update_hessian(v, g), data)
        rebuilds += r.refactorizations
    assert rebuilds <= 6


def test_a_change_that_is_not_convex_is_refused() -> None:
    data = _data(5)
    solver = Solver(Problem(**data))
    solver.solve()
    v = np.linalg.eigh(data["H"])[1][:, 0]
    with pytest.raises(ValueError, match="semidefinite"):
        solver.update_hessian(v, -5.0)
    _same(solver, data)
    with pytest.raises(ValueError, match="shape"):
        solver.update_hessian(np.ones(3))
    with pytest.raises(ValueError, match="dense H"):
        Solver(Problem(None, [1.0], lb=0.0)).update_hessian([1.0])


def test_from_semidefinite_to_definite() -> None:
    solver = Solver(Problem(np.diag([1.0, 0.0]), [-1.0, -1.0], ub=5.0))
    np.testing.assert_allclose(solver.solve().x, [1.0, 5.0], atol=1e-7)
    r = solver.update_hessian([0.0, 1.0]).solve()
    np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-9)
    assert r.outer_iterations == 1


def test_a_singular_change_is_refused_by_the_factor() -> None:
    """``change_metric`` refuses a downdate that would lose the factor's digits."""
    solver = ReferenceSolver(Problem(np.eye(3), [-1.0, 0.0, 0.0]), Options(scaling=False))
    solver.solve()
    v = np.array([1.0, 0.0, 0.0, 0.0])
    assert face.change_metric(engine_run(solver).w, v, -1.0) == face.BREAKDOWN


def test_a_column_major_matrix_is_held_row_major() -> None:
    problem, _ = random_qp(60, 20, seed=4)  # large enough for a sparse plan to be considered
    H, A = np.asarray(problem.H), np.asarray(problem.A)
    x = ReferenceSolver(problem).solve().x.copy()
    for order in ("C", "F"):
        solver = ReferenceSolver(
            Problem(np.array(H, order=order), problem.f, np.array(A, order=order), problem.lb,
                    problem.ub, problem.lbA, problem.ubA)
        )  # fmt: skip
        np.testing.assert_array_equal(solver.solve().x, x)
        solver.update(H=np.array(H, order=order), A=np.array(A, order=order))
        held = engine_run(solver).H
        assert isinstance(held, np.ndarray) and held.flags.c_contiguous
        np.testing.assert_allclose(solver.solve().x, x, atol=1e-9)
