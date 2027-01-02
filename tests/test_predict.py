"""Prediction of the working set (``core/predict.py``): block changes of rows and bounds."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

import nppro
from inside import compiled_only, engine_run, python_only
from nppro import Options, Problem, Solver, Status, kkt_residuals, solve_ls
from nppro.convex._reference import ReferenceSolver
from nppro.core import face, predict, settings
from nppro.core.workspace import Workspace
from nppro.testing import random_lp, random_psd_qp, random_qp
from planted import add_redundant_rows

OFF = Options(predict=False)


def _dense_qp(n: int, m: int, seed: int) -> Problem:
    """QP with random dense rows ``|Ax| ≤ 1``, many of them active at the solution."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    h = (q * np.geomspace(1.0, 100.0, n)) @ q.T
    return Problem(
        h, 20.0 * rng.normal(size=n), rng.normal(size=(m, n)), -2.0, 2.0, -np.ones(m), np.ones(m)
    )


# ------------------------------------------------------------------ whole solves
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(("n", "m"), [(20, 8), (30, 60), (60, 40)])
def test_same_solution_with_far_fewer_iterations(n: int, m: int, seed: int) -> None:
    problem = _dense_qp(n, m, seed)
    a = Solver(problem).solve()
    b = Solver(problem, OFF).solve()
    assert a.status is b.status is Status.OPTIMAL
    np.testing.assert_allclose(a.x, b.x, atol=1e-8)
    np.testing.assert_allclose(a.lam_A, b.lam_A, atol=1e-6)
    assert kkt_residuals(problem, a.x, a.lam_x, a.lam_A).max < 1e-8
    assert b.events["prediction_solves"] == 0 < a.events["prediction_solves"]
    if n > 20:
        assert a.iterations + a.events["prediction_solves"] < b.iterations


def test_one_newton_solve_changes_many_rows() -> None:
    """150 rows, about 90 constraints active: far fewer solves than constraints."""
    r = Solver(_dense_qp(100, 150, 0)).solve()
    assert r.status is Status.OPTIMAL
    assert r.working_set is not None
    active = np.count_nonzero(r.working_set)
    assert active > 75
    assert r.iterations + r.events["prediction_solves"] < active / 3


@pytest.mark.parametrize("seed", range(20))
def test_planted_degenerate_redundant_and_equality_rows(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(3, 40)), int(rng.integers(1, 40))
    base, planted = random_qp(
        n, m, seed=seed, cond=1e4, active_fraction=0.8, degenerate_fraction=0.5 * (seed % 2),
        equality_fraction=0.2,
    )  # fmt: skip
    problem = add_redundant_rows(base, planted, rng, 5)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6 * (1 + np.max(np.abs(planted.x))))


@pytest.mark.parametrize("seed", range(8))
def test_semidefinite_hessian(seed: int) -> None:
    problem, _ = random_psd_qp(25, 15, rank=10, seed=seed)
    a = Solver(problem).solve()
    b = Solver(problem, OFF).solve()
    assert a.status is b.status is Status.OPTIMAL
    assert a.objective == pytest.approx(b.objective, abs=1e-6 * (1 + abs(b.objective)))


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("seed", [1, 12, 52, 53, 100, 249])
def test_multipliers_at_an_ill_conditioned_vertex(seed: int, warm: bool) -> None:
    """A point that misses its rows by 1e-10 there would give multipliers off by up to 0.5."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 45)), int(rng.integers(3, 40))
    problem, planted = random_qp(
        n, m, seed=seed, cond=1e4, active_fraction=1.0 if seed % 2 else 0.7
    )
    r = Solver(problem).solve(planted.x if warm else None)
    assert r.status is Status.OPTIMAL
    scale = 1.0 + float(np.abs(planted.lam_A).max())
    np.testing.assert_allclose(r.lam_A, planted.lam_A, atol=1e-4 * scale)


@pytest.mark.parametrize("kind", ["sparse", "float32", "least squares", "wide least squares"])
def test_every_storage(kind: str) -> None:
    problem = _dense_qp(30, 25, 1)
    h, f, a = problem.H, problem.f, problem.A
    assert isinstance(h, np.ndarray) and isinstance(a, np.ndarray)
    lo, hi = problem.lbA, problem.ubA
    bounds: dict[str, Any] = {"lb": -2.0, "ub": 2.0, "lbA": lo, "ubA": hi}
    tol = 1e-8
    if kind == "sparse":
        h = np.where(np.abs(h) > 1e-12, h, 0.0)
        r = nppro.solve_qp(sp.csr_array(h), f, sp.csr_array(a), **bounds)
        ref = Solver(problem, OFF).solve()
    elif kind == "float32":
        r = nppro.solve_qp(h, f, a, dtype=np.float32, **bounds)
        ref, tol = Solver(problem, OFF).solve(), 1e-3
    else:
        rng = np.random.default_rng(2)
        rows = 80 if kind == "least squares" else 12
        c, d = rng.normal(size=(rows, 30)), 5.0 * rng.normal(size=rows)
        extra = 0.0 if rows > 30 else 0.1  # a wide C needs some curvature for a unique solution
        if extra:
            c, d = np.vstack([c, extra * np.eye(30)]), np.r_[d, np.zeros(30)]
        r = solve_ls(c, d, A=a, **bounds)
        ref = nppro.solve_qp(c.T @ c, -c.T @ d, a, options=OFF, **bounds)
        tol = 1e-6
    assert r.status is ref.status is Status.OPTIMAL
    assert r.events["prediction_solves"] > 0
    np.testing.assert_allclose(r.x, ref.x, atol=tol)


@python_only  # one function of the core, which every compiled solve has inside
@pytest.mark.parametrize("seed", range(20))
def test_a_pass_with_limited_multipliers_is_exact(seed: int) -> None:
    """The cost of a penalized row is that of Huber: quadratic near its range, linear farther out.

    From a start far outside, where most rows are on the linear part, the pass ends at the
    minimizer over the box, and ``y`` has followed ``x``.
    """
    rng = np.random.default_rng(seed)
    n, m, limit = 6, 50, 0.5
    A, H = rng.normal(size=(m, n)), 0.01 * np.eye(n)
    d = A @ rng.normal(size=n) + 0.3 * rng.normal(size=m)
    d[:6] += 8.0 * rng.normal(size=6)
    e = engine_run(
        ReferenceSolver(Problem(H, np.zeros(n), A, -1.0, 1.0, d, d), Options(scaling=False))
    )
    w = e.w
    w.x[:] = 0.0
    w.fk[:] = 0.0
    w.cap[:] = limit
    sig, shift = np.ones(m), np.zeros(m)
    solves = predict._minimize_pass(
        e.H, w, 0.0, 1.0, e.params, sig, shift, np.zeros(m), np.zeros(m), 1e-10, 1e-10, 100
    )
    x = w.x[:n]
    np.testing.assert_allclose(w.y, A @ x, atol=1e-12)
    g = H @ x + A.T @ np.clip(A @ x - d, -limit, limit)
    np.testing.assert_allclose(x, np.clip(x - g, -1.0, 1.0), atol=1e-10)
    assert 0 < solves <= 15


@pytest.mark.parametrize("seed", range(4))
def test_penalized_rows_far_outside_cost_few_newton_solves(seed: int) -> None:
    """Least absolute deviations: at the start nearly every row is on the linear part."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(100, 10))
    d = A @ rng.normal(size=10) + rng.standard_t(2, size=100)
    problem = Problem(None, np.zeros(10), A, lbA=d, ubA=d, wA=1.0)
    a, b = Solver(problem).solve(), Solver(problem, OFF).solve()
    assert a.status is b.status is Status.OPTIMAL
    assert a.objective == pytest.approx(b.objective, rel=1e-9)
    assert a.events["newton_solves"] < 60


def test_a_warm_start_that_violates_rows_needs_no_phase_one() -> None:
    problem = _dense_qp(40, 60, 0)
    rng = np.random.default_rng(0)
    solver, cold = Solver(problem), 0
    cold = solver.solve().events["prediction_solves"]
    assert problem.lbA is not None and problem.ubA is not None
    lo, hi = problem.lbA.copy(), problem.ubA.copy()
    warm = []
    for _ in range(10):
        shift = 0.02 * rng.normal(size=60)
        lo, hi = lo + shift, hi + shift
        r = solver.update(lbA=lo, ubA=hi).solve()
        assert r.status is Status.OPTIMAL
        assert r.phase1_iterations == 0
        ref = Solver(Problem(problem.H, problem.f, problem.A, -2.0, 2.0, lo, hi), OFF).solve()
        np.testing.assert_allclose(r.x, ref.x, atol=1e-8)
        warm.append(r.events["prediction_solves"])
    assert np.mean(warm) < cold


def test_a_feasible_warm_start_goes_straight_to_the_engine() -> None:
    problem = _dense_qp(30, 20, 3)
    solver = ReferenceSolver(problem)
    solver.solve()
    r = solver.update(f=problem.f * 1.001).solve()
    assert r.status is Status.OPTIMAL
    assert r.events["prediction_solves"] == 0


def test_problems_without_rows_are_not_predicted() -> None:
    rng = np.random.default_rng(0)
    box = nppro.solve_qp(np.eye(5), rng.normal(size=5), lb=-0.1, ub=0.1)
    assert box.events["prediction_solves"] == 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_lps_are_predicted(dtype: type) -> None:
    few = many = 0
    for seed in range(5):
        problem, planted = random_lp(30, 40, seed=seed, dtype=dtype)
        r = Solver(problem).solve()
        off = Solver(problem, OFF).solve()
        assert r.status is off.status is Status.OPTIMAL
        rel = 1e-3 if dtype is np.float32 else 1e-8
        assert r.objective == pytest.approx(planted.objective, rel=rel)
        assert r.events["prediction_solves"] > 0
        few += r.iterations + r.phase1_iterations
        many += off.iterations + off.phase1_iterations
    assert 10 * few < many


@pytest.mark.parametrize("scale", [1e-5, 1.0, 1e5])
def test_the_prediction_of_an_lp_does_not_depend_on_units(scale: float) -> None:
    for seed in range(10):
        p, planted = random_lp(20, 25, seed=seed)
        bounds = p.lb, p.ub, p.lbA, p.ubA
        for q in (
            Problem(None, p.f * scale, p.A, *bounds),
            Problem(None, p.f, p.A, *(b * scale for b in bounds)),
        ):
            r = Solver(q).solve()
            assert r.status is Status.OPTIMAL
            assert r.objective == pytest.approx(scale * planted.objective, rel=1e-7)


def test_a_feasibility_problem_is_predicted() -> None:
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 20))
    b = A @ rng.normal(size=20)
    r = nppro.solve_lp(np.zeros(20), A=A, lbA=b - 0.1, ubA=b + 0.1)  # f = 0
    assert r.status is Status.OPTIMAL and r.phase1_iterations == 0
    assert np.all(np.abs(A @ r.x - b) <= 0.1 + 1e-9)


@compiled_only
def test_the_time_limit_holds_during_the_prediction() -> None:
    r = Solver(_dense_qp(200, 300, 0), Options(time_limit=1e-9)).solve()
    assert r.status is Status.TIME_LIMIT


def _nearly_linear(seed: int, n: int = 25, m: int = 30) -> Problem:
    """An LP with a small quadratic term of rank 3, in units that hide it (max|H| = 1e-4)."""
    p, _ = random_lp(n, m, seed=seed)
    v = np.random.default_rng(seed).normal(size=(3, n))
    h = v.T @ v
    return Problem(1e-4 * h / np.abs(h).max(), p.f, p.A, p.lb, p.ub, p.lbA, p.ubA)


def test_nearly_linear_problems_end_near_the_solution() -> None:
    few = many = 0
    for seed in range(8):
        problem = _nearly_linear(seed)
        a, b = Solver(problem).solve(), Solver(problem, OFF).solve()
        assert a.status is b.status is Status.OPTIMAL
        assert a.objective == pytest.approx(b.objective, rel=1e-8, abs=1e-8)
        few += a.iterations + a.phase1_iterations
        many += b.iterations + b.phase1_iterations
    assert 10 * few < many


@compiled_only
def test_a_degenerate_real_problem_is_predicted() -> None:
    """QSCAGR7 (Maros–Mészáros), nearly linear: 365 iterations before the weights adapted."""
    with np.load(Path(__file__).parent / "data" / "benchmarks" / "QSCAGR7.npz") as d:
        problem = Problem(d["H"], d["f"], d["A"], d["lb"], d["ub"], d["lbA"], d["ubA"])
        objective = float(d["obj"])
    r = Solver(problem, Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0)).solve()
    assert r.status is Status.OPTIMAL
    assert r.objective == pytest.approx(objective, rel=1e-7)
    assert r.phase1_iterations == 0 and r.iterations < 60


@python_only  # one function of the core, which every compiled solve has inside
@pytest.mark.parametrize("seed", range(10))
def test_a_pass_ends_where_a_full_newton_step_ends(seed: int) -> None:
    """No tolerance is needed: this one is below rounding, and small penalties give no floor."""
    rng = np.random.default_rng(seed)
    n, m = 12, 20
    root, A = rng.normal(size=(n, n)), rng.normal(size=(m, n))
    H = 1e4 * (root @ root.T + np.eye(n))
    f = 1e3 * rng.normal(size=n)  # most variables end inside the box
    e = engine_run(
        ReferenceSolver(
            Problem(H, f, A, -1.0, 1.0, -np.ones(m), np.ones(m)), Options(scaling=False)
        )
    )
    w = e.w
    w.x[:] = 0.0
    w.fk[:] = w.f
    sig = 1e-3 * np.ones(m)
    solves = predict._minimize_pass(
        e.H, w, 0.0, 1.0, e.params, sig, np.zeros(m), np.zeros(m), np.zeros(m), 1e-300, 1e-300, 1000
    )
    assert 0 < solves < 30
    x = w.x[:n]
    y = A @ x
    g = H @ x + f + A.T @ (sig * (y - np.clip(y, -1.0, 1.0)))
    np.testing.assert_allclose(x, np.clip(x - g / 1e4, -1.0, 1.0), atol=1e-9)


@python_only
def test_a_row_that_rounding_puts_on_its_bound_counts() -> None:
    """``½‖x − 1‖²`` with the row ``x₁ + x₂ ≤ 0.2`` as a stiff penalty: its value rounds to 0.2.

    That does not show that the row counts. Without it in the Newton matrix, the step to ``x = 1``
    comes again and again, and the search never leaves the bound.
    """
    problem = Problem(np.eye(2), -np.ones(2), np.ones((1, 2)), -5.0, 5.0, -np.inf, 0.2)
    e = engine_run(ReferenceSolver(problem, Options(scaling=False)))
    w = e.w
    w.x[:] = 0.0
    w.fk[:] = w.f
    solves = predict._minimize_pass(
        e.H, w, 0.0, 1.0, e.params, np.array([1e17]), np.zeros(1), np.zeros(1), np.zeros(1),
        1e-9, 1e-9, 50,
    )  # fmt: skip
    assert solves < 5
    np.testing.assert_allclose(w.x[:2], 0.1, atol=1e-15)


@pytest.mark.parametrize("limit", [20, 60, 200])
def test_the_prediction_leaves_the_engine_its_share_of_the_limit(limit: int) -> None:
    with np.load(Path(__file__).parent / "data" / "benchmarks" / "QSCAGR7.npz") as d:
        problem = Problem(d["H"], d["f"], d["A"], d["lb"], d["ub"], d["lbA"], d["ubA"])
    r = ReferenceSolver(problem, Options(max_iter=limit)).solve()
    assert r.events["prediction_solves"] <= settings.PREDICT_SHARE * limit
    assert r.events["newton_solves"] <= limit


@python_only
@pytest.mark.parametrize("seed", range(10))
def test_only_a_proof_calls_the_rows_inconsistent(seed: int) -> None:
    """The row ``Σx = b`` in the box ``|x| ≤ 1`` is out of reach only for ``|b| > n``.

    At the corner ``x = -1`` it is violated either way: standing there proves nothing.
    """
    n = 5
    rng = np.random.default_rng(seed)
    A = np.vstack([np.ones(n), rng.normal(size=n)])
    for b, impossible in ((n + 0.5, True), (n - 0.5, False)):
        e = engine_run(
            ReferenceSolver(
                Problem(np.eye(n), np.zeros(n), A, -1.0, 1.0, [b, -50.0], [np.inf, 50.0]),
                Options(scaling=False),
            )
        )
        w = e.w
        w.x[:n] = -1.0
        w.y[:] = A @ w.x[:n]
        assert bool(predict._inconsistent(w, np.full(2, 1e3), 1e-9)) == impossible
        w.cap[:] = 10.0  # a penalized row may be violated
        assert not predict._inconsistent(w, np.full(2, 1e3), 1e-9)


def test_infeasible_problems_are_given_up_when_that_is_proved() -> None:
    rng = np.random.default_rng(3)
    n, m = 40, 60
    A = rng.normal(size=(m, n))
    y = A @ rng.uniform(-0.5, 0.5, n)
    lo, hi = y - rng.uniform(0, 1, m), y + rng.uniform(0, 1, m)
    rows = np.vstack([A, A[0] + A[1]])  # its largest value is hi[0] + hi[1]
    problem = Problem(
        np.eye(n), rng.normal(size=n), rows, -3.0, 3.0,
        np.r_[lo, hi[0] + hi[1] + 0.1], np.r_[hi, np.inf],
    )  # fmt: skip
    r = Solver(problem).solve()
    assert r.status is Status.INFEASIBLE
    assert r.certificate is not None


def _passes(monkeypatch: pytest.MonkeyPatch, problem: Problem, stop: int = 1000) -> list[Any]:
    """Solve and return ``(ρ, σ, tolerance, x at the end)`` of every pass; pass ``stop`` fails."""
    seen: list[Any] = []
    solve = predict._minimize_pass

    def observed(H: Any, w: Any, rho: float, pen: float, p: Any, sig: Any, *rest: Any) -> int:
        solves = -1 if len(seen) == stop else int(solve(H, w, rho, pen, p, sig, *rest))
        seen.append((rho, sig.copy(), rest[3], w.x.copy()))
        if solves < 0:
            w.x[:] = np.nan
        return solves

    monkeypatch.setattr(predict, "_minimize_pass", observed)
    assert Solver(problem).solve().status is Status.OPTIMAL
    return seen


@python_only
def test_a_point_far_from_its_rows_gets_no_face(monkeypatch: pytest.MonkeyPatch) -> None:
    """A face factor costs several Newton solves: 2 of 3 were built in vain at 400 x 400."""
    misses: list[float] = []
    reset, violation = face.reset, predict._violation
    last = [0.0]

    def measured(w: Any) -> float:
        last[0] = float(violation(w))
        return last[0]

    def counted(*args: Any) -> int:
        misses.append(last[0])
        return int(reset(*args))

    monkeypatch.setattr(predict, "_violation", measured)
    monkeypatch.setattr(face, "reset", counted)
    n = 40
    for seed in range(3):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        h = (q * np.geomspace(1.0, 100.0, n)) @ q.T
        A, one = rng.normal(size=(n, n)), np.ones(n)
        p = Problem(h, 20.0 * rng.normal(size=n), A, -2.0, 2.0, -one, one)
        misses.clear()
        assert Solver(p).solve().status is Status.OPTIMAL
        assert misses
        assert misses[0] <= 0.1  # (later ones are of the engine)


@python_only
@pytest.mark.parametrize("kind", ["lp", "semidefinite", "definite"])
def test_the_penalties_never_fall_and_the_proximal_weight_never_grows(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # what the convergence of the passes rests on: no pass moves away from a solution
    problem = {
        "lp": lambda: random_lp(12, 9, seed=3)[0],
        "semidefinite": lambda: random_psd_qp(12, 8, rank=5, seed=4)[0],
        "definite": lambda: random_qp(12, 9, seed=5)[0],
    }[kind]()
    seen = _passes(monkeypatch, problem)
    assert len(seen) >= 2
    for (rho, sig, tol, _), (rho_next, sig_next, tol_next, _) in pairwise(seen):
        assert rho_next <= rho and tol_next <= tol
        assert np.all(sig_next >= sig)
        assert rho_next >= rho * settings.PREDICT_SHRINK * (1.0 - 1e-15)
        assert np.all(sig_next <= sig * settings.PREDICT_GROWTH * (1.0 + 1e-15))


@python_only
@pytest.mark.parametrize("stop", [0, 2])
def test_a_pass_that_cannot_be_solved_ends_the_prediction(
    stop: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # nothing is taken from it: the engine goes on from the last pass that was solved
    seen = _passes(monkeypatch, random_lp(12, 9, seed=3)[0], stop)
    assert len(seen) == stop + 1


# ------------------------------------------------------------------ the parts
def _workspace(n: int, m: int, seed: int) -> tuple[Workspace, np.ndarray, np.ndarray]:
    """Workspace with random data and the (n', n') Hessian padded for the κ slot."""
    rng = np.random.default_rng(seed)
    w = Workspace.allocate(n, m)
    q = rng.normal(size=(n, n))
    h = q @ q.T + np.eye(n)
    w.A_dense[:, :n] = rng.normal(size=(m, n))
    w.lb[:n], w.ub[:n] = -1.0, 1.0
    w.lbA[:], w.ubA[:] = -0.5, 0.5
    return w, h, rng.uniform(0.5, 2.0, m)


def _held(w: Workspace, nF: int) -> np.ndarray:
    """``UᵀDU`` of the factor, in the order of the variables (zero outside)."""
    W = w.W[:nF, :nF]
    u = np.triu(W, 1) + np.eye(nF)
    out = np.zeros((w.x.size, w.x.size))
    f = w.perm[:nF]
    out[np.ix_(f, f)] = u.T @ np.diag(np.diag(W)) @ u
    return out


def test_updates_of_the_newton_matrix_match_a_rebuild() -> None:
    n, m = 40, 60
    w, h, sig = _workspace(n, m, 0)
    rng = np.random.default_rng(1)
    active = (rng.random(m) < 0.5).astype(float)
    free = np.r_[(rng.random(n) < 0.7).astype(float), 0.0]
    held, work = active.copy(), np.zeros(2 * (n + 1))

    def fill() -> int:
        f = np.flatnonzero(free)
        w.pos[:] = -1
        w.perm[: f.size] = f
        w.pos[f] = np.arange(f.size)
        return int(f.size)

    nF = fill()
    assert predict._build(h, w.A, w, 0.1, 1.0, sig, active, nF)
    updated = 0
    for _ in range(30):
        for flags, size in ((active, m), (free, n)):
            k = rng.integers(size, size=2)
            flags[k] = 1.0 - flags[k]
        nF = predict._update(h, w.A, w, 0.1, sig, active, held, free, nF, work)
        if nF < 0:
            nF = fill()
            assert predict._build(h, w.A, w, 0.1, 1.0, sig, active, nF)
            held[:] = active
            continue
        updated += 1
        a = w.A_dense[:, :n]
        want = (h + 0.1 * np.eye(n) + (a.T * (sig * active)) @ a) * np.outer(free[:n], free[:n])
        np.testing.assert_allclose(_held(w, nF)[:n, :n], want, atol=1e-10 * np.abs(want).max())
    assert updated > 20


@pytest.mark.parametrize("m", [12, 90])  # fewer rows than variables, and several blocks of rows
def test_kept_products_follow_rows_variables_and_penalty(m: int) -> None:
    n = 30
    w, h, sig = _workspace(n, m, 0)
    rng = np.random.default_rng(1)
    active = (rng.random(m) < 0.5).astype(float)
    free = rng.random(n) < 0.7
    a = w.A_dense[:, :n]
    penalty, kept = 1.0, 0
    # rows and variables that change: none, few, and as many as there are
    for rows, variables in [(0, 0), (1, 0), (0, 3), (2, 5), (m, n), (1, 1), (m // 2, 0), (1, 2)]:
        flip = rng.choice(m, rows, replace=False)
        active[flip] = 1.0 - active[flip]
        flip = rng.choice(n, variables, replace=False)
        free[flip] = ~free[flip]
        f = np.flatnonzero(free)
        w.pos[:] = -1
        w.perm[: f.size], w.pos[f] = f, np.arange(f.size)
        assert predict._build(h, w.A, w, 0.1, penalty, penalty * sig, active, f.size)
        want = h + 0.1 * np.eye(n) + (a.T * (penalty * sig * active)) @ a
        want *= np.outer(free, free)
        np.testing.assert_allclose(_held(w, f.size)[:n, :n], want, atol=1e-12 * abs(want).max())
        np.testing.assert_array_equal(np.sort(w.perm[: f.size]), f)
        np.testing.assert_array_equal(w.pos[w.perm[: f.size]], np.arange(f.size))
        np.testing.assert_array_equal(w.rpos >= 0, active != 0.0)
        kept += not np.array_equal(w.perm[: f.size], f)  # variables that stayed come first
        penalty *= 10.0
    assert kept > 0


@python_only
def test_products_are_formed_anew_after_a_face_in_vain(monkeypatch: pytest.MonkeyPatch) -> None:
    """A face marks its own rows, so after one that is given up no row is in the products."""
    products, reset = predict._products, face.reset
    log = []

    def checked(
        A: np.ndarray, w: Workspace, penalty: float, sig: np.ndarray, active: np.ndarray, nF: int
    ) -> np.ndarray:
        P = products(A, w, penalty, sig, active, nF)
        a = A[:, w.perm[:nF]]
        want = np.tril((a.T * (sig / penalty * (active != 0.0))) @ a)
        np.testing.assert_allclose(np.tril(P[:nF, :nF]), want, atol=1e-12 * max(1.0, a.size))
        log.append("products")
        return P

    def watched(*args: Any) -> int:
        log.append("face")
        return int(reset(*args))

    monkeypatch.setattr(predict, "_products", checked)
    monkeypatch.setattr(face, "reset", watched)
    after = 0
    for seed in range(40):
        log.clear()
        assert Solver(_dense_qp(12, 36, seed)).solve().status is Status.OPTIMAL
        after += "face products" in " ".join(log)
    assert after > 0


def test_a_row_of_large_penalty_leaves_the_newton_matrix_without_a_rebuild() -> None:
    """It leaves a pivot of about ``ρ/σ`` of its size: small, but not rounding."""
    n, m = 40, 20
    w, h, sig = _workspace(n, m, 0)
    sig[:] = 1e10
    active, free = np.ones(m), np.r_[np.ones(n), 0.0]
    held, work = active.copy(), np.zeros(2 * (n + 1))
    w.perm[:n] = w.pos[:n] = np.arange(n)
    w.pos[n] = -1
    assert predict._build(h, w.A, w, 0.1, 1.0, sig, active, n)
    active[1] = 0.0
    assert predict._update(h, w.A, w, 0.1, sig, active, held, free, n, work) == n
    a = w.A_dense[:, :n]
    want = h + 0.1 * np.eye(n) + (a.T * (sig * active)) @ a
    np.testing.assert_allclose(_held(w, n)[:n, :n], want, atol=1e-10 * np.abs(want).max())


@python_only
def test_a_step_that_was_not_exact_does_not_end_the_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full step ends a pass as its minimizer. An updated matrix has to show that it was exact."""
    update, build = predict._update, predict._build
    log = []

    def drifted(H: np.ndarray, A: np.ndarray, w: Workspace, *rest: Any) -> int:
        nF = update(H, A, w, *rest)
        if nF > 0:
            w.W[np.arange(nF), np.arange(nF)] *= np.geomspace(0.1, 10.0, nF)
            log.append("updated")
        return nF

    def built(*args: Any) -> bool:
        log.append("built")
        return build(*args)

    monkeypatch.setattr(predict, "_update", drifted)
    monkeypatch.setattr(predict, "_build", built)
    rebuilt = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        n, m = 30, 20
        root, A = rng.normal(size=(n, n)), rng.normal(size=(m, n))
        H, f = root @ root.T / n + np.eye(n), 3.0 * rng.normal(size=n)
        e = engine_run(
            ReferenceSolver(
                Problem(H, f, A, -1.0, 1.0, -np.ones(m), np.ones(m)), Options(scaling=False)
            )
        )
        w = e.w
        w.x[:] = 0.0
        w.fk[:] = w.f
        sig = 10.0 * np.ones(m)
        log.clear()
        solves = predict._minimize_pass(
            e.H, w, 0.0, 1.0, e.params, sig, np.zeros(m), np.zeros(m), np.zeros(m), 1e-9, 1e-9, 1000
        )
        assert solves > 0
        x = w.x[:n]
        y = A @ x
        g = H @ x + f + A.T @ (sig * (y - np.clip(y, -1.0, 1.0)))
        np.testing.assert_allclose(x, np.clip(x - g, -1.0, 1.0), atol=1e-8)
        rebuilt += log[-1] == "built" and "updated" in log
    assert rebuilt


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("m", [15, 200])
def test_the_search_ends_at_the_first_minimizer_of_the_projected_path(seed: int, m: int) -> None:
    n = 12
    w, h, sig = _workspace(n, m, seed)
    rng = np.random.default_rng(100 + seed)
    a = w.A_dense[:, :n]
    x0, shift, f = rng.uniform(-1, 1, n), rng.normal(size=m), 3.0 * rng.normal(size=n)
    if m > 100:  # rows that are crossed together, and a pull far across the others
        a[::7], shift[::7] = a[0], shift[0]
        sig /= m
        f *= 10.0

    def value(x: np.ndarray) -> float:
        z = a @ x + shift
        dist = z - np.clip(z, w.lbA, w.ubA)
        return float(0.5 * x @ h @ x + f @ x + 0.5 * sig @ dist**2)

    d = np.r_[rng.normal(size=n), 0.0]
    z = a @ x0 + shift
    gradient = h @ x0 + f + a.T @ (sig * (z - np.clip(z, w.lbA, w.ubA)))
    if gradient @ d[:n] > 0:
        d = -d
    direction = d[:n].copy()
    w.x[:n], w.y[:], w.dy[:] = x0, a @ x0, a @ direction
    q, hd = np.r_[h @ x0 + f, 0.0], np.r_[h @ direction, 0.0]
    scratch = [np.zeros(m), np.zeros(n + 1), np.zeros(m), np.zeros(m)]
    side, tx, ty, col = scratch
    w.perm[:n] = np.arange(n)
    status = predict._search(h, w, 0.0, sig, shift, side, tx, ty, col, q, d, hd, n)
    assert status != predict.UNBOUNDED
    # reference: the first local minimum on a fine grid of the path P(x0 + t d)
    ts = np.linspace(0.0, 4.0, 400001)
    step = 200
    values = np.array([value(np.clip(x0 + t * direction, -1, 1)) for t in ts[::step]])
    rise = np.flatnonzero(np.diff(values) > 0)
    best = values[rise[0]] if rise.size else values[-1]
    assert value(w.x[:n]) <= best + 1e-6 * (1 + abs(best))
    np.testing.assert_allclose(w.y, a @ w.x[:n], atol=1e-12)
    np.testing.assert_allclose(q[:n], h @ w.x[:n] + f, atol=1e-11)


def test_a_dense_prediction_builds_few_factors() -> None:
    """A face built in vain in every pass cost a third of the time once, and no count showed it.

    The same Newton solves: 30 factors without it, 36 with it.
    """
    built = 0
    one = np.ones(200)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(200, 200)))
        H = (q * np.geomspace(1.0, 100.0, 200)) @ q.T
        f, A = 20.0 * rng.normal(size=200), rng.normal(size=(200, 200))
        r = Solver(Problem(H, f, A, -2.0, 2.0, -one, one)).solve()
        assert r.refactorizations < r.events["factorizations"]
        built += r.events["factorizations"]
    assert built <= 33


def test_a_sparse_prediction_builds_a_factor_for_every_solve() -> None:
    rng = np.random.default_rng(0)
    A = sp.random_array((400, 400), density=0.0075, rng=rng, format="csr")
    H = sp.diags_array(np.geomspace(1.0, 100.0, 400)).tocsr()
    bound = np.full(400, 0.3)
    problem = Problem(H, 20.0 * rng.normal(size=400), A, -2.0, 2.0, -bound, bound)
    events = Solver(problem).solve().events
    assert 0 < events["prediction_solves"] <= events["factorizations"]
