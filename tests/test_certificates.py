"""Certificates of infeasibility, unboundedness and implicit equalities (ROADMAP §6.7)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from inside import python_only
from nppro import (
    Options,
    Problem,
    Solver,
    Status,
    certificate_residuals,
    kkt_residuals,
    solve_lp,
    solve_qp,
)
from nppro.core import certificate
from nppro.testing import (
    add_implicit_equalities,
    random_infeasible,
    random_lp,
    random_qp,
    random_unbounded_lp,
)
from planted import highs


@pytest.mark.parametrize("seed", range(25))
def test_planted_farkas_vectors_are_found_and_verified(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(1, 30)), int(rng.integers(1, 30))
    problem, planted = random_infeasible(n, m, seed=seed, qp=bool(seed % 2))
    r = Solver(problem).solve()
    assert r.status is Status.INFEASIBLE
    assert r.certificate is not None
    assert r.objective == np.inf
    res = certificate_residuals(problem, r)
    assert res.kind == "infeasible"
    assert res.is_valid(1e-6)
    # the planted vector is a valid certificate too (the generator is honest)
    own = replace(r, certificate=planted.vector)
    assert certificate_residuals(problem, own).is_valid(1e-9)
    assert planted.margin > 0.0


@pytest.mark.parametrize("seed", range(25))
def test_planted_rays_are_found_and_verified(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(1, 30)), int(rng.integers(0, 30))
    problem, planted = random_unbounded_lp(n, m, seed=seed)
    r = Solver(problem).solve()
    assert r.status is Status.UNBOUNDED
    assert r.certificate is not None
    assert r.objective == -np.inf
    res = certificate_residuals(problem, r)
    assert res.kind == "unbounded"
    assert res.is_valid(1e-6)
    own = replace(r, certificate=np.concatenate([planted.vector, np.zeros(m)]))
    assert certificate_residuals(problem, own).is_valid(1e-9)


def _with_a_ray(seed: int, margin: float) -> dict[str, Any]:
    """An LP whose cost falls along a ray, and whose rows contradict each other by ``margin``.

    ``y'A >= 0``, ``x >= 0`` and ``y'b = -margin``; a negative ``margin`` makes it feasible.
    """
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(3, 40)), int(rng.integers(3, 40))
    ray = np.where(rng.random(n) < 0.4, rng.random(n), 0.0)
    ray[0] = 1.0
    along = ray / (ray @ ray)
    A = rng.standard_normal((m, n))
    y = np.zeros(m)
    some = rng.choice(m, int(rng.integers(2, min(m, 8) + 1)), replace=False)
    y[some] = rng.uniform(0.2, 1.0, some.size)
    A -= np.outer(A @ ray + (y == 0.0) * rng.random(m), along)
    slack = np.where((ray > 0.0) | (rng.random(n) < 0.5), 0.0, rng.random(n))
    last = some[-1]
    others = y.copy()
    others[last] = 0.0
    A[last] = (slack - others @ A) / y[last]
    b = A @ np.where(slack > 0.0, 0.0, rng.random(n)) + (y == 0.0) * rng.random(m)
    b[last] = (-margin - others @ b) / y[last]
    f = rng.standard_normal(n)
    f -= along * (f @ ray + 0.5)
    return {"H": None, "f": f, "A": A, "lb": 0.0, "ubA": b}


@pytest.mark.parametrize("predict", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_ray_does_not_hide_that_the_rows_contradict_each_other(
    dtype: type[np.floating[Any]], predict: bool
) -> None:
    """Far along the ray, rounding hides the margin: 2.0.0 called a part of these unbounded."""
    margin = 1e-5 if dtype is np.float64 else 0.03
    options = Options(predict=predict)
    for seed in range(60):
        data = _with_a_ray(seed, margin)
        r = Solver(Problem(**data, dtype=dtype), options).solve()
        assert r.status is Status.INFEASIBLE, seed
        if dtype is np.float32:
            continue
        # a solver that comes back along the ray from the feasible problem
        feasible = Problem(**_with_a_ray(seed, -0.1))
        solver = Solver(feasible, options)
        first = solver.solve()
        assert first.status is Status.UNBOUNDED, seed
        assert certificate_residuals(feasible, first).is_valid(1e-6)
        assert solver.update(ubA=data["ubA"]).solve().status is not Status.UNBOUNDED, seed


def test_a_one_row_proof_needs_no_iteration() -> None:
    # x in [0, 1]², x₀ + x₁ ≥ 3: the activity range of the row ends at 2
    problem = Problem(np.eye(2), [0.0, 0.0], [[1.0, 1.0]], 0.0, 1.0, 3.0, np.inf)
    r = Solver(problem).solve()
    assert r.status is Status.INFEASIBLE
    assert r.iterations == 0
    assert r.phase1_iterations == 0
    assert certificate_residuals(problem, r).is_valid()


def test_corrupted_certificates_are_rejected_by_the_checker() -> None:
    problem, _ = random_infeasible(10, 12, seed=2)
    r = Solver(problem).solve().copy()
    assert certificate_residuals(problem, r).is_valid()
    n = problem.n
    assert r.certificate is not None
    corrupted = (
        np.zeros_like(r.certificate),
        -r.certificate,  # σ turns positive
        r.certificate + np.concatenate([np.zeros(n), np.ones(len(r.certificate) - n)]),
    )
    for c in corrupted:  # the last one is no longer stationary
        bad = replace(r, certificate=c)
        assert not certificate_residuals(problem, bad).is_valid()

    ray_problem, _ = random_unbounded_lp(10, 8, seed=2)
    u = Solver(ray_problem).solve().copy()
    assert certificate_residuals(ray_problem, u).is_valid()
    assert u.certificate is not None
    for c in (-u.certificate, 0.0 * u.certificate):
        bad = replace(u, certificate=c)
        assert not certificate_residuals(ray_problem, bad).is_valid()


@python_only
def test_a_certificate_that_fails_its_check_gives_no_false_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    infeasible, _ = random_infeasible(8, 10, seed=1)
    unbounded, _ = random_unbounded_lp(8, 6, seed=1)
    monkeypatch.setattr(certificate, "farkas_ok", lambda w, tol: False)
    monkeypatch.setattr(certificate, "ray_ok", lambda H, w, c, tp, td: False)
    r = Solver(infeasible).solve()  # no proof: the point of the least violation, and it says so
    assert r.status is Status.SUBOPTIMAL
    assert "a bound is violated" in r.message
    assert r.primal_residual > 1e-3
    assert Solver(unbounded).solve().status is Status.NUMERICAL_ERROR


@pytest.mark.parametrize("seed", range(30))
def test_planted_forcing_rows_are_found_and_the_solution_is_unchanged(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(4, 30)), int(rng.integers(3, 30))
    make = random_qp if seed % 2 else random_lp
    problem, planted = make(n, m, seed=seed, implicit_fraction=0.4)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    # repaired multipliers satisfy the KKT conditions of the original problem
    k = kkt_residuals(problem, r.x, r.lam_x, r.lam_A)
    assert k.max < 1e-6 * max(1.0, float(np.max(np.abs(problem.f)))), k
    if problem.H is not None:
        np.testing.assert_allclose(r.x, planted.x, atol=1e-6 * (1 + np.max(np.abs(planted.x))))
    else:
        assert abs(r.objective - planted.objective) < 1e-7 * (1 + abs(planted.objective))
    if r.certificate is not None and np.any(r.certificate):
        res = certificate_residuals(problem, r)
        assert res.kind == "implicit_equalities"
        assert res.is_valid(1e-6)
        forced = np.flatnonzero(r.certificate[:n])
        assert r.working_set is not None
        assert np.all(r.working_set[forced] != 0)  # the forced variables sit on their bounds


def test_forcing_rows_are_found_where_planted() -> None:
    found = 0
    for seed in range(40):
        problem, _ = random_lp(12, 12, seed=seed, implicit_fraction=0.5)
        r = Solver(problem, Options(predict=False)).solve()  # Phase I finds them
        found += int(r.certificate is not None and bool(np.any(r.certificate)))
    assert found >= 30


def test_forcing_row_example() -> None:
    # x₀ + x₁ ≥ 2 with x in [0, 1]² forces x = (1, 1); the third variable is free to choose
    r = solve_lp(
        [-1.0, -1.0, -1.0],
        A=[[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
        lb=0.0,
        ub=1.0,
        lbA=[2.0, -10.0],
        ubA=[9.0, 10.0],
        options=Options(predict=False),
    )
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, [1.0, 1.0, 1.0])
    problem = Problem(None, [-1.0, -1.0, -1.0], [[1, 1, 0], [0, 1, 1]], 0.0, 1.0, [2, -10], [9, 10])
    assert certificate_residuals(problem, r).kind == "implicit_equalities"


@pytest.mark.parametrize("seed", range(10))
def test_opposing_rows_keep_the_solution(seed: int) -> None:
    # implicit equalities no cheap test sees: aᵀx ≤ v together with −aᵀx ≤ −v
    base, planted = random_lp(15, 10, seed=seed) if seed % 2 else random_qp(15, 10, seed=seed)
    problem, plant = add_implicit_equalities(base, planted, 4, seed=seed)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-6
    if problem.H is not None:
        np.testing.assert_allclose(r.x, plant.x, atol=1e-6 * (1 + np.max(np.abs(plant.x))))
    else:
        assert abs(r.objective - highs(problem).fun) < 1e-7 * (1 + abs(plant.objective))


def test_optimal_results_without_reduction_carry_a_zero_certificate() -> None:
    r = solve_qp(np.eye(2), [-1.0, -1.0], ub=0.5)
    assert r.status is Status.OPTIMAL
    assert r.certificate is not None
    assert not np.any(r.certificate)


def test_inverted_bounds_are_their_own_proof_and_an_unproved_infeasible_is_not() -> None:
    inverted = Problem(None, [1.0, 1.0], [[1.0, 1.0]], [0.0, 2.0], [1.0, 1.0], 0.0, 1.0)
    r = Solver(inverted).solve()
    assert r.status is Status.INFEASIBLE
    res = certificate_residuals(inverted, r)
    assert res.kind == "inverted_bounds"
    assert res.is_valid()

    consistent = Problem(None, [1.0, 1.0], [[1.0, 1.0]], 0.0, 1.0, 0.0, 1.0)
    optimal = Solver(consistent).solve()
    assert certificate_residuals(consistent, optimal).is_valid()  # nothing claimed
    forged = replace(optimal, status=Status.INFEASIBLE, certificate=None)
    assert not certificate_residuals(consistent, forged).is_valid()
    forged = replace(optimal, status=Status.INFEASIBLE, certificate=np.zeros(3))
    assert not certificate_residuals(consistent, forged).is_valid()


@pytest.mark.parametrize(
    ("f", "A", "lbA", "ubA", "lb", "ub"),
    [
        # a forced variable and a contradicting equality: the Phase I multipliers lacked
        # the sign repair of the forcing rows
        ([1.0], [[1.0], [2.0]], [2.0, 0.0], [2.0, 0.0], 0.0, 3.0),
        # rounding noise (1e-17) on a row without a bound of that sign made σ infinite
        (
            [0.0, 1.0, 0.0],
            [[1.0, 2.0, -1.0], [-2.0, -1.0, 0.0], [2.0, 1.0, 0.0], [0.0, 2.0, 2.0]],
            [-np.inf, -1.0, -np.inf, -np.inf],
            [-1.0, -1.0, 0.0, 0.0],
            -np.inf,
            [np.inf, np.inf, 3.0],
        ),
    ],
)
def test_infeasibility_is_reported_with_a_proof(
    f: list[float], A: list[list[float]], lbA: list[float], ubA: list[float], lb: float, ub: object
) -> None:
    problem = Problem(None, f, A, lbA=lbA, ubA=ubA, lb=lb, ub=ub)  # type: ignore[arg-type]
    r = Solver(problem).solve()
    assert r.status is Status.INFEASIBLE, r.message
    assert certificate_residuals(problem, r).is_valid(1e-9)


def test_random_infeasible_integer_problems_are_all_proved() -> None:
    """Small integer data give degenerate rows, implicit equalities and exact zeros."""
    rng = np.random.default_rng(0)
    proved = 0
    for _ in range(500):
        n, m = int(rng.integers(1, 9)), int(rng.integers(1, 12))
        A = rng.integers(-2, 3, (m, n)).astype(float)
        ubA = rng.integers(-1, 3, m).astype(float)
        lbA = np.where(rng.random(m) < 0.2, ubA, -np.inf)
        lb = np.where(rng.random(n) < 0.5, 0.0, -np.inf)
        ub = np.where(rng.random(n) < 0.5, 3.0, np.inf)
        f = rng.integers(-2, 3, n).astype(float)
        problem = Problem(None, f, A, lbA=lbA, ubA=ubA, lb=lb, ub=ub)
        feasibility = Problem(None, np.zeros(n), A, lbA=lbA, ubA=ubA, lb=lb, ub=ub)
        if highs(feasibility).status != 2:  # 2: infeasible; with f it may also mean unbounded
            continue
        r = Solver(problem).solve()
        assert r.status is Status.INFEASIBLE, r.message
        assert certificate_residuals(problem, r).is_valid(1e-7)
        proved += 1
    assert proved > 130


def _lp_with_a_ray(n: int, m: int, seed: int, gap: float) -> Problem:
    """An LP with a ray of descent, whose rows miss each other by ``gap`` (< 0: feasible)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(m, n))
    ub = np.where(rng.random(n) < 0.5, 2.0, np.inf)
    ubA = A @ rng.uniform(size=n)
    w = rng.uniform(size=m)
    f = rng.normal(size=n)
    lbA = np.r_[np.full(m, -np.inf), w @ ubA + gap]
    return Problem(None, f, np.vstack([A, w @ A]), 0.0, ub, lbA, np.r_[ubA, np.inf])


@pytest.mark.parametrize("predict", [True, False])
@pytest.mark.parametrize("seed", range(12))
def test_a_ray_from_an_infeasible_point_proves_nothing(seed: int, predict: bool) -> None:
    """The prediction runs along the ray to 1e9, where rounding hides a violation of 1e-5."""
    problem = _lp_with_a_ray(40, 5, seed, gap=1e-5)
    r = Solver(problem, Options(predict=predict)).solve()
    assert r.status is Status.INFEASIBLE, r.message
    assert certificate_residuals(problem, r).is_valid(1e-8)


@pytest.mark.parametrize("seed", range(10))
def test_the_point_of_an_unbounded_lp_is_feasible(seed: int) -> None:
    problem = _lp_with_a_ray(40, 5, seed, gap=-0.1)
    assert problem.lbA is not None and problem.ubA is not None and problem.A is not None
    r = Solver(problem).solve()
    assert r.status is Status.UNBOUNDED, r.message
    assert certificate_residuals(problem, r).is_valid(1e-6)
    y = problem.A @ r.x
    assert max(np.max(problem.lbA - y), np.max(y - problem.ubA)) <= 1e-6
