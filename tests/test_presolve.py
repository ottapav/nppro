"""Presolve as a separate step (docs/history.md M6): structure, data map, postsolve, persistence."""

from __future__ import annotations

import importlib
from typing import Any

import numba
import numpy as np
import pytest

import nppro
from nppro import (
    Options,
    PresolveOptions,
    Problem,
    Solver,
    Status,
    certificate_residuals,
    kkt_residuals,
    presolve,
    solve_lp,
    solve_qp,
)
from nppro.convex.presolve import _PROBE_SEED
from nppro.core import presolve_map
from nppro.core.presolve_map import EMPTY, KEPT, SINGLE
from nppro.testing import (
    PlantedSolution,
    add_implicit_equalities,
    random_infeasible,
    random_lp,
    random_psd_qp,
    random_qp,
    random_unbounded_lp,
)
from planted import add_reducible_rows, move_bounds_to_rows

SEEDS = range(12)


def solved(problem: Problem, pre: Any = None) -> nppro.Result:
    return Solver(pre if pre is not None else problem).solve().copy()


def assert_optimal_on_original(problem: Problem, r: nppro.Result, tol: float = 1e-6) -> None:
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < tol


def assert_valid_certificate(problem: Problem, r: nppro.Result, kind: str) -> None:
    res = certificate_residuals(problem, r)
    assert res.kind == kind
    assert res.is_valid(1e-6), res


def dummy(problem: Problem) -> PlantedSolution:
    n, m = problem.n, problem.m
    return PlantedSolution(np.zeros(n), np.zeros(n), np.zeros(m), 0.0)


# --------------------------------------------------------------------- structure
def _dense(pre: nppro.PresolvedProblem) -> np.ndarray:
    assert isinstance(pre.A_reduced, np.ndarray)  # dense input, dense reduced rows
    return pre.A_reduced


def test_rows_are_classified_and_normalized() -> None:
    A = [[0, 0, 0], [0, 2, 0], [1, 2, 0], [-2, -4, 0], [3, 6, 0], [0, 1, 1]]
    pre = presolve(Problem(np.eye(3), np.ones(3), A=A))
    assert pre.map.kind.tolist() == [EMPTY, SINGLE, KEPT, KEPT, KEPT, KEPT]
    assert pre.map.target[1] == 1 and pre.map.scale[1] == 2.0
    assert pre.map.target[2] == pre.map.target[3] == pre.map.target[4]
    assert pre.map.target[5] != pre.map.target[2]
    s = pre.stats
    assert (s.rows, s.empty, s.singleton, s.merged, s.reduced_rows) == (6, 1, 1, 2, 2)
    np.testing.assert_allclose(np.linalg.norm(_dense(pre), axis=1), 1.0)
    a = np.asarray(A, float)
    for j in (2, 3, 4, 5):
        np.testing.assert_allclose(
            pre.map.scale[j] * _dense(pre)[pre.map.target[j]], a[j], atol=1e-14
        )
    assert pre.map.scale[3] < 0 < pre.map.scale[2]
    assert "m=6 -> 2" in repr(pre)


def test_switches_turn_reductions_off() -> None:
    A = [[0, 0], [0, 2], [1, 2], [2, 4]]
    p = Problem(np.eye(2), np.ones(2), A=A)
    none = presolve(
        p,
        PresolveOptions(
            empty_rows=False, singleton_rows=False, normalize_rows=False, parallel_rows=False
        ),
    )
    assert none.m_reduced == 4 and none.map.kind.tolist() == [KEPT] * 4
    np.testing.assert_array_equal(none.A_reduced, A)
    assert presolve(p, PresolveOptions(parallel_rows=False)).m_reduced == 2
    raw = presolve(p, PresolveOptions(normalize_rows=False, empty_rows=False))
    assert raw.map.kind[0] == KEPT
    np.testing.assert_array_equal(_dense(raw)[raw.map.target[3]], [1.0, 2.0])
    assert raw.map.scale[3] == pytest.approx(2.0)
    np.testing.assert_allclose(
        _dense(presolve(p, PresolveOptions(parallel_rows=False)))[1],
        [1 / np.sqrt(5), 2 / np.sqrt(5)],
    )


def test_options_validation_and_default_tolerance() -> None:
    with pytest.raises(ValueError, match="parallel_tol"):
        PresolveOptions(parallel_tol=0.0)
    assert PresolveOptions()._direction_tolerance(
        np.float32
    ) > PresolveOptions()._direction_tolerance(np.float64)
    assert PresolveOptions(parallel_tol=1e-3)._direction_tolerance(np.float64) == 1e-3


def test_nearly_parallel_rows_are_not_merged() -> None:
    A = [[1.0, 2.0, 3.0], [1.0 + 1e-6, 2.0, 3.0]]
    assert presolve(Problem(np.eye(3), np.ones(3), A=A)).m_reduced == 2
    assert (
        presolve(Problem(np.eye(3), np.ones(3), A=A), PresolveOptions(parallel_tol=1e-5)).m_reduced
        == 1
    )


def test_equal_projection_but_different_direction_is_verified_entrywise() -> None:
    g = np.random.default_rng(_PROBE_SEED).standard_normal(3)
    k = g / np.linalg.norm(g)
    d1 = np.array([1.0, 2.0, 3.0])
    d1 /= np.linalg.norm(d1)
    th = 1e-2  # Rodrigues rotation about g keeps the projection on g
    d2 = d1 * np.cos(th) + np.cross(k, d1) * np.sin(th) + k * (k @ d1) * (1 - np.cos(th))
    A = [d1, d2, 3.0 * d2, 2.0 * d1]
    pre = presolve(Problem(np.eye(3), np.ones(3), A=A))
    assert pre.m_reduced == 2
    assert pre.map.target.tolist() == [0, 1, 1, 0]


def test_extreme_scales_and_trivial_shapes() -> None:
    big = presolve(Problem(np.eye(2), np.ones(2), A=[[1e200, 1e200], [1e-200, 1e-200]]))
    assert big.m_reduced == 1 and np.all(np.isfinite(big.map.scale))
    none = presolve(Problem(np.eye(2), np.ones(2)))
    assert none.A_reduced.shape == (0, 2) and none.stats.reduced_rows == 0
    empty = presolve(Problem(None, np.ones(2), A=np.zeros((3, 2))))
    assert empty.m_reduced == 0 and empty.stats.empty == 3
    f32 = presolve(Problem(None, np.ones(2), A=[[1, 2], [3, 6]], dtype=np.float32))
    assert f32.dtype is np.float32 and f32.A_reduced.dtype == np.float32 and f32.m_reduced == 1


# ---------------------------------------------------------------- same solutions
FAMILIES = {
    "qp": lambda s: random_qp(14, 8, seed=s),
    "lp": lambda s: random_lp(14, 8, seed=s),
    "psd": lambda s: random_psd_qp(14, 8, rank=9, seed=s),
}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_presolved_solve_matches_plain_solve(family: str, seed: int) -> None:
    problem, planted = FAMILIES[family](seed)
    rng = np.random.default_rng(seed)
    problem, planted = add_reducible_rows(problem, planted, rng)
    pre = presolve(problem)
    assert pre.m_reduced < problem.m
    r = solved(problem, pre)
    assert_optimal_on_original(problem, r)
    assert r.objective == pytest.approx(solved(problem).objective, rel=1e-7, abs=1e-7)
    if family != "psd":
        np.testing.assert_allclose(r.x, planted.x, atol=1e-6)
    assert_working_set_consistent(problem, r)


@pytest.mark.parametrize("make", [random_qp, random_lp])
@pytest.mark.parametrize("seed", SEEDS)
def test_binding_singleton_rows_receive_the_multipliers(make: Any, seed: int) -> None:
    problem, planted = make(12, 6, seed=seed)
    rng = np.random.default_rng(seed)
    problem, planted = move_bounds_to_rows(problem, planted, rng, 0.8)
    pre = presolve(problem)
    assert pre.stats.singleton >= 6
    r = solved(problem, pre)
    assert_optimal_on_original(problem, r)
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6)
    if make is random_lp:  # a vertex with independent active constraints: unique multipliers
        np.testing.assert_allclose(r.lam_x, planted.lam_x, atol=1e-6)
        np.testing.assert_allclose(r.lam_A, planted.lam_A, atol=1e-6)
    assert_working_set_consistent(problem, r)


def assert_working_set_consistent(problem: Problem, r: nppro.Result, tol: float = 1e-6) -> None:
    ws = r.working_set
    assert ws is not None
    n = problem.n
    act = np.asarray(problem.A, float) @ r.x if problem.m else np.zeros(0)
    for code, value, lo, hi, lam in (
        *zip(ws[:n], r.x, problem.lb, problem.ub, r.lam_x, strict=True),
        *zip(ws[n:], act, problem.lbA, problem.ubA, r.lam_A, strict=True),
    ):
        if code == nppro.core.workspace.LOWER:
            assert abs(value - lo) <= tol
        elif code == nppro.core.workspace.UPPER:
            assert abs(value - hi) <= tol
        elif code == nppro.core.workspace.FIXED:
            assert abs(value - lo) <= tol or abs(value - hi) <= tol
        elif code == nppro.core.workspace.DEPENDENT:
            assert min(abs(value - lo), abs(value - hi)) <= tol
        else:
            assert abs(lam) <= 1e-9


def test_implicit_equalities_from_opposing_rows_are_merged() -> None:
    problem, planted = random_qp(10, 5, seed=2)
    problem, planted = add_implicit_equalities(problem, planted, 3, seed=1)
    pre = presolve(problem)
    assert pre.stats.merged >= 3
    r = solved(problem, pre)
    assert_optimal_on_original(problem, r)
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6)
    assert_valid_certificate(problem, r, "none")
    assert_working_set_consistent(problem, r)


def test_semidefinite_and_float32_problems_are_presolved() -> None:
    problem, planted = random_psd_qp(12, 6, rank=7, seed=4)
    problem, _ = add_reducible_rows(problem, planted, np.random.default_rng(0))
    r = solved(problem, presolve(problem))
    assert r.outer_iterations >= 1
    assert r.objective == pytest.approx(planted.objective, rel=1e-6, abs=1e-6)
    p32, pl32 = random_qp(10, 5, seed=1, dtype=np.float32)
    p32, pl32 = add_reducible_rows(p32, pl32, np.random.default_rng(1))
    r32 = Solver(presolve(p32)).solve()
    assert r32.status is Status.OPTIMAL
    np.testing.assert_allclose(r32.x, pl32.x, atol=2e-3)


# ----------------------------------------------------------------------- updates
@pytest.mark.parametrize("seed", range(6))
def test_update_through_the_map_equals_presolving_the_updated_problem(seed: int) -> None:
    problem, planted = random_qp(12, 7, seed=seed)
    problem, planted = add_reducible_rows(problem, planted, np.random.default_rng(seed))
    problem, planted = move_bounds_to_rows(problem, planted, np.random.default_rng(seed), 0.5)
    assert problem.H is not None
    solver = Solver(presolve(problem))
    solver.solve()
    rng = np.random.default_rng(100 + seed)
    for _ in range(4):  # widening keeps the planted point feasible
        f = problem.f + 0.2 * rng.standard_normal(12)
        lb = problem.lb - rng.uniform(0.0, 0.3, 12)
        ub = problem.ub + rng.uniform(0.0, 0.3, 12)
        lbA = problem.lbA - rng.uniform(0.0, 0.3, problem.m)
        ubA = problem.ubA + rng.uniform(0.0, 0.3, problem.m)
        updated = Problem(problem.H, f, problem.A, lb, ub, lbA, ubA)
        r = solver.update(f=f, lb=lb, ub=ub, lbA=lbA, ubA=ubA).solve()
        fresh = solved(updated)
        assert_optimal_on_original(updated, r)
        np.testing.assert_allclose(r.x, fresh.x, atol=1e-6)
        np.testing.assert_allclose(r.x, solved(updated, presolve(updated)).x, atol=1e-6)


def test_update_validates_original_sizes() -> None:
    problem, planted = random_qp(6, 3, seed=1)
    problem, _ = add_reducible_rows(problem, planted, np.random.default_rng(1))
    solver = Solver(presolve(problem))
    with pytest.raises(ValueError, match=f"lbA must have shape \\({problem.m},\\)"):
        solver.update(lbA=np.zeros(1))
    solver.update(ubA=np.inf)  # scalars broadcast to the original rows
    assert solver.solve().status is Status.OPTIMAL


# ------------------------------------------------------------------- infeasibility
def box_problem(**kw: Any) -> Problem:
    return Problem(np.eye(2), [0.0, 0.0], **kw)


CASES = {
    "empty row": dict(A=[[0, 0], [1, 1]], lbA=[1.0, -np.inf], ubA=[2.0, np.inf]),
    "empty row above": dict(A=[[0, 0]], lbA=[-np.inf], ubA=[-1.0]),
    "row against box": dict(A=[[2, 0]], lbA=[6.0], ub=[1.0, np.inf]),
    "negative row against box": dict(A=[[-2, 0]], ubA=[-6.0], ub=[1.0, np.inf]),
    "box lower against row": dict(A=[[2, 0]], ubA=[2.0], lb=[3.0, -np.inf]),
    "two rows": dict(A=[[2, 0], [4, 0]], lbA=[6.0, -np.inf], ubA=[np.inf, 4.0]),
    "parallel rows": dict(A=[[1, 1], [-2, -2]], ubA=[1.0, -6.0]),
    "parallel rows lower": dict(A=[[1, 1], [3, 3]], lbA=[-np.inf, 9.0], ubA=[1.0, np.inf]),
}


@pytest.mark.parametrize("case", CASES)
def test_the_data_map_finds_infeasibility_with_a_valid_certificate(case: str) -> None:
    problem = box_problem(**CASES[case])
    pre = presolve(problem)
    assert pre.status is Status.INFEASIBLE
    with pytest.raises(ValueError, match="no reduced problem"):
        _ = pre.reduced
    r = Solver(pre).solve()
    assert r.status is Status.INFEASIBLE
    assert (r.iterations, r.outer_iterations, r.updates) == (0, 0, 0)
    assert r.certificate is not None and r.objective == np.inf
    assert_valid_certificate(problem, r, "infeasible")
    assert not np.any(r.lam_x) and not np.any(r.lam_A)


def test_inverted_bounds_have_no_certificate() -> None:
    for problem in (
        Problem(np.eye(2), [0.0, 0.0], lb=[1.0, 0.0], ub=[0.0, 1.0]),
        Problem(np.eye(2), [0.0, 0.0], A=[[1, 1]], lbA=[2.0], ubA=[1.0]),
    ):
        r = Solver(presolve(problem)).solve()
        assert r.status is Status.INFEASIBLE and r.certificate is None
        assert "inconsistent" in r.message
        assert_valid_certificate(problem, r, "inverted_bounds")


def test_a_crossing_within_tolerance_becomes_an_equality() -> None:
    A = [[1.0, 1.0], [-3.0, -3.0]]
    problem = box_problem(A=A, ubA=[1.0, -3.0 - 1e-13])
    r = Solver(presolve(problem)).solve()
    assert r.status is Status.OPTIMAL
    assert abs(r.x.sum() - 1.0) < 1e-9


def test_the_solver_recovers_after_infeasible_data() -> None:
    problem = box_problem(A=[[0, 0], [1, 1]], lbA=[-1.0, -np.inf], ubA=[1.0, 0.5], lb=-5.0)
    solver = Solver(presolve(problem))
    assert solver.solve().status is Status.OPTIMAL
    assert solver.update(lbA=[2.0, -np.inf]).solve().status is Status.INFEASIBLE
    r = solver.update(lbA=[-1.0, -np.inf]).solve()
    assert r.status is Status.OPTIMAL
    assert_optimal_on_original(problem, r)


@pytest.mark.parametrize("seed", range(8))
def test_engine_certificates_are_postsolved(seed: int) -> None:
    problem, _ = random_infeasible(12, 8, seed=seed)
    problem, _ = move_bounds_to_rows(problem, dummy(problem), np.random.default_rng(seed), 0.7)
    problem, _ = add_reducible_rows(
        problem, dummy(problem), np.random.default_rng(seed), empty=1, singleton=0, parallel=4
    )
    r = Solver(presolve(problem)).solve()
    assert r.status is Status.INFEASIBLE
    assert_valid_certificate(problem, r, "infeasible")


@pytest.mark.parametrize("seed", range(8))
def test_rays_are_postsolved(seed: int) -> None:
    problem, _ = random_unbounded_lp(12, 8, seed=seed)
    problem, _ = move_bounds_to_rows(problem, dummy(problem), np.random.default_rng(seed), 0.7)
    problem, _ = add_reducible_rows(
        problem, dummy(problem), np.random.default_rng(seed), empty=0, singleton=0, parallel=4
    )
    r = Solver(presolve(problem)).solve()
    assert r.status is Status.UNBOUNDED
    assert_valid_certificate(problem, r, "unbounded")


# ----------------------------------------------------------------------- the API
def test_one_shot_functions_take_presolve() -> None:
    qp, planted = random_qp(8, 5, seed=3)
    qp, planted = add_reducible_rows(qp, planted, np.random.default_rng(3))
    assert qp.H is not None
    args = (qp.f, qp.A, qp.lb, qp.ub, qp.lbA, qp.ubA)
    r = solve_qp(qp.H, *args, presolve=True)
    np.testing.assert_allclose(r.x, solve_qp(qp.H, *args).x, atol=1e-7)
    lp, _ = random_lp(8, 5, seed=3)
    args = (lp.f, lp.A, lp.lb, lp.ub, lp.lbA, lp.ubA)
    assert solve_lp(*args, presolve=True).objective == pytest.approx(
        solve_lp(*args).objective, abs=1e-8
    )


def test_save_and_load_round_trip(tmp_path: Any) -> None:
    for problem in (
        add_reducible_rows(*random_qp(9, 4, seed=1), np.random.default_rng(1))[0],
        add_reducible_rows(*random_lp(9, 4, seed=1), np.random.default_rng(1))[0],
    ):
        pre = presolve(problem)
        path = tmp_path / "p.npz"
        pre.save(path)
        back = nppro.PresolvedProblem.load(path)
        assert back.stats == pre.stats and back.dtype is pre.dtype and back.is_lp == pre.is_lp
        for a, b in zip(pre.map, back.map, strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(back.A_reduced, pre.A_reduced)
        np.testing.assert_array_equal(solved(problem, back).x, solved(problem, pre).x)
        assert back.nbytes == pre.nbytes


def test_load_rejects_foreign_files(tmp_path: Any) -> None:
    path = tmp_path / "other.npz"
    np.savez(path, x=np.zeros(3))
    with pytest.raises(ValueError, match="not a presolved problem"):
        nppro.PresolvedProblem.load(path)


def test_reduced_problem_is_a_problem_with_the_same_solution() -> None:
    problem, planted = random_qp(10, 5, seed=5)
    problem, planted = move_bounds_to_rows(problem, planted, np.random.default_rng(5), 0.6)
    problem, planted = add_reducible_rows(problem, planted, np.random.default_rng(5))
    pre = presolve(problem)
    assert pre.status is None and pre.reduced is pre.reduced
    assert (pre.reduced.n, pre.reduced.m) == (problem.n, pre.m_reduced)
    r = solved(pre.reduced)
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6)


def test_memory_footprint_of_a_presolved_solver_is_known_and_constant() -> None:
    problem, planted = random_qp(11, 6, seed=2)
    problem, _ = add_reducible_rows(problem, planted, np.random.default_rng(2))
    pre = presolve(problem)
    solver = Solver(pre, Options())
    expected = Solver.estimate_footprint(11, problem.m, np.float64, m_reduced=pre.m_reduced)
    assert solver.memory_footprint == expected
    solver.solve()
    solver.update(f=np.ones(11), ub=3.0)
    solver.solve()
    assert solver.memory_footprint == expected
    assert expected < Solver(problem).memory_footprint + presolve_map.state_nbytes(
        11, problem.m, pre.m_reduced, np.float64
    )


# --------------------------------------------------------------------- allocation
_nrt = importlib.import_module("numba.core.runtime._nrt_python")
rtsys = importlib.import_module("numba.core.runtime").rtsys
_nrt.memsys_enable_stats()

jit_only = pytest.mark.skipif(
    getattr(numba.config, "DISABLE_JIT", False), reason="allocation is a property of compiled code"
)


def runtime_allocations() -> int:
    return int(rtsys.get_allocation_stats().alloc)


@jit_only
def test_solving_a_presolved_problem_allocates_a_fixed_amount() -> None:
    def count(seed: int) -> tuple[int, int]:
        problem, planted = random_lp(40, 25, seed=seed)
        problem, _ = add_reducible_rows(problem, planted, np.random.default_rng(seed))
        solver = Solver(presolve(problem), Options(predict=False))  # many iterations
        before = runtime_allocations()
        r = solver.solve()
        assert r.status is Status.OPTIMAL
        return runtime_allocations() - before, r.iterations

    count(0)  # compile
    results = [count(s) for s in range(1, 8)]
    assert len({c for c, _ in results}) == 1, results
    assert max(i for _, i in results) > min(i for _, i in results) + 3


@jit_only
def test_the_data_map_and_postsolve_allocate_a_fixed_amount() -> None:
    def per_call(seed: int, infeasible: bool) -> list[int]:
        problem, planted = random_qp(30, 20, seed=seed)
        problem, planted = add_reducible_rows(
            problem, planted, np.random.default_rng(seed), parallel=6
        )
        pre = presolve(problem)
        n, mr, m = problem.n, pre.m_reduced, problem.m
        ms = presolve_map.MapState.allocate(n, mr)
        lb, ub = problem.lb.copy(), problem.ub.copy()
        lbA, ubA = problem.lbA.copy(), problem.ubA.copy()
        if infeasible:
            lb[0], ub[0] = 1.0, 0.0
        olb, oub, olbA, oubA = np.empty(n), np.empty(n), np.empty(mr), np.empty(mr)
        vx, vy = np.zeros(n), np.zeros(mr)
        ox, oy, ws = np.zeros(n), np.zeros(m), np.zeros(m + n, dtype=np.int8)
        ws_red = np.zeros(n + 1 + mr, dtype=np.int8)
        dep_red = np.zeros(mr, dtype=np.int8)
        calls = (
            lambda: presolve_map.apply(pre.map, ms, lb, ub, lbA, ubA, olb, oub, olbA, oubA, 1e-9),
            lambda: presolve_map.farkas(pre.map, ms, lbA, 2, 0, n, np.zeros(n + m)),
            lambda: presolve_map.postsolve_dual(pre.map, ms, vx, vy, ox, oy),
            lambda: presolve_map.postsolve_ray(pre.map, vx, vy, ox, oy),
            lambda: presolve_map.postsolve_ws(
                pre.map, ms, lb, ub, lbA, ubA, ws_red, dep_red, n + 1, ws
            ),
        )
        out = []
        for call in calls:
            call()
            before = runtime_allocations()
            call()
            out.append(runtime_allocations() - before)
        return out

    first = per_call(0, False)
    assert per_call(1, False) == first == per_call(2, True)
