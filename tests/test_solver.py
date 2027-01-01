"""The :class:`~nppro.Solver` object: updates, warm starts, validation, ownership of arrays."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from nppro import Options, Problem, Solver, Status, solve_lp, solve_qp
from nppro.core.workspace import Workspace
from nppro.testing import random_lp, random_qp


def test_memory_footprint_is_known_before_solving_and_does_not_change() -> None:
    for make, dtype in ((random_qp, np.float64), (random_lp, np.float32)):
        problem, _ = make(12, 7, seed=3, dtype=dtype)
        solver = Solver(problem)
        before = solver.memory_footprint
        assert before == Solver.estimate_footprint(12, 7, dtype, qp=problem.H is not None)
        assert before > Workspace.nbytes(12, 7, dtype)
        solver.solve()
        solver.update(f=np.ones(12), ub=2.0)
        solver.solve()
        assert solver.memory_footprint == before


def test_solver_keeps_no_reference_to_the_arrays_of_the_problem() -> None:
    # the footprint counts the solver's own buffers: a reference to the H of the problem
    # would keep n² bytes alive that memory_footprint does not report
    problem, _ = random_qp(10, 6, seed=2)
    names = ("H", "f", "A", "lb", "ub", "lbA", "ubA")
    before = [sys.getrefcount(getattr(problem, name)) for name in names]
    solver = Solver(problem)
    solver.solve()
    assert [sys.getrefcount(getattr(problem, name)) for name in names] == before


def test_update_is_equivalent_to_a_fresh_solver() -> None:
    problem, _ = random_qp(15, 8, seed=1)
    assert problem.H is not None
    solver = Solver(problem)
    solver.solve()
    rng = np.random.default_rng(0)
    for _ in range(4):
        f = problem.f + 0.3 * rng.standard_normal(15)
        ub = problem.ub + rng.uniform(0.0, 0.5, 15)
        expected = solve_qp(problem.H, f, problem.A, problem.lb, ub, problem.lbA, problem.ubA)
        r = solver.update(f=f, ub=ub).solve()
        assert r.status is Status.OPTIMAL
        np.testing.assert_allclose(r.x, expected.x, atol=1e-7)
        assert r.objective == pytest.approx(expected.objective, rel=1e-8, abs=1e-8)


def test_update_returns_the_solver_and_broadcasts_scalars() -> None:
    solver = Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0))
    assert solver.update(ub=0.25) is solver
    np.testing.assert_allclose(solver.solve().x, [0.25, 0.25])
    solver.update(lb=-5.0, ub=np.inf, f=[1.0, -1.0])
    np.testing.assert_allclose(solver.solve().x, [-1.0, 1.0])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"f": [1.0]}, "shape"),
        ({"ub": [[1.0, 1.0]]}, "shape"),
        ({"lbA": [0.0, 0.0]}, "shape"),
        ({"f": [np.inf, 0.0]}, "finite"),
        ({"f": [np.nan, 0.0]}, "NaN"),
        ({"lb": [np.nan, 0.0]}, "NaN"),
        ({"ubA": [np.nan]}, "NaN"),
    ],
)
def test_update_rejects_bad_data_and_leaves_the_solver_usable(
    kwargs: dict[str, object], match: str
) -> None:
    solver = Solver(Problem(np.eye(2), [-1.0, -1.0], [[1.0, 1.0]], 0.0, 1.0, -np.inf, 1.5))
    expected = solver.solve().copy()
    with pytest.raises(ValueError, match=match):
        solver.update(**kwargs)  # type: ignore[arg-type]
    np.testing.assert_allclose(solver.solve().x, expected.x)


def test_solving_again_without_changes_costs_no_iterations() -> None:
    problem, _ = random_qp(30, 12, seed=5)
    solver = Solver(problem, Options(predict=False))
    first = solver.solve().copy()
    assert first.iterations > 1
    again = solver.solve()
    assert again.status is Status.OPTIMAL
    assert again.iterations <= 1  # the pass that finds nothing left to do
    assert again.updates == 0
    assert again.phase1_iterations == 0
    np.testing.assert_allclose(again.x, first.x, atol=1e-12)


def test_a_small_change_is_cheaper_from_the_previous_solution_than_from_scratch() -> None:
    warm_total = cold_total = 0
    options = Options(predict=False)
    for seed in range(10):
        problem, _ = random_qp(40, 15, seed=seed, active_fraction=0.4)
        rng = np.random.default_rng(seed)
        f = problem.f + 0.02 * rng.standard_normal(40)
        warm = Solver(problem, options)
        warm.solve()
        warm_total += warm.update(f=f).solve().iterations
        cold_total += Solver(problem, options).update(f=f).solve().iterations
    assert warm_total < cold_total


def test_x0_is_validated() -> None:
    solver = Solver(Problem(np.eye(3), np.zeros(3)))
    for bad in (np.zeros(2), np.zeros((3, 1)), [0.0, np.nan, 0.0], [0.0, np.inf, 0.0]):
        with pytest.raises(ValueError, match="x0"):
            solver.solve(bad)
    assert solver.solve().status is Status.OPTIMAL


def test_x0_changes_the_start_not_the_answer() -> None:
    problem, planted = random_qp(20, 10, seed=2)
    solver = Solver(problem)
    reference = solver.solve(np.zeros(20)).copy()
    for x0 in (planted.x, 10.0 * np.ones(20), -10.0 * np.ones(20)):  # the last two leave the box
        r = solver.solve(x0)
        assert r.status is Status.OPTIMAL
        np.testing.assert_allclose(r.x, reference.x, atol=1e-7)


def test_an_indefinite_hessian_is_refused() -> None:
    for h in (-np.eye(2), [[1.0, 2.0], [2.0, 1.0]], [[1.0, 0.0], [0.0, -1e-2]]):
        with pytest.raises(ValueError, match="not positive semidefinite"):
            Solver(Problem(np.asarray(h), [0.0, 0.0]))


def test_result_arrays_are_read_only_views_and_copy_owns_its_data() -> None:
    problem, _ = random_lp(10, 6, seed=0)
    solver = Solver(problem)
    r = solver.solve()
    arrays = [r.x, r.lam_x, r.lam_A, r.working_set, r.certificate]
    for a in arrays:
        assert a is not None
        assert not a.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            a[0] = 1.0
    owned = r.copy()
    x_before = owned.x.copy()
    solver.update(f=-problem.f).solve()  # overwrites the views of the first result
    np.testing.assert_array_equal(owned.x, x_before)
    for a in (owned.x, owned.lam_x, owned.lam_A):
        assert a.flags.writeable
        assert a.base is None or a.base is not r.x


def test_one_shot_functions_return_independent_writeable_results() -> None:
    first = solve_lp([1.0, -1.0], lb=-1.0, ub=1.0)
    second = solve_lp([-1.0, 1.0], lb=-1.0, ub=1.0)
    np.testing.assert_allclose(first.x, [-1.0, 1.0])
    np.testing.assert_allclose(second.x, [1.0, -1.0])
    first.x[0] = 99.0  # must not touch the other result
    np.testing.assert_allclose(second.x, [1.0, -1.0])
    qp = solve_qp(np.eye(2), [-1.0, -1.0], ub=0.5)
    assert qp.x.flags.writeable
    assert qp.lam_x.flags.writeable


def test_inconsistent_bounds_are_reported_as_such() -> None:
    r = solve_lp([1.0, 1.0], lb=[0.0, 2.0], ub=[1.0, 1.0])
    assert r.status is Status.INFEASIBLE
    assert "inconsistent" in r.message
    assert r.certificate is None
    assert r.iterations == 0


def test_status_and_message_agree_after_an_update_that_changes_the_outcome() -> None:
    solver = Solver(Problem(np.eye(1), [0.0], [[1.0]], -1.0, 1.0, -0.5, 0.5))
    assert solver.solve().status is Status.OPTIMAL
    r = solver.update(lbA=2.0, ubA=3.0).solve()
    assert r.status is Status.INFEASIBLE
    assert r.certificate is not None
    r = solver.update(lbA=-0.5, ubA=0.5).solve()
    assert r.status is Status.OPTIMAL
    np.testing.assert_allclose(r.x, [0.0], atol=1e-12)


def test_an_lp_can_be_updated_and_resolved_through_all_three_outcomes() -> None:
    solver = Solver(Problem(None, [-1.0, -1.0], [[1.0, 1.0]], 0.0, np.inf, -np.inf, 2.0))
    assert solver.solve().status is Status.OPTIMAL
    r = solver.update(ub=np.inf, ubA=np.inf).solve()
    assert r.status is Status.UNBOUNDED
    r = solver.update(ub=1.0, lbA=5.0, ubA=6.0).solve()
    assert r.status is Status.INFEASIBLE
    r = solver.update(lbA=-np.inf, ubA=2.0).solve()
    assert r.status is Status.OPTIMAL
    assert r.objective == pytest.approx(-2.0)


def test_constraints_released_in_vain_return_in_one_step() -> None:
    """Several are released at a point where no other is tied; some come straight back.

    That is no degenerate point: under the virtual perturbation they would return one per solve.
    """
    n = 60
    degenerate = zero = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        h = (q * np.geomspace(1.0, 100.0, n)) @ q.T
        f = 3.0 * rng.normal(size=n)
        a = rng.normal(size=(2 * n, n))
        solver = Solver(Problem(h, f, a, None, None, -np.ones(2 * n), np.ones(2 * n)))
        solver.solve()
        for _ in range(3):
            solver.update(f=f + 3.0 * rng.normal(size=n))
            result = solver.solve()
            assert result.status is Status.OPTIMAL
            degenerate += result.events["degenerate_points"]
            zero += result.events["zero_steps"]
    assert zero > 0  # some were released in vain
    assert degenerate == 0
