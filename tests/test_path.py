"""The projected path search (ROADMAP D4, §4.3; ``nppro._core.path``): box QPs and few rows."""

from __future__ import annotations

import numpy as np
import pytest

from nppro import Options, Problem, Solver, Status, kkt_residuals
from nppro._core import engine, face, path
from nppro._core.workspace import FIXED, FREE, LOWER, UPPER, Workspace, path_rows
from nppro.testing import pathref, random_psd_qp, random_qp

CASES = [
    (20, 0.1, 0.0, 0.0),
    (20, 0.9, 0.0, 0.0),
    (80, 0.5, 0.0, 0.0),
    (80, 0.9, 0.5, 0.1),  # degenerate: multipliers and slacks that vanish together
    (200, 0.3, 0.0, 0.0),
    (200, 0.9, 0.3, 0.05),
]


def box(
    n: int, seed: int, active: float, degenerate: float, equality: float
) -> tuple[Problem, np.ndarray]:
    problem, planted = random_qp(
        n, 0, seed=seed, active_fraction=active, degenerate_fraction=degenerate,
        equality_fraction=equality, infinite_fraction=0.1,
    )  # fmt: skip
    return problem, planted.x


@pytest.mark.parametrize(("n", "active", "degenerate", "equality"), CASES)
@pytest.mark.parametrize("seed", range(3))
def test_box_qp_reaches_the_planted_solution(
    n: int, active: float, degenerate: float, equality: float, seed: int
) -> None:
    problem, x_star = box(n, seed, active, degenerate, equality)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-6
    assert np.max(np.abs(r.x - x_star)) < 1e-6 * (1.0 + np.max(np.abs(x_star)))


@pytest.mark.parametrize(("n", "active", "degenerate", "equality"), CASES)
def test_same_optimum_as_the_ratio_test_route(
    n: int, active: float, degenerate: float, equality: float
) -> None:
    """A redundant zero row sends the run through the ratio test (one bound per iteration)."""
    problem, _ = box(n, 5, active, degenerate, equality)
    assert problem.H is not None
    with_row = Problem(
        problem.H, problem.f, np.zeros((1, n)), problem.lb, problem.ub, [-1.0], [1.0]
    )
    a = Solver(problem).solve()
    b = Solver(with_row).solve()
    assert a.status is Status.OPTIMAL
    assert b.status is Status.OPTIMAL
    scale = 1.0 + abs(b.objective)
    assert abs(a.objective - b.objective) < 1e-8 * scale
    assert np.max(np.abs(a.x - b.x)) < 1e-6 * (1.0 + np.max(np.abs(b.x)))


@pytest.mark.parametrize("seed", range(3))
def test_many_bounds_per_iteration(seed: int) -> None:
    """From the origin a box QP with many active bounds needs few iterations, not one per bound."""
    problem, _ = box(200, seed, 0.9, 0.0, 0.0)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL
    assert r.working_set is not None
    fixed = int(np.sum(r.working_set[:200] != 0))
    assert fixed > 100
    assert r.iterations <= 40  # the ratio test takes about one iteration per fixed variable


def test_semidefinite_hessian() -> None:
    """The proximal loop runs the same passes: a box QP with a singular H takes the path too."""
    problem, _ = random_psd_qp(60, 0, rank=20, seed=3)
    with_row = Problem(
        problem.H, problem.f, np.zeros((1, 60)), problem.lb, problem.ub, [-1.0], [1.0]
    )
    a = Solver(problem).solve()
    b = Solver(with_row).solve()
    assert a.status is b.status
    if a.status is Status.OPTIMAL:
        assert abs(a.objective - b.objective) < 1e-7 * (1.0 + abs(b.objective))


def test_single_precision() -> None:
    problem, x_star = random_qp(40, 0, seed=2, active_fraction=0.6, dtype=np.float32)
    r = Solver(problem).solve()
    assert r.status in (Status.OPTIMAL, Status.OPTIMAL_INACCURATE)
    assert np.max(np.abs(r.x - x_star.x)) < 1e-2 * (1.0 + np.max(np.abs(x_star.x)))


def test_warm_start_after_a_change_of_f() -> None:
    problem, _ = box(100, 1, 0.6, 0.0, 0.0)
    s = Solver(problem, Options())
    s.solve()
    rng = np.random.default_rng(0)
    for _ in range(5):
        f = problem.f + 0.05 * rng.standard_normal(100) * (1.0 + np.abs(problem.f))
        r = s.update(f=f).solve()
        fresh = Solver(Problem(problem.H, f, None, problem.lb, problem.ub, None, None)).solve()
        assert r.status is Status.OPTIMAL
        assert abs(r.objective - fresh.objective) < 1e-8 * (1.0 + abs(fresh.objective))


# ------------------------------------------------------------------ the path with affine rows
def _face_with_rows(
    n: int, m: int, k: int, seed: int
) -> tuple[Workspace, np.ndarray, pathref.PathData]:
    """A QP face with ``k`` active rows at an interior point, set up in a workspace and solved.

    Returns the workspace after the Newton direction of the face, ``H`` and the same path as
    the reference's data. The inactive rows have bounds that some of them reach along the path.
    """
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h = (q * np.logspace(0, 2, n)) @ q.T
    h = (h + h.T) / 2
    f = -h @ (3.0 * rng.standard_normal(n))
    a = rng.standard_normal((m, n)) / np.sqrt(n)
    x0 = rng.uniform(-0.5, 0.5, n)
    lb, ub = -1.0 - rng.uniform(0, 1, n), 1.0 + rng.uniform(0, 1, n)
    y0 = a @ x0
    la, ua = y0 - 0.3 - rng.uniform(0, 1, m), y0 + 0.3 + rng.uniform(0, 1, m)
    ua[:k] = y0[:k]  # the first k rows are active at their upper bound
    n1 = n + 1
    w = Workspace.allocate(n, m)
    w.A[:, :n] = a
    w.f[:n] = f
    w.fk[:n] = f
    w.lb[:n], w.ub[:n] = lb, ub
    w.lbA[:], w.ubA[:] = la, ua
    w.x[:n] = x0
    w.ws[:] = FREE
    w.ws[n] = FIXED  # κ
    w.ws[n1 : n1 + k] = UPPER
    assert face.reset(h, w.A, w, 0.0, 1e-6) == face.OK
    engine.refresh(h, w, 0.0)
    face.newton_direction(h, w.A, w)
    free = np.array([w.perm[r] for r in range(w.cnt[0])], dtype=np.int64)
    d0 = np.zeros(n)
    d0[free] = w.d[: len(free)]
    data = pathref.PathData(
        h, h @ x0 + f, x0.copy(), lb, ub, a, la, ua, free, np.arange(k, dtype=np.int64), d0
    )
    return w, h, data


@pytest.mark.parametrize(("n", "m", "k"), [(48, 0, 0), (48, 6, 0), (64, 12, 2), (96, 20, 5)])
@pytest.mark.parametrize("seed", range(6))
def test_one_path_matches_the_reference(n: int, m: int, k: int, seed: int) -> None:
    """The compiled path takes the reference's events and ends at its point (``pathref``)."""
    w, h, data = _face_with_rows(n, m, k, seed)
    ref = pathref.dense_path(data)
    capacity = path_rows(n, m)
    if k + len(ref.hit_rows) > path.row_cap(len(data.free), capacity):
        pytest.skip("the reference meets more rows than the projection holds")
    progress, activated, _ = path.search(h, w, 0.0, 1e-9, 1e-9, 1e-6, 1e-12, capacity)
    assert progress
    assert activated == len(ref.fixed) + len(ref.hit_rows)
    n1 = n + 1
    fixed = {(i, int(w.ws[i])) for i in range(n) if w.ws[i] in (LOWER, UPPER)}
    assert fixed == {(i, LOWER if c < 0 else UPPER) for i, c in ref.fixed}
    rows = {(j, int(w.ws[n1 + j])) for j in range(k, m) if w.ws[n1 + j] != FREE}
    assert rows == {(j, LOWER if c < 0 else UPPER) for j, c in ref.hit_rows}
    np.testing.assert_allclose(w.x[:n], ref.x, atol=1e-9, rtol=0)
    np.testing.assert_allclose(w.g[:n], h @ w.x[:n] + data.g0 - h @ data.x0, atol=1e-9)
    inactive = w.ws[n1:] == FREE
    np.testing.assert_allclose(w.y[inactive], (data.A @ w.x[:n])[inactive], atol=1e-12)


def _few_rows(n: int, m: int, seed: int) -> Problem:
    """A dense QP whose rows are mostly inactive at the solution (the path's domain)."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h = (q * np.logspace(0, 2, n)) @ q.T
    a = rng.standard_normal((m, n)) / np.sqrt(n)
    return Problem(
        (h + h.T) / 2, -h @ rng.standard_normal(n), a,
        -np.abs(rng.standard_normal(n)) - 0.05, np.abs(rng.standard_normal(n)) + 0.05,
        -np.abs(rng.standard_normal(m)) * 0.5 - 0.05, np.abs(rng.standard_normal(m)) * 0.5 + 0.05,
    )  # fmt: skip


@pytest.mark.parametrize(("n", "m"), [(100, 2), (200, 5), (200, 20), (300, 30)])
@pytest.mark.parametrize("seed", range(3))
def test_few_rows_take_few_iterations(n: int, m: int, seed: int) -> None:
    """With few active rows a cold solve needs tens of iterations, not one per active bound."""
    problem = _few_rows(n, m, seed)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-8
    assert r.working_set is not None
    assert int(np.count_nonzero(r.working_set[:n])) > n // 4  # many bounds active
    assert r.iterations <= 70  # the ratio test took 110–250 on these (ROADMAP §4.3)


@pytest.mark.parametrize(("n", "m", "active"), [(60, 20, 0.2), (120, 10, 0.5), (120, 60, 0.3)])
@pytest.mark.parametrize("seed", range(4))
def test_rows_reach_the_planted_solution(n: int, m: int, active: float, seed: int) -> None:
    problem, planted = random_qp(
        n, m, seed=seed, active_fraction=active, infinite_fraction=0.1, degenerate_fraction=0.2
    )
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-6
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6 * (1.0 + np.max(np.abs(planted.x))))


def test_the_projection_has_a_cap() -> None:
    """At most min(32, p) rows, and one per 8 free variables, take part in a path."""
    assert path_rows(200, 100) == 32
    assert path_rows(10, 3) == 3
    assert path.row_cap(200, 32) == 25
    assert path.row_cap(400, 32) == 32
    assert path.row_cap(5, 32) == 1


def test_rows_beyond_the_cap_end_the_path_and_the_solve_still_converges() -> None:
    """Many rows met on the way (more than the projection holds): the ratio test takes over."""
    problem = _few_rows(40, 30, 1)
    tight = Problem(problem.H, problem.f * 10, problem.A, problem.lb * 10, problem.ub * 10,
                    problem.lbA * 0.05, problem.ubA * 0.05)  # fmt: skip
    r = Solver(tight).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(tight, r.x, r.lam_x, r.lam_A).max < 1e-8
    assert r.working_set is not None
    assert int(np.count_nonzero(r.working_set[41:])) > path.row_cap(40, 32)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rows_single_and_double_precision(dtype: type) -> None:
    problem, planted = random_qp(80, 8, seed=7, active_fraction=0.5, dtype=dtype)
    r = Solver(problem).solve()
    assert r.status in (Status.OPTIMAL, Status.OPTIMAL_INACCURATE), r.message
    tol = 1e-6 if dtype is np.float64 else 2e-2
    np.testing.assert_allclose(r.x, planted.x, atol=tol * (1.0 + np.max(np.abs(planted.x))))
