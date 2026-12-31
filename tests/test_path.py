"""The projected path search (ROADMAP D4, §4.3; ``nppro.core.path``): box QPs and few rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import pathref
from inside import python_only
from nppro import Options, Problem, Solver, Status, kkt_residuals
from nppro.core import engine, face, line, path
from nppro.core.workspace import FIXED, FREE, LOWER, UPPER, Workspace, path_rows
from nppro.testing import random_lp, random_qp

CASES = [
    (20, 0.1, 0.0, 0.0),
    (20, 0.9, 0.0, 0.0),
    (80, 0.5, 0.0, 0.0),
    (80, 0.9, 0.5, 0.1),  # degenerate: multipliers and slacks that vanish together
    (120, 0.9, 0.3, 0.05),
]
# the working set of a problem with rows is predicted by default: without that, the path does it
PATH = Options(predict=False)


def box(
    n: int, seed: int, active: float, degenerate: float, equality: float
) -> tuple[Problem, np.ndarray]:
    problem, planted = random_qp(
        n, 0, seed=seed, active_fraction=active, degenerate_fraction=degenerate,
        equality_fraction=equality, infinite_fraction=0.1,
    )  # fmt: skip
    return problem, planted.x


@pytest.mark.parametrize(("n", "active", "degenerate", "equality"), CASES)
@pytest.mark.parametrize("seed", range(2))
def test_box_qp_reaches_the_planted_solution(
    n: int, active: float, degenerate: float, equality: float, seed: int
) -> None:
    problem, x_star = box(n, seed, active, degenerate, equality)
    r = Solver(problem).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-6
    assert np.max(np.abs(r.x - x_star)) < 1e-6 * (1.0 + np.max(np.abs(x_star)))
    assert r.iterations <= 30  # the ratio test takes about one iteration per fixed variable


# ------------------------------------------------------------------ the path with affine rows
def _face_with_rows(
    n: int, m: int, k: int, seed: int, twins: bool = False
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
    if twins:  # the last rows repeat the first
        a[m // 2 :], la[m // 2 :], ua[m // 2 :] = a[: m // 2], la[: m // 2], ua[: m // 2]
    ua[:k] = y0[:k]  # the first k rows are active at their upper bound
    n1 = n + 1
    w = Workspace.allocate(n, m)
    w.A_dense[:, :n] = a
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


@pytest.mark.parametrize(("n", "m", "k"), [(48, 0, 0), (48, 6, 0), (64, 8, 2), (96, 12, 5)])
@pytest.mark.parametrize("seed", range(6))
def test_one_path_matches_the_reference(n: int, m: int, k: int, seed: int) -> None:
    """The compiled path takes the reference's events and ends at its point (``pathref``)."""
    w, h, data = _face_with_rows(n, m, k, seed)
    ref = pathref.dense_path(data)
    capacity = path_rows(n, m)
    assert k + len(ref.hit_rows) <= path.row_cap(len(data.free), capacity)  # room for all rows
    progress, activated, _ = path.search(h, w, 0.0, 1e-9, 1e-9, 1e-6, capacity)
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


def test_a_path_without_room_for_a_row_ends_there() -> None:
    n, m, k = 96, 32, 2
    w, h, data = _face_with_rows(n, m, k, 0)
    capacity = path_rows(n, m)
    ref, room = pathref.dense_path(data), path.row_cap(len(data.free), capacity)
    assert k + len(ref.hit_rows) > room
    progress, activated, _ = path.search(h, w, 0.0, 1e-9, 1e-9, 1e-6, capacity)
    assert progress and 0 < activated < len(ref.fixed) + len(ref.hit_rows)
    assert np.count_nonzero(w.ws[n + 1 :] != FREE) == room + 1  # the row met last ends the path
    x, step = w.x[:n], w.x[:n] - data.x0
    assert np.all((data.lb <= x) & (x <= data.ub))
    y = data.A @ x
    assert np.all((data.la - 1e-12 <= y) & (y <= data.ua + 1e-12))
    assert data.g0 @ step + 0.5 * step @ h @ step < 0.0  # the objective went down


def test_a_row_met_together_with_its_copy_ends_the_path() -> None:
    n, m = 64, 8
    w, h, data = _face_with_rows(n, m, 0, 0, twins=True)
    ref = pathref.dense_path(data)
    assert ref.hit_rows
    progress, _, _ = path.search(h, w, 0.0, 1e-9, 1e-9, 1e-6, path_rows(n, m))
    assert progress
    rows = w.ws[n + 1 :]
    assert np.count_nonzero(rows) == 2  # the row and its copy
    np.testing.assert_array_equal(rows[: m // 2], rows[m // 2 :])


@python_only
def test_the_path_ends_when_as_many_rows_as_variables_are_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The direction is 0 there. A projection would leave its rounding, and the path follow that."""
    left = []
    project = path._project

    def observed(A: Any, kk: Any, nF: int, perm: Any, st: Any, *rest: Any) -> None:
        left.append((np.count_nonzero(st[:nF] == line.MOVING), kk))
        project(A, kk, nF, perm, st, *rest)

    monkeypatch.setattr(path, "_project", observed)
    n, k = 32, 3
    square = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        h = np.diag(rng.uniform(1.0, 2.0, n))
        w = Workspace.allocate(n, k)
        w.A_dense[:, :n] = rng.standard_normal((k, n))
        w.f[:n] = w.fk[:n] = -50.0 * rng.standard_normal(n)
        reach = rng.uniform(0.1, 0.5, n)
        reach[-k:] = 1e6  # the last three variables meet no bound
        w.lb[:n], w.ub[:n] = -reach, reach
        w.lbA[:], w.ubA[:] = -1e9, 0.0
        w.ws[:] = FREE
        w.ws[n:] = FIXED, *(UPPER,) * k
        assert face.reset(h, w.A, w, 0.0, 1e-6) == face.OK
        engine.refresh(h, w, 0.0)
        face.newton_direction(h, w.A, w)
        progress, _, _ = path.search(h, w, 0.0, 1e-9, 1e-9, 1e-6, path_rows(n, k))
        assert progress
        np.testing.assert_allclose(w.A_dense[:, :n] @ w.x[:n], 0.0, atol=1e-9)
        square += np.count_nonzero(w.ws[:n] == FREE) == k
    assert square  # some paths come to that point
    assert all(moving > rows for moving, rows in left)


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


@pytest.mark.parametrize(("n", "m"), [(100, 2), (100, 10), (160, 16)])
@pytest.mark.parametrize("seed", range(2))
def test_few_rows_take_few_iterations(n: int, m: int, seed: int) -> None:
    """With few active rows a cold solve needs tens of iterations, not one per active bound."""
    problem = _few_rows(n, m, seed)
    r = Solver(problem, PATH).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-8
    assert r.working_set is not None
    assert int(np.count_nonzero(r.working_set[:n])) > n // 4  # many bounds active
    assert r.iterations <= 40  # the ratio test takes one for every active bound


@pytest.mark.parametrize(("n", "m", "active"), [(60, 20, 0.2), (100, 10, 0.5), (80, 40, 0.3)])
@pytest.mark.parametrize("seed", range(3))
def test_rows_reach_the_planted_solution(n: int, m: int, active: float, seed: int) -> None:
    problem, planted = random_qp(
        n, m, seed=seed, active_fraction=active, infinite_fraction=0.1, degenerate_fraction=0.2
    )
    r = Solver(problem, PATH).solve()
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
    r = Solver(tight, PATH).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(tight, r.x, r.lam_x, r.lam_A).max < 1e-8
    assert r.working_set is not None
    assert int(np.count_nonzero(r.working_set[41:])) > path.row_cap(40, 32)


def test_rows_in_single_precision() -> None:
    problem, planted = random_qp(80, 8, seed=7, active_fraction=0.5, dtype=np.float32)
    r = Solver(problem, PATH).solve()
    assert r.status in (Status.OPTIMAL, Status.SUBOPTIMAL), r.message
    np.testing.assert_allclose(r.x, planted.x, atol=2e-2 * (1.0 + np.max(np.abs(planted.x))))


def test_a_box_lp_takes_one_path() -> None:
    rng = np.random.default_rng(3)
    f = -rng.random(200)
    r = Solver(Problem(None, f, lb=np.zeros(200), ub=1.0 + rng.random(200)), PATH).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert r.iterations <= 3
    assert np.all(r.x > 0.99)


@pytest.mark.parametrize("m", [0, 3])
def test_an_unbounded_lp_ends_with_a_ray_after_the_path(m: int) -> None:
    """The path meets the bounds of all variables but one; the ray along that one is left."""
    ub = np.r_[np.arange(1.0, 20.0), np.inf]
    A = np.c_[np.ones((m, 19)) * np.arange(1, m + 1)[:, None], np.zeros(m)] if m else None
    problem = Problem(None, -np.ones(20), A, lb=0.0, ub=ub, ubA=np.full(m, 50.0) if m else None)
    r = Solver(problem, PATH).solve()
    assert r.status is Status.UNBOUNDED, r.message


@pytest.mark.parametrize("seed", range(4))
def test_an_lp_with_few_rows_takes_the_path_through_them(seed: int) -> None:
    problem, planted = random_lp(120, 10, seed=seed)
    r = Solver(problem, PATH).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert kkt_residuals(problem, r.x, r.lam_x, r.lam_A).max < 1e-8
    np.testing.assert_allclose(r.x, planted.x, atol=1e-6)
    assert r.iterations + r.phase1_iterations < 80  # 137 to 217 with one release at a time
