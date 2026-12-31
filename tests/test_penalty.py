"""Exact (L1) penalties ``wx``, ``wA`` against the same problem with slack variables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import nppro
from inside import python_only
from nppro import Options, Problem, Solver, Status, kkt_residuals, solve_lp, solve_ls, solve_qp
from nppro.core import penalty
from nppro.core.workspace import Workspace
from nppro.testing import sparse_copy


def _slack(p: Problem) -> Problem:
    """``v⁺, v⁻ ≥ 0``: ``lo ≤ a·x + v⁻ − v⁺ ≤ hi`` at the cost ``w(v⁺ + v⁻)``."""
    n, m = p.n, p.m
    assert isinstance(p.A, np.ndarray)
    a = np.vstack([np.eye(n), p.A])
    w = np.concatenate([np.full(n, np.inf) if p.wx is None else p.wx,
                        np.full(m, np.inf) if p.wA is None else p.wA])  # fmt: skip
    k = np.flatnonzero(np.isfinite(w))
    e = np.zeros((n + m, k.size))
    e[k, np.arange(k.size)] = 1.0
    size = n + 2 * k.size
    h = np.zeros((size, size))
    if p.H is not None:
        h[:n, :n] = p.H  # type: ignore[assignment]
    return Problem(
        h if p.H is not None else None, np.concatenate([p.qp_f, w[k], w[k]]), np.hstack([a, e, -e]),
        np.r_[np.full(n, -np.inf), np.zeros(2 * k.size)], None,
        np.r_[p.lb, p.lbA], np.r_[p.ub, p.ubA],
    )  # fmt: skip


def _check(p: Problem, r: nppro.Result, tol: float = 1e-8) -> None:
    ref = Solver(_slack(p)).solve()
    assert r.status is ref.status is Status.OPTIMAL, r.message
    shift = 0.0 if p.d is None else 0.5 * float(p.d @ p.d)
    scale = 1.0 + abs(ref.objective)
    assert r.objective == pytest.approx(ref.objective + shift, abs=tol * scale)
    assert r.objective == pytest.approx(p.objective(r.x), abs=tol * scale)
    k = kkt_residuals(p, r.x, r.lam_x, r.lam_A)
    assert k.max < tol * scale
    assert k.gap < tol * scale


def _random(seed: int, mode: str, *, lp: bool = False) -> Problem:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 25)), int(rng.integers(1, 30))
    q = rng.normal(size=(n, n))
    a = rng.normal(size=(m, n))
    x = rng.normal(size=n)
    y = a @ x
    lo, hi = y - rng.uniform(0.0, 0.5, m), y + rng.uniform(0.0, 0.5, m)
    lo[rng.random(m) < 0.2] = -np.inf
    equal = rng.random(m) < 0.1
    lo[equal] = hi[equal] = y[equal]
    wx = np.where(rng.random(n) < 0.5, rng.uniform(0.0, 2.0, n), np.inf)
    wa = np.where(rng.random(m) < 0.6, rng.uniform(0.0, 3.0, m), np.inf)
    return Problem(
        None if lp else q @ q.T / n + 0.1 * np.eye(n), 3.0 * rng.normal(size=n), a,
        x - 0.3, x + 0.3, lo, hi,
        wx=wx if "x" in mode else None, wA=wa if "A" in mode else None,
    )  # fmt: skip


@pytest.mark.parametrize("mode", ["x", "A", "xA"])
@pytest.mark.parametrize("seed", range(25))
def test_random_qps_match_the_slack_problem(seed: int, mode: str) -> None:
    p = _random(seed, mode)
    _check(p, Solver(p).solve())


@pytest.mark.parametrize("seed", range(25))
def test_random_lps_match_the_slack_problem(seed: int) -> None:
    p = _random(seed, "xA", lp=True)
    ref = Solver(_slack(p)).solve()
    r = Solver(p).solve()
    assert r.status is ref.status
    if r.status is Status.OPTIMAL:
        _check(p, r)
    else:
        assert nppro.certificate_residuals(p, r).is_valid(1e-7)


@pytest.mark.parametrize("kind", ["sparse", "no prediction", "unscaled"])
def test_other_storages_and_options(kind: str) -> None:
    p = _random(3, "A")
    options = {"no prediction": Options(predict=False), "unscaled": Options(scaling=False)}
    _check(p, Solver(sparse_copy(p) if kind == "sparse" else p, options.get(kind)).solve())


def test_a_large_weight_is_a_hard_bound_and_a_small_one_gives_way() -> None:
    # x wants 3, the bound is 1: the multiplier of the hard bound is 2
    for weight, x, lam in ((5.0, 1.0, 2.0), (2.5, 1.0, 2.0), (0.5, 2.5, 0.5), (0.0, 3.0, 0.0)):
        r = solve_qp([[1.0]], [-3.0], A=[[1.0]], ubA=1.0, wA=weight)
        assert r.x[0] == pytest.approx(x)
        assert r.lam_A[0] == pytest.approx(lam)
        r = solve_qp([[1.0]], [-3.0], ub=1.0, wx=weight)
        assert r.x[0] == pytest.approx(x)
        assert r.lam_x[0] == pytest.approx(lam)
        assert r.objective == pytest.approx(0.5 * x * x - 3.0 * x + weight * max(0.0, x - 1.0))


@pytest.mark.parametrize("seed", range(4))
def test_lasso(seed: int) -> None:
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(60, 40))
    d = c[:, :4] @ np.full(4, 2.0) + rng.normal(size=60)
    mu = 0.2 * float(np.abs(c.T @ d).max())
    r = solve_ls(c, d, lb=0.0, ub=0.0, wx=mu)
    assert r.status is Status.OPTIMAL
    gradient = c.T @ (c @ r.x - d)
    zero = r.x == 0.0
    assert 20 < np.count_nonzero(zero) < 40  # exact zeros
    assert np.all(np.abs(gradient[zero]) <= mu * (1 + 1e-9))
    np.testing.assert_allclose(gradient[~zero], -mu * np.sign(r.x[~zero]), atol=1e-8)
    assert r.objective == pytest.approx(0.5 * np.sum((c @ r.x - d) ** 2) + mu * np.abs(r.x).sum())


def test_median_regression_is_an_lp() -> None:
    rng = np.random.default_rng(0)
    t = rng.standard_cauchy(101)
    r = solve_lp([0.0], A=np.ones((101, 1)), lbA=t, ubA=t, wA=1.0)
    assert r.x[0] == pytest.approx(np.median(t))


@python_only
def test_one_side_at_a_time_only_without_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    # after the first run there is nothing to compare its cost with: that is not a degenerate point
    seen: list[tuple[bool, int]] = []
    cross = penalty.cross

    def spy(w: Workspace, P: penalty.Penalties, tol: float, single: bool) -> int:
        seen.append((single, cross(w, P, tol, single)))
        return seen[-1][1]

    monkeypatch.setattr(penalty, "cross", spy)
    rng = np.random.default_rng(0)
    q, n = rng.normal(size=(40, 40)), 40
    H, f = q @ q.T / n + 0.1 * np.eye(n), 3.0 * rng.normal(size=n)
    r = Solver(Problem(H, f, lb=-0.3, ub=0.3, wx=rng.uniform(0.0, 2.0, n))).solve()
    assert r.status is Status.OPTIMAL
    assert len(seen) > 2
    assert not any(single for single, _ in seen)
    assert seen[1][1] > 1  # so the second run changes several sides


def test_infeasible_hard_rows_and_unbounded_penalized_problems() -> None:
    r = solve_qp(np.eye(1), [0.0], A=[[1.0], [1.0]], lbA=[2.0, -np.inf], ubA=[np.inf, 1.0],
                 wA=[np.inf, np.inf])  # fmt: skip
    assert r.status is Status.INFEASIBLE
    p = Problem(None, [-1.0], A=[[1.0], [1.0], [1.0]], lbA=[2.0, -np.inf, 0.0],
                ubA=[np.inf, 1.0, 0.0], wA=[np.inf, np.inf, 1.0])  # fmt: skip
    r = Solver(p).solve()
    assert r.status is Status.INFEASIBLE
    assert nppro.certificate_residuals(p, r).is_valid(1e-9)
    p = Problem(None, [-1.0], ub=1.0, wx=0.5)  # beyond the bound the cost still falls
    r = Solver(p).solve()
    assert r.status is Status.UNBOUNDED
    assert nppro.certificate_residuals(p, r).is_valid(1e-9)


def test_repeated_solves_new_bounds_weights_and_a_fork() -> None:
    p, rng = _random(7, "A"), np.random.default_rng(0)
    solver = Solver(p)
    solver.solve()
    other = solver.fork()
    f, wa = p.f.copy(), p.wA
    assert wa is not None
    for _ in range(6):
        f = f + 0.3 * rng.normal(size=p.n)
        wa = np.where(np.isfinite(wa), rng.uniform(0.1, 3.0, p.m), np.inf)
        new = Problem(p.H, f, p.A, p.lb, p.ub, p.lbA, p.ubA, wA=wa)
        _check(new, solver.update(f=f, wA=wa).solve())
    _check(p, other.solve())
    hard = solver.update(wA=np.inf).solve()
    ref = solve_qp(p.H, f, p.A, p.lb, p.ub, p.lbA, p.ubA)  # type: ignore[arg-type]
    np.testing.assert_allclose(hard.x, ref.x, atol=1e-8)


def test_the_solution_can_be_differentiated() -> None:
    p, rng = _random(5, "A"), np.random.default_rng(1)
    v, df = rng.normal(size=p.n), rng.normal(size=p.n)
    da = rng.normal(size=(p.m, p.n))
    assert isinstance(p.A, np.ndarray)
    solver = Solver(p)
    r = solver.solve()
    assert np.any(np.abs(r.lam_A) == p.wA)  # some row is violated
    g, t = solver.gradient(v), 1e-6
    ends = [
        v @ Solver(Problem(p.H, p.f + s * df, p.A + s * da, p.lb, p.ub, p.lbA, p.ubA,
                           wA=p.wA)).solve().x
        for s in (t, -t)
    ]  # fmt: skip
    want = (ends[0] - ends[1]) / (2 * t)
    assert g.f @ df + np.sum(g.A * da) == pytest.approx(want, rel=1e-4, abs=1e-5)


def test_bad_input() -> None:
    cases: list[dict[str, Any]] = [
        {"wA": -1.0}, {"wA": [1.0, 2.0]}, {"wA": np.nan}, {"wA": 1.0, "lbA": 2.0},
    ]  # fmt: skip
    for case in cases:
        with pytest.raises(ValueError, match="wA"):
            Problem(np.eye(1), [0.0], [[1.0]], **{"ubA": 1.0, **case})
    p = Problem(np.eye(1), [0.0], [[1.0]], ubA=1.0, wA=1.0)
    with pytest.raises(ValueError, match="penalized"):
        nppro.presolve(p)
    with pytest.raises(ValueError, match="soft rows"):
        Problem(None, [0.0], C=[[1.0]], lbC=0.0, wx=1.0, lb=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        Solver(p).update(wA=-1.0)


@pytest.mark.parametrize(
    "bad", [{"lb": [1.0, 2.0, 3.0]}, {"f": [np.nan, 0.0]}, {"H": -np.eye(2)}, {"wx": -1.0}]
)
def test_a_rejected_update_changes_nothing(bad: dict[str, Any]) -> None:
    solver = Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0))
    solver.solve()
    good: dict[str, Any] = {"f": [-3.0, -3.0], "ub": 1.5, "wx": 0.1}
    with pytest.raises(ValueError, match=r"must|not positive"):
        solver.update(**(good | bad))
    assert solver.solve().x.tolist() == [1.0, 1.0]


def _unbounded_without_its_penalties(seed: int) -> Problem:
    """An LP with some free variables and some penalized bounds, whose origin violates hard rows."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 16)), int(rng.integers(1, 28))
    a = rng.normal(size=(m, n)) * (rng.random((m, n)) < 0.8)
    x = rng.normal(size=n)
    y = a @ x
    return Problem(
        None, 3.0 * rng.normal(size=n), a,
        np.where(rng.random(n) < 0.1, -np.inf, x - 2.0 * rng.random(n)), x + 2.0 * rng.random(n),
        np.where(rng.random(m) < 0.4, -np.inf, y - rng.random(m)), y + rng.random(m),
        wx=np.where(rng.random(n) < 0.3, rng.uniform(0.1, 20.0, n), np.inf),
        wA=np.where(rng.random(m) < 0.5, rng.uniform(0.1, 20.0, m), np.inf),
    )  # fmt: skip


@pytest.mark.parametrize("seed", [246, 273, 636, 981])
@pytest.mark.parametrize("predict", [True, False])
def test_the_start_is_not_far_out_on_a_ray(seed: int, predict: bool) -> None:
    # without the penalized bounds the LP is unbounded: its last point (1e16 and more) has no digit
    # left, and the solve from there was a numerical error or called the problem infeasible
    p = _unbounded_without_its_penalties(seed)
    _check(p, Solver(p, Options(predict=predict)).solve())
