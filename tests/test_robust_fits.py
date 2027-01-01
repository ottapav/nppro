"""Robust least squares: soft rows whose force has a limit (``wC``, the loss of Huber)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from nppro import (
    Options,
    Problem,
    Solver,
    Status,
    certificate_residuals,
    kkt_residuals,
    presolve,
    solve_ls,
    solve_qp,
)
from nppro.core.soft import line_search
from nppro.testing import sparse_copy

INF = np.inf


def robust_problem(seed: int, kappa: float = 1.0, dtype: Any = np.float64) -> Problem:
    """Rows with targets, ranges or one side, outliers, and forces with and without a limit."""
    rng = np.random.default_rng(seed)
    n, mc, m = int(rng.integers(1, 8)), int(rng.integers(8, 40)), int(rng.integers(0, 4))
    u, _, vt = np.linalg.svd(rng.standard_normal((mc, n)), full_matrices=False)
    C = np.sqrt(mc) * (u * np.geomspace(1.0, 1.0 / kappa, n)) @ vt
    mid = C @ rng.standard_normal(n) + 0.1 * rng.standard_normal(mc)
    mid[rng.random(mc) < 0.2] += 5.0
    kind = rng.integers(0, 4, mc)
    lo = np.where(kind == 1, -INF, mid - 0.1 * (kind != 3))
    hi = np.where(kind == 2, INF, mid + 0.1 * (kind != 3))
    wC = np.where(rng.random(mc) < 0.7, 0.3 * rng.random(mc), INF)
    box = {"lb": -0.8, "ub": 0.9} if seed % 2 else {}
    A = rng.standard_normal((m, n))
    f = C.T @ (0.1 * wC.min() * rng.standard_normal(mc))  # (small: the problem is bounded)
    return Problem(None, f, A, lbA=-0.5, ubA=0.4, C=C, lbC=lo, ubC=hi, wC=wC, dtype=dtype, **box)


def with_slacks(p: Problem) -> float:
    """Return the optimal value from ``½‖z‖² + Σ w·dist(Cx − z, range)``, a penalized QP."""
    assert p.C is not None and p.lbC is not None and p.ubC is not None and p.wC is not None
    mc, n = p.C.shape
    H = np.diag(np.r_[np.zeros(n), np.ones(mc)])
    A = np.block([[p.C, -np.eye(mc)], [np.asarray(p.A), np.zeros((p.m, mc))]])
    free = np.full(mc, INF)
    r = solve_qp(
        H, np.r_[p.f, np.zeros(mc)], A, np.r_[p.lb, -free], np.r_[p.ub, free],
        np.r_[p.lbC, p.lbA], np.r_[p.ubC, p.ubA], wA=np.r_[p.wC, np.full(p.m, INF)],
    )  # fmt: skip
    assert r.ok, r.message
    return r.objective


@pytest.mark.parametrize("seed", range(60))
def test_a_robust_fit_matches_the_qp_with_slacks(seed: int) -> None:
    p = robust_problem(seed)
    r = Solver(p).solve()
    assert r.ok, r.message
    assert r.objective == pytest.approx(with_slacks(p), rel=1e-7, abs=1e-8)
    assert r.objective == pytest.approx(p.objective(r.x), rel=1e-12, abs=1e-12)
    k = kkt_residuals(p, r.x, r.lam_x, r.lam_A)
    assert k.max < 1e-8


@pytest.mark.parametrize("seed", range(20))
def test_ill_conditioned_robust_fits_reach_the_rounding_level(seed: int) -> None:
    """``κ(C) = 1e6``: the normal equations would leave four digits."""
    p = robust_problem(seed, kappa=1e6)
    r = Solver(p).solve()
    assert r.ok, r.message
    assert p.C is not None
    C = np.asarray(p.C)
    size = np.abs(C).sum(axis=0).max() * (1.0 + np.abs(C @ r.x).max())
    assert kkt_residuals(p, r.x, r.lam_x, r.lam_A).stationarity < 1e-11 * size


@pytest.mark.parametrize("seed", range(12))
def test_robust_fits_in_float32(seed: int) -> None:
    p = robust_problem(seed, dtype=np.float32)
    r = Solver(p, Options(tol_dual=1e-4, tol_primal=1e-5)).solve()
    assert r.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
    assert r.objective == pytest.approx(with_slacks(robust_problem(seed)), rel=1e-3, abs=1e-3)


def test_a_limit_above_all_residuals_changes_nothing() -> None:
    p = robust_problem(3)
    data: dict[str, Any] = {"A": p.A, "C": p.C, "lbC": p.lbC, "ubC": p.ubC}
    plain, high = (Problem(None, p.f, wC=w, **data) for w in (INF, 1e3))
    assert plain.wC is None
    assert high.wC is not None
    np.testing.assert_allclose(Solver(high).solve().x, Solver(plain).solve().x, rtol=1e-12)


def test_a_target_is_a_range_of_one_point() -> None:
    rng = np.random.default_rng(0)
    C, d = rng.standard_normal((30, 4)), rng.standard_normal(30)
    a, b = solve_ls(C, d, wC=0.3), solve_ls(C, lbC=d, ubC=d, wC=0.3)
    np.testing.assert_array_equal(a.x, b.x)
    p = Problem(None, np.zeros(4), C=C, d=d, wC=0.3)
    assert p.is_soft
    assert p.d is None
    assert "robust least squares" in repr(p)
    fit = Problem(None, np.zeros(4), C=C, d=d, wC=INF)  # no limit: ordinary least squares
    assert not fit.is_soft
    np.testing.assert_array_equal(fit.d, d)


def test_small_limits_give_the_least_sum_of_distances() -> None:
    """The median: as the limit goes to zero the loss is ``w·|r|``."""
    d = np.array([1.0, 2.0, 4.0, 8.0, 100.0])
    assert solve_ls(np.ones((5, 1)), d, wC=1e-3).x[0] == pytest.approx(4.0, abs=2e-3)


def test_a_row_without_force_does_not_count() -> None:
    rng = np.random.default_rng(1)
    C, d, wC = rng.standard_normal((12, 3)), rng.standard_normal(12), np.full(12, 0.4)
    wC[::3] = 0.0
    kept = wC > 0.0
    r = solve_ls(C, d, wC=wC, lb=-0.3)
    np.testing.assert_allclose(r.x, solve_ls(C[kept], d[kept], wC=0.4, lb=-0.3).x, atol=1e-10)
    assert solve_ls(C, d, wC=0.0).objective == 0.0


def test_new_limits_rows_and_forks_start_warm() -> None:
    rng = np.random.default_rng(2)
    C, d = rng.standard_normal((40, 5)), rng.standard_normal(40)
    s = Solver(Problem(None, np.zeros(5), C=C, lbC=d, ubC=d, lb=-0.2, ub=0.2))
    s.solve()
    for wC in (0.5, np.linspace(0.05, 1.0, 40), 0.1, INF):
        got = s.update(wC=wC).solve()
        assert got.ok
        want = solve_ls(C, d, lb=-0.2, ub=0.2, wC=wC)
        np.testing.assert_allclose(got.x, want.x, atol=1e-8)
        np.testing.assert_allclose(s.fork().solve().x, want.x, atol=1e-8)
    s.update(wC=0.1).solve()
    more = rng.standard_normal((40, 5))  # a new C keeps the limits
    want = solve_ls(more, d, lb=-0.2, ub=0.2, wC=0.1)
    np.testing.assert_allclose(s.update(C=more).solve().x, want.x, atol=1e-8)
    fewer = s.update(C=C[:9], lbC=d[:9], ubC=d[:9], wC=0.2).solve()
    want = solve_ls(C[:9], d[:9], lb=-0.2, ub=0.2, wC=0.2)
    np.testing.assert_allclose(fewer.x, want.x, atol=1e-8)


def test_presolved_saved_and_sparse_problems(tmp_path: Any) -> None:
    p = robust_problem(5)
    want = Solver(p).solve().copy()
    q = presolve(p)
    q.save(tmp_path / "p.npz")
    loaded = type(q).load(tmp_path / "p.npz")
    np.testing.assert_array_equal(loaded.wC, p.wC)
    for other in (q, loaded, sparse_copy(p)):
        assert Solver(other).solve().objective == pytest.approx(want.objective, rel=1e-9)
    with np.load(tmp_path / "p.npz") as data:  # a file of format 1 has no limits
        old: dict[str, Any] = {k: data[k] for k in data.files if k != "wC"}
        old["format"] = np.array(1)
    np.savez(tmp_path / "old.npz", **old)
    assert type(q).load(tmp_path / "old.npz").wC is None


def test_a_robust_fit_is_unbounded_if_the_linear_term_beats_the_forces() -> None:
    C, wC = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]]), np.array([0.5, 0.25, 0.5])
    for slope, bounded in ((0.74, True), (0.76, False)):  # along x[0] the forces are 0.75
        p = Problem(None, [slope, 0.0], C=C, d=[1.0, 2.0, 3.0], wC=wC)
        r = Solver(p).solve()
        assert r.status is (Status.OPTIMAL if bounded else Status.UNBOUNDED)
        if not bounded:
            c = certificate_residuals(p, r)
            assert c is not None
            assert c.is_valid()
    p = Problem(None, [0.6, 0.0], C=C, d=[1.0, 2.0, 3.0], wC=wC)
    r = Solver(p).solve()
    fake = r.copy()
    object.__setattr__(fake, "status", Status.UNBOUNDED)
    object.__setattr__(fake, "certificate", np.array([-1.0, 0.0]))
    c = certificate_residuals(p, fake)
    assert c is not None
    assert not c.is_valid()  # the forces are in the price of the ray


@pytest.mark.parametrize("seed", range(40))
def test_rays_with_limited_forces_end_or_fall_forever(seed: int) -> None:
    """Beyond the last breakpoint the slope is ``a0 + Σ cap·|v|``: rounding must not bend it."""
    rng = np.random.default_rng(seed)
    for _ in range(50):
        m = int(rng.integers(1, 12))
        y, v, cap = rng.standard_normal(m), rng.standard_normal(m), rng.random(m)
        lo = y + rng.standard_normal(m)
        hi = lo + rng.random(m) * rng.integers(0, 2, m)
        size = float(cap @ np.abs(v))
        for a0 in (-size * (1.0 + 1e-6), -size, -size * (1.0 - 1e-6), -2.0 * size):
            t = line_search(
                y, v, lo, hi, cap, a0, INF, np.zeros(4 * m), float(np.finfo(np.float64).eps)
            )
            if a0 < -size:
                assert t == INF
            else:  # at the latest where the last row reaches its limit
                last = np.max(np.maximum((lo - cap - y) / v, (hi + cap - y) / v))
                assert t <= max(last, 0.0) * (1.0 + 1e-9)


def test_an_unbounded_fit_does_not_spoil_the_next_solve() -> None:
    for seed in range(60):
        rng = np.random.default_rng(seed)
        n, mc = int(rng.integers(2, 10)), 20
        C, d = rng.standard_normal((mc, n)), rng.standard_normal(mc)
        lb, wC = np.where(rng.random(n) < 0.5, -1.0, -INF), 0.1 * rng.random(mc)
        strong = 5.0 * rng.standard_normal(n)
        s = Solver(Problem(None, strong, lb=lb, C=C, d=d, wC=wC))
        for f in (strong, strong * 1.1, np.zeros(n), strong, 0.01 * strong):
            r = s.update(f=f).solve()
            fresh = Solver(Problem(None, f, lb=lb, C=C, d=d, wC=wC)).solve()
            assert r.status is fresh.status, (seed, r.message, fresh.message)
            if r.ok:
                assert r.objective == pytest.approx(fresh.objective, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("seed", [454, 448, 362])
def test_a_ray_that_the_rows_stop_does_not_come_again(seed: int) -> None:
    """The engine takes the smallest direction of ``C`` for a ray; the exact search does not.

    Up to 1.4.0 the loop went back to the same point until the iteration limit.
    """
    kappa = 1e6 if seed == 454 else 1e8
    rng = np.random.default_rng(seed)
    n, mc = int(rng.integers(2, 8)), int(rng.integers(2, 30))
    u, _, vt = np.linalg.svd(rng.standard_normal((mc, n)), full_matrices=False)
    C = np.sqrt(mc) * (u * np.geomspace(1.0, 1.0 / kappa, min(n, mc))) @ vt
    y = C @ rng.standard_normal(n) + 0.1 * rng.standard_normal(mc)
    w = rng.random(mc)
    lo = np.where(rng.random(mc) < 0.4, -INF, y - 0.1 * w)
    hi = np.where(rng.random(mc) < 0.4, INF, y + 0.1 * w)
    f = C.T @ (0.1 * rng.standard_normal(mc)) if seed % 3 else np.zeros(n)
    box: dict[str, Any] = {"lb": -0.8, "ub": 0.9} if seed % 2 else {}
    A = rng.standard_normal((2, n)) if seed % 4 > 1 else None
    p = Problem(None, f, A, ubA=0.3 if A is not None else None, C=C, lbC=lo, ubC=hi, **box)
    r = Solver(p).solve()
    assert r.events["newton_solves"] < 1000
    # with 1e8 the rounding of the platform decides whether the tolerance is reached
    assert r.ok or (kappa == 1e8 and r.status is Status.SUBOPTIMAL), r.message


def test_limit_errors() -> None:
    C, d = np.eye(2), np.zeros(2)
    with pytest.raises(ValueError, match="give C"):
        Problem(np.eye(2), d, wC=1.0)
    for bad in (-1.0, np.nan, [1.0]):
        with pytest.raises(ValueError, match="wC must"):
            Problem(None, d, C=C, d=d, wC=bad)
    with pytest.raises(ValueError, match="cannot be combined"):
        Problem(None, d, C=C, d=d, wC=1.0, lb=0.0, wx=1.0)
    s = Solver(Problem(None, d, C=C, d=d, wC=1.0))
    with pytest.raises(ValueError, match="wC must"):
        s.update(wC=-1.0)
    with pytest.raises(ValueError, match="no target d"):
        s.update(d=d)
    with pytest.raises(ValueError, match="only be updated for soft"):
        Solver(Problem(None, d, C=C, d=d)).update(wC=1.0)
    with pytest.raises(ValueError, match="only be updated for soft"):
        Solver(Problem(None, d, C=C, d=d)).update(C=C, wC=1.0)


@pytest.mark.parametrize("seed", [2261, 5672, 12458, 25976])
def test_an_active_row_that_leaves_its_bound_is_noticed(seed: int) -> None:
    """Few rows are fitted, so the last stage of each fit has only a tiny weight.

    An active row that the factor cannot tell from the others then leaves its bound, into the
    feasible set: the result was SUBOPTIMAL, with a gap of up to 0.5.
    """
    rng = np.random.default_rng(seed)
    n, mc, m = int(rng.integers(4, 18)), int(rng.integers(6, 30)), int(rng.integers(3, 20))
    C, x, A = rng.normal(size=(mc, n)), rng.normal(size=n), rng.normal(size=(m, n))
    middle, width = C @ x + rng.normal(size=mc), 2 * rng.random(mc)
    wC = np.where(rng.random(mc) < 0.6, 3 * rng.random(mc), INF)
    f, y = rng.normal(size=n) * rng.choice([0.1, 1, 10]), A @ x
    lb, ub = x - 3 * rng.random(n), x + 3 * rng.random(n)
    lbA, ubA = y - 2 * rng.random(m), y + 2 * rng.random(m)
    p = Problem(None, f, A, lb, ub, lbA, ubA, C=C, lbC=middle - width, ubC=middle + width, wC=wC)
    r = Solver(p).solve()
    assert r.status is Status.OPTIMAL
    assert r.duality_gap <= 1e-8
