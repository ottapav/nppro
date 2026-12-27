"""What one solve leaves behind must not reach the next: factor, point, limits, new data."""

import copy
import pickle
from collections.abc import Callable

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
from nppro.core import start
from nppro.core.workspace import Workspace


def random_rows(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``H, f, A, y`` with ``y = A x`` for some ``x``."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(1, 8)), int(rng.integers(2, 9))
    G = rng.standard_normal((n, n))
    A = rng.standard_normal((m, n))
    y = A @ rng.standard_normal(n)
    return G.T @ G + 0.1 * np.eye(n), 3.0 * rng.standard_normal(n), A, y


# --------------------------------------------------------------------- the factor of Phase I
@pytest.mark.parametrize("seed", range(40))
def test_a_solve_that_ends_in_phase_one_leaves_no_factor(seed: int) -> None:
    H, f, A, y = random_rows(seed)
    rng = np.random.default_rng(seed)
    right = solve_qp(H, f, A, lbA=y - 1.0, ubA=y + 1.0)
    # stopped by the limit
    s = Solver(Problem(H, f, A, lbA=y - 1.0, ubA=y + 1.0), Options(predict=False, max_iter=2))
    s.solve(5.0 * rng.standard_normal(f.size))
    for _ in range(40):
        r = s.solve()
        if r.status is not Status.MAX_ITER:
            assert r.objective == pytest.approx(right.objective, rel=1e-8, abs=1e-8)
            break
    # infeasible: two copies of a row with disjoint ranges
    B, z = np.vstack([A, A[:1]]), np.append(y, y[0])
    apart = np.zeros(z.size)
    apart[-1] = 4.0
    s = Solver(Problem(H, f, B, lbA=z + apart - 1.0, ubA=z + apart + 1.0), Options(predict=False))
    assert s.solve(3.0 * rng.standard_normal(f.size)).status is Status.INFEASIBLE
    r = s.update(lbA=z - 1.0, ubA=z + 1.0).solve()
    assert r.objective == pytest.approx(right.objective, rel=1e-8, abs=1e-8)


def test_only_dependent_rows_are_reported_as_dependent() -> None:
    A = np.vstack([np.eye(3), np.eye(3)[:1]])  # the last row repeats the first
    f = np.full(3, -5.0)
    rank_one = {"C": np.ones((1, 3)), "d": [0.0]}  # its solve drops the factor at the end
    for H, fit in ((np.eye(3), {}), (None, rank_one)):
        p = Problem(H, f, A, ubA=1.0, **fit)  # type: ignore[arg-type]
        for q in (p, presolve(p)):
            r = Solver(q).solve()
            assert r.working_set is not None
            codes = r.working_set[3:].tolist()
            assert codes[1:3] == [1, 1]
            assert sorted([codes[0], codes[3]]) in ([1, 3], [0, 1])  # one of the two is enough
    s = Solver(Problem(np.eye(3), f, A[:3], lbA=2.0), Options(predict=False, max_iter=1))
    r = s.solve()  # stopped in Phase I
    assert r.status is Status.MAX_ITER
    assert r.working_set is not None
    assert 3 not in r.working_set


# --------------------------------------------------------------------- new matrices
@pytest.mark.parametrize("sparse", [False, True])
def test_a_new_hessian_drops_the_old_factor(sparse: bool) -> None:
    sp = pytest.importorskip("scipy.sparse")
    most = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n, m = 8, 6
        A = rng.standard_normal((m, n))
        y, f = A @ rng.standard_normal(n), 3.0 * rng.standard_normal(n)
        G = rng.standard_normal((2, n, n))
        old, new = (g.T @ g + 0.5 * np.eye(n) for g in G)
        store = sp.csr_array if sparse else np.asarray
        s = Solver(Problem(store(old), f, store(A), lbA=y - 1.0, ubA=y + 1.0))
        s.solve()
        r = s.update(H=store(new)).solve()
        right = solve_qp(new, f, A, lbA=y - 1.0, ubA=y + 1.0)
        assert r.status is Status.OPTIMAL
        assert r.objective == pytest.approx(right.objective, rel=1e-8, abs=1e-8)
        most = max(most, r.iterations)
    assert most <= 25  # on the factor of the old H: over 200, or no solution


# --------------------------------------------------------------------- unbounded fits
def unbounded_fit(seed: int) -> Problem:
    """A fit with fewer rows than variables and a linear term outside the row space."""
    rng = np.random.default_rng(seed)
    return Problem(
        None, rng.standard_normal(9), C=rng.standard_normal((4, 9)), d=rng.standard_normal(4),
        lb=np.where(np.arange(9) < 3, -1.0, -np.inf), wx=np.where(np.arange(9) < 2, 1.0, np.inf),
    )  # fmt: skip


@pytest.mark.parametrize("seed", range(20))
def test_an_unbounded_fit_is_reported_and_leaves_a_usable_point(seed: int) -> None:
    p = unbounded_fit(seed)
    s = Solver(p)
    r = s.solve()
    assert r.status is Status.UNBOUNDED
    assert certificate_residuals(p, r).is_valid()
    # a bounded problem next: from far out on the ray every residual would be rounding
    r = s.update(f=np.zeros(9), lb=np.full(9, -2.0), ub=np.full(9, 2.0)).solve()
    assert r.status is Status.OPTIMAL
    assert abs(r.objective) < 100.0


def test_the_multipliers_of_a_fit_at_a_vertex_are_not_recomputed_without_a_weight() -> None:
    # as many active rows as free variables, a fit of rank one
    rng = np.random.default_rng(3)
    for _ in range(200):
        A, C = rng.standard_normal((8, 3)), rng.standard_normal((1, 3))
        y, f, d = A @ rng.standard_normal(3), 3.0 * rng.standard_normal(3), rng.standard_normal(1)
        p = Problem(None, f, A, lbA=y - 1.0, ubA=y + 1.0, C=C, d=d)
        r = Solver(p).solve()
        if r.status is Status.OPTIMAL:
            assert kkt_residuals(p, r.x, r.lam_x, r.lam_A).max < 1e-7
        else:
            assert r.status is Status.UNBOUNDED


# --------------------------------------------------------------------- points that are not finite
def test_a_start_that_is_not_finite_counts_as_the_origin() -> None:
    w = Workspace.allocate(3, 0)
    w.lb[:3], w.ub[:3] = [-np.inf, 1.0, -np.inf], [np.inf, 2.0, np.inf]
    w.x[:3] = [np.nan, -np.inf, 5.0]
    assert start.box_start(w, 3, 1e-9)
    assert w.x[:3].tolist() == [0.0, 1.0, 5.0]


# --------------------------------------------------------------------- the checks of new data
def solver(**data: object) -> Solver:
    return Solver(Problem(np.eye(2), [-2.0, -2.0], **data))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "change", [{"lb": np.inf}, {"ub": [0.0, -np.inf]}, {"lbA": np.inf}, {"ubA": -np.inf}]
)
def test_update_refuses_the_bounds_that_a_problem_refuses(change: dict[str, object]) -> None:
    s = solver(A=[[1.0, 1.0]], ubA=1.0)
    with pytest.raises(ValueError, match="must not contain"):
        s.update(**change)  # type: ignore[arg-type]
    assert s.solve().objective == pytest.approx(-1.75)


def test_set_bounds_checks_both_sides_before_a_change() -> None:
    s = solver(lb=0.0, ub=1.0)
    for bad in ({"lb": np.inf}, {"lb": 0.5, "ub": np.nan}, {"lb": 0.5, "ub": -np.inf}):
        with pytest.raises(ValueError, match="must not contain"):
            s.set_bounds(0, **bad)
    assert s.solve().x.tolist() == [1.0, 1.0]


def test_a_penalized_range_cannot_be_inverted_later() -> None:
    s = solver(lb=0.0, ub=1.0, wx=1.0)
    attempts: list[Callable[[], object]] = [
        lambda: s.update(lb=2.0),
        lambda: s.update(ub=[0.5, -1.0]),
        lambda: s.set_bounds(1, 3.0, 2.0),
        lambda: s.set_bounds(1, lb=1.5),
        lambda: solver(lb=0.0, ub=1.0).update(lb=2.0, wx=1.0),
        lambda: solver(A=[[1.0, 0.0]], ubA=1.0, wA=1.0).update(lbA=2.0),
    ]
    for attempt in attempts:
        with pytest.raises(ValueError, match="lower <= upper"):
            attempt()
    assert s.solve().x.tolist() == [1.0, 1.0]
    assert solver(lb=0.0, ub=1.0).update(lb=2.0).solve().status is Status.INFEASIBLE  # hard: fine


def test_verbose_reports_every_solve(capsys: pytest.CaptureFixture[str]) -> None:
    p = Problem(np.eye(1), [1.0], lb=2.0, ub=1.0)
    for q in (p, presolve(p)):
        Solver(q, Options(verbose=True)).solve()
        assert capsys.readouterr().out.startswith("nppro: INFEASIBLE")


# --------------------------------------------------------------------- the objective of a fit
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("rows", [0, 2, 40])
def test_the_objective_of_a_fit_counts_every_row(rows: int, dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(rows)
    n = 5
    rel = 1e-10 if dtype is np.float64 else 1e-4
    C, d, f = rng.standard_normal((rows, n)), rng.standard_normal(rows), rng.standard_normal(n)
    soft = {} if dtype is np.float32 else {"wx": 10.0}
    p = Problem(None, f, C=C, d=d, lb=-1.0, ub=1.0, dtype=dtype, **soft)
    s = Solver(p)
    assert s.solve().objective == pytest.approx(p.objective(s.solve().x), rel=rel)
    if rows == 0:
        return
    d = 3.0 * rng.standard_normal(rows)
    q = Problem(None, f, C=C, d=d, lb=-1.0, ub=1.0, dtype=dtype, **soft)
    for t in (s.update(d=d), s.fork(), copy.deepcopy(s), pickle.loads(pickle.dumps(s))):
        r = t.solve()
        assert r.objective == pytest.approx(q.objective(r.x), rel=rel)


def test_the_objective_of_an_exact_fit_is_zero_to_rounding() -> None:
    rng = np.random.default_rng(0)
    C, x = rng.standard_normal((50, 6)), 1e3 * rng.standard_normal(6)
    assert 0.0 <= solve_ls(C, C @ x).objective < 1e-18 * float(x @ x) * 50


def test_a_fit_of_zero_rows_keeps_its_constant_and_takes_new_ones() -> None:
    zero = np.zeros((2, 2))
    assert solve_ls(zero, [1.0, 2.0], lb=0.0, ub=1.0).objective == pytest.approx(2.5)
    assert solve_ls(zero, lbC=1.0, ubC=2.0, lb=0.0, ub=1.0).objective == pytest.approx(1.0)
    s = Solver(Problem(None, np.zeros(2), C=np.zeros((0, 2)), d=[]))  # recursive least squares
    assert s.solve().objective == 0.0
    np.testing.assert_allclose(s.add_rows(np.eye(2), [1.0, 2.0]).solve().x, [1.0, 2.0])
    r = Solver(Problem(None, [1.0, -1.0], C=zero, d=[1.0, 2.0])).solve()
    assert r.status is Status.UNBOUNDED
