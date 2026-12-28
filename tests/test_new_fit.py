"""A new ``C`` for a solver (``Solver.update(C=)``), and entries of ``C`` too small to use."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from nppro import Problem, Solver, Status, presolve, solve_ls
from nppro.core import kernels


def data(mc: int, n: int, seed: int) -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    return rng, rng.standard_normal((mc, n)), rng.standard_normal(mc)


# --------------------------------------------------------------------------- a new C
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("counts", [(30, 30), (30, 12), (4, 30), (4, 5)])  # tall and wide
def test_a_new_c_gives_the_solution_of_a_new_solver(counts: tuple[int, int], dtype: Any) -> None:
    rng, C, d = data(counts[0], 8, 0)
    hard: dict[str, Any] = {"A": rng.standard_normal((5, 8)), "ubA": 0.1, "lb": -0.2, "ub": 0.3}
    s = Solver(Problem(None, np.ones(8), C=C, d=d, dtype=dtype, **hard))
    s.solve()
    tol = 1e-8 if dtype is np.float64 else 1e-3
    for _ in range(4):
        C, d = rng.standard_normal((counts[1], 8)), rng.standard_normal(counts[1])
        r = s.update(C=C, d=d).solve()
        ref = Solver(Problem(None, np.ones(8), C=C, d=d, dtype=dtype, **hard)).solve()
        assert r.status is Status.OPTIMAL
        assert r.objective == pytest.approx(ref.objective, rel=tol, abs=tol)
        if counts[1] >= 8:
            np.testing.assert_allclose(r.x, ref.x, atol=tol)
            np.testing.assert_allclose(r.lam_A, ref.lam_A, atol=100 * tol)


def test_the_target_is_kept_and_can_follow() -> None:
    rng, C, d = data(20, 4, 1)
    s = Solver(Problem(None, np.zeros(4), C=C, d=d, ub=0.1))
    s.solve()
    C = rng.standard_normal((20, 4))
    np.testing.assert_allclose(s.update(C=C).solve().x, solve_ls(C, d, ub=0.1).x, atol=1e-10)
    np.testing.assert_allclose(
        s.update(d=2 * d).solve().x, solve_ls(C, 2 * d, ub=0.1).x, atol=1e-10
    )


def test_a_small_change_starts_from_the_working_set() -> None:
    rng, C, d = data(120, 40, 2)
    s = Solver(Problem(None, np.zeros(40), C=C, d=d, lb=-0.02, ub=0.02))
    s.solve()
    C = C + 1e-6 * rng.standard_normal(C.shape)
    warm = s.update(C=C).solve().iterations
    cold = Solver(Problem(None, np.zeros(40), C=C, d=d, lb=-0.02, ub=0.02)).solve().iterations
    assert warm < cold


def test_a_new_c_with_new_rows_and_bounds() -> None:
    rng, C, d = data(20, 4, 3)
    s = Solver(Problem(None, np.zeros(4), np.eye(4)[:2], ubA=0.1, C=C, d=d))
    s.solve()
    C, A = rng.standard_normal((20, 4)), rng.standard_normal((2, 4))
    r = s.update(C=C, A=A, ubA=0.05, lb=-0.3).solve()
    np.testing.assert_allclose(r.x, solve_ls(C, d, A, ubA=0.05, lb=-0.3).x, atol=1e-10)


def test_a_new_c_after_row_changes_replaces_all_rows() -> None:
    rng, C, d = data(20, 4, 4)
    s = Solver(Problem(None, np.zeros(4), C=C, d=d)).add_rows(C[0], 3.0)
    C, d = rng.standard_normal((9, 4)), rng.standard_normal(9)
    with pytest.raises(ValueError, match="needs its target d"):
        s.update(C=C)
    np.testing.assert_allclose(s.update(C=C, d=d).solve().x, solve_ls(C, d).x, atol=1e-10)
    s.add_rows(C[0], 3.0).remove_rows(C[0], 3.0)
    np.testing.assert_allclose(s.solve().x, solve_ls(C, d).x, atol=1e-10)


@pytest.mark.parametrize("count", [30, 12])
def test_a_new_c_of_soft_rows(count: int) -> None:
    rng, C, _ = data(30, 6, 5)
    lo = rng.standard_normal(30)
    s = Solver(Problem(None, np.zeros(6), C=C, lbC=lo, ubC=lo + 0.5, lb=-0.4, ub=0.4))
    s.solve()
    C = rng.standard_normal((count, 6))
    new = {} if count == 30 else {"lbC": lo[:count], "ubC": lo[:count] + 0.5}
    r = s.update(C=C, **new).solve()
    ref = solve_ls(C, lbC=lo[:count], ubC=lo[:count] + 0.5, lb=-0.4, ub=0.4)
    assert r.status is Status.OPTIMAL
    assert r.objective == pytest.approx(ref.objective, rel=1e-9)
    np.testing.assert_allclose(r.x, ref.x, atol=1e-8)


def test_a_new_c_of_a_presolved_problem_a_fork_and_a_checkpoint() -> None:
    rng, C, d = data(20, 4, 6)
    A = np.array([[2.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    s = Solver(presolve(Problem(None, np.ones(4), A, ubA=0.1, C=C, d=d))).reserve_checkpoints(1)
    x0 = s.solve().x.copy()
    s.checkpoint(0)
    fork = s.fork()
    C1 = rng.standard_normal((20, 4))
    ref = Solver(Problem(None, np.ones(4), A, ubA=0.1, C=C1, d=d)).solve()
    np.testing.assert_allclose(s.update(C=C1).solve().x, ref.x, atol=1e-10)
    s.rollback(0)  # the iterate, not the fit
    np.testing.assert_allclose(s.solve().x, ref.x, atol=1e-10)
    np.testing.assert_allclose(fork.solve().x, x0, atol=1e-10)


def test_bad_fits_change_nothing() -> None:
    _, C, d = data(6, 2, 7)
    s = Solver(Problem(None, np.zeros(2), [[1.0, 1.0]], ubA=0.1, C=C, d=d))
    x = s.solve().x.copy()
    for match, new in (
        ("C", {"C": np.ones((6, 3))}),
        ("d", {"C": np.ones((5, 2))}),
        ("NaN", {"C": np.full((6, 2), np.nan)}),
        ("lbC, ubC and wC", {"C": C, "lbC": 0.0}),
        ("A must have", {"C": np.eye(2), "d": np.ones(2), "A": np.eye(2)}),
        ("least-squares", {"C": np.eye(2), "d": np.ones(2), "H": np.eye(2)}),
    ):
        with pytest.raises(ValueError, match=match):
            s.update(**new)
        np.testing.assert_array_equal(s.solve().x, x)
    soft = Solver(Problem(None, np.zeros(2), C=C, lbC=0.0, ubC=1.0))
    with pytest.raises(ValueError, match="no target d"):
        soft.update(C=C, d=d)
    with pytest.raises(ValueError, match="C can only be updated"):
        Solver(Problem(np.eye(2), np.zeros(2))).update(C=C)


# --------------------------------------------------------------------------- tiny entries
def tiny_block(small: float, n: int, seed: int) -> tuple[Any, Any, Any]:
    """A fit whose first rows are ``small`` in most columns, and its solution without them."""
    rng, C, d = data(3 * n, n, seed)
    C[rng.random(C.shape) < 0.4] *= small
    C[: n - 2, : n - 6] = small * rng.standard_normal((n - 2, n - 6))
    return C, d, np.linalg.lstsq(np.where(np.abs(C) < 1e-18, 0.0, C), d, rcond=None)[0]


@pytest.mark.parametrize("small", [1e-20, 1e-29, 1e-60, 1e-100, 1e-140, 1e-155, 1e-160, 5e-324])
def test_tiny_entries_do_not_change_the_fit(small: float) -> None:
    # products of tiny entries underflow: the fit was wrong with status OPTIMAL
    for seed in range(3):
        C, d, x = tiny_block(small, 12, seed)
        r = solve_ls(C, d)
        assert r.status is Status.OPTIMAL
        np.testing.assert_allclose(r.x, x, atol=1e-9)
        s = Solver(Problem(None, np.zeros(12), C=C[:20], d=d[:20]))
        for i in range(20, 36):
            s.add_rows(C[i], d[i])
        np.testing.assert_allclose(s.solve().x, x, atol=1e-9)
        soft = solve_ls(C, lbC=d, ubC=d)
        np.testing.assert_allclose(soft.x, x, atol=1e-9)


def test_the_jacobian_of_a_peak_fit() -> None:
    t = np.linspace(0.0, 1.0, 400)[:, None]
    z = (t - (np.arange(20) + 0.5) / 20) * 60
    C = np.exp(-0.5 * z**2)  # entries from 1 down to 0, through the subnormal numbers
    d = np.sin(9 * t[:, 0])
    assert C[C > 0].min() < 1e-300
    r = solve_ls(C, d, lb=-0.5, ub=0.5)
    ref = solve_ls(np.where(C < 1e-25, 0.0, C), d, lb=-0.5, ub=0.5)
    np.testing.assert_allclose(r.x, ref.x, atol=1e-12)


@pytest.mark.parametrize("rows", [1, 4])  # one row at a time, four at a time
def test_a_chain_of_small_pivots_keeps_the_row(rows: int) -> None:
    # upper triangular rows with pivots 1e-90, then ordinary ones: each small pivot multiplies the
    # weight of the row that passes by 1e-180
    n = 8
    rng = np.random.default_rng(9)
    small = np.triu(rng.standard_normal((n, n)), 1)
    small[np.arange(n - 1), np.arange(n - 1)] = 1e-90
    V = np.vstack([small, rng.standard_normal((8, n))])
    W = np.zeros((n, n))
    for q in range(0, 16, rows):
        kernels.dyadic_add_rows(W, n, V[q : q + rows].copy(), np.ones(rows), rows, n, 0)
    U = np.triu(W, 1) + np.eye(n)
    np.testing.assert_allclose((U.T * W.diagonal()) @ U, V.T @ V, atol=1e-12)


def test_deleting_columns_from_a_factor_with_small_pivots() -> None:
    n = 9
    U = np.triu(np.random.default_rng(10).standard_normal((n, n)), 1)
    g = np.full(n, 1e-190)
    W = np.diag(g) + U / np.sqrt(g)[:, None]  # rows of ordinary size with tiny leading entries
    full = (np.triu(W, 1) + np.eye(n)).T * g @ (np.triu(W, 1) + np.eye(n))
    for size in range(n, 4, -1):
        kernels.dyadic_delete(W, 0, size, W, size, size)
    T = np.triu(W[:4, :4], 1) + np.eye(4)
    np.testing.assert_allclose((T.T * W.diagonal()[:4]) @ T, full[5:, 5:], atol=1e-12)
