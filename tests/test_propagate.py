"""Bound propagation from row activities (``nppro.discrete.propagate``)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from nppro.discrete import propagate

INF = np.inf


def run(
    A: Sequence[Sequence[float]],
    lbA: list[float],
    ubA: list[float],
    lb: list[float],
    ub: list[float],
    is_int: list[int] | None = None,
    passes: int = 20,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    n = len(lb)
    lo, hi = np.array(lb, dtype=np.float64), np.array(ub, dtype=np.float64)
    changed = np.zeros(2, dtype=np.int32)
    status = propagate.propagate(
        np.array(A, dtype=np.float64),
        np.array(lbA, dtype=np.float64),
        np.array(ubA, dtype=np.float64),
        lo,
        hi,
        np.array(is_int if is_int is not None else [0] * n, dtype=np.int32),
        passes,
        1e-9,
        1e-6,
        changed,
    )
    return int(status), lo, hi, changed


def test_a_knapsack_row_fixes_a_binary() -> None:
    # 3 x0 + 2 x1 + 2 x2 <= 4, x0 = 1 leaves 1 for two weights of 2: x1 = x2 = 0
    status, lo, hi, _ = run([[3, 2, 2]], [-INF], [4], [1, 0, 0], [1, 1, 1], is_int=[1, 1, 1])
    assert status == propagate.TIGHTENED
    assert list(hi) == [1.0, 0.0, 0.0]
    assert list(lo) == [1.0, 0.0, 0.0]


def test_negative_coefficients_and_lower_row_bound() -> None:
    # x0 - x1 >= 1 with x in [0, 5]: x0 >= 1, x1 <= 4
    status, lo, hi, _ = run([[1, -1]], [1], [INF], [0, 0], [5, 5])
    assert status == propagate.TIGHTENED
    assert lo[0] == pytest.approx(1.0, abs=1e-6) and hi[1] == pytest.approx(4.0, abs=1e-6)
    assert hi[0] == 5.0 and lo[1] == 0.0


def test_integer_rounding_goes_inwards() -> None:
    # 2 x <= 7 (x integer in [0, 10]) gives x <= 3.5, rounded to 3
    status, _, hi, _ = run([[2]], [-INF], [7], [0], [10], is_int=[1])
    assert status == propagate.TIGHTENED and hi[0] == 3.0


def test_infinite_terms_block_the_deduction() -> None:
    # x0 + x1 <= 1 with x1 unbounded below: nothing is known about x0, but x1 <= 1 - lb0
    status, lo, hi, _ = run([[1, 1]], [-INF], [1], [0, -INF], [10, 10])
    assert status == propagate.TIGHTENED
    assert hi[0] == 10.0 and lo[1] == -INF
    assert hi[1] == pytest.approx(1.0, abs=1e-6)


def test_an_infinite_bound_becomes_finite() -> None:
    # x0 <= 4 on [0, inf) and x1 >= -2 on (-inf, inf) through x0 + 0 x1 and -x1 <= 2
    status, lo, hi, _ = run([[1, 0], [0, -1]], [-INF, -INF], [4, 2], [0, -INF], [INF, INF])
    assert status == propagate.TIGHTENED
    assert hi[0] == pytest.approx(4.0, abs=1e-6) and lo[1] == pytest.approx(-2.0, abs=1e-6)
    assert lo[0] == 0.0 and hi[1] == INF


def test_infeasible_row_is_detected() -> None:
    status, *_ = run([[1, 1]], [5], [INF], [0, 0], [1, 1])
    assert status == propagate.INFEASIBLE
    status, *_ = run([[1, 1]], [-INF], [-1], [0, 0], [1, 1])
    assert status == propagate.INFEASIBLE


def test_crossing_integer_bounds_are_infeasible() -> None:
    # 2 x = 3 has no integer solution
    status, *_ = run([[2]], [3], [3], [0], [10], is_int=[1])
    assert status == propagate.INFEASIBLE


def test_chain_needs_several_sweeps() -> None:
    # x0 <= 1, x1 <= x0, x2 <= x1 written as rows x_{i+1} - x_i <= 0
    A = [[-1, 1, 0], [0, -1, 1]]
    status, _, hi, changed = run(A, [-INF, -INF], [0, 0], [0, 0, 0], [1, 9, 9])
    assert status == propagate.TIGHTENED
    assert hi[2] == pytest.approx(1.0, abs=1e-6)
    assert changed[1] >= 2


def test_passes_limit_the_work() -> None:
    A = [[0, -1, 1], [-1, 1, 0]]  # the chain in the unlucky order
    _, _, hi1, c1 = run(A, [-INF, -INF], [0, 0], [0, 0, 0], [1, 9, 9], passes=1)
    _, _, hi5, _ = run(A, [-INF, -INF], [0, 0], [0, 0, 0], [1, 9, 9], passes=5)
    assert c1[1] == 1
    assert hi5[2] == pytest.approx(1.0, abs=1e-6) and hi1[2] > 1.0


@pytest.mark.parametrize("seed", range(40))
def test_a_feasible_point_always_stays_inside(seed: int) -> None:
    # planted problems: x* is feasible by construction and must survive every tightening
    rng = np.random.default_rng(seed)
    n, m = 8, 6
    A = rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.6)
    xs = rng.integers(-3, 4, n).astype(np.float64)
    is_int = (rng.random(n) < 0.5).astype(np.int32)
    xs = np.where(is_int == 1, xs, xs + rng.random(n))
    lb = xs - rng.uniform(0, 4, n)
    ub = xs + rng.uniform(0, 4, n)
    lb = np.where(rng.random(n) < 0.2, -INF, np.where(is_int == 1, np.floor(lb), lb))
    ub = np.where(rng.random(n) < 0.2, INF, np.where(is_int == 1, np.ceil(ub), ub))
    act = A @ xs
    lbA = np.where(rng.random(m) < 0.3, -INF, act - rng.uniform(0, 1, m))
    ubA = np.where(rng.random(m) < 0.3, INF, act + rng.uniform(0, 1, m))
    lo, hi = lb.copy(), ub.copy()
    changed = np.zeros(2, dtype=np.int32)
    status = propagate.propagate(A, lbA, ubA, lo, hi, is_int, 30, 1e-9, 1e-6, changed)
    assert status in (propagate.UNCHANGED, propagate.TIGHTENED)
    tol = 1e-7
    assert np.all(xs >= lo - tol) and np.all(xs <= hi + tol)
    assert np.all(lo >= lb) and np.all(hi <= ub)  # bounds only tighten
    ints = is_int == 1
    assert np.all(lo[ints] == np.ceil(lo[ints])) and np.all(hi[ints] == np.floor(hi[ints]))
    if status == propagate.UNCHANGED:
        assert changed[0] == 0
