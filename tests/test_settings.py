"""Settings that no other test would notice (MASTER_PLAN §0.3, step 4).

``benchmarks/sweep.py --tests`` changes each setting by a factor of ten and looks for a test that
fails; the ones here were written for those that had none. The two cases with random problems
allow some slack, as their counts depend on the BLAS that builds the data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inside import engine_run
from nppro import Options, Problem, Solver, Status, solve_ls, solve_qp
from nppro.convex._reference import ReferenceSolver
from nppro.core import kernels, rules
from nppro.core.workspace import CYC_POWER
from test_limits import klee_minty
from test_rules import tied_box


@pytest.mark.parametrize(("curvature", "direct"), [(3e-11, True), (3e-12, False)])
def test_direct_margin(curvature: float, direct: bool) -> None:
    problem = Problem(np.diag([1.0, curvature]), [-1.0, -curvature], lb=-10.0, ub=10.0)
    result = Solver(problem, Options(scaling=False)).solve()
    assert result.status is Status.OPTIMAL
    assert (result.outer_iterations == 1) is direct


@pytest.mark.parametrize(("part", "direct"), [(5e-7, True), (5e-8, False)])
def test_factor_direct_margin(part: float, direct: bool) -> None:
    # the second column keeps `part` of its length beside the first: about 1.5e-7 is the limit
    C = np.array([[1.0, 1.0], [0.0, part], [0.0, 0.0]])
    result = solve_ls(C, C @ [0.5, 0.5], lb=-10.0, ub=10.0, options=Options(scaling=False))
    assert result.status is Status.OPTIMAL
    assert (result.outer_iterations == 1) is direct


def _dependent_fit(seed: int) -> Problem:
    """A fit of lower rank than columns, ill-conditioned on the rest."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 12))
    k = int(rng.integers(1, n))
    u, _, vt = np.linalg.svd(rng.standard_normal((3 * n, n)), full_matrices=False)
    s = np.r_[np.logspace(0, -rng.uniform(6, 10), k), np.zeros(n - k)]
    wide = 1e9 * np.ones(n)
    return Problem(
        None, np.zeros(n), None, -wide, wide, C=(u * s) @ vt, d=rng.standard_normal(3 * n)
    )


@pytest.mark.parametrize("seed", [446, 578])
def test_prox_finish(seed: int) -> None:
    # the weight that finishes such a fit: ten times more or less of it does not get there
    assert Solver(_dependent_fit(seed)).solve().status is Status.OPTIMAL


def test_prox_floor() -> None:
    # eigenvalues from 1 down to 1e-14 and 0: 13 passes, 17 with a floor ten times higher
    rng = np.random.default_rng(1200)
    n = int(rng.integers(2, 8))
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    eigenvalues = 10.0 ** rng.uniform(-14, -8, n)
    eigenvalues[0], eigenvalues[-1] = 1.0, 0.0
    H = (Q * eigenvalues) @ Q.T
    f = rng.standard_normal(n) * 10.0 ** rng.uniform(-10, 0)
    problem = Problem((H + H.T) / 2, f, lb=-10 * np.ones(n), ub=10 * np.ones(n))
    result = Solver(problem, Options(scaling=False, max_iter=100000)).solve()
    assert result.status is Status.OPTIMAL
    assert result.outer_iterations <= 15


def _random_lp(seed: int) -> Problem:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(20, 80)), int(rng.integers(20, 120))
    A = rng.standard_normal((m, n))
    y = A @ rng.uniform(-1, 1, n)
    w = rng.uniform(0, 1, m)
    return Problem(None, rng.standard_normal(n), A, -2 * np.ones(n), 2 * np.ones(n), y - w, y + w)


def test_predict_shrink() -> None:
    # the weight of the prediction falls by a hundred after every pass: by ten, more solves
    seeds = (1152, 1792, 2463, 2119, 1674, 2247)  # 446 Newton solves together, 499 with ten
    solves = sum(Solver(_random_lp(seed)).solve().events["newton_solves"] for seed in seeds)
    assert solves <= 470


@pytest.mark.parametrize(("asymmetry", "accepted"), [(5e-7, True), (5e-6, False)])
def test_symmetry_rtol(asymmetry: float, accepted: bool) -> None:
    H = np.eye(2)
    H[0, 1] = asymmetry
    if accepted:
        assert solve_qp(H, [-1.0, -1.0]).status is Status.OPTIMAL
    else:
        with pytest.raises(ValueError, match="symmetric"):
            solve_qp(H, [-1.0, -1.0])


def test_cycle_start() -> None:
    # the detector of cycles costs a copy of the state, so a short run is spared
    problem = klee_minty(24)  # 52 iterations without the prediction
    started: list[Any] = []
    for limit in (30, 40):
        solver = ReferenceSolver(
            problem, Options(max_iter=limit, scaling=False, tol_rel=0.0, predict=False)
        )
        assert solver.solve().status is Status.MAX_ITER
        started.append(engine_run(solver).w.cnt[CYC_POWER] > 0)
    assert started == [False, True]


def test_virtual_level() -> None:
    # a released constraint joins the ties a millionth below the smallest slack before it
    w = tied_box([0.0, 0.0, 1.0], [0, 1, 2])
    rules.enter_virtual(w, 1e-9)
    w.vslack[:2] = [0.3, 0.7]
    w.vside[2] = 0.0
    rules.join_virtual(w, 1e-9)
    assert 3e-7 <= w.vslack[2] < 6e-7


@pytest.mark.parametrize(("weight", "moved"), [(1e-101, True), (1e-99, False)])
def test_small_weight(weight: float, moved: bool) -> None:
    v = np.array([2.0, 4.0])
    after = kernels._settle(v, weight)
    assert after == (1.0 if moved else weight)
    np.testing.assert_allclose(v * np.sqrt(after), np.array([2.0, 4.0]) * np.sqrt(weight))
