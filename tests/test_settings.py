"""Settings that no other test would notice (MASTER_PLAN §0.3, step 4).

``benchmarks/sweep.py --tests`` changes each setting by a factor of ten and looks for a test that
fails; the ones here were written for those that had none. Their data are exact in binary, so they
are the same on every machine, and with them the solve.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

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


def _hadamard(n: int) -> NDArray[np.float64]:
    """The orthogonal matrix of ±1 of size ``n``, a power of two (``H Hᵀ = n I``)."""
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _dependent_fit(seed: int) -> Problem:
    """A fit of lower rank than columns, ill-conditioned on the rest; every number is exact."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([4, 8]))
    k = int(rng.integers(1, n))
    sizes = 2.0 ** -np.r_[0, rng.integers(20, 34, k - 1)].astype(float)
    U = _hadamard(32)[:, rng.permutation(32)[:k]]
    V = _hadamard(n)[:, rng.permutation(n)[:k]]
    d = rng.integers(-8, 9, 32).astype(float)
    wide = 2.0**30 * np.ones(n)
    return Problem(None, np.zeros(n), None, -wide, wide, C=(U * sizes) @ V.T, d=d)


def test_prox_finish() -> None:
    # the weight that finishes such a fit: ten times more or less of it does not get there
    assert Solver(_dependent_fit(394)).solve().status is Status.OPTIMAL


def test_prox_floor() -> None:
    # eigenvalues 1, two tiny ones and 0: 23 passes, 27 with a floor ten times higher
    rng = np.random.default_rng(15598)
    Q = _hadamard(4) / 2.0
    eigenvalues = 2.0 ** -rng.integers(26, 46, 4).astype(float)
    eigenvalues[0], eigenvalues[-1] = 1.0, 0.0
    f = rng.integers(-64, 65, 4) * 2.0 ** -float(rng.integers(6, 36))
    problem = Problem((Q * eigenvalues) @ Q.T, f, lb=-10 * np.ones(4), ub=10 * np.ones(4))
    result = Solver(problem, Options(scaling=False, max_iter=100000)).solve()
    assert result.status is Status.OPTIMAL
    assert result.outer_iterations <= 25


def _random_lp(seed: int) -> Problem:
    """An LP of eighths and sixteenths: the products that give its bounds are exact."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(20, 80)), int(rng.integers(20, 120))
    A = rng.integers(-16, 17, (m, n)) / 8.0
    y = A @ (rng.integers(-8, 9, n) / 8.0)
    w = rng.integers(0, 9, m) / 8.0
    f = rng.integers(-16, 17, n) / 8.0
    return Problem(None, f, A, -2 * np.ones(n), 2 * np.ones(n), y - w, y + w)


def test_predict_shrink() -> None:
    # the weight of the prediction falls by a hundred after every pass: by ten, more solves
    seeds = (2567, 2419, 1786, 1049, 1261, 1369)  # 364 Newton solves together, 424 with ten
    solves = sum(Solver(_random_lp(seed)).solve().events["newton_solves"] for seed in seeds)
    assert solves <= 394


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
