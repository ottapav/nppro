"""The reference of the projected path with affine rows (``nppro.testing.pathref``).

The K-space backend must take the same decisions as the dense oracle, segment by segment, and the
whole-solve loop around it must reach the engine's optimum with few outer iterations.
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from nppro import Options, Problem, Solver
from nppro.testing import pathref as pr

type Data = tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]

CASES = [(20, 10, 0.5), (40, 20, 0.2), (60, 30, 0.15), (30, 40, 0.1), (80, 20, 0.3)]


def _problem(n: int, m: int, seed: int, scale: float) -> Data:
    """Random strictly convex QP with ``x = 0`` strictly inside every bound and row range."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h = (q * np.logspace(0, 2, n)) @ q.T
    h = (h + h.T) / 2
    f = -h @ rng.standard_normal(n)
    a = rng.standard_normal((m, n)) / np.sqrt(n)
    la = -np.abs(rng.standard_normal(m)) * scale - 0.05
    ua = np.abs(rng.standard_normal(m)) * scale + 0.05
    lb = -np.abs(rng.standard_normal(n)) - 0.05
    ub = np.abs(rng.standard_normal(n)) + 0.05
    return h, f, a, lb, ub, la, ua


def _objective(h: NDArray[np.float64], f: NDArray[np.float64], x: NDArray[np.float64]) -> float:
    return float(0.5 * x @ h @ x + f @ x)


def _paths(n: int, m: int, seed: int, scale: float) -> list[pr.PathData]:
    """Every path search met on the way to the optimum."""
    h, f, a, lb, ub, la, ua = _problem(n, m, seed, scale)
    found: list[pr.PathData] = []
    pr.solve(h, f, a, lb, ub, la, ua, backend="dense", observer=found.append)
    return found


@pytest.mark.parametrize(("n", "m", "scale"), CASES)
@pytest.mark.parametrize("seed", range(4))
class TestUpdatedMatchesDense:
    def test_same_decisions_per_segment(self, n: int, m: int, scale: float, seed: int) -> None:
        for data in _paths(n, m, seed, scale):
            dense = pr.dense_path(data)
            updated = pr.updated_path(data, verify=True)
            assert [s.event for s in updated.segments] == [s.event for s in dense.segments]
            assert updated.stop == dense.stop
            assert updated.fixed == dense.fixed
            assert updated.hit_rows == dense.hit_rows
            for s, t in zip(dense.segments, updated.segments, strict=True):
                assert t.slope == pytest.approx(s.slope, rel=1e-7, abs=1e-9)
                assert t.curv == pytest.approx(s.curv, rel=1e-7, abs=1e-9)
                assert t.step == pytest.approx(s.step, rel=1e-7, abs=1e-9)
            np.testing.assert_allclose(updated.x, dense.x, atol=1e-9)
            assert updated.state_error < 1e-8

    def test_decrease_is_the_objective_decrease(
        self, n: int, m: int, scale: float, seed: int
    ) -> None:
        for data in _paths(n, m, seed, scale):
            for result in (pr.dense_path(data), pr.updated_path(data)):
                dx = result.x - data.x0
                actual = -(data.g0 @ dx + 0.5 * dx @ data.Ht @ dx)
                assert result.decrease == pytest.approx(actual, rel=1e-7, abs=1e-10)
                assert result.decrease >= -1e-12

    def test_end_point_is_feasible_and_active_sets_are_on_their_bounds(
        self, n: int, m: int, scale: float, seed: int
    ) -> None:
        for data in _paths(n, m, seed, scale):
            result = pr.updated_path(data)
            assert np.all(result.x >= data.lb - 1e-9)
            assert np.all(result.x <= data.ub + 1e-9)
            y = data.A @ result.x
            assert np.all(y >= data.la - 1e-8)
            assert np.all(y <= data.ua + 1e-8)
            for j, code in result.fixed:
                assert result.x[j] == (data.ub[j] if code > 0 else data.lb[j])
            for r, code in result.hit_rows:
                assert y[r] == pytest.approx(data.ua[r] if code > 0 else data.la[r], abs=1e-8)
            for r in data.rows:  # rows active at the start stay on their bounds
                assert y[r] == pytest.approx((data.A @ data.x0)[r], abs=1e-8)


@pytest.mark.parametrize(("n", "m", "scale"), CASES)
@pytest.mark.parametrize("backend", ["dense", "updated"])
def test_solve_reaches_the_engine_optimum(n: int, m: int, scale: float, backend: str) -> None:
    """Both backends solve the QP to the engine's optimum in few outer iterations.

    The engine follows the same path while the projection holds few rows (``path.row_cap``), so
    its iteration count is no longer the one-event-per-iteration baseline; the reference, whose
    projection is unbounded, needs at most a few more outer iterations than the engine.
    """
    for seed in range(3):
        h, f, a, lb, ub, la, ua = _problem(n, m, seed, scale)
        engine = Solver(Problem(h, f, a, lb, ub, la, ua), Options(predict=False)).solve()
        ours = pr.solve(
            h, f, a, lb, ub, la, ua, backend="dense" if backend == "dense" else "updated"
        )

        x_engine = np.asarray(engine.x, dtype=np.float64)
        assert _objective(h, f, ours.x) == pytest.approx(_objective(h, f, x_engine), abs=1e-8)
        assert ours.outer <= 45
        assert ours.outer <= engine.iterations + 5


def test_without_rows_the_path_is_the_box_path() -> None:
    """K = 0: a box QP takes about a dozen outer iterations, however many bounds are active."""
    n = 100
    h, f, _, lb, ub, _, _ = _problem(n, 0, 1, 0.3)
    f = f * 8.0  # push most variables onto a bound
    a = np.zeros((0, n))
    none = np.zeros(0)
    engine = Solver(Problem(h, f, lb=lb, ub=ub), Options()).solve()
    ours = pr.solve(h, f, a, lb, ub, none, none)
    assert engine.working_set is not None
    assert int(np.count_nonzero(engine.working_set)) > n // 2
    x_engine = np.asarray(engine.x, dtype=np.float64)
    assert _objective(h, f, ours.x) == pytest.approx(_objective(h, f, x_engine), abs=1e-8)
    assert ours.outer <= 20
    assert ours.row_events == 0


def test_a_single_variable() -> None:
    h = np.array([[2.0]])
    f = np.array([-10.0])
    a = np.zeros((0, 1))
    none = np.zeros(0)
    res = pr.solve(h, f, a, np.array([-1.0]), np.array([1.0]), none, none)
    assert res.x[0] == 1.0
    assert res.var_events == 1


@pytest.mark.parametrize(("n", "m", "scale"), CASES)
@pytest.mark.parametrize("backend", ["dense", "updated"])
def test_rows_that_end_the_path(n: int, m: int, scale: float, backend: str) -> None:
    """A row event ends the path (as in the one-event route); the optimum is the same."""
    for seed in range(3):
        h, f, a, lb, ub, la, ua = _problem(n, m, seed, scale)
        full = pr.solve(h, f, a, lb, ub, la, ua)
        ending = pr.solve(
            h,
            f,
            a,
            lb,
            ub,
            la,
            ua,
            backend="dense" if backend == "dense" else "updated",
            rows_end_path=True,
        )
        assert _objective(h, f, ending.x) == pytest.approx(_objective(h, f, full.x), abs=1e-8)
        assert all(s.row_events <= 1 for s in ending.steps)


def test_a_path_that_ends_at_a_row_reports_it() -> None:
    for data in _paths(40, 20, 0, 0.2):
        result = pr.updated_path(data, rows_end_path=True)
        if result.hit_rows:
            assert result.stop == "row"
            assert len(result.hit_rows) == 1
            assert result.segments[-1].event == ("row", result.hit_rows[0][0])
            return
    pytest.fail("no path met a row")
