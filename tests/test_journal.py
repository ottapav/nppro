"""The log of a solve: a line for each stage and rescue, and sums that are those of the result."""

import numpy as np
import pytest

import nppro
from nppro.core import journal
from nppro.core.workspace import JOURNAL_LINES


def _qp(n: int, m: int, seed: int, dependent: bool = False) -> nppro.Problem:
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    A = rng.standard_normal((m, n))
    if dependent:
        A[m // 2 :] = A[: m - m // 2] + 1e-9 * rng.standard_normal((m - m // 2, n))
    y = A @ rng.uniform(-1, 1, n)
    return nppro.Problem(
        M @ M.T + 1e-3 * np.eye(n), 10 * rng.standard_normal(n), A,
        -1.5 * np.ones(n), 1.5 * np.ones(n), y - 0.3, y + 0.3,
    )  # fmt: skip


def _check_sums(r: nppro.Result) -> None:
    assert r.log_omitted == 0
    assert sum(line.newton_solves for line in r.log) == r.events["newton_solves"]
    assert sum(line.factorizations for line in r.log) == r.events["factorizations"]


@pytest.mark.parametrize("predict", [True, False])
@pytest.mark.parametrize("seed", range(20))
def test_the_lines_hold_all_the_work(seed: int, predict: bool) -> None:
    solver = nppro.Solver(_qp(12, 18, seed, seed % 4 == 0), nppro.Options(predict=predict))
    for _ in range(2):  # cold, then warm: the log is that of the last solve
        r = solver.solve()
        _check_sums(r)
        assert r.log[0].stage == "start"
        assert r.log[-1].stage == "check"
        assert r.log[-1].outcome == r.status.name
        assert r.log[-1].primal == r.primal_residual
        assert {line.stage for line in r.log} <= set(journal.STAGES)


def test_a_cold_solve_names_its_stages() -> None:
    p = nppro.Problem(np.eye(2), [-2.0, -2.0], [[1.0, 1.0]], lbA=[-1.0], ubA=[1.0])
    r = nppro.Solver(p).solve()
    assert [line.stage for line in r.log] == ["start", "predict", "run", "check"]
    assert r.log[2].outcome == "OPTIMAL"
    assert r.explain().splitlines()[1].startswith("start")


def test_phase_one_has_a_line_and_no_point_has_no_residuals() -> None:
    p = nppro.Problem(np.eye(2), [0.0, 0.0], [[1.0, 1.0]], -np.ones(2), np.ones(2), [5.0], [6.0])
    r = nppro.Solver(p, nppro.Options(predict=False)).solve()
    assert r.status is nppro.Status.INFEASIBLE
    check = r.log[-1]
    assert (check.primal, check.dual, check.gap) == (np.inf, np.inf, np.inf)
    _check_sums(r)


def test_a_copy_keeps_its_log() -> None:
    solver = nppro.Solver(_qp(8, 12, 1))
    first = solver.solve().copy()
    lines = first.log
    solver.update(f=np.zeros(8)).solve()
    assert first.log == lines


def test_a_full_log_keeps_its_ends() -> None:
    n, m = 20, 30
    p = _qp(n, m, 3)
    wx = np.full(n, 1e-3)  # penalties: one solve after another, each with its lines
    r = nppro.Solver(nppro.Problem(p.H, p.f, p.A, p.lb, p.ub, p.lbA, p.ubA, wx=wx)).solve()
    assert len(r.log) <= JOURNAL_LINES
    assert r.log_omitted >= 0
    assert r.log[0].stage == "start"
    assert r.log[-1].stage == "check"
    assert sum(line.newton_solves for line in r.log) <= r.events["newton_solves"]
