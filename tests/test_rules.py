"""Decision rules on tiny hand-built workspaces (ROADMAP §6.4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nppro import Problem
from nppro.convex._reference import ReferenceSolver as Solver
from nppro.core import face, rules, settings, start
from nppro.core.jit import FALSE, TRUE
from nppro.core.workspace import FIXED, FREE, LOWER, NF, UPPER, Workspace

INF = np.inf


def make(n: int, lb: list[float], ub: list[float], x: list[float]) -> Workspace:
    w = Workspace.allocate(n, 0)
    w.lb[:n] = lb
    w.ub[:n] = ub
    w.x[:n] = x
    return w


def set_free(w: Workspace, free: list[int]) -> None:
    for r, i in enumerate(free):
        w.perm[r] = i
        w.pos[i] = r
    w.cnt[NF] = len(free)


def ratio(w: Workspace) -> tuple[float, int]:
    """The engine's ratio test: directions of every constraint, then the test."""
    rules.directions(w)
    return rules.ratio_test(w, 1e-9, -1.0)


def test_box_start_clips_and_classifies() -> None:
    w = make(5, [0, 0, 1, -INF, 2], [1, 1, 1, INF, 3], [-1, 0.5, 7, 4, 3.0])
    assert start.box_start(w, 5, 1e-9)
    assert w.x[:5].tolist() == [0.0, 0.5, 1.0, 4.0, 3.0]
    assert w.ws[:5].tolist() == [LOWER, FREE, FIXED, FREE, UPPER]
    assert w.ws[5] == FIXED
    assert w.x[5] == 0.0


def test_reduced_gradient_collects_the_multipliers_of_all_constraints() -> None:
    w = Workspace.allocate(2, 2)
    w.A_dense[:, :2] = [[1.0, 2.0], [3.0, 4.0]]
    w.g[:2] = [1.0, 1.0]
    w.ws[:3] = [LOWER, FREE, FIXED]
    w.ws[3:] = [UPPER, LOWER]
    set_free(w, [1])
    w.rows[0], w.rpos[1], w.cnt[1] = 1, 0, 1  # row 1 in the factor, row 0 outside it
    w.lam[0] = 0.5
    face.reduced_gradient(w.A, w)
    rules.multipliers(w)
    # ĝ = g + 0.5·A_1 = [2.5, 3]; variable 0 fixed: −2.5; row 1 in the factor: λ = 0.5
    assert w.mu.tolist() == [-2.5, 0.0, -0.0, 0.0, 0.5]


def test_box_start_detects_inconsistent_bounds() -> None:
    w = make(2, [0, 2], [1, 1], [0, 0])
    assert not start.box_start(w, 2, 1e-9)


def test_box_start_tolerance_snaps_to_the_bound() -> None:
    w = make(1, [0.0], [10.0], [1e-12])
    start.box_start(w, 1, 1e-9)
    assert w.ws[0] == LOWER
    assert w.x[0] == 0.0


def test_ratio_test_box_picks_the_nearest_breakpoint() -> None:
    w = make(3, [0, -INF, 0], [10, INF, 4], [2, 5, 1])
    set_free(w, [0, 1, 2])
    w.d[:3] = [-1.0, -3.0, 2.0]  # hits lb of var 0 at 2, var 1 never, ub of var 2 at 1.5
    alpha, arg = ratio(w)
    assert alpha == pytest.approx(1.5)
    assert arg == 2


def test_ratio_test_box_unbounded_and_zero_direction() -> None:
    w = make(2, [-INF, -INF], [INF, INF], [0, 0])
    set_free(w, [0, 1])
    w.d[:2] = [1.0, 0.0]
    assert ratio(w) == (INF, -1)


def test_ratio_test_box_never_negative() -> None:
    w = make(1, [0.0], [1.0], [-1e-15])  # slightly outside by rounding
    set_free(w, [0])
    w.d[0] = -1.0
    alpha, _ = ratio(w)
    assert alpha == 0.0


def test_chopped_residual_and_release() -> None:
    w = make(4, [0] * 4, [1] * 4, [0, 1, 0, 1])
    w.ws[:4] = [LOWER, UPPER, LOWER, UPPER]
    w.mu[:4] = [2.0, -3.0, -5.0, 4.0]  # multipliers −ĝ: wrong, wrong, right, right
    assert rules.chopped_residual(w, 0, 4) == 3.0
    assert rules.release(w, 0, 4, 1e-9) == 2
    assert w.ws[:4].tolist() == [FREE, FREE, LOWER, UPPER]


def test_release_one_takes_the_largest_violation() -> None:
    w = make(3, [0] * 3, [1] * 3, [0] * 3)
    w.ws[:3] = [LOWER, LOWER, LOWER]
    w.ws[3] = FIXED  # the κ slot
    w.mu[:3] = [-1.0, 5.0, 7.0]  # right, wrong, more wrong
    assert rules.release_one(w, 1e-9) == 1
    assert w.ws[:3].tolist() == [LOWER, LOWER, FREE]


def test_release_one_ignores_violations_below_tolerance() -> None:
    w = make(1, [0], [1], [0])
    w.ws[0] = LOWER
    w.ws[1] = FIXED
    w.mu[0] = 1e-12
    assert rules.release_one(w, 1e-9) == 0


def _release(w: Workspace, phi: float, phi_ok: bool) -> int:
    p = Solver(Problem(None, [1.0], lb=0.0))._eng.params
    beta = rules.chopped_residual(w, 0, 3)
    return rules.release_constraints(w, p, 1e-9, phi, phi_ok, beta, 0.0, False, True)


def test_proportioning_releases_all_unless_a_constraint_is_tied() -> None:
    """The rule knows neither the metric nor the problem class: it is that of QP, LP and Phase I."""
    for tied in (False, True):
        for phi_ok in (False, True):  # an early release, and one at a face minimizer
            w = make(4, [0] * 4, [1] * 4, [0, 0, 0, 0.0 if tied else 0.5])
            w.ws[:5] = [LOWER, LOWER, LOWER, FREE, FIXED]
            w.mu[:3] = [5.0, 7.0, -1.0]  # wrong, more wrong, right
            assert rules.any_tied(w, 1e-9) == tied
            released = _release(w, 0.0 if phi_ok else 1.0, phi_ok)
            assert released == (2 if not tied else 1 if phi_ok else 0)
            expected = [FREE, FREE] if not tied else [LOWER, FREE if phi_ok else LOWER]
            assert w.ws[:3].tolist() == [*expected, LOWER]


def test_release_ignores_violations_below_tolerance() -> None:
    w = make(1, [0], [1], [0])
    w.ws[0] = LOWER
    w.mu[0] = 1e-12
    assert rules.release(w, 0, 1, 1e-9) == 0


def test_fixed_variables_are_never_released() -> None:
    w = make(1, [1], [1], [1])
    start.box_start(w, 1, 1e-9)
    w.mu[0] = 100.0
    assert rules.chopped_residual(w, 0, 1) == 0.0
    assert rules.release(w, 0, 1, 1e-9) == 0


def test_activate_fixes_the_argmin_and_ties_and_snaps() -> None:
    n = 3
    H = np.eye(n)
    w = make(n, [0, 0, 0], [1, 1, 1], [0.0, 0.5, 0.5 + 1e-13])
    set_free(w, [0, 1, 2])
    w.d[:3] = [-1.0, 0.1, 0.1]  # var 0 at its lower bound blocks; vars 1, 2 move inward
    w.g[:n] = H @ w.x[:n]
    rules.directions(w)
    count = rules.activate(H, w, 0.0, 0, 1e-9, -1.0)
    assert count == 1
    assert w.ws[:3].tolist() == [LOWER, FREE, FREE]


def test_activate_snap_corrects_the_gradient() -> None:
    n = 2
    H = np.array([[2.0, 1.0], [1.0, 3.0]])
    w = make(n, [0.0, -INF], [INF, INF], [1e-10, 1.0])
    set_free(w, [0, 1])
    w.d[:2] = [-1.0, 0.0]
    w.g[:n] = H @ w.x[:n]
    rules.directions(w)
    rules.activate(H, w, 0.0, 0, 1e-9, -1.0)
    assert w.x[0] == 0.0
    np.testing.assert_allclose(w.g[:n], H @ w.x[:n], atol=1e-15)


def test_ratio_test_box_ties_go_to_the_best_pivot() -> None:
    w = make(3, [0, 0, 0], [1, 1, 1], [0.5, 0.0, 0.5])
    set_free(w, [2, 0, 1])  # factor order differs from index order
    w.d[:3] = [1.0, 1.0, 2.0]  # by variable: 2, 0, 1; all three reach their bound at 0.5
    assert ratio(w) == (0.5, 1)  # the largest |d|


def test_ratio_test_box_never_prefers_a_later_breakpoint() -> None:
    w = make(3, [0, 0, 0], [1, 1, 1], [0.5, 0.75, 0.5])
    set_free(w, [1, 2, 0])
    w.d[:3] = [1.0, 3.0, 1.0]  # by variable: 1 first (0.25); 2 fastest, later (1/3); 0 at 0.5
    w.x[2] = 0.0
    assert ratio(w) == (0.25, 1)


def two_rows(lbA: list[float], ubA: list[float], coef: list[float]) -> Workspace:
    w = Workspace.allocate(2, 2)
    w.lb[:2], w.ub[:2] = -INF, INF
    w.A_dense[0, :2] = [coef[0], 0.0]
    w.A_dense[1, :2] = [0.0, coef[1]]
    w.lbA[:], w.ubA[:] = lbA, ubA
    set_free(w, [0, 1])
    w.d[:2] = [1.0, 1.0]
    return w


def test_ratio_test_rows_ties_go_to_the_best_pivot() -> None:
    # both rows are reached at step 1; row 1 moves three times faster
    w = two_rows([-INF, -INF], [1.0, 3.0], [1.0, 3.0])
    n1 = 3
    assert ratio(w) == (1.0, n1 + 1)


def test_ratio_test_variables_and_rows_compete_in_one_test() -> None:
    # variable 0 reaches its bound at 2, row 1 at 1: the row blocks first
    w = two_rows([-INF, -INF], [INF, 3.0], [1.0, 3.0])
    w.ub[0] = 2.0
    assert ratio(w) == (1.0, 4)
    w.ub[0] = 0.5  # now the variable is first
    assert ratio(w) == (0.5, 0)


def test_activate_takes_the_ties_except_those_tied_at_a_noise_rate() -> None:
    for side, expected in ((0.0, [UPPER, UPPER]), (1.0, [UPPER, FREE])):
        w = two_rows([-INF, -INF], [1.0, 3.0], [1.0, 3.0])
        w.y[:] = [1.0, 3.0 - 1e-12]  # both at their bound after the step
        w.dy[:] = [1.0, 3.0]
        w.vside[4] = side  # row 1 tied by the virtual perturbation
        floor = 4.0 if side else -1.0  # its rate 3 counts as noise
        count = rules.activate(np.zeros((0, 0)), w, 0.0, 3, 1e-9, floor)
        assert count == expected.count(UPPER)
        assert w.ws[3:5].tolist() == expected


def test_step_reports_only_a_real_decrease_of_the_objective_as_progress() -> None:
    lp = np.zeros((0, 0))

    def lp_step(d: list[float], length: float) -> bool:
        w = make(2, [-INF, -INF], [INF, INF], [1.0, 2.0])
        w.fk[:3] = [1.0, 1.0, 0.0]
        w.g[:3] = w.fk[:3]  # identity metric: g = fk
        set_free(w, [0, 1])
        w.d[:2] = d
        rules.directions(w)
        return rules.step(lp, w, length, 1e-9)

    assert lp_step([-1.0, -1.0], 1.0)  # a decrease of 2, objective 3
    assert not lp_step([-1.0, -1.0], 0.0)  # a zero step
    assert not lp_step([-1.0, -1.0], 1e-12)  # a step of rounding-error length
    assert not lp_step([1.0, 1.0], 1.0)  # an increase is no progress either


def test_step_progress_of_a_qp_includes_the_curvature() -> None:
    # ½x² − 2x from x = 0 along d = 2: the Newton step (length 1) lowers it by 2; a step of
    # length 2 comes back to 0 (no progress), although gᵀd < 0
    H = np.eye(1)

    def qp_step(length: float) -> bool:
        w = make(1, [-INF], [INF], [0.0])
        w.fk[0] = -2.0
        w.g[0] = -2.0
        set_free(w, [0])
        w.d[0] = 2.0
        w.hd[0] = 2.0  # (H + ρI)d
        rules.directions(w)
        ok = rules.step(H, w, length, 1e-9)
        assert w.x[0] == 2.0 * length
        assert w.g[0] == -2.0 + 2.0 * length
        return ok

    assert qp_step(1.0)
    assert not qp_step(2.0)


def test_phase1_column_is_normalized() -> None:
    w = Workspace.allocate(2, 2)
    w.lb[:3] = -INF
    w.ub[:3] = INF
    w.A_dense[:, :2] = [[1.0, 0.0], [0.0, 1.0]]
    w.lbA[:] = [5000.0, -INF]
    w.ubA[:] = [INF, -2.0]
    start.box_start(w, 2, 1e-9)
    assert start.row_start(w, 1e-9) == start.ROWS_VIOLATED
    start.phase1_setup(w, 1e-9)
    assert np.max(np.abs(w.A_dense[:, 2])) == 1.0
    assert w.x[2] == w.ub[2] == 5000.0
    np.testing.assert_allclose(w.A_dense[:, :3] @ w.x[:3], [5000.0, -2.0])  # feasible at the start


# --------------------------------------------------------------------------- virtual perturbation
def tied_box(x: list[float], free: list[int]) -> Workspace:
    """Box ``[0, 1]`` per variable at ``x``, κ fixed, the given variables free."""
    n = len(x)
    w = make(n, [0.0] * n, [1.0] * n, x)
    w.ws[:n] = [FREE] * n
    w.ws[n] = FIXED  # κ
    set_free(w, free)
    return w


def test_enter_virtual_ties_the_constraints_at_their_bounds_with_distinct_slacks() -> None:
    w = tied_box([0.0, 1.0, 0.5, 0.0], [0, 1, 2, 3])
    w.ws[3] = LOWER  # active: not tied
    assert rules.enter_virtual(w, 1e-9) == 2
    assert w.vside[:5].tolist() == [-1.0, 1.0, 0.0, 0.0, 0.0]  # lower, upper, off, active, κ
    assert 1.0 <= w.vslack[0] < 2.0 and 1.0 <= w.vslack[1] < 2.0 and w.vslack[0] != w.vslack[1]


def test_virtual_ratio_takes_the_smallest_slack_over_rate_and_ignores_receding_ones() -> None:
    w = tied_box([0.0, 0.0, 1.0], [0, 1, 2])
    rules.enter_virtual(w, 1e-9)
    w.vslack[:3] = [1.0, 0.5, 0.2]
    w.d[:3] = [-1.0, -0.25, 0.5]  # toward 0 at rate 1 and 0.25; toward 1 at rate 0.5
    rules.directions(w)
    arg, tau = rules.virtual_ratio(w, -1.0)
    assert arg == 2  # 0.2/0.5 < 1/1 < 0.5/0.25
    assert tau == pytest.approx(0.4)
    w.d[:3] = [1.0, 1.0, -1.0]  # every tied constraint moves away
    rules.directions(w)
    assert rules.virtual_ratio(w, -1.0)[0] == -1


def test_virtual_ratio_skips_rates_at_the_noise_floor() -> None:
    w = tied_box([0.0, 0.0], [0, 1])
    rules.enter_virtual(w, 1e-9)
    w.d[:2] = [-1e-18, 1.0]  # the first moves toward its bound at a noise rate
    rules.directions(w)
    floor = rules.rate_floor(w, True)
    assert 0.0 < floor < 1e-12
    assert rules.virtual_ratio(w, floor)[0] == -1
    assert rules.ratio_test(w, 1e-9, floor)[1] != 0  # nor does it block the real step
    assert rules.rate_floor(w, False) < 0.0  # outside the mode every rate counts


def test_virtual_step_moves_the_slacks_and_activates_the_blocker_at_its_bound() -> None:
    w = tied_box([0.0, 0.0, 1.0], [0, 1, 2])
    rules.enter_virtual(w, 1e-9)
    w.vslack[:3] = [1.0, 0.5, 0.2]
    w.d[:3] = [-1.0, 0.25, 0.5]
    rules.directions(w)
    rules.virtual_step(np.zeros((0, 0)), w, 0.0, 2, 0.4)
    assert w.vslack[0] == pytest.approx(0.6)  # 1 − 0.4·1
    assert w.vslack[1] == pytest.approx(0.6)  # 0.5 + 0.4·0.25: moving away, the slack grows
    assert w.vside[2] == 0.0 and w.ws[2] == UPPER and w.x[2] == 1.0  # active at its bound
    assert w.x[0] == 0.0 and w.x[1] == 0.0  # the real point does not move


def test_join_virtual_ties_released_constraints_on_the_next_level() -> None:
    w = tied_box([0.0, 0.0, 1.0], [0, 1, 2])
    rules.enter_virtual(w, 1e-9)
    w.vslack[:2] = [0.3, 0.7]
    w.vside[2] = 0.0  # variable 2 was active and has just been released at its upper bound
    rules.join_virtual(w, 1e-9)
    assert w.vside[2] == 1.0
    assert (
        0.0 < w.vslack[2] < 2 * settings.VIRTUAL_LEVEL * 0.3
    )  # below every slack of the first level
    rules.leave_virtual(w)
    assert not w.vside[:4].any()


def test_a_row_moves_even_if_the_direction_is_inaccurate() -> None:
    # x moves along the computed d, so a row moves by A_j d whatever the conditioning
    w = Workspace.allocate(2, 2)
    w.A_dense[:, :2] = [[1.0, -1.0], [1.0, -1.0]]
    w.cnt[NF] = 2
    w.perm[:2] = [0, 1]
    w.d[:2] = [1.0, 0.995]
    w.ws[:] = FREE
    w.ws[3 + 1] = FIXED  # an equality outside the factor
    w.rpos[:] = -1
    rules.directions(w)
    assert w.dv[3] == pytest.approx(0.005)
    assert w.dv[4] == pytest.approx(0.005)  # an active one outside the factor too: it may block
    w.d[:2] = [1.0, 1.0 - 1e-16]
    rules.directions(w)
    assert w.dv[3] == 0.0  # the rounding of the product


def test_an_equality_outside_the_factor_blocks_the_virtual_step() -> None:
    w = Workspace.allocate(2, 1)
    w.ws[:] = FREE
    w.vside[0], w.vslack[0], w.dv[0] = -1.0, 1.0, -1.0
    assert rules.virtual_ratio(w, 0.0) == (0, 1.0)
    w.ws[3], w.rpos[0], w.dv[3] = FIXED, -1, 1e-3
    assert rules.virtual_ratio(w, 0.0) == (3, 0.0)


@pytest.mark.parametrize("seed", range(40))
def test_a_row_passed_over_can_neither_be_forced_nor_missed(seed: int) -> None:
    """``start._reaches_beyond`` spares a row its activity range: the exact range must agree."""
    rng = np.random.default_rng(seed)
    n, m, tol = 6, 30, 1e-9
    w = Workspace.allocate(n, m)
    # far from the origin the ends of a range are differences of large terms
    size = 10.0 ** rng.integers(-2, 9)
    lo = np.where(rng.random(n) < 0.2, -np.inf, size * rng.integers(-2, 1, n))
    hi = np.where(rng.random(n) < 0.2, np.inf, np.maximum(lo, 0.0) + size * rng.integers(0, 2, n))
    w.lb[:n], w.ub[:n] = lo, hi
    w.x[:n] = np.clip(size * rng.normal(size=n), lo, hi)  # often at the end of a range
    A = np.round(rng.normal(size=(m, n)), 2) * (rng.random((m, n)) < 0.5)
    w.A_dense[:, :n] = A
    low = np.array([math.fsum(a * (lo if a > 0 else hi) for a, lo, hi in terms(row, w))
                    for row in A])  # fmt: skip
    high = np.array([math.fsum(a * (hi if a > 0 else lo) for a, lo, hi in terms(row, w))
                     for row in A])  # fmt: skip
    # bounds at, just beside and far from the ends of the ranges
    beside = size * rng.choice([0.0, 1e-12, -1e-12, 1e-8, -1e-8, 1.0, -1.0], m)
    w.lbA[:] = np.where(np.isfinite(high), high + beside, -np.inf)
    w.ubA[:] = np.where(np.isfinite(low), low + beside, np.inf)
    rules.row_activity(w)
    largest = start._largest_activity(w, n)
    passed = 0
    for j in range(m):
        if start._reaches_beyond(w, j, n, FALSE, tol, largest):
            assert high[j] == np.inf or high[j] - w.lbA[j] > tol * max(1.0, abs(high[j]))
            passed += 1
        if start._reaches_beyond(w, j, n, TRUE, tol, largest):
            assert low[j] == -np.inf or w.ubA[j] - low[j] > tol * max(1.0, abs(low[j]))
            passed += 1
    assert passed > 0


def terms(row: np.ndarray, w: Workspace) -> list[tuple[np.float64, np.float64, np.float64]]:
    """The entries of ``row`` that are not zero, each with the bounds of its variable."""
    return [(a, w.lb[i], w.ub[i]) for i, a in enumerate(row) if a != 0.0]
