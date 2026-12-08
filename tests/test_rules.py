"""Decision rules on tiny hand-built workspaces (ROADMAP §6.4)."""

from __future__ import annotations

import numpy as np
import pytest

from nppro._core import rules, start
from nppro._core.workspace import FIXED, FREE, LOWER, NF, UPPER, Workspace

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


def ratio(w: Workspace, lowest: bool = False) -> tuple[float, int]:
    """The engine's ratio test: directions of every constraint, then the test."""
    rules.directions(w, 0.0)
    return rules.ratio_test(w, 1e-9, lowest)


def test_box_start_clips_and_classifies() -> None:
    w = make(5, [0, 0, 1, -INF, 2], [1, 1, 1, INF, 3], [-1, 0.5, 7, 4, 3.0])
    assert start.box_start(w, 5, 1e-9)
    assert w.x[:5].tolist() == [0.0, 0.5, 1.0, 4.0, 3.0]
    assert w.ws[:5].tolist() == [LOWER, FREE, FIXED, FREE, UPPER]
    assert w.ws[5] == FIXED
    assert w.x[5] == 0.0


def test_reduced_gradient_collects_the_multipliers_of_all_constraints() -> None:
    w = Workspace.allocate(2, 2)
    w.A[:, :2] = [[1.0, 2.0], [3.0, 4.0]]
    w.g[:2] = [1.0, 1.0]
    w.ws[:3] = [LOWER, FREE, FIXED]
    w.ws[3:] = [UPPER, LOWER]
    set_free(w, [1])
    w.rows[0], w.rpos[1], w.cnt[1] = 1, 0, 1  # row 1 in the factor, row 0 outside it
    w.lam[0] = 0.5
    rules.reduced_gradient(w.A, w, 3)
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


def test_release_one_takes_the_lowest_index_or_the_largest_violation() -> None:
    for lowest, expected in ((True, [LOWER, FREE, LOWER]), (False, [LOWER, LOWER, FREE])):
        w = make(3, [0] * 3, [1] * 3, [0] * 3)
        w.ws[:3] = [LOWER, LOWER, LOWER]
        w.ws[3] = FIXED  # the κ slot
        w.mu[:3] = [-1.0, 5.0, 7.0]  # right, wrong, more wrong
        assert rules.release_one(w, 1e-9, lowest) == 1
        assert w.ws[:3].tolist() == expected


def test_release_one_ignores_violations_below_tolerance() -> None:
    w = make(1, [0], [1], [0])
    w.ws[0] = LOWER
    w.ws[1] = FIXED
    w.mu[0] = 1e-12
    assert rules.release_one(w, 1e-9, False) == 0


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
    rules.directions(w, 0.0)
    count = rules.activate(H, w, 0.0, 0, 1e-9, False)
    assert count == 1
    assert w.ws[:3].tolist() == [LOWER, FREE, FREE]


def test_activate_snap_corrects_the_gradient() -> None:
    n = 2
    H = np.array([[2.0, 1.0], [1.0, 3.0]])
    w = make(n, [0.0, -INF], [INF, INF], [1e-10, 1.0])
    set_free(w, [0, 1])
    w.d[:2] = [-1.0, 0.0]
    w.g[:n] = H @ w.x[:n]
    rules.directions(w, 0.0)
    rules.activate(H, w, 0.0, 0, 1e-9, False)
    assert w.x[0] == 0.0
    np.testing.assert_allclose(w.g[:n], H @ w.x[:n], atol=1e-15)


def test_ratio_test_box_ties_go_to_the_best_pivot_or_to_the_lowest_index() -> None:
    w = make(3, [0, 0, 0], [1, 1, 1], [0.5, 0.0, 0.5])
    set_free(w, [2, 0, 1])  # factor order differs from index order
    w.d[:3] = [1.0, 1.0, 2.0]  # by variable: 2, 0, 1; all three reach their bound at 0.5
    assert ratio(w) == (0.5, 1)  # the largest |d|
    assert ratio(w, lowest=True) == (0.5, 0)  # Bland: the lowest index


def test_ratio_test_box_lowest_never_prefers_a_later_breakpoint() -> None:
    w = make(3, [0, 0, 0], [1, 1, 1], [0.5, 0.75, 0.5])
    set_free(w, [1, 2, 0])
    w.d[:3] = [1.0, 1.0, 1.0]  # variable 1 is later (0.25); 0 and 2 tie at 0.5
    assert ratio(w, lowest=True) == (0.25, 1)


def two_rows(lbA: list[float], ubA: list[float], coef: list[float]) -> Workspace:
    w = Workspace.allocate(2, 2)
    w.lb[:2], w.ub[:2] = -INF, INF
    w.A[0, :2] = [coef[0], 0.0]
    w.A[1, :2] = [0.0, coef[1]]
    w.lbA[:], w.ubA[:] = lbA, ubA
    set_free(w, [0, 1])
    w.d[:2] = [1.0, 1.0]
    return w


def test_ratio_test_rows_ties_go_to_the_best_pivot_or_to_the_lowest_row() -> None:
    # both rows are reached at step 1; row 1 moves three times faster
    w = two_rows([-INF, -INF], [1.0, 3.0], [1.0, 3.0])
    n1 = 3
    assert ratio(w) == (1.0, n1 + 1)
    assert ratio(w, lowest=True) == (1.0, n1 + 0)


def test_ratio_test_variables_and_rows_compete_in_one_test() -> None:
    # variable 0 reaches its bound at 2, row 1 at 1: the row blocks first
    w = two_rows([-INF, -INF], [INF, 3.0], [1.0, 3.0])
    w.ub[0] = 2.0
    assert ratio(w) == (1.0, 4)
    w.ub[0] = 0.5  # now the variable is first
    assert ratio(w) == (0.5, 0)


def test_activate_single_takes_only_the_blocking_row() -> None:
    for single, expected in ((False, [UPPER, UPPER]), (True, [UPPER, FREE])):
        w = two_rows([-INF, -INF], [1.0, 3.0], [1.0, 3.0])
        w.y[:] = [1.0, 3.0 - 1e-12]  # both at their bound after the step
        w.dy[:] = [1.0, 3.0]
        assert rules.activate(np.zeros((0, 0)), w, 0.0, 3, 1e-9, single) == expected.count(UPPER)
        assert w.ws[3:5].tolist() == expected


def test_activate_tied_takes_everything_at_a_bound_and_snaps_it() -> None:
    n = 3
    w = Workspace.allocate(n, 1)
    w.lb[:n], w.ub[:n] = 0.0, 1.0
    w.x[:n] = [1e-12, 1.0, 0.5]
    w.A[0, :n] = [1.0, 1.0, 1.0]
    w.lbA[0], w.ubA[0] = 0.0, 1.5
    w.y[0] = float(w.A[0, :n] @ w.x[:n])
    set_free(w, [0, 1, 2])
    w.ws[n] = FIXED  # κ
    assert rules.activate_tied(np.zeros((0, 0)), w, 0.0, 1e-9) == 3
    assert w.ws[:n].tolist() == [LOWER, UPPER, FREE]
    assert w.ws[n + 1] == UPPER  # the row, tied through the snapped values
    assert w.x[0] == 0.0
    assert w.y[0] == pytest.approx(1.5, abs=1e-15)


def test_activate_tied_leaves_constraints_off_their_bounds_alone() -> None:
    w = Workspace.allocate(2, 1)
    w.lb[:2], w.ub[:2] = 0.0, 1.0
    w.x[:2] = [0.25, 0.75]
    w.A[0, :2] = [1.0, 1.0]
    w.lbA[0], w.ubA[0] = 0.0, 2.0
    w.y[0] = 1.0
    set_free(w, [0, 1])
    w.ws[2] = FIXED  # κ
    assert rules.activate_tied(np.zeros((0, 0)), w, 0.0, 1e-9) == 0
    assert w.ws[:2].tolist() == [FREE, FREE]


def test_step_reports_only_a_real_decrease_of_the_objective_as_progress() -> None:
    lp = np.zeros((0, 0))

    def lp_step(d: list[float], length: float) -> bool:
        w = make(2, [-INF, -INF], [INF, INF], [1.0, 2.0])
        w.fk[:3] = [1.0, 1.0, 0.0]
        w.g[:3] = w.fk[:3]  # identity metric: g = fk
        set_free(w, [0, 1])
        w.d[:2] = d
        rules.directions(w, 0.0)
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
        rules.directions(w, 0.0)
        ok = rules.step(H, w, length, 1e-9)
        assert w.x[0] == 2.0 * length
        assert w.g[0] == -2.0 + 2.0 * length
        return ok

    assert qp_step(1.0)
    assert not qp_step(2.0)


def test_perturbation_relaxes_only_inactive_bounds_and_is_undone_exactly() -> None:
    from nppro._core.workspace import FIXED as WS_FIXED

    w = Workspace.allocate(3, 2)
    w.lb[:4] = [0.0, -1.0, 2.0, 0.0]
    w.ub[:4] = [1.0, 1.0, 2.0, 0.0]
    w.lbA[:] = [0.0, 1.0]
    w.ubA[:] = [5.0, 1.0]
    w.ws[:4] = [FREE, LOWER, WS_FIXED, WS_FIXED]
    w.ws[4:] = [FREE, WS_FIXED]
    w.x[:4] = [0.5, -1.0, 2.0, 0.0]
    bounds = (w.lb.copy(), w.ub.copy(), w.lbA.copy(), w.ubA.copy())
    rules.perturb_bounds(w, 1e-9, 0)
    assert w.lb[0] < 0.0 and w.ub[0] > 1.0  # free variable: relaxed
    assert w.lb[1] == -1.0 and w.ub[1] == 1.0  # active: kept
    assert w.lb[2] == w.ub[2] == 2.0  # equality: kept
    assert w.lb[3] == w.ub[3] == 0.0  # κ: kept
    assert w.lbA[0] < 0.0 and w.ubA[0] > 5.0
    assert w.lbA[1] == w.ubA[1] == 1.0
    first = w.lb[0]
    rules.unperturb_bounds(np.zeros((0, 0)), w, 0.0)
    for a, b in zip((w.lb, w.ub, w.lbA, w.ubA), bounds, strict=True):
        np.testing.assert_array_equal(a, b)
    rules.perturb_bounds(w, 1e-9, 1)
    assert w.lb[0] != first  # another salt, other amounts


def test_unperturb_activates_what_ended_beyond_a_true_bound() -> None:
    w = Workspace.allocate(2, 1)
    w.lb[:3] = [0.0, 0.0, 0.0]
    w.ub[:3] = [1.0, 1.0, 0.0]
    w.lbA[:] = [-np.inf]
    w.ubA[:] = [1.0]
    w.A[0, :2] = [1.0, 1.0]
    w.ws[:3] = [FREE, FREE, FIXED]
    w.ws[3] = FREE
    rules.perturb_bounds(w, 1e-3, 0)
    w.x[:2] = [w.lb[0], 0.5]  # the first variable sits on its perturbed (lower) bound
    rules.row_activity(w, 3)
    rules.unperturb_bounds(np.zeros((0, 0)), w, 0.0)
    assert w.x[0] == 0.0
    assert w.ws[0] == LOWER


def test_phase1_column_is_normalized() -> None:
    w = Workspace.allocate(2, 2)
    w.lb[:3] = -INF
    w.ub[:3] = INF
    w.A[:, :2] = [[1.0, 0.0], [0.0, 1.0]]
    w.lbA[:] = [5000.0, -INF]
    w.ubA[:] = [INF, -2.0]
    start.box_start(w, 2, 1e-9)
    assert start.row_start(w, 1e-9) == start.ROWS_VIOLATED
    start.phase1_setup(w, 1e-9)
    assert np.max(np.abs(w.A[:, 2])) == 1.0
    assert w.x[2] == w.ub[2] == 5000.0
    np.testing.assert_allclose(w.A[:, :3] @ w.x[:3], [5000.0, -2.0])  # feasible at the start
