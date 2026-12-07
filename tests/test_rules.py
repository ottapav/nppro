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


def test_box_start_clips_and_classifies() -> None:
    w = make(5, [0, 0, 1, -INF, 2], [1, 1, 1, INF, 3], [-1, 0.5, 7, 4, 3.0])
    assert start.box_start(w, 5, 1e-9)
    assert w.x[:5].tolist() == [0.0, 0.5, 1.0, 4.0, 3.0]
    assert w.ws[:5].tolist() == [LOWER, FREE, FIXED, FREE, UPPER]
    assert w.ws[5] == FIXED
    assert w.x[5] == 0.0


def test_box_start_detects_inconsistent_bounds() -> None:
    w = make(2, [0, 2], [1, 1], [0, 0])
    assert not start.box_start(w, 2, 1e-9)


def test_box_start_tolerance_snaps_to_the_bound() -> None:
    w = make(1, [0.0], [10.0], [1e-12])
    start.box_start(w, 1, 1e-9)
    assert w.ws[0] == LOWER
    assert w.x[0] == 0.0


def test_max_step_box_picks_the_nearest_breakpoint() -> None:
    w = make(3, [0, -INF, 0], [10, INF, 4], [2, 5, 1])
    set_free(w, [0, 1, 2])
    w.d[:3] = [-1.0, -3.0, 2.0]  # hits lb of var 0 at 2, var 1 never, ub of var 2 at 1.5
    alpha, arg = rules.max_step_box(w)
    assert alpha == pytest.approx(1.5)
    assert arg == 2


def test_max_step_box_unbounded_and_zero_direction() -> None:
    w = make(2, [-INF, -INF], [INF, INF], [0, 0])
    set_free(w, [0, 1])
    w.d[:2] = [1.0, 0.0]
    assert rules.max_step_box(w) == (INF, -1)


def test_max_step_box_never_negative() -> None:
    w = make(1, [0.0], [1.0], [-1e-15])  # slightly outside by rounding
    set_free(w, [0])
    w.d[0] = -1.0
    alpha, _ = rules.max_step_box(w)
    assert alpha == 0.0


def test_chopped_residual_and_release() -> None:
    w = make(4, [0] * 4, [1] * 4, [0, 1, 0, 1])
    w.ws[:4] = [LOWER, UPPER, LOWER, UPPER]
    w.tmp[:4] = [-2.0, 3.0, 5.0, -4.0]  # wrong, wrong, right, right
    assert rules.chopped_residual_norm(w, 4) == 3.0
    assert rules.release_box(w, 4, 1e-9, False) == 2
    assert w.ws[:4].tolist() == [FREE, FREE, LOWER, UPPER]


def test_release_single_takes_the_lowest_index() -> None:
    w = make(3, [0] * 3, [1] * 3, [0] * 3)
    w.ws[:3] = [LOWER, LOWER, LOWER]
    w.tmp[:3] = [1.0, -5.0, -7.0]
    assert rules.release_box(w, 3, 1e-9, True) == 1
    assert w.ws[:3].tolist() == [LOWER, FREE, LOWER]


def test_release_ignores_violations_below_tolerance() -> None:
    w = make(1, [0], [1], [0])
    w.ws[0] = LOWER
    w.tmp[0] = -1e-12
    assert rules.release_box(w, 1, 1e-9, False) == 0


def test_fixed_variables_are_never_released() -> None:
    w = make(1, [1], [1], [1])
    start.box_start(w, 1, 1e-9)
    w.tmp[0] = -100.0
    assert rules.chopped_residual_norm(w, 1) == 0.0
    assert rules.release_box(w, 1, 1e-9, False) == 0


def test_activate_blocking_fixes_the_argmin_and_ties_and_snaps() -> None:
    n = 3
    H = np.eye(n)
    w = make(n, [0, 0, 0], [1, 1, 1], [0.0, 0.5, 0.5 + 1e-13])
    set_free(w, [0, 1, 2])
    w.d[:3] = [-1.0, 0.1, 0.1]  # var 0 at its lower bound blocks; vars 1, 2 move inward
    w.g[:n] = H @ w.x[:n]
    count = rules.activate_blocking(H, w, n, 0, 1e-9)
    assert count == 1
    assert w.ws[:3].tolist() == [LOWER, FREE, FREE]


def test_activate_blocking_snap_corrects_the_gradient() -> None:
    n = 2
    H = np.array([[2.0, 1.0], [1.0, 3.0]])
    w = make(n, [0.0, -INF], [INF, INF], [1e-10, 1.0])
    set_free(w, [0, 1])
    w.d[:2] = [-1.0, 0.0]
    w.g[:n] = H @ w.x[:n]
    rules.activate_blocking(H, w, n, 0, 1e-9)
    assert w.x[0] == 0.0
    np.testing.assert_allclose(w.g[:n], H @ w.x[:n], atol=1e-15)
