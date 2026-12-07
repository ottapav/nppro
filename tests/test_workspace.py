"""Static workspace: shapes, dtypes and the closed-form footprint (ROADMAP §5)."""

from __future__ import annotations

import numpy as np
import pytest

from nppro._core.workspace import FREE, N_COUNTERS, Workspace, sizes


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(("n", "m"), [(1, 0), (5, 3), (4, 10), (30, 30), (0, 2)])
def test_footprint_formula_equals_actual_bytes(n: int, m: int, dtype: type) -> None:
    w = Workspace.allocate(n, m, dtype)
    assert w.total_bytes() == Workspace.nbytes(n, m, dtype)


def test_shapes_follow_n_prime_and_p() -> None:
    n, m = 6, 4
    n1, p = sizes(n, m)
    assert (n1, p) == (7, 4)
    w = Workspace.allocate(n, m)
    assert w.W.shape == (n1, n1 + p)
    assert w.RS.shape == (p, p)
    assert w.A.shape == (m, n1)
    assert w.ws.shape == (n1 + m,)
    assert w.cnt.shape == (N_COUNTERS,)
    assert w.lam_x.shape == (n,)
    assert np.all(w.pos == -1)
    assert np.all(w.rpos == -1)
    assert np.all(w.ws == FREE)


def test_p_is_capped_by_n_prime() -> None:
    assert sizes(3, 100) == (4, 4)


def test_float_buffers_share_the_requested_dtype() -> None:
    w = Workspace.allocate(5, 2, np.float32)
    for name in ("f", "A", "x", "W", "RS", "lam", "lam_x"):
        assert getattr(w, name).dtype == np.float32
    assert w.perm.dtype == np.int32
    assert w.ws.dtype == np.int8


def test_negative_sizes_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        Workspace.allocate(-1, 0)


def test_documented_example_footprint() -> None:
    mb = Workspace.nbytes(1000, 1000, np.float64) / 1e6
    assert 31.0 < mb < 33.0
    assert Workspace.nbytes(1000, 1000, np.float32) < 0.52 * Workspace.nbytes(1000, 1000)
