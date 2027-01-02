"""The checks of what a caller passes in (:mod:`nppro.convex._checks`)."""

from typing import Any

import numpy as np
import pytest

from nppro import Problem, Solver
from nppro.convex import _checks


def test_a_scalar_stands_for_a_vector_and_an_array_is_not_copied() -> None:
    assert _checks.vector(2.0, "f", 3, np.float32).tolist() == [2.0, 2.0, 2.0]
    x = np.ones(3)
    assert np.shares_memory(_checks.vector(x, "f", 3), x)
    assert _checks.rows([1.0, 2.0], "V", 2).shape == (1, 2)
    assert _checks.change(None, "H", (2, 2)).tolist() == [[0.0, 0.0], [0.0, 0.0]]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([1.0, 2.0], r"f must have shape \(3,\), got \(2,\)"),
        ([1.0, np.nan, 0.0], "f must not contain NaN"),
        ([1.0, 1j, 0.0], "f must be real"),
    ],
)
def test_a_bad_vector_is_named(value: list[complex], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _checks.vector(value, "f", 3)


def test_only_finite_vectors_reject_infinity() -> None:
    assert _checks.vector([np.inf, 0.0], "ub", 2).tolist() == [np.inf, 0.0]
    with pytest.raises(ValueError, match="f must be finite"):
        _checks.vector([np.inf, 0.0], "f", 2, finite=True)


def test_every_update_uses_the_same_rule() -> None:
    qp = Solver(Problem(np.eye(2), [-1.0, -1.0], [[1.0, 1.0]], lb=0.0, ub=1.0, lbA=0.0, ubA=2.0))
    for name, size in {"f": 2, "lb": 2, "ub": 2, "lbA": 1, "ubA": 1, "wx": 2, "wA": 1}.items():
        with pytest.raises(ValueError, match=rf"{name} must have shape \({size},\), got \(3,\)"):
            qp.update(**{name: [1.0, 1.0, 1.0]})
    with pytest.raises(ValueError, match=r"x0 must have shape \(2,\)"):
        qp.solve(x0=[0.0])
    with pytest.raises(ValueError, match=r"lb must have shape \(1,\)"):
        qp.set_bounds(0, lb=[0.0, 1.0])
    fit = Solver(Problem(None, np.zeros(2), C=np.eye(2), d=[1.0, 1.0]))
    with pytest.raises(ValueError, match=r"d must have shape \(2,\)"):
        fit.update(d=[1.0])
    np.testing.assert_allclose(qp.solve().x, 1.0)  # nothing has changed
    np.testing.assert_allclose(fit.solve().x, 1.0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_what_an_array_contains(dtype: Any) -> None:
    """In one pass in C++, and for arrays with gaps in NumPy."""
    some = np.finfo(dtype)
    values = [0.0, -0.0, 1.0, -2.5, some.tiny / 4, some.max, -some.max, np.inf, -np.inf, np.nan]
    bits = {np.inf: 2 + 8, -np.inf: 4 + 8}
    for value in values:
        want = 1 + 8 if np.isnan(value) else bits.get(value, 8 if value else 0)
        for shape in ((1,), (37,), (5, 7)):
            arr = np.zeros(shape, dtype)
            arr.flat[arr.size // 2] = value
            assert _checks._contents(arr) == want
            assert _checks._contents(arr.T) == want
            wide = np.zeros((*shape, 2), dtype)
            wide[..., 0] = arr
            assert _checks._contents(wide[..., 0]) == want
    assert _checks._contents(np.zeros(0, dtype)) == 0
    assert _checks._contents(np.array([np.nan, np.inf, -np.inf], dtype)) == 15


@pytest.mark.parametrize("n", [0, 1, 5, 16, 50])
def test_how_far_a_matrix_is_from_symmetric(n: int) -> None:
    M = np.random.default_rng(n).standard_normal((n, n))
    H = M + M.T
    assert _checks.asymmetry(H)[0] == 0.0
    for A in (M, M.T, np.asfortranarray(M)):
        gap, size = _checks.asymmetry(A)
        assert gap == np.max(np.abs(M - M.T), initial=0.0)
        assert size == np.max(np.abs(M), initial=0.0) or n < 2
