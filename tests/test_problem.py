"""Validation and behaviour of :class:`nppro.Problem`."""

import numpy as np
import pytest
from scipy import sparse

from nppro import CsrMatrix, Problem


def test_shapes_and_defaults() -> None:
    p = Problem(np.eye(3), np.ones(3))
    assert (p.n, p.m) == (3, 0)
    assert not p.is_lp
    assert np.all(p.lb == -np.inf)
    assert np.all(p.ub == np.inf)
    assert p.A.shape == (0, 3)


def test_zero_hessian_is_lp() -> None:
    p = Problem(np.zeros((2, 2)), [1.0, 2.0])
    assert p.is_lp
    assert p.H is None


def test_none_hessian_is_lp() -> None:
    assert Problem(None, [1.0]).is_lp


def test_scalar_bounds_broadcast() -> None:
    p = Problem(None, [0.0, 0.0, 0.0], lb=-1.0, ub=2.0)
    assert np.array_equal(p.lb, [-1.0] * 3)
    assert np.array_equal(p.ub, [2.0] * 3)


def test_single_row_a_is_promoted() -> None:
    p = Problem(None, [0.0, 0.0], A=[1.0, 1.0], ubA=3.0)
    assert p.A.shape == (1, 2)


def test_sparse_a_stays_sparse() -> None:
    A = sparse.csr_array(np.array([[1.0, 0.0], [0.0, 2.0]]))
    p = Problem(None, [0.0, 0.0], A=A)
    assert isinstance(p.A, CsrMatrix)
    np.testing.assert_array_equal(p.A.toarray(), A.toarray())


def test_arrays_are_read_only_copies() -> None:
    f = np.array([1.0, 2.0])
    p = Problem(None, f)
    f[0] = 99.0
    assert p.f[0] == 1.0
    with pytest.raises(ValueError, match="read-only"):
        p.f[0] = 5.0


def test_float32_dtype_is_kept() -> None:
    p = Problem(np.eye(2), [1.0, 1.0], dtype=np.float32)
    assert p.f.dtype == np.float32
    assert p.H is not None
    assert p.H.dtype == np.float32


def test_objective() -> None:
    p = Problem([[2.0, 0.0], [0.0, 2.0]], [1.0, -1.0])
    assert p.objective([1.0, 1.0]) == pytest.approx(0.5 * 4.0 + 0.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"H": np.ones((2, 3)), "f": [1.0, 1.0]}, "H must have shape"),
        ({"H": [[1.0, 2.0], [0.0, 1.0]], "f": [1.0, 1.0]}, "symmetric"),
        ({"H": [[1.0, 1e-3], [0.0, 1.0]], "f": [1.0, 1.0]}, "symmetric"),
        ({"H": None, "f": [1.0, np.nan]}, "NaN"),
        ({"H": None, "f": [1.0, np.inf]}, "infinite"),
        ({"H": None, "f": [[1.0]]}, "1-D"),
        ({"H": None, "f": [1.0, 1.0], "A": [[1.0, 2.0, 3.0]]}, "A must have shape"),
        ({"H": None, "f": [1.0, 1.0], "A": [[np.inf, 0.0]]}, "infinite"),
        ({"H": None, "f": [1.0, 1.0], "lb": [0.0]}, "lb must have shape"),
        ({"H": None, "f": [1.0, 1.0], "lb": [np.inf, 0.0]}, "must not contain"),
        ({"H": None, "f": [1.0, 1.0], "ub": [-np.inf, 0.0]}, "must not contain"),
        ({"H": None, "f": [1.0, 1.0], "A": [[1.0, 0.0]], "lbA": [np.nan]}, "NaN"),
    ],
)
def test_invalid_input_raises(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Problem(**kwargs)  # type: ignore[arg-type]


def test_rounding_level_asymmetry_uses_the_symmetric_part() -> None:
    H = np.array([[2.0, 1.0 + 1e-8], [1.0, 2.0]])
    p = Problem(H, [0.0, 0.0])
    assert p.H is not None
    np.testing.assert_array_equal(p.H, p.H.T)
    assert isinstance(p.H, np.ndarray)
    assert p.H[0, 1] == pytest.approx(1.0 + 5e-9)
    assert Problem(np.eye(2), [0.0, 0.0]).H is not None  # a symmetric H is stored as given


def test_inverted_bounds_are_accepted_as_infeasible() -> None:
    p = Problem(None, [0.0], lb=1.0, ub=0.0)
    assert p.lb[0] > p.ub[0]


def test_repr() -> None:
    assert repr(Problem(np.eye(2), [0.0, 0.0])) == "Problem(QP, n=2, m=0, dtype=float64)"
