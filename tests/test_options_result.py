"""Options validation and Result behaviour."""

import numpy as np
import pytest

from nppro import Options, Result, Status


def test_options_defaults_are_valid() -> None:
    opts = Options()
    assert opts.max_iter is None
    assert opts.presolve
    assert not opts.verbose


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": 0},
        {"max_iter": 2.5},
        {"max_iter": True},
        {"tol_dual": 0.0},
        {"gamma_x": -1.0},
        {"tol_primal": float("inf")},
    ],
)
def test_options_reject_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must be"):
        Options(**kwargs)  # type: ignore[arg-type]


def test_options_are_immutable() -> None:
    with pytest.raises(AttributeError):
        Options().tol_dual = 1.0  # type: ignore[misc]


def test_result_ok_flag() -> None:
    x = np.zeros(2)
    r = Result(status=Status.OPTIMAL, x=x, lam_x=x, lam_A=np.zeros(0), obj=0.0)
    assert r.ok
    r2 = Result(status=Status.INFEASIBLE, x=x, lam_x=x, lam_A=np.zeros(0), obj=0.0)
    assert not r2.ok


def test_result_repr() -> None:
    x = np.zeros(1)
    r = Result(status=Status.MAX_ITER, x=x, lam_x=x, lam_A=np.zeros(0), obj=1.5, iterations=7)
    assert "MAX_ITER" in repr(r)
    assert "iterations=7" in repr(r)
