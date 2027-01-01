"""Options validation and Result behaviour."""

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from nppro import Options, Problem, Result, Solver, Status
from nppro.testing import random_lp, random_psd_qp


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": 0},
        {"max_iter": 2.5},
        {"max_iter": True},
        {"tol_dual": 0.0},
        {"tol_primal": float("inf")},
        {"tol_primal": True},
        {"tol_dual": "1e-9"},
        {"tol_rel": -1.0},
        {"tol_rel": float("nan")},
        {"time_limit": True},
        {"time_limit": 0},
    ],
)
def test_options_reject_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must be"):
        Options(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["prox_rho", "gamma_x", "gamma_y", "refactor_every"])
def test_options_that_are_fixed_now_warn_and_do_nothing(name: str) -> None:
    with pytest.warns(DeprecationWarning, match=f"{name}.* has no effect") as caught:
        options = Options(**{name: 3})  # type: ignore[arg-type]
    assert caught[0].filename == __file__  # it points to the call
    assert options == Options()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Options(**{name: None}) == replace(options) == Options()  # type: ignore[arg-type]
    problem, _ = random_psd_qp(20, 10, rank=7, seed=3)
    a, b = Solver(problem, options).solve(), Solver(problem).solve()
    assert a.x.tobytes() == b.x.tobytes() and a.events == b.events


def test_options_take_numbers_of_numpy() -> None:
    numbers: dict[str, Any] = {
        "max_iter": np.int64(5),
        "tol_primal": np.float32(0.5),
        "tol_rel": 0,
        "time_limit": np.float32(2.0),
    }
    options = Options(**numbers)
    assert options == Options(max_iter=5, tol_primal=0.5, tol_rel=0.0, time_limit=2.0)
    assert type(options.max_iter) is int
    assert type(options.time_limit) is float  # float32 added to the clock has no seconds left


def test_options_are_immutable() -> None:
    with pytest.raises(AttributeError):
        Options().tol_dual = 1.0  # type: ignore[misc]


def test_result_ok_flag() -> None:
    x = np.zeros(2)
    r = Result(status=Status.OPTIMAL, x=x, lam_x=x, lam_A=np.zeros(0), objective=0.0)
    assert r.ok
    r2 = Result(status=Status.INFEASIBLE, x=x, lam_x=x, lam_A=np.zeros(0), objective=0.0)
    assert not r2.ok


def test_result_repr() -> None:
    x = np.zeros(1)
    r = Result(status=Status.MAX_ITER, x=x, lam_x=x, lam_A=np.zeros(0), objective=1.5, iterations=7)
    assert "MAX_ITER" in repr(r)
    assert "iterations=7" in repr(r)


def test_tolerance_defaults_depend_on_dtype() -> None:
    opts = Options()
    assert opts._primal_tolerance(np.float64) == 1e-9
    assert opts._dual_tolerance(np.float32) == 1e-4
    assert Options(tol_dual=1e-6)._dual_tolerance(np.float32) == 1e-6


def test_iteration_limit_default_and_explicit() -> None:
    assert Options()._iteration_limit(10, 5) == 250
    assert Options()._iteration_limit(10, 5, proximal=True) == 1000
    assert Options(max_iter=7)._iteration_limit(10, 5) == 7


def test_time_limit_is_validated_and_stops_the_solve() -> None:
    with pytest.raises(ValueError, match="time_limit"):
        Options(time_limit=0.0)
    problem, _ = random_lp(60, 40, seed=1)
    assert Solver(problem, Options(time_limit=1e-12)).solve().status is Status.TIME_LIMIT
    assert Solver(problem, Options(time_limit=60.0)).solve().status is Status.OPTIMAL


def test_verbose_prints_one_summary_line(capsys: pytest.CaptureFixture[str]) -> None:
    Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0), Options(verbose=True)).solve()
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("nppro: OPTIMAL, objective -3,")
