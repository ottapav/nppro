"""Options validation and Result behaviour."""

import numpy as np
import pytest

from nppro import Options, Problem, Result, Solver, Status


def test_options_defaults_are_valid() -> None:
    opts = Options()
    assert opts.max_iter is None
    assert opts.tol_primal is None
    assert opts.refactor_every is None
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
        {"refactor_every": 0},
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
    import pytest

    from nppro import Solver, Status
    from nppro.testing import random_lp

    with pytest.raises(ValueError, match="time_limit"):
        Options(time_limit=0.0)
    problem, _ = random_lp(60, 40, seed=1)
    assert Solver(problem, Options(time_limit=1e-12)).solve().status is Status.TIME_LIMIT
    assert Solver(problem, Options(time_limit=60.0)).solve().status is Status.OPTIMAL


def test_verbose_prints_one_summary_line(capsys: pytest.CaptureFixture[str]) -> None:
    Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0), Options(verbose=True)).solve()
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("nppro: OPTIMAL, objective -3,")
