"""Nonlinear least squares: the certified problems of NIST, constraints, and how a run ends.

``tests/data/nist_strd.json`` holds the nonlinear regression sets of the NIST Statistical Reference
Datasets (public domain): the data, two starts each, and the certified parameters.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nppro import NonlinearFit, Solver, Status, solve_nls

NIST = json.loads((Path(__file__).parent / "data" / "nist_strd.json").read_text(encoding="utf-8"))
Array = np.ndarray[Any, Any]
exp, pi = np.exp, np.pi


def _wave(x: Array, period: Any, c: Any, s: Any) -> Array:
    out: Array = c * np.cos(2 * pi * x / period) + s * np.sin(2 * pi * x / period)
    return out


def _gauss(b: Array, x: Array) -> Any:
    peaks = (b[k] * exp(-((x - b[k + 1]) ** 2) / b[k + 2] ** 2) for k in (2, 5))
    return b[0] * exp(-b[1] * x) + sum(peaks)


def _rational(b: Array, x: Array) -> Any:
    top = b[0] + b[1] * x + b[2] * x**2 + b[3] * x**3
    return top / (1 + b[4] * x + b[5] * x**2 + b[6] * x**3)


def _decays(b: Array, x: Array) -> Any:
    return sum(b[k] * exp(-b[k + 1] * x) for k in (0, 2, 4))


def _chwirut(b: Array, x: Array) -> Any:
    return exp(-b[0] * x) / (b[1] + b[2] * x)


MODELS: dict[str, Callable[[Array, Array], Any]] = {
    "Bennett5": lambda b, x: b[0] * (b[1] + x) ** (-1 / b[2]),
    "BoxBOD": lambda b, x: b[0] * (1 - exp(-b[1] * x)),
    "Chwirut1": _chwirut,
    "Chwirut2": _chwirut,
    "DanWood": lambda b, x: b[0] * x ** b[1],
    "ENSO": lambda b, x: (
        b[0] + _wave(x, 12, b[1], b[2]) + _wave(x, b[3], b[4], b[5]) + _wave(x, b[6], b[7], b[8])
    ),
    "Eckerle4": lambda b, x: b[0] / b[1] * exp(-0.5 * ((x - b[2]) / b[1]) ** 2),
    "Gauss1": _gauss,
    "Gauss2": _gauss,
    "Gauss3": _gauss,
    "Hahn1": _rational,
    "Kirby2": lambda b, x: (b[0] + b[1] * x + b[2] * x**2) / (1 + b[3] * x + b[4] * x**2),
    "Lanczos1": _decays,
    "Lanczos2": _decays,
    "Lanczos3": _decays,
    "MGH09": lambda b, x: b[0] * (x**2 + x * b[1]) / (x**2 + x * b[2] + b[3]),
    "MGH10": lambda b, x: b[0] * exp(b[1] / (x + b[2])),
    "MGH17": lambda b, x: b[0] + b[1] * exp(-x * b[3]) + b[2] * exp(-x * b[4]),
    "Misra1a": lambda b, x: b[0] * (1 - exp(-b[1] * x)),
    "Misra1b": lambda b, x: b[0] * (1 - (1 + b[1] * x / 2) ** -2.0),
    "Misra1c": lambda b, x: b[0] * (1 - (1 + 2 * b[1] * x) ** -0.5),
    "Misra1d": lambda b, x: b[0] * b[1] * x / (1 + b[1] * x),
    "Nelson": lambda b, x: b[0] - b[1] * x[0] * exp(-b[2] * x[1]),
    "Rat42": lambda b, x: b[0] / (1 + exp(b[1] - b[2] * x)),
    "Rat43": lambda b, x: b[0] / (1 + exp(b[1] - b[2] * x)) ** (1 / b[3]),
    "Roszman1": lambda b, x: b[0] - b[1] * x - np.arctan(b[2] / (x - b[3])) / pi,
    "Thurber": _rational,
}


def complex_step(function: Callable[[Array], Any]) -> Callable[[Array], Array]:
    """The Jacobian of an analytic function, exact to rounding."""

    def jacobian(x: Array) -> Array:
        columns = []
        for i in range(x.size):
            z = x.astype(complex)
            z[i] += 1e-30j
            columns.append(np.imag(function(z)) / 1e-30)
        return np.array(columns).T

    return jacobian


def nist(name: str) -> tuple[Callable[[Array], Any], dict[str, Any]]:
    case = NIST[name]
    y, *x = np.array(case["data"])
    y = np.log(y) if name == "Nelson" else y  # as NIST states this model
    points = x[0] if len(x) == 1 else np.array(x)
    return lambda b: MODELS[name](b, points) - y, case


def digits(x: Array, certified: Any) -> float:
    error = np.max(np.abs(x - certified) / np.abs(certified))
    return float(-np.log10(max(error, 1e-16)))


def stationarity(fit: NonlinearFit, A: Array | None = None) -> float:
    """``‖Jᵀr + lam_x + Aᵀlam_A‖∞`` relative to the size of its terms."""
    g = fit.jacobian.T @ fit.residual + fit.lam_x
    if A is not None:
        g = g + A.T @ fit.lam_A
    size = np.linalg.norm(fit.jacobian, axis=0) * np.linalg.norm(fit.residual)
    return float(np.max(np.abs(g) / size))


# --------------------------------------------------------------------------- NIST
@pytest.mark.parametrize("start", ["start_1", "start_2"])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_certified_fits(name: str, start: str) -> None:
    residual, case = nist(name)
    fit = solve_nls(residual, case[start], complex_step(residual))
    assert fit.status is Status.OPTIMAL
    assert digits(fit.x, case["certified"]) >= 5
    if name != "Lanczos1":  # its residual, 1e-13, is rounding of the data
        assert 2 * fit.objective == pytest.approx(case["rss"], rel=1e-6)


@pytest.mark.parametrize("name", ["Misra1a", "Eckerle4", "Thurber", "MGH09", "Lanczos3"])
def test_differences_instead_of_a_jacobian(name: str) -> None:
    residual, case = nist(name)
    fit = solve_nls(residual, case["start_2"])
    assert fit.status is Status.OPTIMAL
    assert digits(fit.x, case["certified"]) >= 5


# --------------------------------------------------------------------------- constraints
def decay(b: Array) -> Any:
    t = np.linspace(0.0, 2.0, 25)
    return b[0] * exp(-b[1] * t) + b[2] * exp(-b[3] * t) - np.cos(t) - 1.2


def test_bounds_and_rows_with_multipliers() -> None:
    A = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, -1.0]])
    hard: dict[str, Any] = {"lb": [0.3, 0.0, 0.0, 0.0], "ub": [1.6, 3.0, 3.0, 3.0]}
    fit = solve_nls(
        decay, [1.0, 1.0, 1.0, 0.5], complex_step(decay), A, lbA=[-np.inf, 0.3], ubA=[2.0, 5.0],
        **hard,
    )  # fmt: skip
    assert fit.status is Status.OPTIMAL
    assert np.all(A @ fit.x <= [2.0 + 1e-8, 5.0])
    assert np.all(A @ fit.x >= [-np.inf, 0.3 - 1e-8])
    assert np.all((fit.x >= hard["lb"]) & (fit.x <= hard["ub"]))
    assert stationarity(fit, A) < 1e-7
    assert fit.lam_A[0] > 1e-3  # x0 + x2 <= 2 is active
    assert np.count_nonzero(fit.lam_x) + np.count_nonzero(fit.lam_A) >= 2


@pytest.mark.parametrize("seed", range(6))
def test_no_feasible_point_nearby_is_better(seed: int) -> None:
    rng = np.random.default_rng(seed)
    M, y = rng.standard_normal((12, 4)), 3.0 * rng.standard_normal(12)
    A = rng.standard_normal((2, 4))

    def residual(x: Array) -> Any:
        return np.tanh(M @ x) * 2.0 - y

    fit = solve_nls(residual, np.zeros(4), lb=-0.4, ub=0.6, A=A, ubA=0.1)
    assert fit.status is Status.OPTIMAL
    assert stationarity(fit, A) < 1e-6
    for _ in range(300):
        x = np.clip(fit.x + 1e-3 * rng.standard_normal(4), -0.4, 0.6)
        if np.all(A @ x <= 0.1):
            assert 0.5 * np.sum(residual(x) ** 2) >= fit.objective * (1 - 1e-12)


def test_a_linear_residual_is_solve_ls() -> None:
    from nppro import solve_ls

    rng = np.random.default_rng(1)
    C, d = rng.standard_normal((20, 5)), rng.standard_normal(20)
    fit = solve_nls(lambda x: C @ x - d, np.full(5, 0.05), lambda _: C, lb=-0.1, ub=0.1)
    ref = solve_ls(C, d, lb=-0.1, ub=0.1)
    np.testing.assert_allclose(fit.x, ref.x, atol=1e-9)
    np.testing.assert_allclose(fit.lam_x, ref.lam_x, atol=1e-7)


def test_the_residual_is_only_called_at_feasible_points() -> None:
    seen = []

    def residual(x: Array) -> Any:
        seen.append(x)
        return np.sqrt(x) - np.array([2.0, 0.1])  # nan for x < 0

    fit = solve_nls(residual, [-3.0, 9.0], lb=0.0, ub=[3.0, 10.0], A=[[1.0, 1.0]], ubA=4.0)
    assert np.min(seen) >= 0.0
    assert np.max(np.sum(seen, axis=1)) <= 4.0 + 1e-6
    np.testing.assert_allclose(fit.x, [3.0, 0.01], atol=1e-7)


def test_a_start_outside_moves_to_the_nearest_point() -> None:
    fit = solve_nls(lambda x: x - 9.0, [2.0, 4.0], A=[[1.0, 0.0]], ubA=1.0, max_iter=0)
    np.testing.assert_allclose(fit.x, [1.0, 4.0], atol=1e-9)


def test_sparse_rows() -> None:
    scipy_sparse = pytest.importorskip("scipy.sparse")
    A = np.array([[1.0, 0.0, 1.0, 0.0]])
    start = [1.0, 1.0, 0.5, 0.5]
    dense = solve_nls(decay, start, A=A, ubA=1.8)
    sparse = solve_nls(decay, start, A=scipy_sparse.csr_array(A), ubA=1.8)
    np.testing.assert_allclose(sparse.x, dense.x, atol=1e-9)


def test_fixed_variables_and_starts_at_a_bound() -> None:
    fit = solve_nls(decay, [1.0, 1.0, 0.5, 0.0], lb=[0, 0, 0.5, 0], ub=[9, 9, 0.5, 9])
    assert fit.status is Status.OPTIMAL
    assert fit.x[2] == 0.5
    assert np.all(fit.jacobian[:, 2] == 0.0)


# --------------------------------------------------------------------------- how a run ends
def test_contradictory_constraints() -> None:
    fit = solve_nls(lambda x: x, [0.0], A=[[1.0]], lbA=2.0, ub=1.0)
    assert fit.status is Status.INFEASIBLE
    assert fit.evaluations == 0


def test_a_zero_residual_and_no_variables() -> None:
    fit = solve_nls(lambda x: x - 1.0, [1.0, 1.0])
    assert (fit.status, fit.iterations, fit.optimality) == (Status.OPTIMAL, 0, 0.0)
    empty = solve_nls(lambda _: np.ones(3), np.zeros(0))
    assert empty.status is Status.OPTIMAL
    assert empty.objective == pytest.approx(1.5)


def test_the_limit_of_steps() -> None:
    residual, case = nist("Thurber")
    start = solve_nls(residual, case["start_1"], max_iter=0)
    fit = solve_nls(residual, case["start_1"], max_iter=5)
    assert (fit.status, fit.iterations) == (Status.MAX_ITER, 5)
    assert fit.objective < start.objective


def test_an_interrupt_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    residual, case = nist("Thurber")
    solve, calls = Solver.solve, []

    def interrupted(self: Solver, x0: Any = None) -> Any:
        calls.append(1)
        result = solve(self, x0)
        return result if len(calls) < 4 else replace(result, status=Status.INTERRUPTED)

    monkeypatch.setattr(Solver, "solve", interrupted)
    fit = solve_nls(residual, case["start_1"], complex_step(residual))
    assert (fit.status, len(calls)) == (Status.INTERRUPTED, 4)


def test_a_singular_jacobian_at_the_solution() -> None:
    # Freudenstein and Roth: a local minimum with a large residual and a singular Jacobian
    def residual(x: Array) -> Any:
        a = ((5 - x[1]) * x[1] - 2) * x[1]
        b = ((x[1] + 1) * x[1] - 14) * x[1]
        return np.array([x[0] - 13 + a, x[0] - 29 + b])

    fit = solve_nls(residual, [0.5, -2.0], complex_step(residual))
    assert fit.status is Status.OPTIMAL
    assert 2 * fit.objective == pytest.approx(48.984253679, rel=1e-9)


def test_a_wrong_jacobian_is_not_optimal() -> None:
    residual, case = nist("Misra1a")
    right = complex_step(residual)
    fit = solve_nls(residual, case["start_2"], lambda b: -right(b))
    assert fit.status is Status.SUBOPTIMAL
    assert fit.optimality > 1e-3


def test_values_that_are_not_finite_shorten_the_step() -> None:
    fit = solve_nls(lambda x: np.log(x) + 3.0, [1.0])  # the first steps leave x > 0
    assert fit.status is Status.OPTIMAL
    assert fit.x[0] == pytest.approx(np.exp(-3.0))


def test_a_function_may_use_its_buffer_again() -> None:
    buffer = np.zeros(2)

    def residual(x: Array) -> Any:
        buffer[:] = [10 * (x[1] - x[0] ** 2), 1 - x[0]]
        x[:] = np.nan  # and spoil its argument
        return buffer

    np.testing.assert_allclose(solve_nls(residual, [-1.2, 1.0]).x, 1.0, atol=1e-8)


def test_arguments() -> None:
    def eye(x: Array) -> Array:
        return np.eye(x.size)

    for match, args, options in (
        ("x0 must have shape", (np.array, np.eye(2)), {}),
        ("x0 must be finite", (np.array, [np.nan]), {}),
        ("tol must be positive", (np.array, [1.0]), {"tol": 0.0}),
        ("max_iter must be", (np.array, [1.0]), {"max_iter": -1}),
        ("lb must have shape", (np.array, [1.0]), {"lb": [0.0, 1.0]}),
        ("residual must return shape", (eye, [1.0, 1.0]), {}),
        ("residual is not finite", (lambda x: x * np.inf, [1.0]), {}),
        ("too large", (lambda x: x * 1e200, [1.0]), {}),
        ("jacobian must return shape", (np.array, [1.0, 2.0], lambda _: np.eye(3)), {}),
        ("jacobian is not finite", (np.array, [1.0], lambda _: [[np.nan]]), {}),
    ):
        with pytest.raises(ValueError, match=match):
            solve_nls(*args, **options)
    sizes = iter([2, 3])
    with pytest.raises(ValueError, match=r"residual must return shape \(2,\)"):
        solve_nls(lambda _: np.ones(next(sizes)), [1.0], lambda _: np.ones((2, 1)))
