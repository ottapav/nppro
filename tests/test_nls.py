"""Nonlinear least squares: the certified problems of NIST, constraints, and how a run ends.

``tests/data/nist_strd.json`` holds the nonlinear regression sets of the NIST Statistical Reference
Datasets (public domain): the data, two starts each, and the certified parameters.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nppro import NonlinearFit, Solver, Status, solve_ls, solve_nls
from nppro.nonlinear.nls import _Loss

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


def stationarity(fit: NonlinearFit, A: Array | None = None, wr: Any = np.inf) -> float:
    """``‖Jᵀr + lam_x + Aᵀlam_A‖∞`` relative to the size of its terms, ``r`` clipped to ``±wr``."""
    force = np.clip(fit.residual, -wr, wr)
    g = fit.jacobian.T @ force + fit.lam_x
    if A is not None:
        g = g + A.T @ fit.lam_A
    size = np.linalg.norm(fit.jacobian, axis=0) * np.linalg.norm(force)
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


# --------------------------------------------------------------------------- robust fits
def huber(r: Array, wr: Any) -> float:
    a = np.abs(r)
    return float(np.sum(np.where(a <= wr, 0.5 * a**2, wr * (a - 0.5 * wr))))


def with_outliers(name: str, size: float, seed: int = 0) -> tuple[Any, dict[str, Any], float]:
    """A tenth of the data off by ``size`` to ``2 size`` times the noise; a limit of 1.5 noises."""
    residual, case = nist(name)
    noise = float(np.sqrt(np.mean(residual(np.array(case["certified"])) ** 2)))
    rng = np.random.default_rng(seed)
    m = len(case["data"][0])
    rows = rng.choice(m, max(1, m // 10), replace=False)
    off = np.zeros(m)
    off[rows] = size * noise * rng.choice([-1, 1], rows.size) * (1 + rng.random(rows.size))
    return (lambda b: residual(b) - off), case, 1.5 * noise


@pytest.mark.parametrize(
    "name", ["Chwirut2", "Eckerle4", "Gauss1", "Hahn1", "Kirby2", "Misra1a", "Rat43", "Thurber"]
)
def test_outliers(name: str) -> None:
    residual, case, wr = with_outliers(name, 20.0)
    fit = solve_nls(residual, case["start_2"], complex_step(residual), wr=wr)
    assert fit.status is Status.OPTIMAL
    assert stationarity(fit, wr=wr) < 1e-7
    assert fit.objective == pytest.approx(huber(fit.residual, wr), rel=1e-12)
    plain = solve_nls(residual, case["start_2"], complex_step(residual))
    true = residual(np.array(case["certified"]))
    error, spoiled = (np.linalg.norm(f.residual - true) for f in (fit, plain))
    assert error < 0.5 * spoiled  # how far the outliers move the curve


def test_the_size_of_an_outlier_does_not_matter() -> None:
    residual, case, wr = with_outliers("Misra1a", 1e3)
    x = solve_nls(residual, case["start_2"], complex_step(residual), wr=wr).x
    for size in (1e5, 1e8):
        far, *_ = with_outliers("Misra1a", size)
        fit = solve_nls(far, case["start_2"], complex_step(far), wr=wr)
        assert fit.status is Status.OPTIMAL
        np.testing.assert_allclose(fit.x, x, rtol=1e-6)


def test_robust_fits_with_bounds_rows_and_multipliers() -> None:
    A = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, -1.0]])
    wr = np.where(np.arange(25) % 3 == 0, np.inf, 0.02)
    fit = solve_nls(
        decay, [1.0, 1.0, 1.0, 0.5], complex_step(decay), A, [0.3, 0.0, 0.0, 0.0], 3.0,
        [-np.inf, 0.3], [2.0, 5.0], wr=wr,
    )  # fmt: skip
    assert fit.status is Status.OPTIMAL
    assert np.any(np.abs(fit.residual) > wr)
    assert stationarity(fit, A, wr) < 1e-7
    assert fit.lam_A[0] > 1e-3
    assert fit.x[0] + fit.x[2] <= 2.0 + 1e-8


def test_a_linear_residual_with_limits_is_solve_ls() -> None:
    rng = np.random.default_rng(1)
    C, d = rng.standard_normal((20, 5)), rng.standard_normal(20)
    fit = solve_nls(lambda x: C @ x - d, np.full(5, 0.05), lambda _: C, lb=-0.1, ub=0.1, wr=0.4)
    ref = solve_ls(C, d, lb=-0.1, ub=0.1, wC=0.4)
    np.testing.assert_allclose(fit.x, ref.x, atol=1e-9)
    np.testing.assert_allclose(fit.lam_x, ref.lam_x, atol=1e-7)
    assert fit.objective == pytest.approx(ref.objective, rel=1e-12)


def test_limits_that_are_infinite_or_zero() -> None:
    residual, case = nist("Misra1a")
    start, J = case["start_1"], complex_step(residual)
    plain = solve_nls(residual, start, J)
    np.testing.assert_array_equal(solve_nls(residual, start, J, wr=np.inf).x, plain.x)
    keep = np.arange(len(case["data"][0])) % 4 != 0  # a limit of 0 leaves a residual out
    some = solve_nls(residual, start, J, wr=np.where(keep, np.inf, 0.0))
    alone = solve_nls(lambda b: residual(b)[keep], start, lambda b: J(b)[keep])
    np.testing.assert_allclose(some.x, alone.x, rtol=1e-7)
    assert solve_nls(residual, start, J, wr=0.0).objective == 0.0


def test_the_decrease_of_the_loss_keeps_its_digits() -> None:
    rng = np.random.default_rng(3)
    w = np.where(rng.random(200) < 0.3, np.inf, rng.random(200))
    a = 3.0 * rng.standard_normal(200)
    a[w == np.inf] *= 0.1
    loss = _Loss.of(w, 200)
    for size in (1e-9, 1e-3, 1.0, 10.0):
        c = size * rng.standard_normal(200)
        got = loss.decrease(a, a + c, c, c)
        exact = sum(_exact(x, limit) - _exact(x + dx, limit) for x, dx, limit in
                    zip(map(Fraction, a), map(Fraction, c), w, strict=True))  # fmt: skip
        assert got == pytest.approx(float(exact), rel=1e-6 if size == 1e-9 else 1e-11)


def _exact(r: Fraction, w: float) -> Fraction:
    limit = Fraction(w) if np.isfinite(w) else abs(r)
    return r * r / 2 if abs(r) <= limit else limit * (abs(r) - limit / 2)


# --------------------------------------------------------------------------- how a run ends
@pytest.mark.parametrize("name", ["MGH10", "MGH09", "Nelson", "BoxBOD"])
@pytest.mark.parametrize("robust", [False, True])
def test_optimal_is_stationary_in_the_present_scale(name: str, robust: bool) -> None:
    """From MGH10's far start the columns of ``J`` shrink by many orders of magnitude."""
    for size in (20.0, 200.0):
        residual, case, wr = with_outliers(name, size, seed=2)
        wr = wr if robust else np.inf
        for start in ("start_1", "start_2"):
            fit = solve_nls(residual, case[start], complex_step(residual), wr=wr, max_iter=100)
            if fit.status is Status.OPTIMAL and np.all(
                np.any(np.abs(fit.jacobian) > 1e-30, axis=0)
            ):
                assert stationarity(fit, wr=wr) < 1e-5


def test_a_step_that_fails_shrinks_the_region(monkeypatch: pytest.MonkeyPatch) -> None:
    residual, case, wr = with_outliers("Misra1a", 20.0)
    want = solve_nls(residual, case["start_2"], complex_step(residual), wr=wr)
    solve, calls = Solver.solve, []

    def failing(self: Solver, x0: Any = None) -> Any:
        calls.append(1)
        result = solve(self, x0)
        if len(calls) not in (2, 3):
            return result
        return replace(result, status=Status.MAX_ITER, x=-result.x)

    monkeypatch.setattr(Solver, "solve", failing)
    fit = solve_nls(residual, case["start_2"], complex_step(residual), wr=wr)
    assert fit.status is Status.OPTIMAL
    np.testing.assert_allclose(fit.x, want.x, rtol=1e-6)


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
        ("wr must be a number or", (np.array, [1.0]), {"wr": [1.0, 2.0]}),
        ("wr must be non-negative", (np.array, [1.0]), {"wr": -1.0}),
        ("wr must be non-negative", (np.array, [1.0]), {"wr": np.nan}),
    ):
        with pytest.raises(ValueError, match=match):
            solve_nls(*args, **options)
    sizes = iter([2, 3])
    with pytest.raises(ValueError, match=r"residual must return shape \(2,\)"):
        solve_nls(lambda _: np.ones(next(sizes)), [1.0], lambda _: np.ones((2, 1)))
