"""``Solver.derivative`` and ``Solver.gradient`` against finite differences of whole solves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inside import engine_run
from nppro import Options, Problem, Solver, Status, presolve
from nppro.convex._reference import ReferenceSolver
from nppro.core import face
from nppro.core.soft import PUSHED
from nppro.testing import sparse_copy

VECTORS = ("f", "lb", "ub", "lbA", "ubA")


def _data(seed: int, n: int = 12, m: int = 9, semidefinite: bool = False) -> dict[str, Any]:
    """QP with bounds, inequality rows and an equality, some of each active."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, n))
    h = q @ q.T / n + 0.5 * np.eye(n)
    if semidefinite:  # flat along two variables: rows must fix them
        h[:2], h[:, :2] = 0.0, 0.0
    a = rng.normal(size=(m, n))
    x = rng.normal(size=n)
    y = a @ x
    lo, hi = y - rng.uniform(0.1, 1.0, m), y + rng.uniform(0.1, 1.0, m)
    lo[0] = hi[0] = y[0]
    return {
        "H": h, "f": 3.0 * rng.normal(size=n), "A": a, "lb": x - rng.uniform(0.2, 1.0, n),
        "ub": x + rng.uniform(0.2, 1.0, n), "lbA": lo, "ubA": hi,
    }  # fmt: skip


def _solve(data: dict[str, Any], **kw: Any) -> Solver:
    solver = Solver(Problem(**data), Options(tol_dual=1e-11, tol_rel=1e-13, **kw))
    assert solver.solve().status in (Status.OPTIMAL, Status.SUBOPTIMAL)
    return solver


def _x(data: dict[str, Any]) -> dict[str, np.ndarray]:
    r = _solve(data).solve()
    return {"x": r.x, "lam_x": r.lam_x, "lam_A": r.lam_A}


def _direction(data: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(1000 + seed)
    change = {k: rng.normal(size=np.shape(v)) for k, v in data.items()}
    if "H" in change:
        change["H"] = change["H"] + change["H"].T
        if not np.any(data["H"][0]):  # keep a semidefinite H so
            change["H"][:2], change["H"][:, :2] = 0.0, 0.0
    if "lbA" in change:
        change["ubA"][0] = change["lbA"][0]  # an equality stays one
    return change


def _moved(data: dict[str, Any], change: dict[str, Any], t: float) -> dict[str, Any]:
    return {k: v + t * change[k] for k, v in data.items()}


@pytest.mark.parametrize("semidefinite", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_derivative_matches_finite_differences(seed: int, semidefinite: bool) -> None:
    data = _data(seed, semidefinite=semidefinite)
    change = _direction(data, seed)
    solver = _solve(data)
    got = solver.derivative(**change)
    t = 1e-6
    plus, minus = (_x(_moved(data, change, s * t)) for s in (1.0, -1.0))
    for name, atol in (("x", 1e-6), ("lam_x", 1e-5), ("lam_A", 1e-5)):
        want = (plus[name] - minus[name]) / (2 * t)
        scale = 1.0 + np.abs(want).max()
        np.testing.assert_allclose(getattr(got, name), want, atol=atol * scale, err_msg=name)


@pytest.mark.parametrize("kind", ["dense", "sparse", "unscaled", "no prediction"])
@pytest.mark.parametrize("seed", range(6))
def test_gradient_is_the_transpose_of_the_derivative(seed: int, kind: str) -> None:
    data, v = _data(seed), np.random.default_rng(seed).normal(size=12)
    problem = Problem(**data)
    options = {"unscaled": Options(scaling=False), "no prediction": Options(predict=False)}
    solver = Solver(sparse_copy(problem) if kind == "sparse" else problem, options.get(kind))
    solver.solve()
    g = solver.gradient(v)
    for name in (*VECTORS, "H", "A"):
        change = _direction(data, seed)
        dx = solver.derivative(**{name: change[name]}).x
        assert np.sum(getattr(g, name) * change[name]) == pytest.approx(v @ dx, abs=1e-8), name


@pytest.mark.parametrize("mc", [30, 5])
@pytest.mark.parametrize("seed", range(5))
def test_least_squares(seed: int, mc: int) -> None:
    """Data ``C`` and ``d`` of a tall fit, and of a wide one that the constraints make unique."""
    rng = np.random.default_rng(seed)
    n = 8
    data: dict[str, Any] = {
        "H": None,
        "f": np.zeros(n),
        "C": rng.normal(size=(mc, n)),
        "d": rng.normal(size=mc),
    }
    if mc < n:
        data["A"], data["lbA"] = rng.normal(size=(4, n)), rng.normal(size=4)
        data["ubA"] = data["lbA"]
    else:
        data["ub"] = 0.05
    v = rng.normal(size=n)
    solver = Solver(Problem(**data))
    assert solver.solve().status is Status.OPTIMAL
    g = solver.gradient(v)
    t = 1e-6
    for name in ("C", "d"):
        change = rng.normal(size=data[name].shape)
        ends = [
            v @ Solver(Problem(**{**data, name: data[name] + s * t * change})).solve().x
            for s in (1.0, -1.0)
        ]
        want = (ends[0] - ends[1]) / (2 * t)
        assert np.sum(getattr(g, name) * change) == pytest.approx(want, rel=1e-4, abs=1e-5)
    change = rng.normal(size=mc)
    assert g.d is not None
    assert g.d @ change == pytest.approx(v @ solver.derivative(d=change).x, abs=1e-9)


def _soft_data(seed: int, constrained: bool, robust: bool = False) -> dict[str, Any]:
    """Soft fit whose rows have two bounds, one, or equal ones; ``robust``: with limited forces."""
    rng = np.random.default_rng(seed)
    n, mc = 6, 30
    C, mid = rng.normal(size=(mc, n)), 2.0 * rng.normal(size=mc)
    kind = np.arange(mc) % 4
    lo = np.where(kind == 1, -np.inf, mid - 0.4 * (kind != 3))
    hi = np.where(kind == 2, np.inf, mid + 0.4 * (kind != 3))
    data: dict[str, Any] = {"H": None, "f": rng.normal(size=n), "C": C, "lbC": lo, "ubC": hi}
    if robust:  # (with infinite ones the changes would be, too)
        data["wC"] = np.where(kind == 0, 20.0, 0.5 + rng.random(mc))
    if constrained:
        A = rng.normal(size=(3, n))
        data |= {"A": A, "lb": np.full(n, -0.3), "ub": np.full(n, 0.4)}
        data |= {"lbA": np.array([0.1, -5.0, -0.2]), "ubA": np.array([0.1, 0.1, 5.0])}
    return data


def _soft_direction(data: dict[str, Any], seed: int) -> dict[str, Any]:
    change = _direction({k: v for k, v in data.items() if k != "H"}, seed)
    equal = data["lbC"] == data["ubC"]
    change["ubC"][equal] = change["lbC"][equal]
    return change


@pytest.mark.parametrize("robust", [False, True])
@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_soft_fits_match_finite_differences(seed: int, constrained: bool, robust: bool) -> None:
    data = _soft_data(seed, constrained, robust)
    change = _soft_direction(data, seed)
    solver, v = _solve(data), np.random.default_rng(seed).normal(size=6)
    inside = ReferenceSolver(Problem(**data))
    inside.solve()
    fitted = inside._soft
    assert fitted is not None
    assert 0 < np.count_nonzero(fitted.active) < 30
    assert robust == np.any(fitted.active == PUSHED)
    t = 1e-6
    # forward: all data but C at once, with the multipliers
    moving = {k: d for k, d in change.items() if k != "C"}
    got = solver.derivative(**moving)
    ends = [_x({**data, **_moved({k: data[k] for k in moving}, moving, s * t)})
            for s in (1.0, -1.0)]  # fmt: skip
    for name, atol in (("x", 1e-6), ("lam_x", 1e-5), ("lam_A", 1e-5)):
        want = (ends[0][name] - ends[1][name]) / (2 * t)
        scale = 1.0 + np.abs(want).max(initial=0.0)
        np.testing.assert_allclose(getattr(got, name), want, atol=atol * scale, err_msg=name)
    # reverse: every datum, the matrix C included, against forward or against differences
    g = solver.gradient(v)
    assert g.d is None
    for name, step in change.items():
        if name == "C":
            xs = [_x({**data, "C": data["C"] + s * t * step})["x"] for s in (1.0, -1.0)]
            want = v @ (xs[0] - xs[1]) / (2 * t)
            assert np.sum(g.C * step) == pytest.approx(want, rel=1e-4, abs=1e-5)
        else:
            want = v @ solver.derivative(**{name: step}).x
            assert np.sum(getattr(g, name) * step) == pytest.approx(want, abs=1e-8), name


def test_a_soft_fit_with_equal_bounds_is_the_ordinary_fit() -> None:
    rng = np.random.default_rng(0)
    C, d, v = rng.normal(size=(20, 4)), rng.normal(size=20), rng.normal(size=4)
    data: dict[str, Any] = {"H": None, "f": np.zeros(4), "C": C, "ub": 0.05}
    soft, fit = _solve({**data, "lbC": d, "ubC": d}), _solve({**data, "d": d})
    a, b = soft.gradient(v), fit.gradient(v)
    assert a.lbC is not None and a.ubC is not None and b.d is not None
    np.testing.assert_allclose(a.lbC + a.ubC, b.d, atol=1e-9)
    assert not np.any(a.lbC * a.ubC)  # a row below its target follows the lower bound alone
    np.testing.assert_allclose(a.C, b.C, atol=1e-9)
    step = rng.normal(size=20)
    np.testing.assert_allclose(
        soft.derivative(lbC=step, ubC=step).x, fit.derivative(d=step).x, atol=1e-9
    )
    exact = Solver(Problem(None, [0.0], C=[[1.0]], lbC=2.0, ubC=2.0))  # met: half of each
    exact.solve()
    a = exact.gradient([1.0])
    assert a.lbC is not None and a.ubC is not None
    np.testing.assert_allclose([a.lbC[0], a.ubC[0]], 0.5)


@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_an_ill_conditioned_soft_fit_whose_factor_was_dropped(scale: float) -> None:
    """The factor is built again with the weight of this fit, not with that of the setup."""
    rng = np.random.default_rng(1)
    u, _, vt = np.linalg.svd(rng.normal(size=(40, 5)), full_matrices=False)
    C = scale * (u * np.geomspace(1.0, 1e-5, 5)) @ vt
    y = 10.0 * rng.normal(size=40)
    solver = ReferenceSolver(Problem(None, np.zeros(5), C=C, lbC=y - 0.1, ubC=y + 0.1))
    assert solver.solve().status is Status.OPTIMAL
    fitted = solver._soft
    assert fitted is not None
    on = fitted.active != 0
    step = rng.normal(size=40)
    face.invalidate(engine_run(solver).w)
    got = solver.derivative(lbC=step, ubC=step).x
    np.testing.assert_allclose(got, np.linalg.lstsq(C[on], step[on])[0], rtol=1e-5)


def test_what_the_data_determine_has_a_gradient() -> None:
    """Two rows and three unknowns: ``x`` is not unique, ``C x`` is."""
    C = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
    solver = Solver(Problem(None, np.zeros(3), C=C, lbC=[1.0, 2.0], ubC=[1.0, 2.0]))
    assert solver.solve().status is Status.OPTIMAL
    g = solver.gradient(C[0])  # L = C[0]·x, which is lbC[0]
    assert g.lbC is not None and g.ubC is not None
    np.testing.assert_allclose(g.lbC + g.ubC, [1.0, 0.0], atol=1e-9)
    with pytest.raises(ValueError, match="not unique"):
        solver.gradient([1.0, 0.0, 0.0])


def test_a_vertex_of_an_lp_moves_with_its_bounds() -> None:
    solver = Solver(Problem(None, [-1.0, -1.0], [[1.0, 2.0]], lb=0.0, ub=[1.0, 5.0], ubA=5.0))
    np.testing.assert_allclose(solver.solve().x, [1.0, 2.0])
    np.testing.assert_allclose(solver.derivative(ubA=1.0, ub=[1.0, 0.0]).x, [1.0, 0.0], atol=1e-12)
    g = solver.gradient([0.0, 1.0])
    np.testing.assert_allclose(g.f, 0.0, atol=1e-12)
    np.testing.assert_allclose(g.ubA, 0.5)


def test_no_derivative_raises() -> None:
    v = [1.0, 1.0]
    fresh = Solver(Problem(np.eye(2), [0.0, 0.0]))
    with pytest.raises(ValueError, match="solve the problem first"):
        fresh.gradient(v)
    fresh.solve()
    fresh.gradient(v)
    fresh.update(f=[1.0, 1.0])
    with pytest.raises(ValueError, match="solve the problem first"):
        fresh.gradient(v)
    flat = Solver(Problem(np.diag([1.0, 0.0]), [0.0, 0.0]))  # x[1] is free
    flat.solve()
    with pytest.raises(ValueError, match="not unique"):
        flat.gradient(v)
    flat.solve()
    with pytest.raises(ValueError, match="shape"):
        flat.gradient([1.0])
    reduced = Solver(presolve(Problem(np.eye(2), [0.0, 0.0], [[1.0, 1.0]], ubA=1.0)))
    reduced.solve()
    with pytest.raises(ValueError, match="presolved"):
        reduced.gradient(v)
    soft = Solver(Problem(None, [0.0, 0.0], C=np.eye(2), lbC=1.0))
    soft.solve()
    for bad in ({"H": np.eye(2)}, {"d": v}):
        with pytest.raises(ValueError, match="data of a least-squares"):
            soft.derivative(**bad)
    with pytest.raises(ValueError, match="soft least squares"):
        _solve(_data(0)).derivative(lbC=1.0)
    with pytest.raises(AttributeError, match="least-squares"):
        _ = _solve(_data(0)).gradient(np.ones(12)).C


def test_the_solver_goes_on_after_a_derivative() -> None:
    data = _data(3)
    a, b = _solve(data), _solve(data)
    a.gradient(np.ones(12))
    f = data["f"] * 1.1
    np.testing.assert_array_equal(a.update(f=f).solve().x, b.update(f=f).solve().x)


def test_float32() -> None:
    data = _data(1)
    single = Solver(Problem(**data, dtype=np.float32))
    single.solve()
    double = _solve(data)
    v = np.ones(12)
    np.testing.assert_allclose(single.gradient(v).f, double.gradient(v).f, atol=1e-3)
