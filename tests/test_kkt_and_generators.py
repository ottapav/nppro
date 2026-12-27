"""The KKT oracle must accept planted optima and reject perturbed points."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nppro import kkt_residuals
from nppro.testing import PlantedSolution, random_lp, random_qp

TOL = 1e-10


def _check(problem, sol: PlantedSolution) -> None:  # type: ignore[no-untyped-def]
    res = kkt_residuals(problem, sol.x, sol.lam_x, sol.lam_A)
    assert res.is_optimal(TOL), res


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(1, 12),
    m=st.integers(0, 12),
    seed=st.integers(0, 2**32 - 1),
    degenerate=st.sampled_from([0.0, 0.5]),
    equality=st.sampled_from([0.0, 0.3]),
    inf_frac=st.sampled_from([0.0, 0.5, 1.0]),
)
def test_planted_qp_satisfies_kkt(
    n: int, m: int, seed: int, degenerate: float, equality: float, inf_frac: float
) -> None:
    problem, sol = random_qp(
        n,
        m,
        seed=seed,
        degenerate_fraction=degenerate,
        equality_fraction=equality,
        infinite_fraction=inf_frac,
    )
    _check(problem, sol)


@settings(max_examples=60, deadline=None)
@given(n=st.integers(1, 12), m=st.integers(0, 12), seed=st.integers(0, 2**32 - 1))
def test_planted_lp_satisfies_kkt(n: int, m: int, seed: int) -> None:
    problem, sol = random_lp(n, m, seed=seed)
    assert problem.is_lp
    _check(problem, sol)


def test_planted_solution_is_feasible_and_unique_minimum_in_qp() -> None:
    problem, sol = random_qp(6, 4, seed=3)
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = sol.x + 1e-3 * rng.standard_normal(6)
        # any feasible perturbation must not decrease the objective
        if kkt_residuals(problem, x, np.zeros(6), np.zeros(4)).primal == 0.0:
            assert problem.objective(x) >= sol.objective - 1e-12


def test_perturbed_point_is_rejected() -> None:
    problem, sol = random_qp(5, 3, seed=7, active_fraction=0.5)
    res = kkt_residuals(problem, sol.x + 0.05, sol.lam_x, sol.lam_A)
    assert not res.is_optimal(1e-6)


def test_wrong_multiplier_sign_is_detected() -> None:
    problem, sol = random_qp(4, 2, seed=11, active_fraction=0.6, degenerate_fraction=0.0)
    bad = -sol.lam_x
    res = kkt_residuals(problem, sol.x, bad, sol.lam_A)
    assert res.max > 1e-6


def test_multiplier_on_infinite_bound_is_detected() -> None:
    from nppro import Problem

    p = Problem(None, [1.0])  # no bounds at all
    res = kkt_residuals(p, [0.0], [0.5])
    assert res.dual_sign == pytest.approx(0.5)


def test_float32_problem_checked_in_float64() -> None:
    problem, sol = random_qp(5, 3, seed=5, dtype=np.float32)
    res = kkt_residuals(problem, sol.x, sol.lam_x, sol.lam_A)
    assert res.max < 1e-4


def test_wrong_shape_raises() -> None:
    problem, _ = random_qp(3, 1, seed=1)
    with pytest.raises(ValueError, match="x must have shape"):
        kkt_residuals(problem, [0.0, 0.0], [0.0, 0.0, 0.0], [0.0])


def test_a_point_with_nan_is_no_optimum() -> None:
    problem, _ = random_qp(3, 1, seed=1)
    with pytest.raises(ValueError, match="x must not contain NaN"):
        kkt_residuals(problem, [np.nan, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0])


def test_generator_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError, match="n >= 1"):
        random_qp(0, 1)
    with pytest.raises(ValueError, match="m >= 0"):
        random_lp(2, -1)


@pytest.mark.parametrize("coupling", ["random", "mmatrix", "mixed"])
def test_degenerate_rows_and_couplings_keep_the_planted_solution(coupling: str) -> None:
    problem, sol = random_qp(
        15, 12, seed=4, cond=1e3, coupling=coupling, dependent_rows=3, near_rows=3
    )
    assert isinstance(problem.H, np.ndarray)
    assert np.linalg.eigvalsh(problem.H)[0] > 0
    assert np.linalg.cond(problem.H) == pytest.approx(1e3, rel=1e-6)
    assert kkt_residuals(problem, sol.x, sol.lam_x, sol.lam_A).max < 1e-10
    slack = np.minimum(problem.A @ sol.x - problem.lbA, problem.ubA - problem.A @ sol.x)
    assert np.sum(np.abs(slack) < 1e-12) > np.sum(sol.lam_A != 0)  # dependent rows are active
    assert np.sum((slack > 0) & (slack <= 1e-5)) >= 1  # near rows


def test_default_draws_are_unchanged_by_the_degeneracy_knobs() -> None:
    a, _ = random_qp(10, 8, seed=7)
    b, _ = random_qp(10, 8, seed=7, dependent_rows=0, near_rows=0)
    np.testing.assert_array_equal(a.f, b.f)
    np.testing.assert_array_equal(a.A, b.A)


def test_unknown_coupling_raises() -> None:
    with pytest.raises(ValueError, match="coupling"):
        random_qp(5, 2, coupling="diagonal")
