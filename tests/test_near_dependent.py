"""Tight rows that are nearly dependent (ROADMAP §8, ``experiments/near_dependent``).

A tight row ``r = c₁A_i + c₂A_k + β·e_v + δ·noise`` (two active rows, one active variable)
with ``δ = 1e-7`` is independent, but its pivot as a difference is below ``eps`` times its size. The
factor keeps no orthogonal basis of its rows; it repeats a projection until only rounding is left,
which tells such a row from the others and keeps the direction on all of them
(docs/decisions/M14-projections-on-demand.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from nppro import Options, Problem, Solver, Status
from nppro.core import certificate, engine, face, rules
from nppro.core.workspace import FIXED, UPPER, Workspace
from nppro.testing import random_psd_qp

NONE = np.zeros((0, 0))  # the metric of an LP


def near_dependent_qp(seed: int, delta: float) -> tuple[Problem, float]:
    """The family of ``experiments/near_dependent/family.py``, sizes drawn from ``seed``."""
    sizes = np.random.default_rng(seed)
    n = int(sizes.integers(15, 40))
    m = int(sizes.integers(10, 40))
    rank = int(sizes.integers(0, max(1, n // 5)))
    rows = int(sizes.integers(1, 6))
    rng = np.random.default_rng(seed + 10_000)
    problem, planted = random_psd_qp(
        n, m, rank=rank, seed=seed, active_fraction=0.6, degenerate_fraction=0.3
    )
    A = np.array(problem.A, dtype=float)
    lbA = np.array(problem.lbA, dtype=float)
    ubA = np.array(problem.ubA, dtype=float)
    lb = np.asarray(problem.lb, dtype=float)
    ub = np.asarray(problem.ub, dtype=float)
    x = np.asarray(planted.x, dtype=float)
    y = A @ x
    tight = [j for j in range(m) if abs(y[j] - lbA[j]) < 1e-12 or abs(y[j] - ubA[j]) < 1e-12]
    at_bound = [i for i in range(n) if abs(x[i] - lb[i]) < 1e-12 or abs(x[i] - ub[i]) < 1e-12]
    loose = [j for j in range(m) if j not in tight]
    rng.shuffle(loose)
    for j in loose[:rows]:
        i, k = rng.choice(tight, size=2, replace=False)
        v = int(rng.choice(at_bound))
        a = rng.uniform(0.5, 1.5) * A[i] - rng.uniform(0.5, 1.5) * A[k]
        a[v] += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5)
        a += delta * np.linalg.norm(a) * rng.standard_normal(n) / np.sqrt(n)
        A[j] = a
        value = float(a @ x)
        if rng.random() < 0.5:
            lbA[j], ubA[j] = value, value + rng.uniform(0.1, 1.0)
        else:
            lbA[j], ubA[j] = value - rng.uniform(0.1, 1.0), value
    out = Problem(problem.H, problem.f, A=A, lbA=lbA, ubA=ubA, lb=lb, ub=ub)
    return out, float(planted.objective)


# Seeds that ended NUMERICAL_ERROR while the factor could not hold such a row: it moved with the
# direction, was proven independent and rejected again at every iteration.
@pytest.mark.parametrize("seed", [23, 49])
def test_a_row_the_factor_cannot_hold_does_not_stall_the_run(seed: int) -> None:
    problem, optimum = near_dependent_qp(seed, 1e-7)
    # the mechanism is the engine's: without the prediction, which leads around the row or not
    options = Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0, predict=False)
    r = Solver(problem, options).solve()
    assert r.status is Status.OPTIMAL, r.message
    assert r.objective == pytest.approx(optimum, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("predict", [True, False])
def test_phase_1_accepts_a_violation_that_nothing_proves_necessary(predict: bool) -> None:
    """At ``δ = 1e-8`` Phase I stops at ``κ`` of about 1e-8: 53 of 300 seeds failed without it.

    With a factor that holds both rows, one of the twelve may end ``SUBOPTIMAL``: the rows meet
    their bounds to 1e-9, their multipliers are 1e6, and the gap is the product.
    """
    options = Options(tol_primal=1e-6, tol_dual=1e-6, tol_rel=0.0, predict=predict)
    solved = 0
    for seed in (8, 9, 12, 15, 18, 21, 52, 62, 63, 68, 75, 84):
        problem, optimum = near_dependent_qp(seed, 1e-8)
        r = Solver(problem, options).solve()
        assert r.status in (Status.OPTIMAL, Status.SUBOPTIMAL), (seed, r.message)
        assert r.primal_residual <= 1e-6
        assert r.objective == pytest.approx(optimum, rel=1e-3, abs=1e-3)
        if r.status is Status.OPTIMAL:
            assert r.objective == pytest.approx(optimum, rel=1e-6, abs=1e-6)
            solved += 1
    assert solved >= 11


def _lp_with_copied_rows(seed: int, delta: float, margin: float = 0.0) -> Problem:
    """An LP in a box, some rows of which are scaled copies of others up to ``delta``.

    With a ``margin`` one more row contradicts a combination of the others by it.
    """
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 60)), int(rng.integers(8, 80))
    A = rng.normal(size=(m, n))
    x = rng.uniform(size=n)
    C = rng.normal(size=(n, n))
    of = rng.integers(0, m, m // 4)
    copies = A[of] * rng.uniform(0.5, 2.0, (of.size, 1)) + delta * rng.normal(size=(of.size, n))
    equal = rng.random(m) < 0.15
    slack = np.where(equal | (rng.random(m) < 0.5), 0.0, rng.random(m))
    ubA = np.r_[A @ x + slack, copies @ x]
    lbA = np.r_[np.where(equal, A @ x, -np.inf), np.full(of.size, -np.inf)]
    A = np.vstack([A, copies])
    if margin > 0.0:
        y = rng.random(ubA.size) * (rng.random(ubA.size) < 0.4)
        A, lbA, ubA = np.vstack([A, y @ A]), np.r_[lbA, y @ ubA + margin], np.r_[ubA, np.inf]
    f = 0.5 * rng.normal(size=n) - C.T @ (C @ x)
    return Problem(None, f, A, 0.0, x + rng.integers(0, 3, n), lbA, ubA)


@pytest.mark.parametrize("predict", [True, False])
def test_the_multipliers_of_nearly_dependent_rows_are_refined(predict: bool) -> None:
    """The factor squares their conditioning: ``λ`` lost the digits that ``x`` kept."""
    for seed in range(60):
        r = Solver(_lp_with_copied_rows(seed, 1e-5), Options(predict=predict)).solve()
        assert r.status is Status.OPTIMAL, (seed, r.message)


def _lp_with_noisy_copies(seed: int) -> Problem:
    """An LP in a box around a feasible point, half of its rows ``±`` the others and noise."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(5, 30)), int(rng.integers(5, 40))
    A, x = rng.normal(size=(m, n)), rng.normal(size=n)
    noise = 10.0 ** rng.uniform(-10, -5, m)
    for j in range(m // 2, m):
        A[j] = A[j - m // 2] * rng.choice([1.0, -1.0]) + noise[j] * rng.normal(size=n)
    lower, upper = rng.random(m), rng.random(m) * (rng.random(m) < 0.7)
    lb, ub = x - rng.random(n), x + rng.random(n)
    return Problem(None, rng.normal(size=n), A, lb, ub, A @ x - lower, A @ x + upper)


@pytest.mark.parametrize("predict", [True, False])
def test_the_last_correction_stays_in_the_feasible_set(predict: bool) -> None:
    """Putting the active rows back onto their bounds moved ``x`` across others, by up to 0.6."""
    for seed in (76, 428, 488, 542, 553, 675, 973, 975, 1088, 1164, 1180, 1190, 1247, 1305):
        r = Solver(_lp_with_noisy_copies(seed), Options(predict=predict)).solve()
        assert r.primal_residual < 1e-6, (seed, r.message)


def test_a_small_contradiction_is_still_infeasible() -> None:
    for seed in range(40):
        r = Solver(_lp_with_copied_rows(seed, 1e-8, margin=1e-6)).solve()
        assert r.status is Status.INFEASIBLE, (seed, r.message)


def semidefinite_qp_with_near_copies(seed: int) -> Problem:
    """A feasible QP with ``H`` of a third of the rank, and copies of a third of its rows."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 40))
    m = int(rng.integers(10, n))
    k = max(1, m // 3)
    a = rng.normal(size=(m, n)) * (rng.random((m, n)) < 0.3)
    a = np.vstack([a, a[:k] + 1e-6 * rng.normal(size=(k, n))])
    x = rng.normal(size=n)
    y = a @ x
    g = rng.normal(size=(n // 3, n))
    slack = rng.random(m + k) * (rng.random(m + k) < 0.5)
    return Problem(g.T @ g, rng.normal(size=n), a, x - 3.0, x + 3.0, y - slack, y + slack)


@pytest.mark.parametrize("tol", [1e-9, 1e-6])
def test_repeated_projections_hold_the_rows(tol: float) -> None:
    """With two projections 41 to 43 % of the family is solved (400 seeds)."""
    options = Options(tol_primal=tol, tol_dual=tol)
    solved = 0
    for seed in range(40):
        problem = semidefinite_qp_with_near_copies(seed)
        r = Solver(problem, options).solve()
        solved += r.status is Status.OPTIMAL
        if r.status is Status.OPTIMAL:
            y = np.asarray(problem.A) @ r.x
            scale = np.maximum(1.0, np.abs(y)) * tol * 1.01
            assert np.all(y >= problem.lbA - scale) and np.all(y <= problem.ubA + scale)
    assert solved >= 30  # 35 and 39; chaotic: any change moves 40 seeds by up to 6, 2 000 by 1 %


def _two_rows_and_one_between(slope: float) -> Workspace:
    """Two active rows, 1e-6 apart, meet at the origin; ``x = (0, -1e-3)`` misses one by 1e-9.

    A third row is in the way. The objective changes by ``slope`` along the second variable.
    """
    w = Workspace.allocate(2, 3)
    w.A_dense[:] = [[1.0, 0.0, 0.0], [1.0, 1e-6, 0.0], [0.0, 1.0, 0.0]]
    w.lo[:], w.hi[:] = -np.inf, np.inf
    w.ubA[:] = [0.0, 0.0, -5e-4]
    w.x[:] = [0.0, -1e-3, 0.0]
    w.g[:] = [-1.0, slope, 0.0]
    w.ws[2] = FIXED
    w.ws[3:5] = UPPER
    rules.row_activity(w)
    assert face.reset(NONE, w.A, w, 0.0) == face.OK
    return w


def test_a_correction_that_leaves_the_feasible_set_is_not_taken() -> None:
    w = _two_rows_and_one_between(-1.0)
    x = w.x.copy()
    assert engine.correct(NONE, w, 0.0, 1e-9) == engine.OUTSIDE
    np.testing.assert_array_equal(w.x, x)
    assert engine.correct(NONE, w, 0.0, np.inf) == engine.MOVED  # from an infeasible point
    np.testing.assert_allclose(w.x, 0.0, atol=1e-15)
    assert engine.correct(NONE, w, 0.0, 1e-9) == engine.UNMOVED


@pytest.mark.parametrize("slope", [-1.0, 1.0])
def test_a_correction_that_lowers_the_objective_is_a_step(slope: float) -> None:
    w = _two_rows_and_one_between(slope)
    how = engine.restore(NONE, w, 0.0, 1e-9)
    np.testing.assert_allclose(w.x, [0.0, -5e-4, 0.0], atol=1e-15)  # as far as the third row
    assert how == (engine.BLOCKED if slope < 0.0 else engine.MOVED)
    assert (w.ws[5] == UPPER) == (slope < 0.0)


def _semidefinite_with_near_copies(seed: int) -> Problem:
    """A semidefinite QP, some of whose rows are copies of others up to 1e-9 to 1e-3."""
    r = np.random.default_rng(seed)
    n = int(r.integers(20, 90))
    m = int(r.integers(10, n))
    A = r.normal(size=(m, n)) * (r.random((m, n)) < 0.3)
    k = int(r.integers(1, max(2, m // 3)))
    rows = r.integers(0, m, k)
    noise = 10.0 ** r.uniform(-9, -3) * r.normal(size=(k, n)) * (r.random((k, n)) < 0.3)
    A = np.vstack([A, A[rows] + noise])
    total = m + k
    x = r.normal(size=n)
    y = A @ x
    width = r.uniform(0, 1, total) * (r.random(total) < 0.5)
    q = int(r.integers(1, n // 2))
    G = r.normal(size=(q, n)) * (r.random((q, n)) < 0.5)
    H = G.T @ G / q * 10.0 ** r.uniform(-2, 2)
    f = r.normal(size=n)
    ubA = y + r.uniform(0, 1, total) * (width > 0)
    return Problem(H, f, A=A, lb=x - 3, ub=x + 3, lbA=y - width, ubA=ubA)


@pytest.mark.parametrize(
    ("seed", "tol", "predict"),
    [(107, 1e-6, True), (440, 1e-9, False), (14, 1e-9, True), (838, 1e-6, False)],
)
def test_no_result_leaves_its_rows(seed: int, tol: float, predict: bool) -> None:
    """Each of these ended 2e-3 to 0.2 outside a row while a factor that lost it was still used."""
    problem = _semidefinite_with_near_copies(seed)
    options = Options(tol_primal=tol, tol_dual=tol, predict=predict)
    result = Solver(problem, options).solve()
    assert result.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
    y = np.asarray(problem.A) @ result.x
    missed = np.maximum(np.asarray(problem.lbA) - y, y - np.asarray(problem.ubA))
    assert missed.max() <= 1e-6


@pytest.mark.parametrize("seed", [3, 11, 583, 858, 1289, 1455])
@pytest.mark.parametrize("tol", [1e-9, 1e-6])
def test_rounding_of_the_gradient_is_no_misfit(seed: int, tol: float) -> None:
    """A direction of length 1e-9 on rows 1e-7 apart: no projection takes away less than rounding.

    The factor fitted its rows. It was called broken, and so was every one built from the data.
    How large the rounding is depends on the processor, so the data are also perturbed by it.
    """
    r = np.random.default_rng(7000 + seed)
    n = int(r.integers(4, 40))
    k = max(2, n // 2)
    A = r.standard_normal((k, n))
    distance = 10 ** r.uniform(-10, -5)
    copies = A[r.integers(0, k, k // 2 + 1)] + distance * r.standard_normal((k // 2 + 1, n))
    A = np.vstack([A, copies])
    x = r.standard_normal(n)
    equal = r.random(A.shape[0]) < 0.3
    below, above = r.random((2, A.shape[0])) * ~equal
    G = r.standard_normal((n, n))
    f = r.standard_normal(n)
    for _ in range(10):
        y = A @ x
        for H in (G.T @ G, None):
            problem = Problem(H, f, A=A, lb=x - 1, ub=x + 1, lbA=y - below, ubA=y + above)
            for predict in (True, False):
                options = Options(tol_primal=tol, tol_dual=tol, predict=predict)
                result = Solver(problem, options).solve()
                assert result.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
                assert result.primal_residual <= 1e-6
        A = A * (1 + np.finfo(np.float64).eps * r.integers(-1, 2, A.shape))


@pytest.mark.parametrize("seed", [220, 1105])
def test_a_residual_does_not_make_up_a_proof_of_infeasibility(seed: int) -> None:
    """These are feasible; a certificate with a residual of 1e-9 said they are not."""
    problem = _semidefinite_with_near_copies(seed)
    result = Solver(problem, Options(tol_primal=1e-6, tol_dual=1e-6, predict=False)).solve()
    assert result.status is not Status.INFEASIBLE  # how well it is solved depends on the processor


@pytest.mark.parametrize(("entry", "proof"), [(1e-9, False), (0.0, True)])
def test_what_a_certificate_leaves_counts_with_the_bounds(entry: float, proof: bool) -> None:
    """``x₁ + entry·x₂ ≤ −5 − 5e-8`` with ``x₁ ≥ −5``: ``x₂ = −100`` satisfies it if it can."""
    w = Workspace.allocate(2, 1)
    w.A_dense[:] = [[1.0, entry, 0.0]]
    w.lo[:], w.hi[:] = [-5.0, -100.0, 0.0, -np.inf], [5.0, 100.0, 0.0, -5.0 - 5e-8]
    w.cert[:] = [-1.0, 0.0, 0.0, 1.0]
    assert certificate.farkas_ok(w, 1e-9) == proof
