"""The solve of the C++ port, from the feasible start to the multipliers, against the reference.

Whole solves of random problems, in every storage of ``H`` and ``A`` and in both precisions, also
stopped after a few iterations. Every buffer of the workspace, scratch included, must have the same
bits, so a difference shows at the first iteration that makes one. How to run it: ``cpp_core.py``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cpp_core import EACH, Draw, _copies, call, check, library, metrics, require_build
from nppro import Options, Problem
from nppro.convex._reference import ReferenceSolver as Solver
from nppro.convex.problem import sparse_copy
from nppro.core import driver, penalty, prox, refinement, rules, soft, start, workspace, wset
from nppro.core.arrays import DType
from nppro.core.prox import Policy, Weights
from nppro.core.workspace import FIXED, FREE
from nppro.testing import (
    random_infeasible,
    random_lp,
    random_psd_qp,
    random_qp,
    random_unbounded_lp,
    random_unbounded_psd_qp,
)

require_build()

SEEDS = (0, 1, 2, 165)  # with the last one a proximal weight falls too far and rises again
BOTH = pytest.mark.parametrize("dtype", [np.float32, np.float64])
RARE = ("PHASE1_ITER", "EV_DEGENERATE", "EV_VIRTUAL_STEPS", "EV_PREDICTION")


def _fit(rng: np.random.Generator, n: int, m: int, dtype: DType, *, rank: int) -> Problem:
    """Least squares with ``C`` of the given rank, and its last direction nearly lost."""
    U, V = rng.standard_normal((n + 5, rank)), rng.standard_normal((rank, n))
    U[:, -1] *= rng.choice([1.0, 1e-3, 1e-6])
    C, A = U @ V, rng.standard_normal((m, n))
    x = rng.standard_normal(n)
    lb, ub = np.where(rng.random((2, n)) < 0.5, np.inf, rng.random((2, n))) * [[-1.0], [1.0]] + x
    row = A @ x
    return Problem(None, rng.standard_normal(n) * rng.choice([0.0, 0.1]), A, lb, ub,
                   lbA=row - 0.3, ubA=row + rng.choice([0.0, 0.5], m), C=C,
                   d=C @ x + rng.standard_normal(n + 5), dtype=dtype)  # fmt: skip


def _problems(storage: str, dtype: DType, seed: int) -> Iterator[Problem]:
    """Problems of every kind and outcome."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(3, 30)), int(rng.integers(2, 25))
    if storage == "fit":
        for rank in (n, n, n - 1, n // 2, 1):
            yield _fit(rng, n, m, dtype, rank=rank)
        return
    kind: dict[str, Any] = {"seed": seed, "dtype": dtype}
    planted = [
        random_qp(n, m, **kind),
        random_qp(n, m, degenerate_fraction=0.5, equality_fraction=0.1, **kind),
        random_qp(n, m, cond=1e7, dependent_rows=2, **kind),
        random_psd_qp(n, m, rank=n // 2, **kind),
        random_psd_qp(n, m, rank=1, scale=1e-6, **kind),
        random_lp(n, m, **kind),
        random_lp(n, m, implicit_fraction=0.3, **kind),
        random_infeasible(n, m, **kind),
        random_infeasible(n, m, qp=True, **kind),
        random_unbounded_lp(n, m, **kind),
        random_unbounded_psd_qp(n, m, rank=n // 2, **kind),
    ]
    large = random_qp(80, 50, active_fraction=0.9, equality_fraction=0.5, **kind)
    for problem, _ in [*planted, large]:
        yield problem if storage == "dense" else sparse_copy(problem)
    if storage == "dense":
        yield _outside(rng, n, dtype)
        yield _integers(rng, n, m, dtype, qp=False)
        yield _integers(rng, n, m, dtype, qp=True)
        yield _near_copies(rng, n, m, dtype)
    else:
        yield _banded(rng, 80, 40, dtype)


def _outside(rng: np.random.Generator, n: int, dtype: DType) -> Problem:
    """A row that no point of the box satisfies."""
    a = rng.standard_normal(n)
    return Problem(None, a, a[None], -1.0, 1.0, lbA=abs(a).sum() + 1.0, dtype=dtype)


def _near_copies(rng: np.random.Generator, n: int, m: int, dtype: DType) -> Problem:
    """A semidefinite QP with some of its rows twice, 1e-6 apart (1e-3 in ``float32``)."""
    A = rng.standard_normal((m, n))
    k, apart = m // 2, 1e-3 if dtype == np.float32 else 1e-6
    A = np.vstack([A, A[:k] + apart * rng.standard_normal((k, n))])
    x, G = rng.standard_normal(n), rng.standard_normal((n // 3 + 1, n))
    slack = rng.random(m + k) * (rng.random(m + k) < 0.5)
    y = A @ x
    return Problem(G.T @ G, rng.standard_normal(n), A, x - 3.0, x + 3.0,
                   lbA=y - slack, ubA=y + slack, dtype=dtype)  # fmt: skip


def _integers(rng: np.random.Generator, n: int, m: int, dtype: DType, *, qp: bool) -> Problem:
    """Small integers: exact ties everywhere."""
    A = rng.integers(-1, 2, (m, n))
    H = np.eye(n) if qp else None
    return Problem(H, rng.integers(-3, 4, n), A, 0.0, 2.0, lbA=-1.0, ubA=1.0, dtype=dtype)


def _banded(rng: np.random.Generator, n: int, m: int, dtype: DType) -> Problem:
    """So few entries that the prediction takes the sparse factor."""
    H = np.diag(2.0 + rng.random(n)) + np.diag(rng.random(n - 1), 1)
    A = np.zeros((m, n))
    for j in range(m):
        A[j, 2 * j : 2 * j + 3] = rng.standard_normal(min(3, n - 2 * j))
    return sparse_copy(Problem((H + H.T) / 2, 5.0 * rng.standard_normal(n), A, -1.0, 1.0,
                               lbA=-0.3, ubA=0.2, dtype=dtype))  # fmt: skip


def _check_refined(lib: Any, problem: Problem, options: Options, seen: Counter[str]) -> None:
    """Compare the call that solves a problem completely, with its report and its outputs."""
    eng = Solver(problem, options)._eng
    w = eng.w

    def solve(
        dual: float = eng.wanted.dual, rel: float = eng.wanted.rel, limit: int = eng.max_iter,
        *, primal: float = eng.wanted.primal, **changes: Any,
    ) -> None:  # fmt: skip
        p = eng.run_params._replace(**changes)
        out = eng.raw if dual < 1.0 else eng.raw._replace(ws=eng.raw.ws[:0])  # it is not copied
        wanted = refinement.Tolerances(primal, dual, rel)
        args = (eng.H, eng.H0, w, eng.weights, p, limit, eng.scaling, out, wanted)
        report = check(lib, refinement, "minimize_refined", args)
        seen[f"code {report.code}"] += 1
        seen["certificate"] += report.has_cert

    eps = float(np.finfo(w.x.dtype).eps)
    solve()
    solve(10.0, 0.0)
    for tol in (1e2 * eps, eps, 1e-3 * eps):  # met after a refinement, or never
        solve(tol, tol)
        solve(primal=tol)
    solve(eps, 0.0, max_solves=20)  # the budget may end within a refinement
    refinement.minimize_refined(
        eng.H, eng.H0, w, eng.weights, eng.run_params, eng.max_iter, eng.scaling, eng.raw,
        eng.wanted,
    )  # fmt: skip
    for limit in range(1, 5):  # enough to confirm the solution, not to refine it: that is undone
        solve(1e-3 * eps, 0.0, limit)
    w.f[:-1] *= 1.1
    solve()  # warm
    eng.scaling = eng.scaling._replace(c=np.nan)
    solve()  # residuals without a digit


def _check_penalties(
    lib: Any, problem: Problem, options: Options, shares: tuple[float, float], seen: Counter[str]
) -> None:
    """Compare solves in which a share of the rows and of the variables has bounds at a price."""
    rng = np.random.default_rng(3)
    eng = Solver(problem, options)._eng
    w = eng.w
    n = w.x.size - 1
    price = np.full(w.ws.size, np.inf, dtype=w.x.dtype)
    cheap = rng.random(price.size) < np.r_[np.full(n, shares[1]), 0.0, np.full(w.y.size, shares[0])]
    price[cheap] = rng.choice([0.0, 0.03, 0.3, 1.0, 30.0], np.count_nonzero(cheap))
    P = penalty.Penalties.allocate(price, n + 1)

    def solve(limit: int = eng.max_iter, **changes: Any) -> tuple[Any, ...]:
        p = eng.run_params._replace(**changes)
        args = (eng.H, eng.H0, w, P, eng.weights, p, limit, eng.scaling, eng.raw, eng.wanted)
        report, shift = check(lib, penalty, "minimize", args)
        seen[f"code {report.code}"] += 1
        seen["crossed"] += shift != 0.0
        return args

    for limit in (0, 1, 2, 5):
        solve(limit)
    solve(max_solves=8)
    solve(tol_dual=0.0, tol_rel=0.0)
    penalty.minimize(*solve())
    w.f[:-1] += 0.3 * abs(w.f).max() * rng.standard_normal(n)
    solve()  # warm: the prediction runs only
    w.lbA[::2] += 0.5  # if a hard row is violated
    w.ubA[::2] += 0.5
    solve()


def _soft_fit(rng: np.random.Generator, dtype: DType) -> Problem:
    """Soft rows of every kind: targets, ranges, one-sided, with a limit; few, some or many."""
    n = int(rng.integers(1, 9))
    mc = int(rng.choice([rng.integers(1, n + 2), rng.integers(n, 40), rng.integers(300, 500)]))
    C = rng.standard_normal((mc, n))
    if rng.random() < 0.6:  # up to an ill-conditioned one, in no special direction
        Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
        C = C @ (Q * np.logspace(0, -rng.uniform(2, 11), n)) @ Q.T
    if n > 2 and rng.random() < 0.3:  # dependent columns
        C[:, 0] = C[:, 1] - 2.0 * C[:, 2]
    d = C @ rng.standard_normal(n) + 0.5 * rng.standard_t(1.5, mc)
    lo, hi = np.where(rng.random((2, mc)) < 0.2, np.inf, rng.random((2, mc))) * [[-1.0], [1.0]] + d
    exact = rng.random(mc) < rng.choice([0.0, 0.5, 1.0])
    lo[exact] = hi[exact] = d[exact]
    limits = [np.inf, 0.0, 0.1, 1.0]
    wC = rng.choice(limits, mc, p=rng.choice([[1, 0, 0, 0], [0.2, 0.1, 0.4, 0.3]]))
    if mc > 20:  # a row without any force that starts on its target, at x = 0
        lo[7] = hi[7] = wC[7] = 0.0
    f = rng.standard_normal(n) * rng.choice([0.0, 0.0, 0.3, 30.0])
    kind = rng.integers(3)
    if kind == 0:  # free
        return Problem(None, f, C=C, lbC=lo, ubC=hi, wC=wC, dtype=dtype)
    lb, ub = -rng.random(n), np.where(rng.random(n) < 0.5, np.inf, rng.random(n))
    if kind == 1:
        return Problem(None, f, None, lb, ub, C=C, lbC=lo, ubC=hi, wC=wC, dtype=dtype)
    A = rng.standard_normal((3, n))
    lbA = A @ rng.standard_normal(n)
    ubA = lbA + rng.choice([0.0, 1.0, -1.0], 3, p=[0.3, 0.65, 0.05])  # rarely infeasible
    ubA = np.maximum(ubA, lbA) if rng.random() < 0.9 else lbA
    return Problem(None, f, A, lb, ub, lbA, ubA, C=C, lbC=lo, ubC=hi, wC=wC, dtype=dtype)


def _check_soft(lib: Any, problem: Problem, seen: Counter[str]) -> None:
    """Compare fits with soft rows: cold, warm, and stopped early for every reason."""
    solver = Solver(problem, Options(predict=bool(problem.n % 2)))
    e, S = solver._eng, solver._soft
    assert S is not None
    w = e.w

    def solve(policy: Policy = e.policy, *, warm: bool = False, **changes: Any) -> tuple[Any, ...]:
        p = e.run_params._replace(**changes)
        args = (e.H, e.H0, w, S, policy, p, e.scaling, e.raw, e.wanted, warm)
        report, weights = check(lib, soft, "minimize", args)
        seen[f"code {report.code}"] += 1
        seen["weights"] += weights.first > 0.0
        return args

    for limit in range(4):
        solve(e.policy._replace(limit=limit, proximal_limit=limit))
        solve(max_solves=3 * limit + 1)
    solve(deadline=-1.0)
    solve(warm=True)
    soft.minimize(*solve())
    seen["pushed"] += bool(np.any(S.active == soft.PUSHED))
    solve(warm=True)
    rng = np.random.default_rng(2)
    move = 0.3 * rng.standard_normal(S.lo.size)
    S.lo[:] += move
    S.hi[:] += move
    soft.minimize(*solve(warm=True))  # rows come and go
    S.R.W[:] *= 1.0 + 1e-7 * rng.random(S.R.W.shape)  # the factor has drifted
    solve(warm=True)


def _check_solves(lib: Any, problem: Problem, options: Options, seen: Counter[str]) -> None:
    """Compare a cold solve, runs that stop early for every reason, and a warm solve."""
    eng = Solver(problem, options)._eng
    w = eng.w

    def solve(limit: int = eng.max_iter, **changes: Any) -> tuple[Any, ...]:
        p = eng.params._replace(**changes)
        args = (eng.H, eng.H0, w, eng.weights, p, limit)
        status = check(lib, driver, "minimize_with_restart", args)
        seen[f"status {status}"] += 1
        return args

    for limit in (1, 2, 4, 8):
        solve(limit)
    solve(max_solves=1)
    solve(max_solves=5)
    solve(deadline=-1.0)  # it is over
    w.cnt[workspace.INTERRUPT] = 1
    solve(interruptible=True)
    w.cnt[workspace.INTERRUPT] = 0
    solve(tol_dual=0.0, tol_rel=0.0)  # to the floor of the rounding errors
    solve(tol_primal=0.0)  # every check of the rows fails: all restarts
    for limit in (3, 6, eng.max_iter):  # and some of them
        solve(limit, tol_primal=1e-3 * float(np.finfo(w.x.dtype).eps))
    caps = w.cap.copy()
    w.cap[::2] = 0.3  # penalized rows, as the prediction sees them
    solve()
    w.cap[:] = caps
    driver.minimize_with_restart(*solve())
    for name in RARE:
        seen[name] += bool(w.cnt[getattr(workspace, name)] > 0)
    seen["passes"] += bool(w.cnt[workspace.OUTER_ITER] > 1)
    rng = np.random.default_rng(1)
    w.f[:-1] += 0.3 * abs(w.f).max() * rng.standard_normal(w.f.size - 1)
    solve()
    w.lbA[::2] += 0.5  # now x violates some rows, and the prediction has multipliers to start from
    w.ubA[::2] += 0.5
    solve()


@EACH
@BOTH
@pytest.mark.parametrize("storage", ["dense", "sparse", "fit"])
def test_whole_solves(path: Path, dtype: DType, storage: str) -> None:
    lib = library(path)
    seen: Counter[str] = Counter()
    for seed in SEEDS:
        for problem in _problems(storage, dtype, seed):
            for predict in (False, True):
                _check_solves(lib, problem, Options(predict=predict), seen)
    # every outcome, and what a problem needs only now and then
    assert {f"status {k}" for k in range(7)} - {"status 2", "status 3"} <= set(seen)
    assert storage == "fit" or {"status 2", "status 3"} <= set(seen)
    assert all(seen[name] > 0 for name in (*RARE, "passes"))


@EACH
@BOTH
@pytest.mark.parametrize("storage", ["dense", "sparse", "fit"])
def test_the_complete_call(path: Path, dtype: DType, storage: str) -> None:
    lib = library(path)
    seen: Counter[str] = Counter()
    for seed in SEEDS:
        for problem in _problems(storage, dtype, seed):
            for predict in (False, True):
                _check_refined(lib, problem, Options(predict=predict), seen)
    assert {f"code {k}" for k in (0, 1, 2, 4, 7)} | {"certificate"} <= set(seen)
    assert storage == "fit" or seen["code 3"] > 0


@EACH
@pytest.mark.parametrize(  # not all six: numba takes minutes for each
    ("storage", "dtype"), [("dense", np.float32), ("dense", np.float64), ("sparse", np.float64)]
)
def test_bounds_at_a_price(path: Path, dtype: DType, storage: str) -> None:
    lib = library(path)
    seen: Counter[str] = Counter()
    for seed in SEEDS:
        for problem in _problems(storage, dtype, seed):
            for predict in (False, True):
                for shares in ((0.7, 0.0), (0.0, 0.5), (0.5, 0.5)):
                    _check_penalties(lib, problem, Options(predict=predict), shares, seen)
    assert {f"code {k}" for k in (0, 1, 3, 4)} | {"crossed"} <= set(seen)


@EACH
@BOTH
def test_soft_fits(path: Path, dtype: DType) -> None:
    lib = library(path)
    seen: Counter[str] = Counter()
    rng = np.random.default_rng(1)
    for _ in range(150):
        _check_soft(lib, _soft_fit(rng, dtype), seen)
    assert {f"code {k}" for k in (0, 1, 2, 3, 4, 5, 7)} | {"weights", "pushed"} <= set(seen)


@EACH
@BOTH
def test_the_weights_of_a_metric(path: Path, dtype: DType) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(7), dtype)
    seen = set()
    for _ in range(20):
        for M, n in metrics(draw):
            for H in (M, -M) if isinstance(M, np.ndarray) else (M,):  # -M is not convex
                definite = draw.size(0, 4) == 0
                policy = Policy(Weights(1e-6, 1e-4, 1e-2), 1e-11, 10, 40)
                scratch = np.zeros((n, n), dtype=dtype)
                args = (H, policy, 2.0, definite, np.zeros(n, dtype=np.int32), scratch)
                weights, unit, convex = prox.choose_weights(*_copies(args))
                out = np.zeros(4)
                assert call(lib, "prox.choose_weights", (*args, out))[0] == convex
                np.testing.assert_array_equal(out, [*weights, unit])
                seen.add((weights.first > 0.0, weights.last > 0.0, convex))
    assert len(seen) >= 4


@EACH
@BOTH
def test_what_a_solve_rarely_needs(path: Path, dtype: DType) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(5), dtype)
    pulled = set()
    for _ in range(20):
        n, m = draw.size(1, 12), draw.size(1, 12)
        A = draw(m, n)
        problem = Problem(None, draw(n), A, -5.0, 5.0, lbA=-1.0, ubA=1.0, dtype=dtype)
        w = Solver(problem, Options(scaling=False))._eng.w
        w.x[:n] = 0.1 * draw.rng.random() * draw(n)
        rules.row_activity(w)
        for k in range(w.ws.size):
            wset.set_code(w, k, FREE)
        check(lib, start, "phase1_setup", (w, 1e-6))  # with violated rows and without
        w.dv[:], w.vslack[:], w.vside[:] = draw(n + 1 + m), 1.0, 1.0
        H = np.zeros((0, 0), dtype=dtype)
        for arg in range(n + 1 + m):
            check(lib, rules, "virtual_step", (H, w, 0.0, arg, 0.1))
        w.ws[-1] = FIXED  # an equality that depends on the rows of the factor
        check(lib, rules, "virtual_step", (H, w, 0.0, n + m, 0.0))
        w.safe[:n], w.x[:n] = w.x[:n], 3.0 * draw(n)  # x has left the rows
        pulled.add(check(lib, rules, "pull_back", (w, 1e-6)))
    assert pulled == {False, True}
