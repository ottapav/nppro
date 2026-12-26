"""Exact (L1) penalties: a bound that may be crossed at a price.

A constraint ``k`` of finite weight ``w_k`` costs ``w_k·dist(value_k, [lo_k, hi_k])`` instead of
being enforced. The multiplier of such a constraint lies in ``[−w_k, w_k]``: strictly inside
while the constraint holds, at the end of that interval once it is violated.

The cost is linear on each side of a bound. On the *side* ``s_k`` (−1 below, 0 inside, 1 above)
the constraint is an ordinary one with another range, and the cost joins the linear term::

    s = 0:   lo ≤ a·x ≤ hi
    s = 1:   hi ≤ a·x           f + w·a
    s = −1:        a·x ≤ lo     f − w·a

For given sides the problem is an ordinary QP or LP, which the engine solves as it is. At its
solution a constraint with a multiplier outside ``[−w, w]`` sits at a kink that the objective
descends through: its side changes, all of them at once, and the next solve starts from the same
point. The point is feasible for the new sides and the objective falls, so no choice of sides
repeats; at a degenerate point, where it may stay, the sides change one at a time.

:func:`minimize` is the whole loop. If the start violates a hard row, a first solve without the
penalized constraints serves as Phase I.
"""

from __future__ import annotations

from typing import NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from nppro._core import data, driver, engine, predict, rules, solve, wset
from nppro._core._jit import TRUE, jit
from nppro._core.metric import Metric
from nppro._core.settings import PENALTY_DESCENT, PENALTY_ROUNDING
from nppro._core.solve import Measures, Output
from nppro._core.workspace import (
    DEPENDENT,
    FIXED,
    FREE,
    LOWER,
    UPPER,
    Params,
    Workspace,
    eps_of,
    n_vars,
)
from nppro._typing import FloatArray

INF = float("inf")


class Penalties(NamedTuple):
    """The weights, the sides, and the data of the problem while the sides are applied.

    ``soft[q]`` is the index of the ``q``-th penalized constraint; ``side``, ``lo`` and ``hi`` are
    indexed by ``q``.
    """

    weights: FloatArray  # (n'+m) by constraint of the workspace, scaled; inf for a hard one
    soft: NDArray[np.int64]
    side: NDArray[np.int8]
    lo: FloatArray  # the ranges of the problem
    hi: FloatArray
    f: FloatArray  # (n') its linear term
    force: FloatArray  # (n'+m) s·w, the part of the multipliers that is in the linear term

    @classmethod
    def allocate(cls, weights: FloatArray, n1: int) -> Self:
        """Return the arrays for ``weights`` and ``n1 = n'`` variables."""
        soft = np.flatnonzero(np.isfinite(weights)).astype(np.int64)
        dt = weights.dtype
        return cls(
            weights, soft, np.zeros(soft.size, dtype=np.int8), np.zeros(soft.size, dtype=dt),
            np.zeros(soft.size, dtype=dt), np.zeros(n1, dtype=dt), np.zeros(weights.size, dtype=dt),
        )  # fmt: skip


@jit
def enter(w: Workspace, P: Penalties) -> None:
    """Keep the data of the problem in ``w``; :func:`leave` puts it back."""
    for q in range(P.soft.shape[0]):
        P.lo[q] = w.lo[P.soft[q]]
        P.hi[q] = w.hi[P.soft[q]]
    for i in range(P.f.shape[0]):
        P.f[i] = w.f[i]


@jit
def relax(w: Workspace, P: Penalties) -> None:
    """Drop the penalized constraints (to find a point that satisfies the hard ones)."""
    for q in range(P.soft.shape[0]):
        w.lo[P.soft[q]] = -INF
        w.hi[P.soft[q]] = INF
        P.side[q] = 0
        P.force[P.soft[q]] = 0.0
    for i in range(P.f.shape[0]):
        w.f[i] = P.f[i]


@jit
def choose(w: Workspace, P: Penalties, tol: float) -> None:
    """Take the sides on which ``w.x`` lies (at a bound: inside) and apply them."""
    data.mul(w.A, w.x, n_vars(w), w.y)
    for q in range(P.soft.shape[0]):
        value, lo, hi = w.val[P.soft[q]], P.lo[q], P.hi[q]
        P.side[q] = 0
        if hi < INF and value > hi + tol * max(1.0, abs(hi)):
            P.side[q] = 1
        elif lo > -INF and value < lo - tol * max(1.0, abs(lo)):
            P.side[q] = -1
    apply(w, P)


@jit
def apply(w: Workspace, P: Penalties) -> None:
    """Write the ranges and the linear term of the sides into the workspace."""
    n1 = n_vars(w)
    for k in range(P.force.shape[0]):
        P.force[k] = 0.0
    for q in range(P.soft.shape[0]):
        k, s = P.soft[q], P.side[q]
        w.lo[k] = P.hi[q] if s > 0 else (-INF if s < 0 else P.lo[q])
        w.hi[k] = INF if s > 0 else (P.lo[q] if s < 0 else P.hi[q])
        P.force[k] = s * P.weights[k]
    for i in range(n1):
        w.f[i] = P.f[i] + P.force[i]
    data.mul_t_add(w.A, P.force[n1:], n1, w.f)


@jit
def leave(w: Workspace, P: Penalties, out: Output) -> float:
    """Put the data back; the working set and the multipliers become those of the problem.

    Returns the cost of the penalties at ``w.x``, in the units of the scaled problem.
    """
    n1 = n_vars(w)
    n = n1 - 1
    cost = 0.0
    for i in range(n1):
        w.f[i] = P.f[i]
    for q in range(P.soft.shape[0]):
        k, s = P.soft[q], P.side[q]
        w.lo[k] = P.lo[q]
        w.hi[k] = P.hi[q]
        if s != 0:
            bound = P.hi[q] if s > 0 else P.lo[q]
            cost += np.float64(P.force[k]) * (np.float64(w.val[k]) - np.float64(bound))
        code = w.ws[k]
        if s > 0 and code == LOWER:
            code = UPPER
        elif s < 0 and code == UPPER:
            code = LOWER
        if code != FREE and P.lo[q] == P.hi[q]:
            code = FIXED
        if code != FREE:
            wset.relabel(w, k, np.int64(code))  # type: ignore[arg-type]
        if k < n:
            w.lam_x[k] += P.force[k]
            out.lam_x[k] += P.force[k] / (out.c * out.D[k])
            out.ws[k] = code
        else:
            j = k - n1
            w.lam_A[j] += P.force[k]
            out.lam_A[j] += P.force[k] * out.E[j] / out.c
            if out.ws[n + j] != DEPENDENT:
                out.ws[n + j] = code
    return cost


@jit
def constant(P: Penalties) -> float:
    """Cost of the penalties minus their linear term: ``−Σ s·w·bound``."""
    out = 0.0
    for q in range(P.soft.shape[0]):
        if P.side[q] != 0:
            bound = P.hi[q] if P.side[q] > 0 else P.lo[q]
            out -= np.float64(P.force[P.soft[q]]) * np.float64(bound)
    return out


@jit
def _new_side(P: Penalties, q: int, total: float, limit: float) -> int:
    """Return the side that the multiplier ``total`` of the ``q``-th constraint asks for."""
    s = P.side[q]
    if s == 0:
        return np.int64(1 if total > limit else -1)  # type: ignore[return-value]
    if P.lo[q] == P.hi[q]:  # its inside is one point: cross it at once if so far out
        if s < 0 and total > limit:
            return np.int64(1)  # type: ignore[return-value]
        if s > 0 and total < -limit:
            return np.int64(-1)  # type: ignore[return-value]
    return np.int64(0)  # type: ignore[return-value]


@jit
def cross(w: Workspace, P: Penalties, tol: float, single: bool) -> int:
    """Change the sides whose multiplier left ``[−w, w]`` by more than ``tol``; their number.

    ``single``: only the one that is farthest out.
    """
    n1 = n_vars(w)
    eps = eps_of(w)
    count = 0
    most = 0.0
    worst = np.int64(0)
    for q in range(P.soft.shape[0]):
        k = P.soft[q]
        if w.ws[k] == FREE:
            continue
        s, limit = P.side[q], P.weights[k]
        total = (w.lam_x[k] if k < n1 else w.lam_A[k - n1]) + P.force[k]
        # the interval of the multipliers of this side: [−w, w], [0, w] above, [−w, 0] below
        top = 0.0 if s < 0 else limit
        bottom = 0.0 if s > 0 else -limit
        out = max(total - top, bottom - total)
        if out > most:
            most = out
            worst = np.int64(q)
        if out > max(tol, PENALTY_ROUNDING * eps * limit):
            count += 1
            if not single:
                P.side[q] = _new_side(P, np.int64(q), total, limit)  # type: ignore[arg-type]
    if count > 0 and single:
        k = P.soft[worst]
        total = (w.lam_x[k] if k < n1 else w.lam_A[k - n1]) + P.force[k]
        P.side[worst] = _new_side(P, worst, total, P.weights[k])  # type: ignore[arg-type]
        count = 1
    return count


@jit
def _clip(w: Workspace) -> None:
    """Move ``x`` into the box and evaluate ``y = A x``."""
    n1 = n_vars(w)
    for i in range(n1 - 1):
        w.x[i] = min(max(w.x[i], w.lb[i]), w.ub[i])
    data.mul(w.A, w.x, n1, w.y)


@jit
def _predict(
    H: Metric, w: Workspace, P: Penalties, rho: float, p: Params, max_iter: int
) -> tuple[bool, bool]:
    """Move ``w.x`` to the predicted solution, penalties included; return ``(tried, found)``.

    Only for penalized rows; the sides of penalized variables change in blocks
    on the way of the runs.
    """
    n1 = n_vars(w)
    if not p.predict:
        return False, False
    for q in range(P.soft.shape[0]):
        if P.soft[q] < n1:
            return False, False
    _clip(w)
    if predict.has_multipliers(w):  # a warm start: only if it violates a hard row
        miss = 0.0
        for j in range(w.y.shape[0]):
            if P.weights[n1 + j] == INF:
                miss = max(miss, w.lbA[j] - w.y[j], w.y[j] - w.ubA[j])
        if miss <= p.tol_primal:
            return False, False
    for j in range(w.cap.shape[0]):
        w.cap[j] = P.weights[n1 + j]
    found = predict.working_set(H, w, rho, p, max_iter)
    for j in range(w.cap.shape[0]):
        w.cap[j] = INF
    return True, found


@jit
def _without_prediction(p: Params) -> Params:
    return Params(
        p.tau_dep, p.tol_primal, p.tol_dual, p.tol_rel, p.gamma_x, p.gamma_y, p.refactor_every,
        p.deadline, p.interruptible, False, p.prox_floor, p.max_solves,
    )  # fmt: skip


@jit
def minimize(
    H: Metric, H0: FloatArray, w: Workspace, P: Penalties, rho: tuple[float, float, float],
    p: Params, max_iter: int, tol: float, rel: float, out: Output, counts: NDArray[np.int64],
) -> tuple[int, Measures, float]:  # fmt: skip
    """Solve with the penalties ``P`` from ``w.x``; arguments and result as :func:`solve.solve`.

    Every run is an ordinary problem on the sides of the penalized bounds where the last point
    lies. The objective in the measures includes the penalties; their part, in the units of the
    problem, is the last result.
    """
    n = n_vars(w) - 1
    enter(w, P)
    tried, found = _predict(H, w, P, rho[0], p, max_iter)
    if tried:
        p = _without_prediction(p)
    relax(w, P)
    _clip(w)
    code = engine.OPTIMAL
    result = (INF, INF, INF, INF, INF, INF, False)
    if rules.row_violation(w) > p.tol_primal:
        code, result = solve.solve(H, H0, w, rho, p, max_iter, tol, rel, out, counts)
    if code in (engine.OPTIMAL, solve.SUBOPTIMAL, engine.UNBOUNDED):
        choose(w, P, p.tol_primal)
        if found:
            driver.settle(H, w, rho[0], p, TRUE)
        best = INF
        single = False
        moved = 1
        for _ in range(max_iter):
            code, result = solve.solve(H, H0, w, rho, p, max_iter, tol, rel, out, counts)
            if code not in (engine.OPTIMAL, solve.SUBOPTIMAL):
                moved = 0
                break
            scale = max(rules.norm_inf(w.f, n), rules.norm_inf(w.g, n))
            cost = result[5] * out.c + constant(P)
            moved = cross(w, P, engine.dual_threshold(p, scale), single)
            if moved == 0:
                break
            single = not cost < best - PENALTY_DESCENT * abs(best)  # a degenerate point
            best = min(best, cost)
            apply(w, P)
        if moved > 0:
            code = engine.MAX_ITER
    shift = constant(P) / out.c
    cost = leave(w, P, out) / out.c
    primal, dual, gap, dual_scale, gap_scale, objective, has_cert = result
    return code, (primal, dual, gap, dual_scale, gap_scale, objective + shift, has_cert), cost
