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

:func:`minimize` is the whole loop, one compiled call like :func:`refinement.minimize_refined`,
which it calls for each choice of sides. If the start violates a hard row, a first solve without
the penalized constraints serves as Phase I.
"""

from __future__ import annotations

from typing import NamedTuple, Self

import numpy as np

from nppro.core import data, driver, engine, predict, refinement, rules, wset
from nppro.core.arrays import FloatArray, Int8Array, Int64Array
from nppro.core.jit import FALSE, TRUE, jit, jit_entry
from nppro.core.measure import Output
from nppro.core.metric import Metric
from nppro.core.prox import Weights
from nppro.core.refinement import Report
from nppro.core.scaling import Scaling
from nppro.core.settings import INF, PENALTY_PROGRESS, PENALTY_ROUNDING
from nppro.core.workspace import (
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


class Penalties(NamedTuple):
    """The weights, the sides, and the data of the problem while the sides are applied.

    ``soft[q]`` is the ``q``-th penalized constraint of the workspace; ``side``, ``lo`` and ``hi``
    are indexed by ``q``. Plain arrays, allocated once (:meth:`allocate`).
    """

    weights: FloatArray  # (n'+m) by constraint of the workspace, scaled; inf for a hard one
    soft: Int64Array
    side: Int8Array  # -1 below, 0 inside, 1 above
    lo: FloatArray  # the range of the problem
    hi: FloatArray
    f: FloatArray  # (n') its linear term
    force: FloatArray  # (n'+m) s·w: the part of the multipliers that is in the linear term

    @classmethod
    def allocate(cls, weights: FloatArray, n1: int) -> Self:
        """Return the arrays for ``weights`` (by constraint of the workspace), ``n1 = n'``."""
        soft = np.flatnonzero(np.isfinite(weights)).astype(np.int64)
        dt, q = weights.dtype, soft.size
        return cls(
            weights, soft, np.zeros(q, dtype=np.int8), np.zeros(q, dtype=dt),
            np.zeros(q, dtype=dt), np.zeros(n1, dtype=dt), np.zeros(weights.size, dtype=dt),
        )  # fmt: skip

    def copy(self) -> Penalties:
        """Return the same weights with buffers of their own (for a fork of the solver)."""
        return Penalties.allocate(self.weights, self.f.size)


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
def constant(P: Penalties) -> float:
    """Cost of the penalties minus their linear term: ``−Σ s·w·bound``, for the current sides."""
    out = 0.0
    for q in range(P.soft.shape[0]):
        s = P.side[q]
        if s != 0:
            bound = P.hi[q] if s > 0 else P.lo[q]
            out -= np.float64(s * P.weights[P.soft[q]]) * np.float64(bound)
    return out


@jit
def leave(w: Workspace, P: Penalties, scale: Scaling, out: Output) -> None:
    """Put the data back; the working set and the multipliers become those of the problem."""
    n1 = n_vars(w)
    n = n1 - 1
    D, E, c = scale.D, scale.E, scale.c
    for i in range(n1):
        w.f[i] = P.f[i]
    for q in range(P.soft.shape[0]):
        k, s = P.soft[q], P.side[q]
        w.lo[k] = P.lo[q]
        w.hi[k] = P.hi[q]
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
            out.lam_x[k] += P.force[k] / (c * D[k])
            out.ws[k] = code
        elif k > n:
            j = k - n1
            w.lam_A[j] += P.force[k]
            out.lam_A[j] += P.force[k] * E[j] / c
            if out.ws[n + j] != DEPENDENT:
                out.ws[n + j] = code


@jit
def _new_side(P: Penalties, q: int, total: float, limit: float) -> int:
    """Return the side that the multiplier ``total`` of the ``q``-th constraint asks for."""
    s = P.side[q]
    if s == 0:
        return 1 if total > limit else -1
    if P.lo[q] == P.hi[q]:  # its inside is one point: cross it at once if so far out
        if s < 0 and total > limit:
            return 1
        if s > 0 and total < -limit:
            return -1
    return 0


@jit
def cross(w: Workspace, P: Penalties, tol: float, single: bool) -> int:
    """Change the sides whose multiplier left ``[−w, w]`` by more than ``tol``; their number.

    ``single``: only the one that is farthest out (the first of equal ones).
    """
    n1 = n_vars(w)
    floor = PENALTY_ROUNDING * eps_of(w)
    count = 0
    most = 0.0
    worst: int = np.int64(-1)  # type: ignore[assignment]  # not a literal (_new_side compiles once)
    for q in range(P.soft.shape[0]):
        k = P.soft[q]
        if w.ws[k] == FREE:
            continue
        limit = P.weights[k]
        total = (w.lam_x[k] if k < n1 else w.lam_A[k - n1]) + P.force[k]
        top = 0.0 if P.side[q] < 0 else limit  # the interval of the multipliers of this side
        bottom = 0.0 if P.side[q] > 0 else -limit
        far = max(total - top, bottom - total, 0.0)
        if far > most:
            most = far
            worst = q
        if far > max(tol, floor * limit):
            count += 1
            if not single:
                P.side[q] = _new_side(P, q, total, limit)
    if count > 0 and single:
        k = P.soft[worst]
        total = (w.lam_x[k] if k < n1 else w.lam_A[k - n1]) + P.force[k]
        P.side[worst] = _new_side(P, worst, total, P.weights[k])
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
def _hard_violation(w: Workspace, P: Penalties) -> float:
    """Largest violation by ``w.y`` of a row that is not penalized."""
    n1 = n_vars(w)
    miss = 0.0
    for j in range(w.y.shape[0]):
        if P.weights[n1 + j] == INF:
            miss = max(miss, w.lbA[j] - w.y[j], w.y[j] - w.ubA[j])
    return miss


@jit
def _predict(
    H: Metric, w: Workspace, P: Penalties, rho: float, p: Params, max_iter: int, tol: float
) -> tuple[bool, bool]:
    """Move ``w.x`` to the predicted solution, penalties included; return ``(tried, found)``.

    Only for penalized rows; the sides of penalized variables change in blocks on the way of
    the runs. A warm start is predicted only if it violates a hard row. From a start that satisfies
    the hard rows, only a point that does too and costs less is taken.
    """
    n1 = n_vars(w)
    if not p.predict:
        return False, False
    for q in range(P.soft.shape[0]):
        if P.soft[q] < n1:
            return False, False
    _clip(w)
    kept = _hard_violation(w, P) <= tol
    if kept and predict.has_multipliers(w):
        return False, False
    for i in range(n1):
        w.best[i] = w.x[i]
    for j in range(w.cap.shape[0]):
        w.cap[j] = P.weights[n1 + j]
    found = predict.working_set(H, w, rho, p, max_iter)
    if kept:
        _clip(w)
        if _hard_violation(w, P) > tol or not rules.lowers(H, w, w.best):
            found = False
            for i in range(n1):
                w.x[i] = w.best[i]
    for j in range(w.cap.shape[0]):
        w.cap[j] = INF
    return True, found


@jit
def _without_prediction(p: Params) -> Params:
    return Params(
        p.tau_dep, p.tol_primal, p.tol_dual, p.tol_rel, p.gamma_x, p.gamma_y, p.refactor_every,
        p.deadline, p.interruptible, False, p.prox_floor, p.max_solves,
    )  # fmt: skip


@jit_entry
def minimize(
    H: Metric, H0: FloatArray, w: Workspace, P: Penalties, weights: Weights, p: Params,
    max_iter: int, scaling: Scaling, out: Output, tol: float, rel: float,
) -> tuple[Report, float]:  # fmt: skip
    """Solve with the penalties ``P`` from ``w.x`` (the arguments of ``minimize_refined``).

    Every run is an ordinary problem on the sides of the penalized bounds where the last point
    lies. Returns the report of the last run (the counters add up all runs) and the constant of the
    penalties (:func:`constant`), which its objective lacks, in the units of the problem.
    """
    n = n_vars(w) - 1
    c = scaling.c
    counts = refinement.no_counts()
    enter(w, P)
    tried, found = _predict(H, w, P, weights.first, p, max_iter, p.tol_primal)
    if tried:
        p = _without_prediction(p)
    relax(w, P)
    _clip(w)
    code = engine.OPTIMAL
    report = Report(code, refinement.no_measures(), False, counts)
    feasible = True
    if rules.row_violation(w, w.y) > p.tol_primal:
        report = refinement.minimize_refined(H, H0, w, weights, p, max_iter, scaling, out, tol, rel)
        counts = refinement.add_counts(counts, report.counts)
        code = report.code
        if code == engine.UNBOUNDED:  # far out no digit is left: a point near the origin instead
            for i in range(n + 1):
                w.x[i] = 0.0
                w.f[i] = 0.0
            _clip(w)
            report = refinement.minimize_refined(
                H, H0, w, weights, p, max_iter, scaling, out, tol, rel
            )
            counts = refinement.add_counts(counts, report.counts)
            code = report.code
        feasible = code in (engine.OPTIMAL, engine.SUBOPTIMAL)
    if feasible:
        choose(w, P, p.tol_primal)
        if found:
            driver.settle(H, w, weights.first, p, TRUE)
        best = INF
        single = FALSE  # (not a literal: one compiled copy of cross)
        moved = 1
        for _ in range(max_iter):
            report = refinement.minimize_refined(
                H, H0, w, weights, p, max_iter, scaling, out, tol, rel
            )
            counts = refinement.add_counts(counts, report.counts)
            code = report.code
            if code not in (engine.OPTIMAL, engine.SUBOPTIMAL):
                moved = 0
                break
            # the cost at this point, with the sides it was solved with (cross changes them)
            cost = report.measures.objective * c + constant(P)
            scale = max(rules.linear_norm(H, w.f, n), rules.norm_inf(w.g, n))
            moved = cross(w, P, engine.dual_threshold(p, scale), single)
            if moved == 0:
                break
            # no progress since the last run: a degenerate point
            single = best < INF and not cost < best - PENALTY_PROGRESS * abs(best)
            best = min(best, cost)
            apply(w, P)
        if moved > 0:
            code = engine.MAX_ITER
    shift = constant(P) / c
    leave(w, P, scaling, out)
    return Report(code, report.measures, report.has_cert, counts), shift
