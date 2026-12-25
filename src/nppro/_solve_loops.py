"""The solve loops around the engine: penalized bounds and soft least-squares rows.

Each solves a sequence of ordinary problems with :meth:`EngineRun.run` and leaves the result of
the whole problem in the output buffers of the :class:`~nppro._engine_run.EngineRun`.
"""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from nppro._engine_run import SUBOPTIMAL, EngineRun
from nppro._typing import FloatArray
from nppro.core import (
    DEPENDENT,
    Penalties,
    SoftRows,
    data,
    driver,
    engine,
    predict,
    rules,
    workspace,
)


def solve_penalized(eng: EngineRun, P: Penalties) -> int:
    """Solve with bounds that may be violated at a price (:mod:`nppro._core.penalty`).

    Every run is an ordinary problem on the sides of the penalized bounds where the last
    point lies. If the start violates a hard row, the first run leaves the penalized
    bounds out and serves as Phase I.
    """
    w, n = eng.w, eng.n
    counts = np.zeros(len(eng.counts), dtype=np.int64)
    code, best, single = engine.OPTIMAL, math.inf, False
    P.enter(w)
    predicted = _predict_penalized(eng, P)
    P.relax()
    np.clip(w.x[:n], w.lb[:n], w.ub[:n], out=w.x[:n])
    data.mul(w.A, w.x, n + 1, w.y)
    feasible = True
    if rules.row_violation(w) > eng.tol_p:
        code = eng.run()
        counts += eng.counts
        feasible = code in (engine.OPTIMAL, SUBOPTIMAL, engine.UNBOUNDED)
    if feasible:
        P.choose(eng.tol_p)
        if predicted:
            driver.settle(eng.H, w, eng.rho, eng.run_params, True)
        for _ in range(eng.max_iter):
            code = eng.run()
            counts += eng.counts
            if code not in (engine.OPTIMAL, SUBOPTIMAL):
                break
            p = eng.run_params
            scale = max(rules.norm_inf(w.f, n), rules.norm_inf(w.g, n))
            if not P.cross(engine.dual_threshold(p, scale), single=single):
                break
            cost = eng.obj * eng.c + P.constant()
            single = not cost < best - 1e-12 * abs(best)  # a degenerate point
            best = min(best, cost)
            P.apply()
        else:
            code = engine.MAX_ITER
    eng.counts = tuple(int(v) for v in counts)  # type: ignore[assignment]
    _leave_penalties(eng, P)
    return code


def _predict_penalized(eng: EngineRun, P: Penalties) -> bool:
    """Move ``w.x`` to the predicted solution, penalties included; whether there is one.

    Only for penalized rows; the sides of penalized variables change in blocks
    on the way of the runs.
    """
    w, n, params = eng.w, eng.n, eng.run_params
    rows = P.weights[n + 1 :]
    if not params.predict or np.isfinite(P.weights[:n]).any():
        return False
    np.clip(w.x[:n], w.lb[:n], w.ub[:n], out=w.x[:n])
    data.mul(w.A, w.x, n + 1, w.y)
    if predict.has_multipliers(w):  # a warm start: only if it violates a hard row
        miss = np.maximum(w.lbA - w.y, w.y - w.ubA)[np.isinf(rows)]
        if float(np.max(miss, initial=0.0)) <= eng.tol_p:
            return False
    w.cap[:] = rows
    found = predict.working_set(eng.H, w, eng.rho, params, eng.max_iter)
    w.cap[:] = np.inf
    eng.run_params = params._replace(predict=False)
    return bool(found)


def _leave_penalties(eng: EngineRun, P: Penalties) -> None:
    """Put the data back; the outputs become those of the problem (multipliers, cost, set)."""
    w, n = eng.w, eng.n
    eng.obj += P.constant() / eng.c
    P.leave()
    force = np.zeros(w.val.size, dtype=eng.dtype)
    force[P.soft] = P.force
    w.lam_x[:] += force[:n]
    w.lam_A[:] += force[n + 1 :]
    eng.lam_x_out += force[:n] / (eng.c * eng.D)
    eng.lam_A_out += force[n + 1 :] * eng.E / eng.c
    code = np.concatenate([w.ws[:n], w.ws[n + 1 :]])
    eng.ws_out[:] = np.where(eng.ws_out == DEPENDENT, DEPENDENT, code)


def solve_soft(eng: EngineRun, S: SoftRows, *, warm: bool) -> int:
    """Solve soft least squares: Newton steps on the rows outside (:mod:`nppro._core.soft`).

    Every step is a least-squares problem under the hard constraints, solved by the
    engine from the last one. It is accepted as the solution if the gradient of the soft
    rows, computed from ``C``, is the one the engine worked with: then the rows fitted are
    the rows outside, the factor has not drifted, and the multipliers are those of the
    soft problem.

    ``warm``: ``w.x`` is a solution or a given start.
    """
    w, n = eng.w, eng.n
    D = eng.D.astype(np.float64)
    f = w.f[:n].astype(np.float64) / (eng.c * D)
    # the current point is a base for the line search only if it is feasible
    x: FloatArray = np.clip(w.x[:n].astype(np.float64), w.lb[:n], w.ub[:n]) * D
    y = S.C @ x
    S.activate(*(S.outside(y) if warm else S.nearest(y)))
    hard = w.lbA.size > 0 or bool(np.any(np.isfinite(w.lb[:n]) | np.isfinite(w.ub[:n])))
    if not hard:
        x = S.newton(x, f, eng.max_iter, lambda: _stopped(eng, count=True))
        y = S.C @ x
        w.x[:n] = x / D
    based = not hard
    counts = np.zeros(len(eng.counts), dtype=np.int64)
    code = engine.MAX_ITER
    for _ in range(eng.max_iter):
        eng.replace_metric(S.factor)
        code = eng.run()
        counts += eng.counts
        if code == engine.UNBOUNDED:  # with the rows fitted now: follow the ray
            ray = eng.raw_cert[:n].astype(np.float64)
            if not based:
                x = eng.x_out.astype(np.float64)
                y = S.C @ x
                based = True
            t = S.search(y, ray, f, math.inf)
            if t == math.inf:
                break
            x = x + t * ray
        elif code not in (engine.OPTIMAL, SUBOPTIMAL):
            break
        else:
            x_new = eng.x_out.astype(np.float64)
            y_new = S.C @ x_new
            miss = _soft_miss(eng, S, y_new, D)
            if miss <= 1.0:
                break
            rows = S.outside(y_new)
            if S.is_active(*rows):
                if not S.fresh:  # the right rows, a drifted factor
                    S.activate(*rows, rebuild=True)
                    continue
                code = _soft_suboptimal(eng, code, miss)
                break
            t = S.search(y, x_new - x, f, 1.0) if based else 1.0
            if t == 0.0:
                if not S.fresh:
                    S.activate(S.active, S.target, rebuild=True)
                    continue
                code = _soft_suboptimal(eng, code, miss)
                break
            x = x + t * (x_new - x)
            based = True
        y = S.C @ x
        w.x[:n] = x / D  # feasible: a point of the segment between feasible points
        S.activate(*S.outside(y))
    else:
        code = engine.MAX_ITER
    eng.counts = tuple(int(v) for v in counts)  # type: ignore[assignment]
    x = eng.x_out.astype(np.float64)
    r = S.residual(S.C @ x)
    eng.obj = 0.5 * float(r @ r) + float(f @ x)
    return code


def _stopped(eng: EngineRun, *, count: bool = False) -> bool:
    """Whether a limit is reached or the user pressed Ctrl-C; ``count`` one Newton solve more."""
    cnt = eng.w.cnt
    if eng.exhausted() or cnt[workspace.INTERRUPT] or perf_counter() > eng.run_params.deadline:
        return True
    cnt[workspace.EV_SOLVES] += count
    return False


def _soft_miss(eng: EngineRun, S: SoftRows, y: FloatArray, D: FloatArray) -> float:
    """Add the error of the engine's gradient to the dual residual; how far it misses (≤ 1).

    The engine's gradient term is that of the rows fitted, read from their factor; the
    true one is ``Cᵀ(y − clip(y))`` of all rows. Only what exceeds the rounding error of
    computing the latter counts, as least squares is measured on its factor too.
    """
    w, n = eng.w, eng.n
    g = w.g[:n].astype(np.float64) / (eng.c * D)
    f = w.f[:n].astype(np.float64) / (eng.c * D)
    true = S.C.T @ S.residual(y)
    diff = np.abs(true - (g - f))
    primal, dual, gap = eng.residuals
    tol, rel = eng.tol_user
    scale = max(float(np.max(np.abs(f), initial=0.0)), float(np.max(np.abs(g), initial=0.0)))
    if dual + float(np.max(diff, initial=0.0)) > tol + rel * scale:
        diff = np.maximum(diff - S.rounding(eng.x_out, y), 0.0)
    error = float(np.max(diff, initial=0.0))
    eng.residuals = (primal, dual + error, gap)
    return (dual + error) / (tol + rel * scale)


def _soft_suboptimal(eng: EngineRun, code: int, miss: float) -> int:
    if code != SUBOPTIMAL:
        eng.inaccuracy = (
            f"optimal for the working precision, but the stationarity of the soft rows "
            f"misses its tolerance {miss:.1f} times"
        )
    return SUBOPTIMAL
