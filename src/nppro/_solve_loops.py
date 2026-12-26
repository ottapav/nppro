"""The solve loop around the engine for soft least-squares rows.

It solves a sequence of ordinary problems with :meth:`EngineRun.run` and leaves the result of
the whole problem in the output buffers of the :class:`~nppro._engine_run.EngineRun`.
"""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from nppro._engine_run import SUBOPTIMAL, EngineRun
from nppro._typing import FloatArray
from nppro.core import (
    SoftRows,
    engine,
    workspace,
)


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
