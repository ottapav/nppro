"""One solve: feasible start, Phase I if needed, then the proximal loop (ROADMAP §6.5, §6.6).

The driver adds no algorithm of its own. Phase I is an LP posed in the same
workspace (κ as an extra variable) and run through :func:`engine.iterate` with the
identity metric; its working set seeds the main run, which is the proximal loop of
:mod:`nppro.core.prox` (one pass when ``ρ = 0``). Statuses that claim
infeasibility or unboundedness carry a verified certificate (§6.7).
"""

from __future__ import annotations

from nppro.core import certificate, engine, face, journal, predict, prox, rules, start
from nppro.core.arrays import FloatArray
from nppro.core.jit import FALSE, TRACE, TRUE, jit, jit_inline
from nppro.core.metric import Metric
from nppro.core.profile import P_PREDICT, P_START, timer_start, timer_stop
from nppro.core.prox import Weights
from nppro.core.settings import INF, SETTLE_MOVES
from nppro.core.workspace import (
    ATTEMPTS,
    EV_PREDICTION,
    ITER,
    OUTER_ITER,
    PHASE1_ITER,
    RESTART_ITER,
    STOPPED_INFEASIBLE,
    Params,
    Workspace,
    n_vars,
)


@jit
def settle(H: Metric, w: Workspace, rho: float, p: Params, move: bool) -> int:
    """Derive the working set from ``w.x``; with ``move``, put ``x`` on its rows if they allow it.

    A predicted point may miss its rows by the tolerance. The engine keeps an exact point exact,
    and at an ill-conditioned vertex the multipliers need that. Returns the code of
    :func:`start.row_start`.
    """
    n = n_vars(w) - 1
    rows = start.ROWS_OK
    for _ in range(SETTLE_MOVES):
        certificate.clear(w)
        start.box_start(w, n, p.tol_primal)
        rows = start.row_start(w, p.tol_primal)
        if (
            not move or rows != start.ROWS_OK
            or face.transition(H, w.A, w, rho) != face.OK
            or engine.correct(H, w, rho, p.tol_primal) != engine.MOVED
        ):  # fmt: skip
            break
    return rows


@jit_inline
def _phase1(H0: FloatArray, w: Workspace, p: Params, max_iter: int) -> int:
    """Make ``w.x`` feasible: ``OPTIMAL``, or ``INFEASIBLE`` with a Farkas vector, or a failure.

    Nearly dependent rows can stop Phase I at a violation of 1e-8 with no proof that there is no
    better point. The solve goes on from such an ``x``, too (``OPTIMAL``): what violation is left
    at its end is measured there (:mod:`nppro.core.refinement`).
    """
    start.phase1_setup(w, p.tol_primal)
    face.invalidate(w)
    status = engine.iterate(H0, w, 0.0, p, max_iter, TRUE, TRUE, FALSE)
    left = start.phase1_violation(w)  # before phase1_restore takes the slack away
    w.cnt[PHASE1_ITER] = w.cnt[ITER]
    w.cnt[ITER] = 0  # those of the main run, which may not follow
    feasible = status == engine.OPTIMAL and start.phase1_feasible(w, p.tol_primal)
    if TRACE:
        print("phase I:", status, "feasible", feasible)
    if status == engine.OPTIMAL and not feasible:
        m = w.A.shape[0]
        n1 = n_vars(w)
        # the certificate of the forcing rows is overwritten: keep it in scratch
        for i in range(n1):
            w.safe[i] = w.cert[i]
        for j in range(m):
            w.dy[j] = w.cert[n1 + j]
        certificate.repair(w)  # signs on what the forcing rows fixed (still in w.cert)
        certificate.fill_multipliers(w, p.tol_primal)
        if certificate.farkas_ok(w, p.tol_primal):
            status = engine.INFEASIBLE
        else:
            for i in range(n1):
                w.cert[i] = w.safe[i]
            for j in range(m):
                w.cert[n1 + j] = w.dy[j]
    journal.stage(w, journal.PHASE1, status, journal.NONE, left, 0.0, 0.0)
    start.phase1_restore(w)
    face.invalidate(w)  # it holds the identity metric: also if the solve ends here, or the
    return status  # next one would start from it


@jit_inline
def _attempt(
    H: Metric, H0: FloatArray, w: Workspace, rho: float, p: Params, max_iter: int, first: bool
) -> int:
    """One pass of :func:`minimize_with_restart`.

    The working set is predicted (:mod:`nppro.core.predict`) on the ``first`` pass of a problem
    with rows, unless a feasible point and multipliers carry over from an earlier solve.

    From a feasible start every iterate is feasible, and the objective never rises. The prediction
    keeps neither promise on its way, so it only proposes a point: its result, made feasible by
    Phase I if needed, replaces ``x`` if it is feasible and lowers the objective.
    """
    tol_primal = p.tol_primal
    n = n_vars(w) - 1
    certificate.clear(w)
    w.cnt[ITER] = 0
    w.cnt[PHASE1_ITER] = 0
    w.cnt[OUTER_ITER] = 0
    for i in range(w.fk.shape[0]):
        w.fk[i] = w.f[i]
    t0 = timer_start()
    if not start.box_start(w, n, tol_primal):
        return engine.INFEASIBLE
    rows = start.row_start(w, tol_primal)
    timer_stop(w, P_START, t0)
    journal.stage(w, journal.START, rows, journal.NONE, rules.row_violation(w, w.y), 0.0, 0.0)
    if rows == start.ROWS_INCONSISTENT:
        return engine.INFEASIBLE
    kept = False  # w.best holds a feasible start
    if rows == start.ROWS_INFEASIBLE:
        return engine.INFEASIBLE if certificate.farkas_ok(w, tol_primal) else engine.NUMERICAL_ERROR
    if (
        first and p.predict and w.A.shape[0] > 0
        and (rows == start.ROWS_VIOLATED or not predict.has_multipliers(w))
    ):  # fmt: skip
        kept = rows == start.ROWS_OK
        for i in range(n_vars(w)):
            w.best[i] = w.x[i]
        t0 = timer_start()
        found = predict.working_set(H, w, rho, p, max_iter)
        certificate.clear(w)
        rules.row_activity(w)
        if found and face.transition(H, w.A, w, rho) == face.OK:  # x onto the predicted rows
            feasible = rules.row_violation(w, w.y) <= tol_primal
            engine.correct(H, w, rho, tol_primal if feasible else INF)
        if found and rules.row_violation(w, w.y) == 0.0:
            rows = start.ROWS_OK  # on the bounds of the predicted working set
        else:
            rows = settle(H, w, rho, p, found)
        proposed = 1 if found else 0
        journal.stage(
            w, journal.PREDICT, proposed, journal.NONE, rules.row_violation(w, w.y), 0.0, 0.0
        )
        timer_stop(w, P_PREDICT, t0)
    if rows == start.ROWS_VIOLATED:
        status = _phase1(H0, w, p, max_iter)
        if status != engine.OPTIMAL and not kept:
            return status
        if status == engine.OPTIMAL and (not kept or rules.feasible(w, p.tol_primal)):
            rows = start.ROWS_OK  # a feasible start is worth more than a point that is not
    if kept and (rows != start.ROWS_OK or not rules.lowers(H, w, w.best)):
        journal.rescue(w, journal.DROP_PREDICTION, journal.NONE, 0.0)
        for i in range(n_vars(w)):
            w.x[i] = w.best[i]
        settle(H, w, rho, p, FALSE)
    for i in range(n_vars(w)):
        w.safe[i] = w.x[i]
    status = prox.minimize_proximal(H, w, rho, p, max_iter)
    violation = rules.row_violation(w, w.y)
    journal.stage(w, journal.RUN, status, w.cnt[OUTER_ITER], violation, 0.0, 0.0)
    stopped = status in (engine.MAX_ITER, engine.TIME_LIMIT, engine.INTERRUPTED)
    if (stopped or status == engine.NUMERICAL_ERROR) and rules.pull_back(w, tol_primal):
        # (no Newton solve: the limit holds)
        journal.rescue(w, journal.PULL_BACK, journal.NONE, 0.0)
        engine.finalize(H, w, 0.0, FALSE)
    if status == engine.OPTIMAL and not certificate.is_zero(w):
        certificate.repair(w)
    return status


@jit_inline
def _feasible_ray(
    H: Metric, H0: FloatArray, w: Workspace, rho: float, p: Params, max_iter: int
) -> int:
    """Return the verdict on an ``UNBOUNDED`` solve that knows no feasible point.

    A ray proves it only together with a feasible point. Phase I looks for one from the origin, and
    the ray, which does not depend on the point, is kept. ``INFEASIBLE`` if there is none.
    """
    n1 = n_vars(w)
    iters = w.cnt[ITER]
    before = w.cnt[PHASE1_ITER]
    for i in range(n1):
        w.best[i] = w.cert[i]
        w.x[i] = min(max(0.0, w.lb[i]), w.ub[i])
    status = engine.OPTIMAL
    journal.rescue(w, journal.RAY_CHECK, journal.NONE, 0.0)
    if settle(H, w, rho, p, TRUE) == start.ROWS_VIOLATED:
        status = _phase1(H0, w, p, max_iter)
        w.cnt[PHASE1_ITER] += before
        w.cnt[ITER] = iters
    if status != engine.OPTIMAL:
        return status
    if not rules.feasible(w, p.tol_primal):  # the point of the least violation
        return engine.NUMERICAL_ERROR
    certificate.set_ray(w, w.best)
    return engine.UNBOUNDED


@jit_inline
def minimize_with_restart(
    H: Metric,
    H0: FloatArray,
    w: Workspace,
    weights: Weights,
    p: Params,
    max_iter: int,
) -> int:
    """Solve the problem held in ``w`` from the point ``w.x`` (clipped, then made feasible).

    ``H`` is the Hessian (no rows for an LP) and ``H0`` an empty array of the
    same type, the identity metric of Phase I. Returns an engine status code;
    ``w.cert`` holds the Farkas vector (``INFEASIBLE``), the ray
    (``UNBOUNDED``) or the accumulated implicit-equality certificate
    (``OPTIMAL``, already applied to the multipliers).

    A ``NUMERICAL_ERROR`` (a broken factor, a cycle, no Farkas vector) gets
    a restart from the last iterate: the working set is rebuilt from that
    point on fresh numbers, which repairs the drift that long LP steps leave
    in rows the factor had judged dependent. The first attempt uses the weight
    ``weights.first`` (0: ``H`` is solved directly), the restart ``weights.retry``; a second
    restart with ``weights.last`` follows if that is not 0. If the solve
    began with a prediction, the last restart leaves it behind: it starts from the origin. That is
    a candidate too: unless it ends ``OPTIMAL``, the better point of the two is returned.
    ``UNBOUNDED`` needs a feasible point besides the ray. A prediction may follow the ray so far
    (``|x|`` about 1e9) that rounding hides the violation of a row; if no other point is known to be
    feasible (:func:`_known_feasible`), Phase I looks for one (:func:`_feasible_ray`).
    A solve stopped by the iteration limit, the time limit or Ctrl-C keeps its status;
    ``STOPPED_INFEASIBLE`` says whether its point violates a row; after :func:`rules.pull_back`
    that is the case where no feasible point was found before the stop. The
    counters are those of the last attempt; ``RESTART_ITER`` holds the iterations of the
    discarded ones (Phase I included) and ``ATTEMPTS`` the number of attempts.
    """
    w.cnt[RESTART_ITER] = 0
    w.cnt[ATTEMPTS] = 1
    status = engine.NUMERICAL_ERROR
    kept = False  # w.best holds a feasible point of the attempts before
    for attempt in range(4):
        if (attempt == 2 and not weights.last > 0.0) or (
            attempt == 3 and w.cnt[EV_PREDICTION] == 0
        ):
            continue
        if attempt > 0:
            _discard(w)
        if attempt == 3:  # the restarts continued from a predicted point: another start
            kept = rules.feasible(w, p.tol_primal)
            for i in range(n_vars(w)):
                w.best[i] = w.x[i]
                w.x[i] = 0.0
        rho = weights.first
        if attempt == 1:
            rho = weights.retry
        elif attempt == 2:
            rho = weights.last
        if attempt > 0:
            journal.rescue(w, journal.RESTART, w.cnt[ATTEMPTS] - 1, rho)  # the restarts made
        status = _attempt(H, H0, w, rho, p, max_iter, attempt == 0)
        if TRACE:
            print("attempt", attempt, "status", status)
        if status != engine.NUMERICAL_ERROR:
            break
    if (
        kept and status not in (engine.OPTIMAL, engine.UNBOUNDED)
        and not (rules.feasible(w, p.tol_primal) and rules.lowers(H, w, w.best))
    ):  # fmt: skip
        for i in range(n_vars(w)):
            w.x[i] = w.best[i]
        journal.rescue(w, journal.KEEP_BETTER, journal.NONE, 0.0)
        settle(H, w, weights.first, p, FALSE)
        engine.finalize(H, w, 0.0, FALSE)
    if status == engine.UNBOUNDED and not _known_feasible(w, p.tol_primal):
        status = _feasible_ray(H, H0, w, weights.first, p, max_iter)
    if w.cnt[ATTEMPTS] > 1:
        face.invalidate(w)  # the factor holds the weight of a restart, not the next solve's
    stopped = status in (engine.MAX_ITER, engine.TIME_LIMIT, engine.INTERRUPTED)
    w.cnt[STOPPED_INFEASIBLE] = 1 if stopped and not rules.feasible(w, p.tol_primal) else 0
    return status


@jit
def _known_feasible(w: Workspace, tol: float) -> bool:
    """Whether a feasible point is known beyond doubt: ``x``, the last one kept, or the origin."""
    if rules.surely_feasible(w, w.x, tol) or rules.surely_feasible(w, w.safe, tol):
        return True
    for i in range(n_vars(w)):
        w.best[i] = min(max(0.0, w.lb[i]), w.ub[i])
    return rules.surely_feasible(w, w.best, tol)


@jit
def _discard(w: Workspace) -> None:
    """Count the work of an attempt that ended in a numerical error and forget its factor."""
    w.cnt[RESTART_ITER] += w.cnt[PHASE1_ITER] + w.cnt[ITER]
    w.cnt[ATTEMPTS] += 1
    face.invalidate(w)
