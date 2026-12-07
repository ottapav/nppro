"""One solve: feasible start, Phase I if needed, then the proximal loop (ROADMAP §6.5, §6.6).

The driver adds no algorithm of its own. Phase I is an LP posed in the same
workspace (κ as an extra variable) and run through :func:`engine.run` with the
identity metric; its working set seeds the main run, which is the proximal loop of
:mod:`nppro._core.prox` (one pass when ``ρ = 0``). Statuses that claim
infeasibility or unboundedness carry a verified certificate (§6.7).
"""

from __future__ import annotations

from nppro._core import certificate, engine, face, prox, start
from nppro._core._jit import jit
from nppro._core.workspace import ITER, OUTER_ITER, PHASE1_ITER, Workspace
from nppro._typing import FloatArray


@jit
def _solve_once(
    H: FloatArray,
    H0: FloatArray,
    w: Workspace,
    rho: float,
    tau_dep: float,
    tol_primal: float,
    tol_dual: float,
    gamma_x: float,
    gamma_y: float,
    max_iter: int,
    refactor_every: int,
) -> int:
    """One pass of :func:`solve`."""
    n = w.W.shape[0] - 1
    certificate.clear(w)
    w.cnt[PHASE1_ITER] = 0
    w.cnt[OUTER_ITER] = 0
    for i in range(w.fk.shape[0]):
        w.fk[i] = w.f[i]
    if not start.box_start(w, n, tol_primal):
        return engine.INFEASIBLE
    rows = start.row_start(w, tol_primal)
    if rows == start.ROWS_INCONSISTENT:
        return engine.INFEASIBLE
    if rows == start.ROWS_INFEASIBLE:
        return engine.INFEASIBLE if certificate.farkas_ok(w, tol_primal) else engine.NUMERICAL_ERROR
    if rows == start.ROWS_VIOLATED:
        start.phase1_setup(w, tol_primal)
        face.invalidate(w)
        status = engine.run(
            H0, w, 0.0, tau_dep, tol_primal, tol_dual, gamma_x, gamma_y, max_iter, refactor_every
        )
        w.cnt[PHASE1_ITER] = w.cnt[ITER]
        feasible = status == engine.OPTIMAL and start.phase1_feasible(w, tol_primal)
        if status == engine.OPTIMAL and not feasible:
            certificate.fill_multipliers(w)
            status = (
                engine.INFEASIBLE
                if certificate.farkas_ok(w, tol_primal)
                else engine.NUMERICAL_ERROR
            )
        start.phase1_restore(w)
        if not feasible:
            return status
        face.invalidate(w)
    status = prox.run(
        H, w, rho, tau_dep, tol_primal, tol_dual, gamma_x, gamma_y, max_iter, refactor_every
    )
    if status == engine.OPTIMAL and not certificate.is_zero(w):
        certificate.repair(w)
    return status


@jit
def solve(
    H: FloatArray,
    H0: FloatArray,
    w: Workspace,
    rho: float,
    rho_retry: float,
    tau_dep: float,
    tol_primal: float,
    tol_dual: float,
    gamma_x: float,
    gamma_y: float,
    max_iter: int,
    refactor_every: int,
) -> int:
    """Solve the problem held in ``w`` from the point ``w.x`` (clipped, then made feasible).

    ``H`` is the Hessian (no rows for an LP) and ``H0`` an empty array of the
    same type, the identity metric of Phase I. Returns an engine status code;
    ``w.cert`` holds the Farkas vector (``INFEASIBLE``), the ray
    (``UNBOUNDED``) or the accumulated implicit-equality certificate
    (``OPTIMAL``, already applied to the multipliers).

    A ``NUMERICAL_ERROR`` (a failed check at the end, a broken factor) gets
    one restart from the last iterate: the working set is rebuilt from that
    point on fresh numbers, which repairs the drift that long LP steps leave
    in rows the factor had judged dependent. The restart uses the proximal
    weight ``rho_retry``, normally the larger and better conditioned one
    (``rho`` is the first attempt's: few proximal passes, but a subproblem
    that is closer to singular). The counters are those of the last pass.
    """
    status = _solve_once(
        H, H0, w, rho, tau_dep, tol_primal, tol_dual, gamma_x, gamma_y, max_iter, refactor_every
    )
    if status == engine.NUMERICAL_ERROR:
        face.invalidate(w)
        status = _solve_once(
            H, H0, w, rho_retry, tau_dep, tol_primal, tol_dual, gamma_x, gamma_y, max_iter,
            refactor_every,
        )  # fmt: skip
    return status
