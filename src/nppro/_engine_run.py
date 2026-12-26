"""The state of the engine runs of one :class:`~nppro.Solver`, and one run.

:class:`EngineRun` holds what every solve loop needs: the workspace, the scaled Hessian, the
scaling, the proximal weights, the tolerances and the output buffers. :meth:`EngineRun.run`
makes one engine run, checks its result in the units of the problem and refines it if needed.
The loops for penalized bounds and soft rows call it repeatedly.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from nppro._typing import FloatArray
from nppro.core import (
    Params,
    RowFactor,
    Workspace,
    data,
    driver,
    engine,
    face,
    ldl,
    measure,
    metric,
    settings,
    setup,
    workspace,
)
from nppro.options import Options
from nppro.problem import Matrix

# Status code of EngineRun only (the engine never returns it): an optimal solve whose unscaled
# residuals still miss the tolerances after the refinement (EngineRun.refine).
SUBOPTIMAL = -1


class EngineRun:
    """Workspace, settings and results of the engine runs of one solver (module docstring)."""

    def __init__(
        self, opts: Options, w: Workspace, H: metric.Metric, H0: FloatArray, D: FloatArray,
        E: FloatArray, c: float, *, presolved: bool, m: int,
    ) -> None:  # fmt: skip
        """``H`` and ``w`` hold the scaled data; ``m`` is the number of rows of the problem.

        ``presolved``: the engine then writes multipliers and certificate of the reduced problem
        to the ``raw`` buffers, from which the caller fills the outputs.
        """
        dt = w.f.dtype.type
        n = D.size
        self.opts, self.w, self.H, self.H0, self.D, self.E, self.c = opts, w, H, H0, D, E, c
        self.n, self.dtype = n, dt
        # least squares: the data (C, d) or the factor of its rows, for the objective
        self.ls: tuple[Matrix, FloatArray] | None = None
        self.rows: RowFactor | None = None
        self.tol_p = opts._internal_primal_tolerance(dt)
        self.tau = settings.FACE_TAU_DEP[dt.__name__]
        self.rho = 0.0
        self.rho_retry = 0.0
        self.rho_last = 0.0
        self.scale = 0.0  # max|H|, the unit of the proximal weights
        # the engine tests scaled residuals; a stationarity residual r̃_i is r̃_i / (c·D_i)
        # in the units of the problem, so the absolute tolerance is converted with the
        # largest of these factors (EngineRun.refine checks the unscaled residuals)
        tol_d = opts._dual_tolerance(dt)
        to_scaled = min(1.0, float(c * np.min(D))) if n else 1.0
        self.tol_user = (tol_d, opts._relative_tolerance(dt))
        self.params = Params(
            tau_dep=self.tau,
            tol_primal=self.tol_p,
            tol_dual=tol_d * to_scaled,
            tol_rel=opts._relative_tolerance(dt),
            gamma_x=float(opts.gamma_x),
            gamma_y=float(opts.gamma_y),
            refactor_every=2**62 if opts.refactor_every is None else int(opts.refactor_every),
            predict=bool(opts.predict),
            prox_floor=opts._shrink_floor(dt),
            max_solves=workspace.NO_LIMIT if opts.max_iter is None else opts.max_iter,
        )
        self.run_params = self.params
        # output buffers (the result holds read-only views of them)
        self.x_out = np.zeros(n, dtype=dt)
        self.ws_out = np.zeros(n + m, dtype=np.int8)
        self.cert_out = np.zeros(n + m, dtype=dt)
        self.lam_x_out = np.zeros(n, dtype=dt)
        self.lam_A_out = np.zeros(m, dtype=dt)
        self._make_raw(presolved)
        self.metric_version = 0  # changes of H, which a checkpoint does not hold
        self.clear()

    def _make_raw(self, presolved: bool) -> None:
        """Set the buffers the engine writes: the outputs, or those of the reduced problem."""
        if not presolved:
            self.raw_lam_x, self.raw_lam_A, self.raw_cert = (
                self.lam_x_out, self.lam_A_out, self.cert_out
            )  # fmt: skip
            return
        n, mr, dt = self.n, self.w.lbA.size, self.dtype
        self.raw_lam_x = np.zeros(n, dtype=dt)
        self.raw_lam_A = np.zeros(mr, dtype=dt)
        self.raw_cert = np.zeros(n + mr, dtype=dt)

    def clear(self) -> None:
        """Forget the results of earlier runs."""
        self.residuals = (math.inf, math.inf, math.inf)
        self.scales = (0.0, 0.0)  # what the relative tolerance multiplies: dual residual, gap
        self.obj = math.inf
        self.has_cert = False
        self.inaccuracy = ""  # message of Status.SUBOPTIMAL
        self.counts = (0, 0, 0, 0, 0)

    def fork(self, w: Workspace, H: metric.Metric) -> EngineRun:
        """Return the state for another workspace ``w`` of the same problem, with own outputs."""
        new = copy.copy(self)
        new.w, new.H = w, H
        new.x_out = np.zeros_like(self.x_out)
        new.ws_out = np.zeros_like(self.ws_out)
        new.cert_out = np.zeros_like(self.cert_out)
        new.lam_x_out = np.zeros_like(self.lam_x_out)
        new.lam_A_out = np.zeros_like(self.lam_A_out)
        new._make_raw(self.raw_cert is not self.cert_out)
        new.clear()
        new.run_params = self.params
        return new

    def plan(self) -> None:
        """Choose sparse or dense Newton systems for the prediction, for the present matrices."""
        w = self.w
        if not self.opts.predict:
            return
        plan = ldl.make_plan(self.H, w.A, self.n, w.W.size)
        if plan.size or w.plan.size:  # a new workspace tuple costs more than a plan that is empty
            self.w = w._replace(plan=plan)

    # ------------------------------------------------------------------ proximal weights
    def replace_metric(self, R: RowFactor) -> None:
        """Make the least-squares rows in ``R`` the Hessian."""
        self.H = setup.triangular_metric(R, self.dtype)
        self.metric_version += 1
        face.invalidate(self.w)
        self.set_weights()

    def set_weights(self, *, definite: bool = False, scratch: bool = False) -> None:
        """Set the proximal weights of ``H`` and the iteration limit that depends on them."""
        if self.H is not self.H0:
            self.rho, self.rho_retry, self.rho_last = self.proximal_weights(definite, scratch)
        self.max_iter = self.opts._iteration_limit(self.n, self.w.lbA.size, proximal=self.rho > 0.0)

    def proximal_weights(self, definite: bool, scratch: bool) -> tuple[float, float, float]:
        """Return the proximal weights of the three attempts (:func:`driver.minimize_with_restart`).

        ``(0, ρ_1, ρ_2)`` if ``H`` is solved directly, else ``(ρ_1, ρ_2, ρ_3)``; the weights are
        ``Options._proximal_weights`` times ``max|H|``, ``ρ_1`` the small one, and
        ``ρ_3 = Options._last_weight·max|H|`` (0: no third attempt). Two Cholesky
        attempts on the workspace (ROADMAP D12): ``H + ρ_2 I`` decides whether ``H`` is convex
        to within the tolerance (``ValueError`` if it is not), ``H − δ·max|H|·I`` whether it
        is positive definite enough to be solved without a proximal term
        (``Options._direct_margin``; a numerical error falls back to the proximal loop). A
        given ``prox_rho`` asks for ``δ·max|H| = ρ/100``. A least-squares factor has a test of its
        own (``FACTOR_DIRECT_MARGIN``), and its proximal loop ends without the weight
        (:func:`prox.finish_fit`).

        Called when the factor is empty (``NF = K = 0``: a fresh workspace, or after
        ``face.invalidate``), so ``W`` and ``perm`` are scratch; or with ``scratch``, which
        allocates its own. ``definite`` skips both attempts: ``H`` is solved directly.
        """
        w = self.w
        if isinstance(self.H, metric.Factor):
            scale = float(np.max(self.H.cn))  # max|CᵀC| is on the diagonal
        else:
            scale = data.max_abs(self.H)
        # no row is left in the fit (H = 0): the proximal term keeps the size it had
        scale = self.scale = scale or self.scale
        first, rho = (r * scale for r in self.opts._proximal_weights(self.dtype))
        rho = max(first, rho)
        factor = isinstance(self.H, metric.Factor)
        delta = None if factor else self.opts._direct_margin(self.dtype)
        margin = settings.DIRECT_MARGIN_GIVEN * rho if delta is None else delta * scale
        if definite:
            kind = 0
        elif scratch:
            kind = metric.definiteness(
                self.H,
                np.empty_like(w.perm),
                -margin,
                rho,
                np.empty((self.n + 1,) * 2, w.W.dtype),
            )
        else:
            kind = metric.definiteness(self.H, w.perm, -margin, rho, w.W)
        strict, convex = kind == 0, kind <= 1
        if not convex:
            raise ValueError(
                "H is not positive semidefinite: it has an eigenvalue below "
                f"-{rho:.3g} (prox_rho times the largest entry of H); only convex "
                "problems are supported"
            )
        if not strict:
            return first, rho, self.opts._last_weight(self.dtype) * scale
        if factor:
            return 0.0, rho, 0.0  # direct, the proximal weight for a restart (a dependent face)
        if delta is None:
            return 0.0, 0.0, 0.0
        return 0.0, first, rho

    # ------------------------------------------------------------------ one run
    def run(self) -> int:
        """Run the engine from ``w.x`` and check its result in the units of the problem."""
        code = driver.minimize_with_restart(
            self.H, self.H0, self.w, self.rho, self.rho_retry, self.rho_last,
            self.run_params, self.max_iter,
        )  # fmt: skip
        self.counts = self.read_counts()
        scales = self.finish(code)
        return self.refine(scales) if code == engine.OPTIMAL else code

    def finish(self, code: int) -> tuple[float, float]:
        """Unscale the solution into the output buffers and measure it (one compiled call).

        Stores the residuals, the objective and whether the certificate is non-zero; returns
        the scales ``(dual_scale, gap_scale)`` of the relative tolerance.
        """
        w = self.w
        presolved = self.raw_cert is not self.cert_out
        out = (self.raw_lam_x, self.raw_lam_A, self.raw_cert)
        primal, dual, gap, dscale, gscale, obj, has_cert = measure.write_outputs(
            self.H, w, self.D, self.E, self.c, code == engine.UNBOUNDED, self.x_out, out[0],
            out[1], out[2], self.ws_out, not presolved,
        )  # fmt: skip
        self.residuals = (primal, dual, gap)
        self.scales = (dscale, gscale)
        self.obj = obj
        if self.ls is not None:  # the engine's objective omits the terms of d: use the data
            C, d = self.ls[0].astype(np.float64), self.ls[1].astype(np.float64)
            x = self.x_out.astype(np.float64)
            # the current f (update may have changed it), unscaled exactly: powers of two
            f = w.f[: self.n].astype(np.float64) / (self.c * self.D.astype(np.float64))
            res = C @ x - d
            self.obj = 0.5 * float(res @ res) + float(f @ x)
        elif self.rows is not None:
            x64: FloatArray = self.x_out.astype(np.float64)
            f = w.f[: self.n].astype(np.float64) / (self.c * self.D.astype(np.float64))
            self.obj = self.rows.cost(x64) + float(f @ x64)
        self.has_cert = has_cert
        return dscale, gscale

    def refine(self, scales: tuple[float, float]) -> int:
        """Check an optimal result in the units of the problem; tighten and re-solve if needed.

        The engine stops on the residuals of the scaled problem. Their unscaled values
        (``measure.write_outputs``) are compared with the tolerances of :class:`Options`; if
        the stationarity or the duality gap misses, the solve is repeated from the current
        point and working set with the dual tolerances divided by ``REFINE_MARGIN`` times the
        miss (at least by ``REFINE_CUT``), at most ``REFINE_TRIES`` times, and only while each
        attempt divides the miss by ``REFINE_GAIN`` (it cannot go below the rounding floor of
        the problem). A refinement that does not end optimal is undone by one more solve with
        the original tolerances.

        Returns ``engine.OPTIMAL`` if the unscaled residuals meet the tolerances, else
        ``SUBOPTIMAL`` (the point is optimal for the working precision but the
        tolerance is below the rounding floor of this problem) with the limiting term in
        ``self.inaccuracy``. The primal residual is not part of this check: the engine
        enforces it on the unscaled bounds.
        """
        p = self.run_params
        tol, rel = self.tol_user
        params = p
        miss = math.inf
        self.inaccuracy = ""
        for attempt in range(settings.REFINE_TRIES + 1):
            dual_ratio, gap_ratio = self.misses(scales)
            ratio = max(dual_ratio, gap_ratio)
            if ratio <= 1.0:
                return engine.OPTIMAL
            if attempt == settings.REFINE_TRIES or ratio > miss / settings.REFINE_GAIN:
                break  # out of attempts, or the last one did not help: the rounding floor
            miss = ratio
            # the scaled thresholds that would meet the unscaled ones, with a margin
            factor = min(1.0 / settings.REFINE_CUT, 1.0 / (settings.REFINE_MARGIN * ratio))
            params = params._replace(
                tol_dual=params.tol_dual * factor, tol_rel=params.tol_rel * factor
            )
            # the full budget: a refinement that cycles is stopped by the exact cycle
            # detection (cycle.py), not by a guessed iteration count
            code = driver.minimize_with_restart(
                self.H, self.H0, self.w, self.rho, self.rho_retry, self.rho_last,
                params, self.max_iter,
            )  # fmt: skip
            self.add_counts()
            if code in (engine.INTERRUPTED, engine.TIME_LIMIT) or (
                code == engine.MAX_ITER and self.exhausted()
            ):
                # the user's stop applies to the refinement too: do not run another solve
                # (it could end before it looks at the flag and hide the stop)
                self.finish(code)
                return code
            if code != engine.OPTIMAL:
                # undo the refinement with the original tolerances, then judge that result
                code = driver.minimize_with_restart(
                    self.H,
                    self.H0,
                    self.w,
                    self.rho,
                    self.rho_retry,
                    self.rho_last,
                    p,
                    self.max_iter,
                )
                self.add_counts()
                scales = self.finish(code)
                if code != engine.OPTIMAL:
                    return code
                dual_ratio, gap_ratio = self.misses(scales)
                if max(dual_ratio, gap_ratio) <= 1.0:
                    return engine.OPTIMAL
                break
            scales = self.finish(code)
        _, dual, gap = self.residuals
        dscale, gscale = scales
        if dual_ratio >= gap_ratio:
            name, value, limit = "dual residual (stationarity)", dual, tol + rel * dscale
        else:
            name, value, limit = "duality gap", gap, tol + rel * gscale
        self.inaccuracy = (
            f"optimal for the working precision, but the {name} is {value:.2e} against the "
            f"tolerance {limit:.2e}: the problem is too badly scaled for that tolerance"
        )
        return SUBOPTIMAL

    def exhausted(self) -> bool:
        """Whether the solve has used ``Options.max_iter``."""
        return bool(self.w.cnt[workspace.EV_SOLVES] >= self.run_params.max_solves)

    def misses(self, scales: tuple[float, float]) -> tuple[float, float]:
        """How far the stationarity and the duality gap miss their tolerances (≤ 1: met)."""
        tol, rel = self.tol_user
        _, dual, gap = self.residuals
        dscale, gscale = scales
        return dual / (tol + rel * dscale), gap / (tol + rel * gscale)

    def read_counts(self) -> tuple[int, int, int, int, int]:
        """Return the counters of the last engine run of the solve (its last attempt).

        ``(iterations, passes, Phase I iterations, iterations of discarded attempts,
        restarts)``. The factor updates and rebuilds are totals over all runs of the solve
        (``TOTAL_*``, added by the engine).
        """
        c, at = self.w.cnt, workspace
        return (int(c[at.ITER]), int(c[at.OUTER_ITER]), int(c[at.PHASE1_ITER]),
                int(c[at.RESTART_ITER]), int(c[at.ATTEMPTS]) - 1)  # fmt: skip

    def add_counts(self) -> None:
        """Add the counters of a refinement solve to those of the solve it refines."""
        self.counts = tuple(  # type: ignore[assignment]
            a + b for a, b in zip(self.counts, self.read_counts(), strict=True)
        )
