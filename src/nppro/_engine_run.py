"""The state of the engine runs of one :class:`~nppro.Solver`, and one run.

:class:`EngineRun` holds what every solve loop needs: the workspace, the scaled Hessian, the
scaling, the proximal weights, the tolerances and the output buffers. :meth:`EngineRun.run`
solves the problem that the workspace holds now and measures the result in the units of the user's
problem (:func:`nppro._core.solve.solve`). The loops for penalized bounds and soft rows call it
repeatedly.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from nppro._typing import FloatArray
from nppro.core import (
    Params,
    Penalties,
    RowFactor,
    Workspace,
    face,
    ldl,
    metric,
    penalty,
    settings,
    setup,
    solve,
    workspace,
)
from nppro.options import Options
from nppro.problem import Matrix

SUBOPTIMAL = solve.SUBOPTIMAL  # the status code that no engine run has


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
        # largest of these factors (solve.solve checks the unscaled residuals)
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
        self._counts = np.zeros(solve.N_COUNTS, dtype=np.int64)
        self.metric_version = 0  # changes of H, which a checkpoint does not hold
        self.clear()

    def _make_raw(self, presolved: bool) -> None:
        """Set the buffers the engine writes: the outputs, or those of the reduced problem."""
        if presolved:
            n, mr, dt = self.n, self.w.lbA.size, self.dtype
            self.raw_lam_x = np.zeros(n, dtype=dt)
            self.raw_lam_A = np.zeros(mr, dtype=dt)
            self.raw_cert = np.zeros(n + mr, dtype=dt)
        else:
            self.raw_lam_x, self.raw_lam_A, self.raw_cert = (
                self.lam_x_out, self.lam_A_out, self.cert_out
            )  # fmt: skip
        self._output = solve.Output(
            self.D, self.E, self.c, self.x_out, self.raw_lam_x, self.raw_lam_A, self.raw_cert,
            self.ws_out, not presolved,
        )  # fmt: skip

    def clear(self) -> None:
        """Forget the results of earlier runs."""
        self.residuals = (math.inf, math.inf, math.inf)
        self._scales = (math.inf, math.inf)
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
        new._counts = np.zeros_like(self._counts)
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
        """Choose the proximal weights for ``H`` and the iteration limit that depends on them.

        Called when the factor is empty (``NF = K = 0``: a fresh workspace, or after
        ``face.invalidate``), so ``W`` and ``perm`` are scratch; or with ``scratch``, which
        allocates its own. ``definite``: ``H`` is known to be solved directly.
        """
        if self.H is not self.H0:
            perm, W = self.w.perm, self.w.W
            if scratch:
                perm = np.empty_like(perm)
                W = np.empty((0, 0) if definite else (self.n + 1,) * 2, W.dtype)
            kind, self.scale, first, retry, last = solve.choose_weights(
                self.H, perm, W, self.opts._weight_rule(self.dtype), self.scale, definite
            )
            if kind == solve.NONCONVEX:
                raise ValueError(
                    "H is not positive semidefinite: it has an eigenvalue below "
                    f"-{retry:.3g} (prox_rho times the largest entry of H); only convex "
                    "problems are supported"
                )
            self.rho, self.rho_retry, self.rho_last = first, retry, last
        self.max_iter = self.opts._iteration_limit(self.n, self.w.lbA.size, proximal=self.rho > 0.0)

    # ------------------------------------------------------------------ one run
    def run(self) -> int:
        """Solve from ``w.x`` and measure the result in the units of the problem."""
        self._counts.fill(0)
        code, measures = solve.solve(
            self.H, self.H0, self.w, (self.rho, self.rho_retry, self.rho_last), self.run_params,
            self.max_iter, *self.tol_user, self._output, self._counts,
        )  # fmt: skip
        return self._take(code, measures, 0.0)

    def run_penalized(self, P: Penalties) -> int:
        """As :meth:`run`, with bounds that may be violated at a price."""
        self._counts.fill(0)
        code, measures, cost = penalty.minimize(
            self.H, self.H0, self.w, P, (self.rho, self.rho_retry, self.rho_last), self.run_params,
            self.max_iter, *self.tol_user, self._output, self._counts,
        )  # fmt: skip
        return self._take(code, measures, cost)

    def _take(self, code: int, measures: solve.Measures, cost: float) -> int:
        """Keep the measures of a result; ``cost`` is the part of the penalties."""
        primal, dual, gap, dual_scale, gap_scale, self.obj, self.has_cert = measures
        self.residuals = (primal, dual, gap)
        self._scales = (dual_scale, gap_scale)
        self.counts = tuple(self._counts.tolist())  # type: ignore[assignment]
        if self.ls is not None or self.rows is not None:
            self.obj = self._fit_objective() + cost
        self.inaccuracy = self._inaccuracy() if code == SUBOPTIMAL else ""
        return code

    def _fit_objective(self) -> float:
        """Objective of least squares from its data: the core knows it up to a constant."""
        x: FloatArray = self.x_out.astype(np.float64)
        # the current f (update may have changed it), unscaled exactly: powers of two
        f = self.w.f[: self.n].astype(np.float64) / (self.c * self.D.astype(np.float64))
        if self.ls is not None:
            res = self.ls[0].astype(np.float64) @ x - self.ls[1].astype(np.float64)
            return 0.5 * float(res @ res) + float(f @ x)
        assert self.rows is not None
        return self.rows.cost(x) + float(f @ x)

    def _inaccuracy(self) -> str:
        """Say which residual misses its tolerance."""
        (tol, rel), (_, dual, gap) = self.tol_user, self.residuals
        limits = [tol + rel * scale for scale in self._scales]
        if dual / limits[0] >= gap / limits[1]:
            name, value, limit = "dual residual (stationarity)", dual, limits[0]
        else:
            name, value, limit = "duality gap", gap, limits[1]
        return (
            f"optimal for the working precision, but the {name} is {value:.2e} against the "
            f"tolerance {limit:.2e}: the problem is too badly scaled for that tolerance"
        )

    def exhausted(self) -> bool:
        """Whether the solve has used ``Options.max_iter``."""
        return bool(self.w.cnt[workspace.EV_SOLVES] >= self.run_params.max_solves)
