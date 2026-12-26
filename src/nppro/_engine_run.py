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
    engine,
    face,
    ldl,
    measure,
    metric,
    penalty,
    prox,
    refinement,
    scaling,
    settings,
    setup,
    workspace,
)
from nppro.options import Options
from nppro.problem import Matrix

#: The measures of a solver that has no result.
NO_RESULT = measure.Measures(math.inf, math.inf, math.inf, 0.0, 0.0, math.inf)


class EngineRun:
    """Workspace, settings and results of the engine runs of one solver (module docstring)."""

    def __init__(
        self, opts: Options, w: Workspace, H: metric.Metric, H0: FloatArray, scale: scaling.Scaling,
        *, presolved: bool, m: int,
    ) -> None:  # fmt: skip
        """``H`` and ``w`` hold the data scaled by ``scale``; ``m`` is the problem's rows.

        ``presolved``: the engine then writes multipliers and certificate of the reduced problem
        to the ``raw`` buffers, from which the caller fills the outputs.
        """
        dt = w.f.dtype.type
        n = scale.D.size
        self.opts, self.w, self.H, self.H0, self.scaling = opts, w, H, H0, scale
        self.D, self.E, self.c = scale
        self.n, self.dtype = n, dt
        # least squares: the data (C, d) or the factor of its rows, for the objective
        self.ls: tuple[Matrix, FloatArray] | None = None
        self.rows: RowFactor | None = None
        self.tol_p = opts._internal_primal_tolerance(dt)
        self.tau = settings.FACE_TAU_DEP[dt.__name__]
        self.weights = prox.Weights(0.0, 0.0, 0.0)
        self.unit = 0.0  # max|H|, the unit of the proximal weights
        # the engine tests scaled residuals; a stationarity residual r̃_i is r̃_i / (c·D_i)
        # in the units of the problem, so the absolute tolerance is converted with the
        # largest of these factors (the refinement checks the unscaled residuals)
        tol_d = opts._dual_tolerance(dt)
        to_scaled = min(1.0, float(self.c * np.min(self.D))) if n else 1.0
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
        """Set the buffers the engine writes: the outputs, or those of the reduced problem.

        Those of a reduced problem have no working set: postsolve reads that of the workspace.
        """
        n, mr, dt = self.n, self.w.lbA.size, self.dtype
        self.raw = measure.Output(
            self.x_out, self.lam_x_out, self.lam_A_out, self.cert_out, self.ws_out
        )
        if presolved:
            self.raw = measure.Output(
                self.x_out, np.zeros(n, dt), np.zeros(mr, dt), np.zeros(n + mr, dt),
                np.zeros(0, np.int8),
            )  # fmt: skip

    def clear(self) -> None:
        """Forget the results of earlier runs."""
        self.quality = NO_RESULT
        self.obj = math.inf  # of the problem (self.quality.objective: of the engine's)
        self.has_cert = False
        self.inaccuracy = ""  # message of Status.SUBOPTIMAL
        self.counts = refinement.Counts(0, 0, 0, 0, 0)

    def fork(self) -> EngineRun:
        """Return the state of another solver of the same problem: own workspace and outputs."""
        new = copy.copy(self)
        new.w, new.H = self.w.fork(), metric.fork(self.H)
        if self.rows is not None:
            new.rows = self.rows.copy()
        new.x_out = np.zeros_like(self.x_out)
        new.ws_out = np.zeros_like(self.ws_out)
        new.cert_out = np.zeros_like(self.cert_out)
        new.lam_x_out = np.zeros_like(self.lam_x_out)
        new.lam_A_out = np.zeros_like(self.lam_A_out)
        new._make_raw(self.raw.cert is not self.cert_out)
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

    # ------------------------------------------------------------------ the quadratic term
    @property
    def is_lp(self) -> bool:
        """Whether the problem has no quadratic term."""
        return self.H is self.H0

    def fit_rows(self, R: RowFactor) -> None:
        """Make the least-squares rows in ``R`` the Hessian."""
        self.metric_version += 1
        face.invalidate(self.w)
        self.set_metric(setup.triangular_metric(R, self.dtype))

    def replace_rows(self, R: RowFactor) -> None:
        """Take the rows of ``R`` as the least-squares problem; the data ``(C, d)`` are dropped."""
        self.rows, self.ls = R, None
        self.fit_rows(R)

    def set_target(self, d: FloatArray) -> None:
        """Replace the target ``d`` of least squares."""
        assert self.ls is not None
        assert isinstance(self.H, metric.Factor)
        C = self.ls[0]
        setup.set_target(self.H, C, d, self.D, self.c)
        self.ls = (C, d)

    def replace_hessian(self, H: FloatArray | data.Csr, *, definite: bool = False) -> bool:
        """Make ``H`` (scaled) the Hessian; if it is not convex, ``ValueError`` and no change.

        ``definite``: known to be positive definite enough for a direct solve. Returns whether
        the weight in the factor is still the right one.
        """
        weight = self.weights.first
        self.set_metric(H, definite=definite, scratch=True)
        self.metric_version += 1
        if self.weights.first != weight:
            face.invalidate(self.w)
        return self.weights.first == weight

    def set_metric(
        self, H: metric.Metric, *, definite: bool = False, scratch: bool = False
    ) -> None:
        """Make ``H`` (scaled) the Hessian; choose its proximal weights and the iteration limit.

        ``ValueError`` if ``H`` is not convex (:func:`prox.choose_weights`); nothing changes then.
        The face factor must be empty (``NF = K = 0``: a fresh workspace, or after
        ``face.invalidate``), so that ``W`` and ``perm`` are scratch; ``scratch`` allocates others.
        ``definite``: ``H`` is known to be positive definite enough to be solved directly.
        """
        w, opts = self.w, self.opts
        if H is not self.H0:  # not an LP
            perm, W = w.perm, w.W
            if scratch and not definite:
                perm, W = np.empty_like(perm), np.empty((self.n + 1,) * 2, W.dtype)
            weights, unit, convex = prox.choose_weights(
                H, opts._proximal_weights(self.dtype), opts._direct_margin(self.dtype),
                opts.prox_rho is not None, self.unit, definite, perm, W,
            )  # fmt: skip
            if not convex:
                raise ValueError(
                    "H is not positive semidefinite: it has an eigenvalue below "
                    f"-{weights.retry:.3g} (prox_rho times the largest entry of H); only convex "
                    "problems are supported"
                )
            self.weights, self.unit = weights, unit
        self.H = H
        self.max_iter = opts._iteration_limit(self.n, w.lbA.size, proximal=self.weights.first > 0.0)

    # ------------------------------------------------------------------ one run
    def run(self) -> int:
        """Solve from ``w.x`` in one compiled call and take its report; return the code."""
        code, self.quality, self.has_cert, self.counts = refinement.minimize_refined(
            self.H, self.H0, self.w, self.weights, self.run_params, self.max_iter, self.scaling,
            self.raw, *self.tol_user,
        )  # fmt: skip
        self.obj = self.quality.objective
        if self.ls is not None or self.rows is not None:
            self.obj = self._fit_objective()
        self.inaccuracy = self._describe_miss() if code == engine.SUBOPTIMAL else ""
        return code

    def run_penalized(self, P: penalty.Penalties) -> int:
        """As :meth:`run`, with bounds that may be crossed at a price (:func:`penalty.minimize`)."""
        report, shift, cost = penalty.minimize(
            self.H, self.H0, self.w, P, self.weights, self.run_params, self.max_iter,
            self.scaling, self.raw, *self.tol_user,
        )  # fmt: skip
        code, self.quality, self.has_cert, self.counts = report
        self.obj = self.quality.objective + shift
        if self.ls is not None or self.rows is not None:
            self.obj = self._fit_objective() + cost
        self.inaccuracy = self._describe_miss() if code == engine.SUBOPTIMAL else ""
        return code

    def _fit_objective(self) -> float:
        """Return the objective of least squares from the data: the engine's leaves out ``d``."""
        x: FloatArray = self.x_out.astype(np.float64)
        # the current f (update may have changed it), unscaled exactly: powers of two
        f = self.w.f[: self.n].astype(np.float64) / (self.c * self.D.astype(np.float64))
        if self.ls is not None:
            C, d = self.ls[0].astype(np.float64), self.ls[1].astype(np.float64)
            res = C @ x - d
            return 0.5 * float(res @ res) + float(f @ x)
        assert self.rows is not None
        return self.rows.cost(x) + float(f @ x)

    def _describe_miss(self) -> str:
        """Return the message of ``Status.SUBOPTIMAL``: which term limits, and by how much."""
        q = self.quality
        tol, rel = self.tol_user
        dual_miss, gap_miss = refinement.misses(q, tol, rel)
        if dual_miss >= gap_miss:
            name, value, limit = "dual residual (stationarity)", q.dual, tol + rel * q.dual_scale
        else:
            name, value, limit = "duality gap", q.gap, tol + rel * q.gap_scale
        return (
            f"optimal for the working precision, but the {name} is {value:.2e} against the "
            f"tolerance {limit:.2e}: the problem is too badly scaled for that tolerance"
        )

    def exhausted(self) -> bool:
        """Whether the solve has used ``Options.max_iter``."""
        return bool(self.w.cnt[workspace.EV_SOLVES] >= self.run_params.max_solves)
