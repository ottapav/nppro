"""The state of the engine runs of one :class:`~nppro.Solver`, and one run.

:class:`EngineRun` holds what every solve needs: the workspace, the scaled Hessian, the
scaling, the proximal weights, the tolerances and the output buffers. :meth:`EngineRun.run`
and its variants for penalized bounds and soft rows make one compiled call and take its report.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from nppro.convex.options import Options
from nppro.convex.problem import Matrix, to_dense
from nppro.core import (
    data,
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
    soft,
    workspace,
)
from nppro.core.arrays import FloatArray
from nppro.core.rows import RowFactor
from nppro.core.workspace import Params, Workspace

#: The measures of a solver that has no result.
NO_RESULT = measure.Measures(math.inf, math.inf, math.inf, math.inf, 0.0, 0.0, math.inf)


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
        self.has_hessian = H is not H0  # the problem had one at setup: it can take another
        self.sparse_hessian = isinstance(H, data.Csr)
        self.D, self.E, self.c = scale
        self.n, self.dtype = n, dt
        # least squares: the data (C, d), for a new target or new rows, or the factor of its rows
        self.ls: tuple[Matrix, FloatArray] | None = None
        self.rows: RowFactor | None = None
        self.tol_p = opts._internal_primal_tolerance(dt)
        self.tau = settings.FACE_TAU_DEP[dt.__name__]
        self.weights = prox.Weights(0.0, 0.0, 0.0)
        self.unit = 1.0  # max|H|, the unit of the proximal weights (1: a fit of zero rows)
        # the engine tests scaled residuals; a stationarity residual r̃_i is r̃_i / (c·D_i)
        # in the units of the problem, so the absolute tolerance is converted with the
        # largest of these factors (the refinement checks the unscaled residuals)
        tol_d = opts._dual_tolerance(dt)
        to_scaled = min(1.0, float(self.c * np.min(self.D))) if n else 1.0
        self.wanted = refinement.Tolerances(
            opts._primal_tolerance(dt), tol_d, opts._relative_tolerance(dt)
        )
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
        self.policy = prox.Policy(
            relative=opts._proximal_weights(dt),
            margin=opts._direct_margin(dt),
            given=opts.prox_rho is not None,
            limit=opts._iteration_limit(n, w.lbA.size),
            proximal_limit=opts._iteration_limit(n, w.lbA.size, proximal=True),
        )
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
        self.obj = math.inf  # of the problem (self.quality.objective: without the penalties)
        self.has_cert = False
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
        """Whether the problem has no quadratic term now: none was given, or the new one is 0."""
        return self.H is self.H0

    def fit_rows(self, R: RowFactor) -> None:
        """Make the least-squares rows in ``R`` the Hessian."""
        self.change_metric(setup.triangular_metric(R, self.dtype))

    def change_metric(self, H: metric.Factor) -> None:
        """Make the fit ``H`` the Hessian and drop the face factor of the old one."""
        self.metric_version += 1
        face.invalidate(self.w)
        self.set_metric(H)

    def replace_rows(self, R: RowFactor) -> None:
        """Take the rows of ``R`` as the least-squares problem; the data ``(C, d)`` are dropped."""
        self.rows, self.ls = R, None
        self.fit_rows(R)

    def replace_fit(self, C: Matrix, d: FloatArray) -> None:
        """Take ``(C, d)`` as the least-squares problem, in the scaling of the solver."""
        self.rows, self.ls = None, (C, d)
        self.change_metric(setup.factor_metric(to_dense(C, "C"), d, self.D, self.c, self.dtype))

    def set_target(self, d: FloatArray) -> None:
        """Replace the target ``d`` of least squares."""
        assert self.ls is not None
        assert isinstance(self.H, metric.Factor)
        C = self.ls[0]
        setup.set_target(self.H, C, d, self.D, self.c)
        self.ls = (C, d)

    def replace_hessian(self, H: FloatArray | data.Csr, *, definite: bool = False) -> bool:
        """Make ``H`` (scaled) the Hessian; if it is not convex, ``ValueError`` and no change.

        ``definite``: known to be positive definite enough for a direct solve. The face factor
        is still that of the old ``H``: the caller updates it (``face.change_metric``) or drops it.
        Returns whether the weight in it is still the right one; if not, it is dropped here.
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
        w = self.w
        if H is not self.H0:  # not an LP
            perm, W = w.perm, w.W
            if scratch and not definite:
                perm, W = np.empty_like(perm), np.empty((self.n + 1,) * 2, W.dtype)
            weights, unit, convex = prox.choose_weights(
                H, self.policy, self.unit, definite, perm, W
            )
            if not convex:
                raise ValueError(
                    "H is not positive semidefinite: it has an eigenvalue below "
                    f"-{weights.retry:.3g} (prox_rho times the largest entry of H); only convex "
                    "problems are supported"
                )
            self.weights, self.unit = weights, unit
        else:
            self.weights = prox.Weights(0.0, 0.0, 0.0)
        self.H = H
        proximal = self.weights.first > 0.0
        self.max_iter = self.policy.proximal_limit if proximal else self.policy.limit

    # ------------------------------------------------------------------ one run
    def run(self) -> int:
        """Solve from ``w.x`` in one compiled call and take its report; return the code."""
        report = refinement.minimize_refined(
            self.H, self.H0, self.w, self.weights, self.run_params, self.max_iter, self.scaling,
            self.raw, self.wanted,
        )  # fmt: skip
        return self._take(report)

    def run_penalized(self, P: penalty.Penalties) -> int:
        """As :meth:`run`, with bounds that may be crossed at a price (:func:`penalty.minimize`)."""
        report, shift = penalty.minimize(
            self.H, self.H0, self.w, P, self.weights, self.run_params, self.max_iter,
            self.scaling, self.raw, self.wanted,
        )  # fmt: skip
        return self._take(report, shift)

    def run_soft(self, S: soft.SoftRows, *, warm: bool) -> int:
        """As :meth:`run`, with the soft rows ``S`` for a fit (:func:`soft.minimize`).

        ``warm``: ``w.x`` is a solution or a given start.
        """
        assert isinstance(self.H, metric.Factor)
        self.metric_version += 1  # H is loaded anew
        report, self.weights = soft.minimize(
            self.H, self.H0, self.w, S, self.policy, self.run_params, self.scaling, self.raw,
            self.wanted, warm,
        )  # fmt: skip
        return self._take(report)

    def _take(self, report: refinement.Report, shift: float = 0.0) -> int:
        """Take the report of a solve; ``shift`` is what its objective lacks. Return the code."""
        code, self.quality, self.has_cert, self.counts = report
        self.obj = self.quality.objective + shift
        return code

    def describe_miss(self) -> str:
        """Return the message of ``Status.SUBOPTIMAL``: every term that misses, and by how much."""
        q, t = self.quality, self.wanted
        texts = (
            f"a bound is violated by {q.violation:.2e} (relative to max(1, |bound|)) against the "
            f"tolerance {t.primal:.2e}",
            f"the dual residual (stationarity) is {q.dual:.2e} against the "
            f"tolerance {t.dual + t.rel * q.dual_scale:.2e}",
            f"the duality gap is {q.gap:.2e} against the "
            f"tolerance {t.dual + t.rel * q.gap_scale:.2e}",
        )
        missed = [
            text for text, miss in zip(texts, refinement.misses(q, t), strict=True) if miss > 1.0
        ]
        return f"no better point found in the working precision: {'; '.join(missed)}"
