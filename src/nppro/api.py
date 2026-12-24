"""Public entry points (ROADMAP §3): ``Solver``, ``solve_qp``, ``solve_ls`` and ``solve_lp``.

``Solver`` owns the static workspace and makes one compiled call per
``solve()``. The one-shot functions are a ``Solver`` that is used once.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nppro._core import (
    data,
    driver,
    engine,
    face,
    kernels,
    measure,
    metric,
    predict,
    presolve_map,
    rules,
    scaling,
    sensitivity,
    setup,
)
from nppro._core.penalty import Penalties
from nppro._core.rows import RowFactor, readonly_rows
from nppro._core.soft import SoftRows
from nppro._core.workspace import (
    ATTEMPTS,
    CYCLED,
    DEPENDENT,
    EV_RELEASES,
    INTERRUPT,
    ITER,
    N_EVENTS,
    NF,
    OUTER_ITER,
    PHASE1_ITER,
    RESTART_ITER,
    TOTAL_REFACTS,
    TOTAL_UPDATES,
    Params,
    Workspace,
)
from nppro._interrupt import sigint_flag
from nppro._typing import DType, FloatArray
from nppro.derivative import Derivative, Gradient
from nppro.options import Options
from nppro.presolve import PresolvedProblem
from nppro.presolve import presolve as _presolve
from nppro.problem import Matrix, MatrixLike, Problem, to_dense
from nppro.result import Result, Status
from nppro.sparse import CsrMatrix, require_real

__all__ = ["NodeState", "Solver", "solve_lp", "solve_ls", "solve_qp", "solve_svm"]


class NodeState(NamedTuple):
    """The warm-start state of a solver at one moment: ``O(n + m)`` numbers, no factor.

    ``x`` is the iterate in the units of the problem. ``ws`` is the working set in the
    unified index (variables, the Phase I slot, rows; the codes of
    :mod:`nppro.core.workspace`). The next :meth:`Solver.solve` derives its working set from
    ``x`` (the start pass), so ``x`` alone restores a node; ``ws`` is kept for diagnostics and
    for the cost model of ``nppro.discrete``.
    """

    x: FloatArray
    ws: NDArray[np.int8]


# With a given prox_rho (and for a least-squares factor) H is solved directly if
# H ⪰ PD_MARGIN·ρ·I; ρ is the proximal weight (ROADMAP §6.6).
PD_MARGIN = 0.01
# Solves of fewer than n + m = 40 unknowns are not interruptible by Ctrl-C (they take microseconds).
INTERRUPTIBLE_MIN_SIZE = 40
# Re-solves with tighter tolerances when the unscaled residuals miss (Solver._refine): at most
# REFINE_TRIES, each with the dual tolerances divided by REFINE_MARGIN times the miss but at
# least by REFINE_CUT, and only while each attempt divides the miss by REFINE_GAIN or more.
REFINE_TRIES = 2
REFINE_MARGIN = 4.0
REFINE_CUT = 10.0
REFINE_GAIN = 2.0

# Status code of Solver only (the engine never returns it): an optimal solve whose unscaled
# residuals still miss the tolerances after the refinement (Solver._refine).
SUBOPTIMAL = -1

_STATUS = {
    engine.OPTIMAL: (Status.OPTIMAL, "optimal"),
    SUBOPTIMAL: (Status.SUBOPTIMAL, ""),  # the message names the limiting term
    engine.MAX_ITER: (Status.MAX_ITER, "iteration limit reached"),
    engine.NUMERICAL_ERROR: (
        Status.NUMERICAL_ERROR,
        "the factorization broke down, a certificate failed its check, or the problem is too "
        "ill-conditioned for the working precision",
    ),
    engine.INFEASIBLE: (Status.INFEASIBLE, "the constraints admit no point"),
    engine.UNBOUNDED: (Status.UNBOUNDED, "the objective is unbounded below"),
    engine.TIME_LIMIT: (Status.TIME_LIMIT, "time limit reached"),
    engine.INTERRUPTED: (Status.INTERRUPTED, "interrupted (Ctrl-C)"),
}


class Solver:
    """Solver for ``min ½xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA``.

    The workspace is allocated once from the sizes of the problem, so the
    memory footprint is known beforehand (:attr:`memory_footprint`).
    :meth:`update` changes the data without allocating, and :meth:`solve`
    starts from the previous solution and factor (a warm start).

    Parameters
    ----------
    problem : Problem or PresolvedProblem
        The problem. ``H`` must be positive semidefinite (or absent: a linear
        program). A positive definite ``H`` is solved directly, a semidefinite
        (or nearly singular) one by a proximal loop around the same engine (``Options.prox_rho``).
        The data are copied into the solver (:meth:`update` changes them). For a
        :class:`~nppro.PresolvedProblem`
        the workspace has the size of the reduced problem; data, solution,
        multipliers and certificates stay those of the original one.
    options : Options, optional
        Solver settings.

    Raises
    ------
    ValueError
        If ``H`` is not convex: it has an eigenvalue below ``−ρ``, where ``ρ``
        is the proximal weight (``Options.prox_rho`` times the largest entry of the
        scaled ``H``).

    Examples
    --------
    >>> import numpy as np
    >>> from nppro import Problem, Solver
    >>> solver = Solver(Problem(np.eye(2), [-2.0, -2.0], ub=1.0))
    >>> solver.solve().x.tolist()
    [1.0, 1.0]
    >>> solver.update(ub=[0.5, 2.0]).solve().x.tolist()
    [0.5, 2.0]
    """

    def __init__(self, problem: Problem | PresolvedProblem, options: Options | None = None) -> None:
        self._opts = options or Options()
        n, m, dt = problem.n, problem.m, problem.dtype
        self._n, self._m, self._dtype = n, m, dt
        self._H0 = np.zeros((0, 0), dtype=dt)  # writeable: one array type for every H (one compile)
        self._pm: presolve_map.PresolveMap | None = None
        A: Matrix
        if isinstance(problem, PresolvedProblem):
            self._pm = problem.map
            A, m_red = problem.A_reduced, problem.m_reduced
        else:
            A, m_red = problem.A, m
        # the solver stores H and A as the problem does: a sparse one by rows (data.Csr)
        Hs = None if problem.H is None else _storage(problem.H, kappa=False)
        As = _storage(A, kappa=True)
        # scaling (ROADMAP M7): the workspace holds H̃ = c·DHD, f̃ = c·Df, Ã = EAD
        if self._opts.scaling:
            D, E, c = scaling.compute(Hs, As, problem.qp_f)
        else:
            D, E, c = np.ones(n), np.ones(m_red), 1.0
        self._D: FloatArray = D.astype(dt)
        self._E: FloatArray = E.astype(dt)
        self._c = float(c)
        # H is copied (scaled), so the solver does not depend on the caller's array
        # (D, E and c are powers of two: the scaled entries are exact)
        C = problem.C  # least squares, H = CᵀC
        # least squares: the data (C, d), or the factor of the rows after add_rows/remove_rows,
        # or the rows with ranges (soft least squares)
        self._ls: tuple[Matrix, FloatArray] | None = None
        self._rows: RowFactor | None = None
        self._soft: SoftRows | None = None
        if problem.H is None:
            self._H: metric.Metric = self._H0
        elif C is not None and problem.lbC is not None and problem.ubC is not None:
            Cd = to_dense(C, "C")
            self._soft = SoftRows(Cd, problem.lbC, problem.ubC, D, math.sqrt(c))
            self._soft.activate(*self._soft.nearest(np.zeros(problem.lbC.size)), rebuild=True)
            self._H = setup.triangular_metric(self._soft.factor, dt)
        elif C is not None:
            d: FloatArray = problem.d  # type: ignore[assignment]
            self._H = setup.factor_metric(to_dense(C, "C"), d, D, c, dt)  # the factor reads C dense
            self._ls = (C, d)
        elif isinstance(Hs, data.Csr):
            setup.scale_rows(Hs, D, D, c)
            self._H = Hs
        elif Hs is not None:
            self._H = np.empty((n, n), dtype=dt)
            kernels.scale_into(Hs, D, D, c, self._H)
        sparse_a = isinstance(As, data.Csr)
        self._w = Workspace.allocate(n, m_red, dt, dense_a=not sparse_a)
        w = self._w
        w.f[:n] = c * D * problem.f
        if isinstance(As, data.Csr):
            setup.scale_rows(As, E, D, 1.0)
            self._w = w = w._replace(A=As)
        else:
            kernels.scale_into(As, E, D, 1.0, w.A_dense)
        self._tol_p = self._opts._internal_primal_tolerance(dt)
        self._tol_d = self._opts._dual_tolerance(dt)
        self._tau = engine.TAU_DEP[dt.__name__]
        self._rho = 0.0
        self._rho_retry = 0.0
        self._rho_last = 0.0
        # output buffers (the result holds read-only views of them)
        self._x_out = np.zeros(n, dtype=dt)
        self._ws_out = np.zeros(n + m, dtype=np.int8)
        self._cert_out = np.zeros(n + m, dtype=dt)
        self._lam_x_out = np.zeros(n, dtype=dt)
        self._lam_A_out = np.zeros(m, dtype=dt)
        self._outcome = (presolve_map.OK, 0)  # of the data map; always OK without presolve
        if self._pm is None:
            w.lb[:n], w.ub[:n] = problem.lb, problem.ub
            w.lbA[:], w.ubA[:] = problem.lbA, problem.ubA
            scaling.apply_bounds(self._D, self._E, w.lb[:n], w.ub[:n], w.lbA, w.ubA)
        else:  # the solver keeps the original bounds and maps them into the workspace
            self._data = (
                problem.lb.copy(),
                problem.ub.copy(),
                problem.lbA.copy(),
                problem.ubA.copy(),
            )
            self._state = presolve_map.MapState.allocate(n, m_red)
            # unscaled multipliers and certificate of the reduced problem (postsolve input)
            self._lam_x_red = np.zeros(n, dtype=dt)
            self._lam_A_red = np.zeros(m_red, dtype=dt)
            self._cert_red = np.zeros(n + m_red, dtype=dt)
            self._remap()
        self._penalties: Penalties | None = None  # bounds that may be violated at a price
        if not isinstance(problem, PresolvedProblem) and problem.is_penalized:
            self._set_penalties(problem.wx, problem.wA)
        self._scale = 0.0  # max|H|, the unit of the proximal weights
        self._set_weights()
        self._started = False  # w.x holds a solution or a given start
        self._optimal = False  # the outputs are the solution of the current data
        self._metric_version = 0  # changes of H, which a checkpoint does not hold
        self._rows_version = 0  # changes of A
        o = self._opts
        # the engine tests scaled residuals; a stationarity residual r̃_i is r̃_i / (c·D_i)
        # in the units of the problem, so the absolute tolerance is converted with the
        # largest of these factors (Solver._refine checks the unscaled residuals)
        to_scaled = min(1.0, float(self._c * np.min(self._D))) if n else 1.0
        self._tol_user = (self._tol_d, o._relative_tolerance(dt))
        self._params = Params(
            tau_dep=self._tau,
            tol_primal=self._tol_p,
            tol_dual=self._tol_d * to_scaled,
            tol_rel=o._relative_tolerance(dt),
            gamma_x=float(o.gamma_x),
            gamma_y=float(o.gamma_y),
            refactor_every=2**62 if o.refactor_every is None else int(o.refactor_every),
            predict=bool(o.predict),
            prox_floor=o._shrink_floor(dt),
        )
        self._residuals = (math.inf, math.inf, math.inf)
        self._obj = math.inf
        self._has_cert = False
        self._inaccuracy = ""  # message of Status.SUBOPTIMAL
        self._counts = (0, 0, 0, 0, 0)
        self._make_views()
        self._run_params = self._params
        self._checkpoints: list[tuple[NDArray[np.generic], ...]] = []  # reserve_checkpoints
        self._checkpoint_metric: list[tuple[int, int]] = []

    def _make_views(self) -> None:
        """Make the read-only views of the output buffers, once (the buffers are static)."""
        self._x_view: FloatArray = _readonly(self._x_out)
        self._lam_x_view: FloatArray = _readonly(self._lam_x_out)
        self._lam_A_view: FloatArray = _readonly(self._lam_A_out)
        self._ws_view = _readonly(self._ws_out)
        self._cert_view: FloatArray = _readonly(self._cert_out)
        self._stats_view = _readonly(self._w.cnt[EV_RELEASES : EV_RELEASES + N_EVENTS])

    def __getstate__(self) -> dict[str, object]:
        """Leave the views out: a loaded view would be a copy that no solve writes to."""
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_view")}

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._make_views()

    # ------------------------------------------------------------------ public
    @staticmethod
    def estimate_footprint(
        n: int, m: int, dtype: DType = np.float64, *, qp: bool = True, m_reduced: int | None = None
    ) -> int:
        """Bytes a solver for ``n`` variables and ``m`` rows will hold (ROADMAP §5.1).

        ``qp`` counts the scaled copy of ``H``; ``m_reduced`` is the number of rows after
        :func:`~nppro.presolve` (the buffers of the data map are then included).
        """
        s = np.dtype(dtype).itemsize
        mr = m if m_reduced is None else m_reduced
        total = Workspace.nbytes(n, mr, dtype)
        total += s * (n * n if qp else 0)  # H̃
        total += s * (n + mr)  # D, E
        total += s * (3 * n + 2 * m) + (n + m)  # x, lam_x, lam_A, certificate, working set
        if m_reduced is not None:
            total += presolve_map.state_nbytes(n, m, mr, dtype) + s * (2 * n + 2 * mr)
        return total

    @property
    def memory_footprint(self) -> int:
        """Bytes held by the solver's arrays (known before solving: :meth:`estimate_footprint`).

        For a presolved problem this includes the buffers of the data map; the
        :class:`~nppro.PresolvedProblem` itself is shared and not counted.
        """
        arrays = [self._D, self._E, self._x_out, self._ws_out, self._cert_out,
                  self._lam_x_out, self._lam_A_out]  # fmt: skip
        if isinstance(self._H, np.ndarray) and self._H is not self._H0:
            arrays.append(self._H)
        extra = sum(a.nbytes for a in arrays)
        for S in (self._H, self._w.A):  # the factor of least squares, the matrices by rows
            if isinstance(S, (metric.Factor, data.Csr)):
                extra += sum(a.nbytes for a in S if isinstance(a, np.ndarray))
        extra += sum(o.nbytes for o in (self._rows, self._soft) if o is not None)
        if self._pm is not None:
            extra += presolve_map.state_nbytes(self._n, self._m, self._w.lbA.size, self._dtype)
            extra += self._lam_x_red.nbytes + self._lam_A_red.nbytes + self._cert_red.nbytes
        return self._w.total_bytes() + extra

    def update(
        self,
        *,
        f: ArrayLike | None = None,
        lb: ArrayLike | None = None,
        ub: ArrayLike | None = None,
        lbA: ArrayLike | None = None,
        ubA: ArrayLike | None = None,
        d: ArrayLike | None = None,
        lbC: ArrayLike | None = None,
        ubC: ArrayLike | None = None,
        H: MatrixLike | None = None,
        A: MatrixLike | None = None,
        wx: ArrayLike | None = None,
        wA: ArrayLike | None = None,
    ) -> Solver:
        """Replace problem data in place (no allocation of workspace buffers).

        The previous solution and factor are kept, so the next :meth:`solve`
        is a warm start.

        New matrices ``H`` and ``A`` (sequential quadratic programming, a linear
        time-varying model) keep the solution, the multipliers and the working set as the
        start, the sizes and the storage (dense or sparse), and the scaling chosen at
        setup; the factor is built again. For a change of ``H`` of low rank see
        :meth:`update_hessian`. Not for a presolved problem.

        ``d`` is the target of a least-squares problem, ``½‖Cx − d‖²``; ``C`` cannot
        change. For a ``C`` with more rows than columns the compressed target is
        recomputed from ``C`` and its triangular factor in ``O(mc·n + n²)``; if ``C``
        is near rank deficient, by a QR factorization of ``[C | d]`` as at setup.
        ``lbC`` and ``ubC`` are the ranges of soft least squares, ``wx`` and ``wA`` the weights
        of penalized bounds. To add or remove rows of
        ``C`` use :meth:`add_rows` and :meth:`remove_rows`.
        """
        self._optimal = False
        w, n = self._w, self._n
        target = None
        if d is not None:  # checked before anything is changed
            if self._rows is not None:
                raise ValueError("after add_rows or remove_rows the rows are not kept: d is fixed")
            if self._ls is None:
                raise ValueError("d can only be updated for a least-squares problem")
            mc = self._ls[0].shape[0]
            target = np.array(require_real(d, "d"), dtype=np.float64)
            if target.ndim == 0:
                target = np.full(mc, target)
            if target.shape != (mc,):
                raise ValueError(f"d must have shape ({mc},), got {target.shape}")
            if not np.all(np.isfinite(target)):
                raise ValueError("d must be finite")
        ranges = self._new_ranges(lbC, ubC)
        vectors = self._new_vectors(f=f, lb=lb, ub=ub, lbA=lbA, ubA=ubA)
        weights = None if wx is None and wA is None else self._new_weights(wx, wA)
        if H is not None or A is not None:
            self._replace_matrices(H, A)  # the last step that can fail
        if weights is not None:
            self._set_penalties(*weights)
        if self._pm is None:
            targets = {"lb": w.lb, "ub": w.ub, "lbA": w.lbA, "ubA": w.ubA}
        else:  # bounds are kept at the size of the original problem
            targets = {"lb": self._data[0], "ub": self._data[1]}
            targets |= {"lbA": self._data[2], "ubA": self._data[3]}
        remap = False
        for name, arr in vectors:
            if name == "f":  # into the units of the scaled problem (exact: powers of two)
                np.multiply(arr, self._D, out=w.f[:n])
                w.f[:n] *= self._c
                continue
            targets[name][: arr.size] = arr
            remap = True
            if self._pm is None:
                if name in ("lb", "ub"):
                    np.divide(targets[name][:n], self._D, out=targets[name][:n])
                else:
                    np.multiply(targets[name], self._E, out=targets[name])
        if remap and self._pm is not None:
            self._remap()
        if target is not None:
            self._set_target(target)
        if ranges is not None:
            assert self._soft is not None
            self._soft.lo, self._soft.hi = ranges
        return self

    def _new_vectors(self, **values: ArrayLike | None) -> list[tuple[str, FloatArray]]:
        """Check the new ``f`` and bounds; return those given, at full size."""
        out = []
        for name, value in values.items():
            if value is None:
                continue
            size = self._m if name in ("lbA", "ubA") else self._n
            arr: FloatArray = np.asarray(require_real(value, name), dtype=self._dtype)
            if arr.ndim == 0:
                arr = np.full(size, arr)
            if arr.shape != (size,):
                raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
            if name == "f" and not np.all(np.isfinite(arr)):
                raise ValueError("f must be finite")
            if np.any(np.isnan(arr)):
                raise ValueError(f"{name} must not contain NaN")
            out.append((name, arr))
        return out

    def _new_weights(self, wx: ArrayLike | None, wA: ArrayLike | None) -> list[FloatArray]:
        """Check new weights; the side not given keeps its values."""
        if self._pm is not None or self._soft is not None:
            raise ValueError("a presolved problem or soft rows cannot have penalized bounds")
        old = self._penalties
        weights = np.full(self._w.val.size, np.inf) if old is None else old.weights
        n, m = self._n, self._m
        given = []
        for name, value, size, held in (
            ("wx", wx, n, weights[:n] / (self._c * self._D)),
            ("wA", wA, m, weights[n + 1 :] * self._E / self._c),
        ):
            arr: FloatArray = np.asarray(
                held if value is None else require_real(value, name), dtype=self._dtype
            )
            if arr.shape not in ((), (size,)) or not np.all(arr >= 0.0):
                raise ValueError(f"{name} must be non-negative, of shape ({size},) or a scalar")
            given.append(np.array(np.broadcast_to(arr, (size,))))
        return given

    def _replace_matrices(self, H: MatrixLike | None, A: MatrixLike | None) -> None:
        """Take new ``H`` and ``A`` in the scaling of the solver; nothing changes if one is bad."""
        if self._pm is not None:
            raise ValueError("H and A cannot change in a presolved problem")
        if H is not None and not isinstance(self._H, (np.ndarray, data.Csr)):
            raise ValueError("a least-squares problem has no H: use add_rows and remove_rows")
        if H is not None and self._H is self._H0:
            raise ValueError("the problem is an LP: H cannot be added")
        n, m, dt, w = self._n, self._m, self._dtype, self._w
        new = Problem(H, np.zeros(n), A, dtype=dt)  # checks shape, symmetry and values
        if A is not None and new.m != m:
            raise ValueError(f"A must have {m} rows, got {new.m}")
        for name, value, held in (("H", new.H, self._H), ("A", new.A, w.A)):
            given = H is not None if name == "H" else A is not None
            if given and isinstance(value, CsrMatrix) != isinstance(held, data.Csr):
                raise ValueError(f"{name} must stay dense or sparse, as at the setup")
        if new.H is not None:
            Hs = _storage(new.H, kappa=False)
            if isinstance(Hs, data.Csr):
                setup.scale_rows(Hs, self._D, self._D, self._c)
            else:
                kernels.scale_into(Hs, self._D, self._D, self._c, scaled := np.empty_like(Hs))
                Hs = scaled
            self._take_hessian(Hs)
        if A is None:
            return
        As = _storage(new.A, kappa=True)
        if isinstance(As, data.Csr):
            setup.scale_rows(As, self._E, self._D, 1.0)
            self._w = w._replace(A=As)
        else:
            kernels.scale_into(As, self._E, self._D, 1.0, w.A_dense)
        self._rows_version += 1
        face.invalidate(self._w)

    def _take_hessian(self, H: FloatArray | data.Csr, *, definite: bool = False) -> bool:
        """Make ``H`` (scaled) the Hessian and choose its weight; on ``ValueError`` nothing changes.

        ``definite``: known to be positive definite enough for a direct solve. Returns whether
        the weight in the factor is still the right one.
        """
        old, weight = self._H, self._rho
        self._H = H
        try:
            self._set_weights(definite=definite, scratch=True)
        except ValueError:
            self._H = old
            self._set_weights(definite=weight == 0.0, scratch=True)
            raise
        self._metric_version += 1
        if self._rho != weight:
            face.invalidate(self._w)
        return self._rho == weight

    def update_hessian(self, V: ArrayLike, g: ArrayLike = 1.0) -> Solver:
        """Add ``Σ g_k v_k v_kᵀ`` to ``H`` and to the factor of the last solve.

        For Hessians that change by low rank: quasi-Newton updates (BFGS: two terms), a new
        measurement, a term switched on or off. The factor follows by dyadic rotations,
        ``O(n²)`` per term, so the next :meth:`solve` starts warm, factor included. Terms with
        ``g_k < 0`` need a check that ``H`` stays convex, one factorization of ``H``.

        Parameters
        ----------
        V : array_like of shape (k, n) or (n,)
            The vectors, one per row.
        g : float or array_like of shape (k,)
            Their weights, of either sign.

        Raises
        ------
        ValueError
            If ``H`` would not be convex (nothing has changed then), or the solver has no
            dense ``H``: for least squares use :meth:`add_rows`.

        Examples
        --------
        >>> import numpy as np
        >>> from nppro import Problem, Solver
        >>> solver = Solver(Problem(np.eye(2), [-2.0, -2.0], ub=3.0))
        >>> solver.solve().x.tolist()
        [2.0, 2.0]
        >>> solver.update_hessian([1.0, 0.0], 3.0).solve().x.tolist()  # H = diag(4, 1)
        [0.5, 2.0]
        """
        if not isinstance(self._H, np.ndarray) or self._H is self._H0:
            raise ValueError("update_hessian needs a dense H (least squares: use add_rows)")
        vectors = np.atleast_2d(np.asarray(require_real(V, "V"), dtype=np.float64))
        if vectors.ndim != 2 or vectors.shape[1] != self._n:
            raise ValueError(f"V must have shape (k, {self._n}), got {vectors.shape}")
        weights = np.array(np.broadcast_to(self._change("g", g, vectors.shape[:1]), len(vectors)))
        if not np.all(np.isfinite(vectors)):
            raise ValueError("V must be finite")
        vectors, weights = vectors[weights != 0.0], weights[weights != 0.0]
        order = np.argsort(weights < 0.0, kind="stable")  # what is added comes first
        scaled = (vectors * self._D)[order].astype(self._dtype)
        gs = weights[order] * self._c
        H = self._H + ((scaled.T * gs) @ scaled).astype(self._dtype)
        H = 0.5 * (H + H.T)
        kept = self._take_hessian(H, definite=self._rho == 0.0 and bool(np.all(gs > 0.0)))
        self._optimal = False
        w = self._w
        if kept and w.cnt[NF] > 0:
            row = np.zeros(self._n + 1, dtype=self._dtype)
            for v, weight in zip(scaled, gs, strict=True):
                row[:-1] = v
                if face.change_metric(w, row, float(weight), self._tau) != face.OK:
                    face.invalidate(w)
                    break
        return self

    def _new_ranges(
        self, lbC: ArrayLike | None, ubC: ArrayLike | None
    ) -> tuple[FloatArray, FloatArray] | None:
        """Check new ranges of soft least squares; the side not given keeps its values."""
        if lbC is None and ubC is None:
            return None
        if self._soft is None:
            raise ValueError("lbC and ubC can only be updated for soft least squares")
        out = []
        for name, value, old in (("lbC", lbC, self._soft.lo), ("ubC", ubC, self._soft.hi)):
            arr = old if value is None else np.array(require_real(value, name), dtype=np.float64)
            if arr.ndim == 0:
                arr = np.full(old.size, arr)
            if arr.shape != old.shape:
                raise ValueError(f"{name} must have shape {old.shape}, got {arr.shape}")
            if np.any(np.isnan(arr)):
                raise ValueError(f"{name} must not contain NaN")
            out.append(arr)
        lo, hi = out
        if np.any(lo > hi) or np.any(lo == np.inf) or np.any(hi == -np.inf):
            raise ValueError("lbC must not exceed ubC, nor be +inf (ubC: -inf)")
        return lo, hi

    # -------------------------------------------------------- rows of a least-squares problem
    def add_rows(self, C: ArrayLike, d: ArrayLike, *, forget: float = 1.0) -> Solver:
        """Add rows to a least-squares problem: recursive least squares, under the constraints.

        The objective becomes ``forget·½‖Cx − d‖²`` of the rows so far plus ``½‖C_new x −
        d_new‖²``; ``f`` and the constraints stay. A row costs ``O(n²)`` whatever the number
        of rows before it, and rows are not stored: the solver keeps the triangular factor of
        ``[C | d]`` (:mod:`nppro._core.rows`). The next :meth:`solve` is a warm start.

        Parameters
        ----------
        C : array_like of shape (k, n) or (n,)
            The new rows. A row of weight ``g`` is ``√g`` times the row and its target.
        d : array_like of shape (k,) or scalar
            Their targets.
        forget : float
            Weight of the old rows, in ``(0, 1]``, applied once per call.

        Examples
        --------
        >>> import numpy as np
        >>> from nppro import Problem, Solver
        >>> s = Solver(Problem(None, np.zeros(1), C=[[1.0], [1.0]], d=[1.0, 3.0], ub=2.5))
        >>> s.solve().x.tolist(), s.add_rows([[1.0]], 8.0).solve().x.tolist()
        ([2.0], [2.5])
        """
        rows, target = self._check_rows(C, d)
        if not 0.0 < forget <= 1.0:
            raise ValueError(f"forget must be in (0, 1], got {forget}")
        R = self._row_factor()
        if forget != 1.0:
            R.forget(forget)
        R.add(rows, target)
        self._set_metric(R)
        return self

    def remove_rows(self, C: ArrayLike, d: ArrayLike) -> Solver:
        """Remove rows from a least-squares problem, e.g. the oldest of a sliding window.

        ``C`` and ``d`` are the rows and targets as they were added (after ``k`` calls of
        :meth:`add_rows` with ``forget``, times ``√(forget^k)``): the solver does not store
        rows and cannot check that they are in the fit. ``O(n²)`` per row.

        Raises
        ------
        ValueError
            If the rows left would be linearly dependent to working precision; the
            problem is then unchanged.
        """
        rows, target = self._check_rows(C, d)
        R = self._row_factor().copy()
        if not R.remove(rows, target):
            raise ValueError("without these rows C would be rank deficient; nothing was removed")
        self._set_metric(R)
        return self

    def _check_rows(self, C: ArrayLike, d: ArrayLike) -> tuple[FloatArray, FloatArray]:
        if self._soft is not None:
            raise ValueError("rows cannot be added to or removed from soft least squares")
        if self._ls is None and self._rows is None:
            raise ValueError("rows can only be added to or removed from a least-squares problem")
        rows = np.atleast_2d(np.asarray(require_real(C, "C"), dtype=np.float64))
        if rows.ndim != 2 or rows.shape[1] != self._n:
            raise ValueError(f"C must have shape (k, {self._n}), got {rows.shape}")
        target = np.array(require_real(d, "d"), dtype=np.float64)
        if target.ndim == 0:
            target = np.full(rows.shape[0], target)
        if target.shape != (rows.shape[0],):
            raise ValueError(f"d must have shape ({rows.shape[0]},), got {target.shape}")
        if not (np.all(np.isfinite(rows)) and np.all(np.isfinite(target))):
            raise ValueError("C and d must be finite")
        return readonly_rows(rows), target

    def _row_factor(self) -> RowFactor:
        """Return the factor of the rows; built from the data at the first change of rows."""
        if self._rows is not None:
            return self._rows
        assert self._ls is not None
        C, d = self._ls
        return setup.row_factor(to_dense(C, "C"), d, self._D, self._c)

    def _set_metric(self, R: RowFactor) -> None:
        """Take the rows of ``R`` as the least-squares term; the data are dropped."""
        self._rows, self._ls = R, None
        self._replace_metric(R)

    def _replace_metric(self, R: RowFactor) -> None:
        self._H = setup.triangular_metric(R, self._dtype)
        self._metric_version += 1
        face.invalidate(self._w)
        self._set_weights()

    def _set_weights(self, *, definite: bool = False, scratch: bool = False) -> None:
        """Set the proximal weights of ``H`` and the iteration limit that depends on them."""
        if self._H is not self._H0:
            self._rho, self._rho_retry, self._rho_last = self._proximal_weights(definite, scratch)
        self._max_iter = self._opts._iteration_limit(
            self._n, self._w.lbA.size, proximal=self._rho > 0.0
        )

    def _set_target(self, d: FloatArray) -> None:
        """Replace ``d`` in the metric of least squares (:func:`setup.factor_metric`)."""
        assert self._ls is not None
        F = self._H
        assert isinstance(F, metric.Factor)
        C = self._ls[0]
        if C.shape[0] > self._n:  # the factor holds the QR of a tall C
            e = setup.compressed_target(F.Ct.T, F.g, C, d, self._D, self._c)
            if e is None:  # C near rank deficient: the row factor of [C̃ | d̃], as at setup
                e = setup.row_factor(to_dense(C, "C"), d, self._D, self._c).arrays()[2]
            F.d[:] = e
        else:
            F.d[:] = np.sqrt(self._c) * d
        F.e[:] = np.abs(F.Ct) @ (F.g * np.abs(F.d))
        self._ls = (C, d)

    # --------------------------------------------------------- node operations (MASTER_PLAN §4.1)
    def set_bounds(
        self, idx: ArrayLike, lb: ArrayLike | None = None, ub: ArrayLike | None = None
    ) -> Solver:
        """Change the bounds of the variables ``idx`` in place: one branching decision.

        ``lb`` and ``ub`` are scalars or arrays of the length of ``idx``, in the units of the
        problem. Cost ``O(len(idx))`` (``O(n + m)`` for a presolved problem, whose data map is
        re-applied). The solution and factor are kept, so the next :meth:`solve` is a warm
        start. A variable with ``lb > ub`` makes the next solve ``INFEASIBLE``.
        """
        self._optimal = False
        n, dt = self._n, self._dtype
        ix = np.atleast_1d(np.asarray(idx))
        if ix.size == 0:
            ix = ix.astype(np.intp)
        if ix.ndim != 1 or ix.dtype.kind not in "iu":
            raise ValueError("idx must be an integer index or a 1-d array of integer indices")
        if ix.size and (int(ix.min()) < 0 or int(ix.max()) >= n):
            raise ValueError(f"idx out of range for {n} variables")
        w = self._w
        for name, value in (("lb", lb), ("ub", ub)):
            if value is None:
                continue
            arr = np.broadcast_to(np.asarray(require_real(value, name), dtype=dt), ix.shape)
            if np.any(np.isnan(arr)):
                raise ValueError(f"{name} must not contain NaN")
            if self._pm is None:
                (w.lb if name == "lb" else w.ub)[ix] = arr / self._D[ix]  # exact: powers of two
            else:
                self._data[0 if name == "lb" else 1][ix] = arr
        if self._pm is not None and (lb is not None or ub is not None):
            self._remap()
        return self

    def snapshot(self) -> NodeState:
        """Return the current iterate and working set (copies; ``O(n + m)``, no factor)."""
        w, n = self._w, self._n
        return NodeState(w.x[:n] * self._D, w.ws.copy())

    def restore(self, state: NodeState) -> Solver:
        """Make ``state`` the starting point of the next :meth:`solve`.

        The factor is not part of a node: the solve reaches the node's face from the factor
        the solver holds now, by updates when the face is near and by a rebuild when it is
        not (``face.transition``). Use :meth:`checkpoint` and :meth:`rollback` to also restore
        the factor.
        """
        self._optimal = False
        x = np.asarray(state.x, dtype=self._dtype)
        if x.shape != (self._n,) or not np.all(np.isfinite(x)):
            raise ValueError(f"state.x must be a finite array of shape ({self._n},)")
        np.divide(x, self._D, out=self._w.x[: self._n])
        self._started = True
        return self

    def fork(self) -> Solver:
        """Return an independent solver for the same problem data, for one more worker.

        The copy has its own workspace, outputs and bounds (a copy of the current data and
        iterate) and a cold factor. It shares what is immutable: the scaled ``H``, the
        scalings and the presolve map. The scaled ``A`` is copied (of a sparse one only the
        values), not shared, because the Phase I slot writes into its last column
        (``start.phase1_setup``); sharing it needs that column in a buffer of its own.
        """
        new = object.__new__(Solver)
        new.__dict__.update(self.__dict__)
        n, dt = self._n, self._dtype
        w0 = self._w
        w = Workspace.allocate(n, w0.lbA.size, dt, dense_a=not isinstance(w0.A, data.Csr))
        for dst, src in ((w.f, w0.f), (w.lo, w0.lo), (w.hi, w0.hi), (w.x, w0.x)):
            np.copyto(dst, src)
        if isinstance(w0.A, data.Csr):  # shares the structure; own values and scratch
            w = w._replace(A=w0.A._replace(values=w0.A.values.copy(), row=np.zeros_like(w0.A.row)))
        else:
            np.copyto(w.A_dense, w0.A)
        new._w = w
        if isinstance(self._H, metric.Factor):  # shares Cᵀ and g; own d and scratch
            F = self._H
            new._H = F._replace(
                d=F.d.copy(), e=F.e.copy(), r=np.zeros_like(F.r), u=np.zeros_like(F.u),
                z=np.zeros_like(F.z), s=np.zeros_like(F.s),
            )  # fmt: skip
        if self._rows is not None:
            new._rows = self._rows.copy()
        if self._soft is not None:
            new._soft = self._soft.copy()
        if self._penalties is not None:
            new._penalties = Penalties(w, self._penalties.weights)
        if isinstance(self._H, data.Csr):  # shares the entries, not the scratch row
            new._H = self._H._replace(row=np.zeros_like(self._H.row))
        new._x_out = np.zeros(n, dtype=dt)
        new._ws_out = np.zeros(n + self._m, dtype=np.int8)
        new._cert_out = np.zeros(n + self._m, dtype=dt)
        new._lam_x_out = np.zeros(n, dtype=dt)
        new._lam_A_out = np.zeros(self._m, dtype=dt)
        new._make_views()
        new._residuals = (math.inf, math.inf, math.inf)
        new._obj = math.inf
        new._has_cert = False
        new._inaccuracy = ""
        new._counts = (0, 0, 0, 0, 0)
        new._run_params = self._params
        new._checkpoints, new._checkpoint_metric = [], []
        new._optimal = False
        if self._pm is not None:
            new._data = tuple(a.copy() for a in self._data)  # type: ignore[assignment]
            new._state = presolve_map.MapState.allocate(n, w.lbA.size)
            new._lam_x_red = np.zeros(n, dtype=dt)
            new._lam_A_red = np.zeros(w.lbA.size, dtype=dt)
            new._cert_red = np.zeros(n + w.lbA.size, dtype=dt)
            new._remap()
        return new

    def reserve_checkpoints(self, slots: int) -> Solver:
        """Allocate ``slots`` checkpoint slots now, so that :meth:`checkpoint` never allocates.

        Each slot holds a copy of the solver's state buffers (the layout of
        :class:`~nppro.core.workspace.Workspace`). Calling it again replaces the pool.
        """
        if slots < 0:
            raise ValueError("slots must be non-negative")
        self._checkpoints = [tuple(np.empty_like(a) for a in self._state_arrays())
                             for _ in range(slots)]  # fmt: skip
        self._checkpoint_metric = [(-1, self._rows_version)] * slots
        return self

    def checkpoint(self, slot: int) -> None:
        """Copy the whole solver state (iterate, working set, factor, bounds) into ``slot``.

        A copy of the workspace buffers, no update and no allocation; :meth:`rollback`
        returns to exactly this state. See :meth:`reserve_checkpoints`.
        """
        buffers = self._checkpoint_slot(slot)
        for dst, src in zip(buffers, self._state_arrays(), strict=True):
            np.copyto(dst, src)
        self._checkpoint_metric[slot] = (self._metric_version, self._rows_version)

    def rollback(self, slot: int) -> None:
        """Restore the state saved by :meth:`checkpoint` into ``slot`` (a copy, no rebuild).

        The rows of a least-squares problem are not part of the state: after
        :meth:`add_rows` or :meth:`remove_rows` the new rows stay and the factor is rebuilt.
        The same holds for a new ``H``. A checkpoint made before ``A`` changed is lost
        (``ValueError``).
        """
        self._optimal = False
        buffers = self._checkpoint_slot(slot)
        if self._checkpoint_metric[slot][1] != self._rows_version:
            raise ValueError("A changed after this checkpoint")
        for src, dst in zip(buffers, self._state_arrays(), strict=True):
            np.copyto(dst, src)
        if self._checkpoint_metric[slot][0] != self._metric_version:
            face.invalidate(self._w)  # the saved factor is that of another H
        if self._pm is not None:  # re-apply the restored original bounds (sets the outcome)
            self._remap()

    def _state_arrays(self) -> tuple[NDArray[np.generic], ...]:
        """Return the arrays that make up the state of this solver (what a checkpoint copies)."""
        w = self._w
        arrays: tuple[NDArray[np.generic], ...] = (w.fbuf, w.ibuf, w.bbuf, w.cnt)
        return arrays + (tuple(self._data) if self._pm is not None else ())

    def _checkpoint_slot(self, slot: int) -> tuple[NDArray[np.generic], ...]:
        pool = self._checkpoints
        if not 0 <= slot < len(pool):
            raise ValueError(f"checkpoint slot {slot} not reserved (have {len(pool)})")
        return pool[slot]

    def solve(self, x0: ArrayLike | None = None) -> Result:
        """Solve from ``x0`` (default: the previous solution, the origin at first).

        ``x0`` is clipped into the box. If it violates the affine constraints a
        Phase I LP, run by the same engine, finds a feasible start.

        Returns
        -------
        Result
            Its arrays are read-only views of the solver's buffers, valid until
            the next ``solve()``; use :meth:`Result.copy` to keep them.
        """
        t0 = perf_counter()
        w, n, dt = self._w, self._n, self._dtype
        if x0 is not None:
            start = np.asarray(require_real(x0, "x0"), dtype=dt)
            if start.shape != (n,) or not np.all(np.isfinite(start)):
                raise ValueError(f"x0 must be a finite array of shape ({n},)")
            np.divide(start, self._D, out=w.x[:n])
            self._started = True
        if self._outcome[0] != presolve_map.OK:
            return self._infeasible_data(perf_counter() - t0)
        params = self._params
        if self._opts.time_limit is not None:
            params = params._replace(deadline=t0 + self._opts.time_limit)
        w.cnt[INTERRUPT] = 0
        w.cnt[TOTAL_UPDATES] = 0
        w.cnt[TOTAL_REFACTS] = 0
        w.cnt[EV_RELEASES : EV_RELEASES + N_EVENTS] = 0
        # small problems finish in microseconds: not worth installing a handler (1.7 µs)
        with sigint_flag(
            w.cnt, enabled=self._n + self._m >= INTERRUPTIBLE_MIN_SIZE
        ) as interruptible:
            params = params._replace(interruptible=interruptible)
            self._run_params = params
            code = self._run_problem()
        self._started = True
        result = self._result(code, perf_counter() - t0)
        self._optimal = result.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
        if self._opts.verbose:
            print(result.summary())
        return result

    # ------------------------------------------------------------------ derivatives
    def _face_system(self) -> sensitivity.FaceSystem:
        """Return the linear system of the final face, or raise if there is no derivative."""
        if not self._optimal:
            raise ValueError("solve the problem first: there is no optimal solution of this data")
        if self._pm is not None or self._soft is not None or self._rows is not None:
            raise ValueError(
                "derivatives are not available for a presolved problem, soft rows or a "
                "least-squares problem after add_rows or remove_rows"
            )
        return sensitivity.FaceSystem(
            self._H, self._w, self._rho, self._params, self._D, self._E, self._c
        )

    def _change(self, name: str, value: ArrayLike | None, shape: tuple[int, ...]) -> FloatArray:
        """Return the array of a change of the data (zeros for ``None``, scalars broadcast)."""
        arr = np.asarray(0.0 if value is None else require_real(value, name), dtype=np.float64)
        if arr.shape not in ((), shape):
            raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite")
        return np.broadcast_to(arr, shape)

    def derivative(
        self,
        *,
        f: ArrayLike | None = None,
        lb: ArrayLike | None = None,
        ub: ArrayLike | None = None,
        lbA: ArrayLike | None = None,
        ubA: ArrayLike | None = None,
        H: ArrayLike | None = None,
        A: ArrayLike | None = None,
        d: ArrayLike | None = None,
    ) -> Derivative:
        """Return the first-order change of the solution for a change of the data.

        Each argument is the change of that data (``None``: none). One solve with the face
        factor of the last :meth:`solve`. ``d`` is the target of least squares, where ``H``
        is not data. For many parameters and one scalar use :meth:`gradient`, which also says
        where the derivative exists and what raises.

        Examples
        --------
        >>> import numpy as np
        >>> from nppro import Problem, Solver
        >>> solver = Solver(Problem(np.eye(2), [-2.0, -0.5], ub=1.0))
        >>> solver.solve().x.tolist()
        [1.0, 0.5]
        >>> solver.derivative(f=[0.1, 0.1], ub=[0.2, 0.2]).x.tolist()
        [0.2, -0.1]
        """
        face_system = self._face_system()
        n, m = self._n, self._m
        x, lam_A = self._x_out.astype(np.float64), self._lam_A_out.astype(np.float64)
        slope = np.array(self._change("f", f, (n,)))
        moved_rows = np.zeros(m)
        if H is not None:
            if self._ls is not None:
                raise ValueError("H is not data of a least-squares problem")
            slope += self._change("H", H, (n, n)) @ x
        if d is not None:
            if self._ls is None:
                raise ValueError("d is only data of a least-squares problem")
            slope -= self._ls[0].T @ self._change("d", d, self._ls[1].shape)
        if A is not None:
            dA = self._change("A", A, (m, n))
            slope += dA.T @ lam_A
            moved_rows -= dA @ x
        low, up = face_system.lower, face_system.upper
        dx = low[:n] * self._change("lb", lb, (n,)) + up[:n] * self._change("ub", ub, (n,))
        moved_rows += low[n:] * self._change("lbA", lbA, (m,))
        moved_rows += up[n:] * self._change("ubA", ubA, (m,))
        curved, carried = face_system.apply(dx, np.zeros(m))
        z, mu = face_system.solve(-slope - curved, moved_rows - carried)
        dx += z
        dlam_x = np.where(face_system.held, -slope - face_system.apply(dx, mu)[0], 0.0)
        return Derivative(dx, dlam_x, mu)

    def gradient(self, v: ArrayLike) -> Gradient:
        """Gradient of a scalar ``L(x*)`` with respect to all data, from ``v = ∂L/∂x*``.

        ``x*`` is the solution of the last :meth:`solve` as a function of ``H, f, A`` and the
        bounds (``C, d`` and the bounds for least squares). One solve with the face factor
        that the solver holds, however many data there are (reverse mode): a fraction of the
        solve itself, for tuning a controller or training through a QP.

        The derivative is that of the final working set. It exists where that set stays the
        same for small changes; where an active constraint has a zero multiplier it is one
        of the one-sided derivatives.

        Raises
        ------
        ValueError
            If the last solve did not end optimal or the data changed since, if the solution
            is not unique, or if the problem is presolved, has soft rows or rows added later.

        Examples
        --------
        >>> import numpy as np
        >>> from nppro import Problem, Solver
        >>> solver = Solver(Problem(np.eye(2), [-2.0, -0.5], ub=1.0))
        >>> solver.solve().x.tolist()
        [1.0, 0.5]
        >>> g = solver.gradient([1.0, 1.0])  # L = x[0] + x[1]
        >>> g.f.tolist(), g.ub.tolist()
        ([0.0, -1.0], [1.0, 0.0])
        """
        face_system = self._face_system()
        n = self._n
        weight = self._change("v", v, (n,))
        z, mu = face_system.solve(weight, np.zeros(self._m))
        moved = np.where(face_system.held, weight - face_system.apply(z, mu)[0], 0.0)
        low, up = face_system.lower, face_system.upper
        x = self._x_out.astype(np.float64)
        d = residual = None
        if self._ls is not None:
            C, target = self._ls
            d, residual = C @ z, C @ x - target
        return Gradient(
            f=0.0 - z, lb=moved * low[:n], ub=moved * up[:n], lbA=mu * low[n:], ubA=mu * up[n:],
            d=d, _x=x, _lam_A=self._lam_A_out.astype(np.float64), _row_force=mu,
            _residual=residual,
        )  # fmt: skip

    # ------------------------------------------------------------------ internals
    def _run(self) -> int:
        """Run the engine from ``w.x`` and check its result in the units of the problem."""
        code = driver.minimize_with_restart(
            self._H, self._H0, self._w, self._rho, self._rho_retry, self._rho_last,
            self._run_params, self._max_iter,
        )  # fmt: skip
        self._counts = self._read_counts()
        scales = self._finish(code)
        return self._refine(scales) if code == engine.OPTIMAL else code

    def _run_problem(self) -> int:
        """Run the loop around the engine that the problem needs, if any."""
        if self._soft is not None:
            return self._run_soft(self._soft)
        if self._penalties is not None:
            return self._run_penalized(self._penalties)
        return self._run()

    def _set_penalties(self, wx: FloatArray | None, wA: FloatArray | None) -> None:
        """Scale the weights of the bounds (``None``: hard) and take them."""
        n, w = self._n, self._w
        weights = np.full(w.val.size, np.inf, dtype=self._dtype)
        if wx is not None:
            weights[:n] = wx * self._c * self._D
        if wA is not None:
            weights[n + 1 :] = wA * self._c / self._E
        self._penalties = Penalties(w, weights) if np.isfinite(weights).any() else None

    def _run_penalized(self, P: Penalties) -> int:
        """Solve with bounds that may be violated at a price (:mod:`nppro._core.penalty`).

        Every run is an ordinary problem on the sides of the penalized bounds where the last
        point lies. If the start violates a hard row, the first run leaves the penalized
        bounds out and serves as Phase I.
        """
        w, n = self._w, self._n
        counts = np.zeros(len(self._counts), dtype=np.int64)
        code, best, single = engine.OPTIMAL, math.inf, False
        P.enter(w)
        predicted = self._predict_penalized(P)
        P.relax()
        np.clip(w.x[:n], w.lb[:n], w.ub[:n], out=w.x[:n])
        data.mul(w.A, w.x, n + 1, w.y)
        feasible = True
        if rules.row_violation(w) > self._tol_p:
            code = self._run()
            counts += self._counts
            feasible = code in (engine.OPTIMAL, SUBOPTIMAL, engine.UNBOUNDED)
        if feasible:
            P.choose(self._tol_p)
            if predicted:
                driver.settle(self._H, w, self._rho, self._run_params, True)
            for _ in range(self._max_iter):
                code = self._run()
                counts += self._counts
                if code not in (engine.OPTIMAL, SUBOPTIMAL):
                    break
                p = self._run_params
                scale = max(rules.norm_inf(w.f, n), rules.norm_inf(w.g, n))
                if not P.cross(engine.dual_threshold(p, scale), single=single):
                    break
                cost = self._obj * self._c + P.constant()
                single = not cost < best - 1e-12 * abs(best)  # a degenerate point
                best = min(best, cost)
                P.apply()
            else:
                code = engine.MAX_ITER
        self._counts = tuple(int(v) for v in counts)  # type: ignore[assignment]
        self._leave_penalties(P)
        return code

    def _predict_penalized(self, P: Penalties) -> bool:
        """Move ``w.x`` to the predicted solution, penalties included; whether there is one.

        Only for penalized rows of a QP; the sides of penalized variables change in blocks
        on the way of the runs.
        """
        w, n, params = self._w, self._n, self._run_params
        rows = P.weights[n + 1 :]
        if not params.predict or self._H is self._H0 or np.isfinite(P.weights[:n]).any():
            return False
        np.clip(w.x[:n], w.lb[:n], w.ub[:n], out=w.x[:n])
        data.mul(w.A, w.x, n + 1, w.y)
        if predict.has_multipliers(w):  # a warm start: only if it violates a hard row
            miss = np.maximum(w.lbA - w.y, w.y - w.ubA)[np.isinf(rows)]
            if float(np.max(miss, initial=0.0)) <= self._tol_p:
                return False
        w.cap[:] = rows
        found = predict.working_set(self._H, w, self._rho, params, self._max_iter)
        w.cap[:] = np.inf
        self._run_params = params._replace(predict=False)
        return bool(found)

    def _leave_penalties(self, P: Penalties) -> None:
        """Put the data back; the outputs become those of the problem (multipliers, cost, set)."""
        w, n = self._w, self._n
        self._obj += P.constant() / self._c
        P.leave()
        force = np.zeros(w.val.size, dtype=self._dtype)
        force[P.soft] = P.force
        w.lam_x[:] += force[:n]
        w.lam_A[:] += force[n + 1 :]
        self._lam_x_out += force[:n] / (self._c * self._D)
        self._lam_A_out += force[n + 1 :] * self._E / self._c
        code = np.concatenate([w.ws[:n], w.ws[n + 1 :]])
        self._ws_out[:] = np.where(self._ws_out == DEPENDENT, DEPENDENT, code)

    def _run_soft(self, S: SoftRows) -> int:
        """Solve soft least squares: Newton steps on the rows outside (:mod:`nppro._core.soft`).

        Every step is a least-squares problem under the hard constraints, solved by the
        engine from the last one. It is accepted as the solution if the gradient of the soft
        rows, computed from ``C``, is the one the engine worked with: then the rows fitted are
        the rows outside, the factor has not drifted, and the multipliers are those of the
        soft problem.
        """
        w, n = self._w, self._n
        D = self._D.astype(np.float64)
        f = w.f[:n].astype(np.float64) / (self._c * D)
        # the current point is a base for the line search only if it is feasible
        x: FloatArray = np.clip(w.x[:n].astype(np.float64), w.lb[:n], w.ub[:n]) * D
        y = S.C @ x
        S.activate(*(S.outside(y) if self._started else S.nearest(y)))
        hard = w.lbA.size > 0 or bool(np.any(np.isfinite(w.lb[:n]) | np.isfinite(w.ub[:n])))
        if not hard:
            x = S.newton(x, f, self._max_iter, self._stopped)
            y = S.C @ x
            w.x[:n] = x / D
        based = not hard
        counts = np.zeros(len(self._counts), dtype=np.int64)
        code = engine.MAX_ITER
        for _ in range(self._max_iter):
            self._replace_metric(S.factor)
            code = self._run()
            counts += self._counts
            if code == engine.UNBOUNDED:  # with the rows fitted now: follow the ray
                cert = self._cert_out if self._pm is None else self._cert_red
                ray = cert[:n].astype(np.float64)
                if not based:
                    x = self._x_out.astype(np.float64)
                    y = S.C @ x
                    based = True
                t = S.search(y, ray, f, math.inf)
                if t == math.inf:
                    break
                x = x + t * ray
            elif code not in (engine.OPTIMAL, SUBOPTIMAL):
                break
            else:
                x_new = self._x_out.astype(np.float64)
                y_new = S.C @ x_new
                miss = self._soft_miss(S, y_new, D)
                if miss <= 1.0:
                    break
                rows = S.outside(y_new)
                if S.is_active(*rows):
                    if not S.fresh:  # the right rows, a drifted factor
                        S.activate(*rows, rebuild=True)
                        continue
                    code = self._soft_suboptimal(code, miss)
                    break
                t = S.search(y, x_new - x, f, 1.0) if based else 1.0
                if t == 0.0:
                    if not S.fresh:
                        S.activate(S.active, S.target, rebuild=True)
                        continue
                    code = self._soft_suboptimal(code, miss)
                    break
                x = x + t * (x_new - x)
                based = True
            y = S.C @ x
            w.x[:n] = x / D  # feasible: a point of the segment between feasible points
            S.activate(*S.outside(y))
        else:
            code = engine.MAX_ITER
        self._counts = tuple(int(v) for v in counts)  # type: ignore[assignment]
        x = self._x_out.astype(np.float64)
        r = S.residual(S.C @ x)
        self._obj = 0.5 * float(r @ r) + float(f @ x)
        return code

    def _stopped(self) -> bool:
        """Whether the time limit has passed or the user pressed Ctrl-C."""
        return bool(self._w.cnt[INTERRUPT]) or perf_counter() > self._run_params.deadline

    def _soft_miss(self, S: SoftRows, y: FloatArray, D: FloatArray) -> float:
        """Add the error of the engine's gradient to the dual residual; how far it misses (≤ 1).

        The engine's gradient term is that of the rows fitted, read from their factor; the
        true one is ``Cᵀ(y − clip(y))`` of all rows. Only what exceeds the rounding error of
        computing the latter counts, as least squares is measured on its factor too.
        """
        w, n = self._w, self._n
        g = w.g[:n].astype(np.float64) / (self._c * D)
        f = w.f[:n].astype(np.float64) / (self._c * D)
        true = S.C.T @ S.residual(y)
        diff = np.abs(true - (g - f))
        primal, dual, gap = self._residuals
        tol, rel = self._tol_user
        scale = max(float(np.max(np.abs(f), initial=0.0)), float(np.max(np.abs(g), initial=0.0)))
        if dual + float(np.max(diff, initial=0.0)) > tol + rel * scale:
            diff = np.maximum(diff - S.rounding(self._x_out, y), 0.0)
        error = float(np.max(diff, initial=0.0))
        self._residuals = (primal, dual + error, gap)
        return (dual + error) / (tol + rel * scale)

    def _soft_suboptimal(self, code: int, miss: float) -> int:
        if code != SUBOPTIMAL:
            self._inaccuracy = (
                f"optimal for the working precision, but the stationarity of the soft rows "
                f"misses its tolerance {miss:.1f} times"
            )
        return SUBOPTIMAL

    def _remap(self) -> None:
        """Map the original bounds into the workspace (O(n + m), no allocation)."""
        assert self._pm is not None
        w, n = self._w, self._n
        lb, ub, lbA, ubA = self._data
        self._outcome = presolve_map.apply(
            self._pm, self._state, lb, ub, lbA, ubA, w.lb[:n], w.ub[:n], w.lbA, w.ubA, self._tol_p
        )
        scaling.apply_bounds(self._D, self._E, w.lb[:n], w.ub[:n], w.lbA, w.ubA)

    def _infeasible_data(self, seconds: float) -> Result:
        """Return the result for bounds the data map found contradictory (no engine run)."""
        assert self._pm is not None
        n, w = self._n, self._w
        outcome, index = self._outcome
        self._lam_x_out[:] = 0.0
        self._lam_A_out[:] = 0.0
        self._ws_out[:] = 0
        proved = presolve_map.farkas(
            self._pm, self._state, self._data[2], outcome, index, n, self._cert_out
        )
        message = (
            "the affine constraints admit no point"
            if proved
            else "the bounds are inconsistent (lb > ub or lbA > ubA)"
        )
        np.multiply(w.x[:n], self._D, out=self._x_out)
        return Result(
            status=Status.INFEASIBLE,
            x=self._x_view,
            lam_x=self._lam_x_view,
            lam_A=self._lam_A_view,
            objective=math.inf,
            working_set=self._ws_view,
            certificate=self._cert_view if proved else None,
            solve_time=seconds,
            message=message,
        )

    def _proximal_weights(self, definite: bool, scratch: bool) -> tuple[float, float, float]:
        """Return the proximal weights of the three attempts (:func:`driver.minimize_with_restart`).

        ``(0, ρ_1, ρ_2)`` if ``H`` is solved directly, else ``(ρ_1, ρ_2, ρ_3)``; the weights are
        ``Options._proximal_weights`` times ``max|H|``, ``ρ_1`` the small one, and
        ``ρ_3 = Options._last_weight·max|H|`` (0: no third attempt). Two Cholesky
        attempts on the workspace (ROADMAP D12): ``H + ρ_2 I`` decides whether ``H`` is convex
        to within the tolerance (``ValueError`` if it is not), ``H − δ·max|H|·I`` whether it
        is positive definite enough to be solved without a proximal term
        (``Options._direct_margin``; a numerical error falls back to the proximal loop). A
        given ``prox_rho`` asks for ``δ·max|H| = ρ/100``; a least-squares factor uses that too.

        Called when the factor is empty (``NF = K = 0``: a fresh workspace, or after
        ``face.invalidate``), so ``W`` and ``perm`` are scratch; or with ``scratch``, which
        allocates its own. ``definite`` skips both attempts: ``H`` is solved directly.
        """
        w = self._w
        if isinstance(self._H, metric.Factor):
            scale = float(np.max(self._H.cn))  # max|CᵀC| is on the diagonal
        else:
            scale = data.max_abs(self._H)
        # no row is left in the fit (H = 0): the proximal term keeps the size it had
        scale = self._scale = scale or self._scale
        first, rho = (r * scale for r in self._opts._proximal_weights(self._dtype))
        rho = max(first, rho)
        factor = isinstance(self._H, metric.Factor)
        delta = None if factor else self._opts._direct_margin(self._dtype)
        margin = PD_MARGIN * rho if delta is None else delta * scale
        if definite:
            kind = 0
        elif scratch:
            kind = metric.definiteness(
                self._H,
                np.empty_like(w.perm),
                -margin,
                rho,
                np.empty((self._n + 1,) * 2, w.W.dtype),
            )
        else:
            kind = metric.definiteness(self._H, w.perm, -margin, rho, w.W)
        strict, convex = kind == 0, kind <= 1
        if not convex:
            raise ValueError(
                "H is not positive semidefinite: it has an eigenvalue below "
                f"-{rho:.3g} (prox_rho times the largest entry of H); only convex "
                "problems are supported"
            )
        if not strict:
            return first, rho, self._opts._last_weight(self._dtype) * scale
        if factor:
            return 0.0, rho, 0.0  # direct, the proximal weight for a restart (a dependent face)
        if delta is None:
            return 0.0, 0.0, 0.0
        return 0.0, first, rho

    def _read_counts(self) -> tuple[int, int, int, int, int]:
        """Return the counters of the last engine run of the solve (its last attempt).

        ``(iterations, passes, Phase I iterations, iterations of discarded attempts,
        restarts)``. The factor updates and rebuilds are totals over all runs of the solve
        (``TOTAL_*``, added by the engine).
        """
        c = self._w.cnt
        return (int(c[ITER]), int(c[OUTER_ITER]), int(c[PHASE1_ITER]), int(c[RESTART_ITER]),
                int(c[ATTEMPTS]) - 1)  # fmt: skip

    def _add_counts(self) -> None:
        """Add the counters of a refinement solve to those of the solve it refines."""
        self._counts = tuple(  # type: ignore[assignment]
            a + b for a, b in zip(self._counts, self._read_counts(), strict=True)
        )

    def _finish(self, code: int) -> tuple[float, float]:
        """Unscale the solution into the output buffers and measure it (one compiled call).

        Stores the residuals, the objective and whether the certificate is non-zero; returns
        the scales ``(dual_scale, gap_scale)`` of the relative tolerance.
        """
        w = self._w
        presolved = self._pm is not None
        out = (
            (self._lam_x_red, self._lam_A_red, self._cert_red)
            if presolved
            else (self._lam_x_out, self._lam_A_out, self._cert_out)
        )
        primal, dual, gap, dscale, gscale, obj, has_cert = measure.write_outputs(
            w, self._D, self._E, self._c, code == engine.UNBOUNDED, self._x_out, out[0], out[1],
            out[2], self._ws_out, not presolved,
        )  # fmt: skip
        self._residuals = (primal, dual, gap)
        self._obj = obj
        if self._ls is not None:  # the engine's objective omits the terms of d: use the data
            C, d = self._ls[0].astype(np.float64), self._ls[1].astype(np.float64)
            x = self._x_out.astype(np.float64)
            # the current f (update may have changed it), unscaled exactly: powers of two
            f = w.f[: self._n].astype(np.float64) / (self._c * self._D.astype(np.float64))
            res = C @ x - d
            self._obj = 0.5 * float(res @ res) + float(f @ x)
        elif self._rows is not None:
            x64: FloatArray = self._x_out.astype(np.float64)
            f = w.f[: self._n].astype(np.float64) / (self._c * self._D.astype(np.float64))
            self._obj = self._rows.cost(x64) + float(f @ x64)
        self._has_cert = has_cert
        return dscale, gscale

    def _refine(self, scales: tuple[float, float]) -> int:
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
        ``self._inaccuracy``. The primal residual is not part of this check: the engine
        enforces it on the unscaled bounds.
        """
        p = self._run_params
        tol, rel = self._tol_user
        params = p
        miss = math.inf
        self._inaccuracy = ""
        for attempt in range(REFINE_TRIES + 1):
            dual_ratio, gap_ratio = self._misses(scales)
            ratio = max(dual_ratio, gap_ratio)
            if ratio <= 1.0:
                return engine.OPTIMAL
            if attempt == REFINE_TRIES or ratio > miss / REFINE_GAIN:
                break  # out of attempts, or the last one did not help: the rounding floor
            miss = ratio
            # the scaled thresholds that would meet the unscaled ones, with a margin
            factor = min(1.0 / REFINE_CUT, 1.0 / (REFINE_MARGIN * ratio))
            params = params._replace(
                tol_dual=params.tol_dual * factor, tol_rel=params.tol_rel * factor
            )
            # the full budget: a refinement that cycles is stopped by the exact cycle
            # detection (cycle.py), not by a guessed iteration count
            code = driver.minimize_with_restart(
                self._H, self._H0, self._w, self._rho, self._rho_retry, self._rho_last,
                params, self._max_iter,
            )  # fmt: skip
            self._add_counts()
            if code in (engine.INTERRUPTED, engine.TIME_LIMIT):
                # the user's stop applies to the refinement too: do not run another solve
                # (it could end before it looks at the flag and hide the stop)
                self._finish(code)
                return code
            if code != engine.OPTIMAL:
                # undo the refinement with the original tolerances, then judge that result
                code = driver.minimize_with_restart(
                    self._H,
                    self._H0,
                    self._w,
                    self._rho,
                    self._rho_retry,
                    self._rho_last,
                    p,
                    self._max_iter,
                )
                self._add_counts()
                scales = self._finish(code)
                if code != engine.OPTIMAL:
                    return code
                dual_ratio, gap_ratio = self._misses(scales)
                if max(dual_ratio, gap_ratio) <= 1.0:
                    return engine.OPTIMAL
                break
            scales = self._finish(code)
        _, dual, gap = self._residuals
        dscale, gscale = scales
        if dual_ratio >= gap_ratio:
            name, value, limit = "dual residual (stationarity)", dual, tol + rel * dscale
        else:
            name, value, limit = "duality gap", gap, tol + rel * gscale
        self._inaccuracy = (
            f"optimal for the working precision, but the {name} is {value:.2e} against the "
            f"tolerance {limit:.2e}: the problem is too badly scaled for that tolerance"
        )
        return SUBOPTIMAL

    def _misses(self, scales: tuple[float, float]) -> tuple[float, float]:
        """How far the stationarity and the duality gap miss their tolerances (≤ 1: met)."""
        tol, rel = self._tol_user
        _, dual, gap = self._residuals
        dscale, gscale = scales
        return dual / (tol + rel * dscale), gap / (tol + rel * gscale)

    def _result(self, code: int, seconds: float) -> Result:
        status, message = _STATUS[code]
        if status is Status.SUBOPTIMAL:
            message = self._inaccuracy
        elif status is Status.NUMERICAL_ERROR and self._w.cnt[CYCLED]:
            message = (
                "cycling: the working set and the iterate repeated exactly, so the run would "
                "never end (a degenerate vertex the anti-cycling rules did not resolve)"
            )
        has_cert = self._has_cert and status in (
            Status.INFEASIBLE, Status.UNBOUNDED, Status.OPTIMAL, Status.SUBOPTIMAL
        )  # fmt: skip
        if status is Status.INFEASIBLE and not has_cert:
            message = "the bounds are inconsistent (lb > ub or lbA > ubA)"
        wants_cert = has_cert or status in (Status.OPTIMAL, Status.SUBOPTIMAL)
        if self._pm is not None:
            self._postsolve(status, wants_cert)
        if status in (Status.INFEASIBLE, Status.UNBOUNDED):
            self._residuals = (math.inf, math.inf, math.inf)
        iterations, passes, phase1, discarded, restarts = self._counts
        updates, refacts = int(self._w.cnt[TOTAL_UPDATES]), int(self._w.cnt[TOTAL_REFACTS])
        if status is Status.INFEASIBLE and phase1 > 0:
            iterations = 0
        primal, dual, gap = self._residuals
        obj = math.inf if status is Status.INFEASIBLE else self._obj
        if status is Status.UNBOUNDED:
            obj = -math.inf
        return Result(
            status=status,
            x=self._x_view,
            lam_x=self._lam_x_view,
            lam_A=self._lam_A_view,
            objective=obj,
            iterations=iterations,
            outer_iterations=passes,
            updates=updates,
            refactorizations=refacts,
            phase1_iterations=phase1,
            restart_iterations=discarded,
            restarts=restarts,
            working_set=self._ws_view,
            stats=self._stats_view,
            certificate=self._cert_view if wants_cert else None,
            primal_residual=primal,
            dual_residual=dual,
            duality_gap=gap,
            solve_time=seconds,
            message=message,
        )

    def _postsolve(self, status: Status, wants_cert: bool) -> None:
        """Map multipliers, working set and certificate back to the original problem."""
        assert self._pm is not None
        pm, ms, w, n = self._pm, self._state, self._w, self._n
        lb, ub, lbA, ubA = self._data
        presolve_map.postsolve_ws(pm, ms, lb, ub, lbA, ubA, w.ws, w.rpos, n + 1, self._ws_out)
        presolve_map.postsolve_dual(
            pm, ms, self._lam_x_red, self._lam_A_red, self._lam_x_out, self._lam_A_out
        )
        if not wants_cert:
            return
        z, y = self._cert_red[:n], self._cert_red[n:]
        out_z, out_y = self._cert_out[:n], self._cert_out[n:]
        if status is Status.UNBOUNDED:
            presolve_map.postsolve_ray(pm, z, y, out_z, out_y)
        else:
            presolve_map.postsolve_dual(pm, ms, z, y, out_z, out_y)


def _storage(M: Matrix, kappa: bool) -> FloatArray | data.Csr:
    """Return the solver's storage of a problem matrix: ``data.Csr`` if sparse, else the array.

    ``kappa``: the ``A`` of the workspace, with a slot for Phase I's ``κ`` in every row.
    """
    if not isinstance(M, CsrMatrix):
        return M
    return data.from_rows(M.indptr, M.indices, M.data, M.shape[1], kappa)


def _readonly[T: np.ndarray](a: T) -> T:
    view = a.view()
    view.flags.writeable = False
    return view


def solve_qp(
    H: MatrixLike,
    f: ArrayLike,
    A: MatrixLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
    wx: ArrayLike | None = None,
    wA: ArrayLike | None = None,
    x0: ArrayLike | None = None,
    options: Options | None = None,
    presolve: bool = False,
    dtype: DType = np.float64,
) -> Result:
    """Solve ``min ½ xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA`` with ``H ⪰ 0``.

    Parameters
    ----------
    H, f
        Hessian (symmetric positive semidefinite) and linear term.
    A, lbA, ubA
        Affine constraints ``lbA ≤ A x ≤ ubA`` (default: unbounded rows).
    lb, ub
        Box bounds (default: unbounded).
    wx, wA
        Weights of bounds of ``x`` and ``A x`` that may be violated at the cost
        ``weight·distance`` (exact penalty; default ``inf``: hard bounds). ``lb = ub = 0`` with
        ``wx = μ`` is the term ``μ‖x‖₁``.
    x0
        Starting point (default: the origin). It is clipped into the box; if
        it violates the affine constraints, a Phase I finds a feasible start.
    options
        :class:`~nppro.Options`.
    presolve
        Reduce the rows of ``A`` first (:func:`nppro.presolve`, all reductions). The result
        still refers to the original problem. For repeated solves call
        :func:`nppro.presolve` once and use :class:`~nppro.Solver`.
    dtype
        ``numpy.float64`` (default) or ``numpy.float32``.

    Returns
    -------
    Result
        The solution with multipliers following ``H x + f + lam_x + Aᵀ lam_A = 0``.
        The arrays are copies and can be kept.

    Raises
    ------
    ValueError
        For inconsistent or non-finite data (see :class:`~nppro.Problem`), or
        if ``H`` is not positive semidefinite (see :class:`Solver`).

    Examples
    --------
    >>> import numpy as np
    >>> r = solve_qp(np.eye(2), [-2.0, -2.0], ub=1.0)
    >>> r.status.name, r.x.tolist()
    ('OPTIMAL', [1.0, 1.0])
    >>> r = solve_qp(np.eye(2), [-2.0, -2.0], A=[[1.0, 1.0]], ubA=1.0)
    >>> r.status.name, np.round(r.x, 6).tolist()
    ('OPTIMAL', [0.5, 0.5])
    """
    problem = Problem(H, f, A, lb, ub, lbA, ubA, wx=wx, wA=wA, dtype=dtype)
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()


def solve_ls(
    C: MatrixLike,
    d: ArrayLike | None = None,
    A: MatrixLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
    lbC: ArrayLike | None = None,
    ubC: ArrayLike | None = None,
    wx: ArrayLike | None = None,
    wA: ArrayLike | None = None,
    x0: ArrayLike | None = None,
    options: Options | None = None,
    presolve: bool = False,
    dtype: DType = np.float64,
) -> Result:
    """Solve the least-squares problem ``min ½‖Cx − d‖²  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA``.

    The quadratic term stays a factor: the solver computes ``Cᵀ(Cx)`` and factors ``C``
    by QR, never the product ``CᵀC``, so its accuracy depends on ``κ(C)``, not ``κ(C)²``
    (:class:`~nppro.Problem` with ``C``). A rank-deficient ``C`` (fewer rows than
    variables, or dependent columns) is fine: the solver regularizes it.

    With ``lbC`` and ``ubC`` instead of ``d`` the rows of ``C`` are *soft*: the objective is
    ``½ Σ dist(C_i x, [lbC_i, ubC_i])²``, so a row costs only when it leaves its range, and
    ``lbC_i = ubC_i`` is a target. Soft and hard constraints combine.

    Parameters
    ----------
    C, d
        The fit: ``C`` of shape ``(mc, n)``, ``d`` of shape ``(mc,)``.
    lbC, ubC
        Ranges of the rows of ``C`` (shape ``(mc,)`` or scalar; a side not given is infinite).
    A, lbA, ubA, lb, ub, wx, wA, x0, options, presolve, dtype
        As in :func:`solve_qp`.

    Returns
    -------
    Result
        As in :func:`solve_qp`: the multipliers follow ``Cᵀ(Cx − d) + lam_x + Aᵀ lam_A = 0``,
        and ``Result.objective`` is ``½‖Cx − d‖²`` (soft rows: ``Cx`` minus its nearest point
        in the range takes the place of ``Cx − d``).

    Examples
    --------
    >>> r = solve_ls([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [1.0, 2.0, 2.0], lb=0.0)
    >>> r.status.name, np.round(r.x, 6).tolist()
    ('OPTIMAL', [0.666667, 1.666667])

    A soft limit ``x ≤ 1`` next to the target ``x = 3``:

    >>> solve_ls([[1.0], [1.0]], lbC=[3.0, -np.inf], ubC=[3.0, 1.0]).x.tolist()
    [2.0]
    """
    # a sparse C is not an array: ask for its own shape
    shape: tuple[int, ...] = C.shape if hasattr(C, "shape") else np.asarray(C).shape
    if len(shape) != 2:
        raise ValueError(f"C must be a 2-D matrix, got shape {shape}")
    if d is None and lbC is None and ubC is None:
        raise ValueError("give the targets d, or the ranges lbC and ubC")
    problem = Problem(
        None, np.zeros(shape[1]), A, lb, ub, lbA, ubA, C=C, d=d, lbC=lbC, ubC=ubC, wx=wx, wA=wA,
        dtype=dtype,
    )  # fmt: skip
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()


def solve_svm(
    X: MatrixLike,
    y: ArrayLike,
    rho: ArrayLike = 1.0,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    *,
    x0: ArrayLike | None = None,
    options: Options | None = None,
    dtype: DType = np.float64,
) -> Result:
    """Train a linear support vector machine with the squared hinge loss.

    ``min ½‖ρ∘w‖² + ½ Σ_i max(0, 1 − y_i X_iw)²  s.t.  lb ≤ w ≤ ub``. The class of a new
    sample ``x`` is the sign of ``xᵀw``. A thin wrapper of :func:`solve_ls`: the rows ``y_i
    X_i`` are soft with the range ``[1, ∞)``, and ``ρ`` adds the rows ``diag(ρ) w = 0``.

    Parameters
    ----------
    X : array_like or sparse matrix of shape (samples, n)
        Features, one sample per row. For an intercept add a column of ones.
    y : array_like of shape (samples,)
        Labels, ``-1`` or ``+1``.
    rho : float or array_like of shape (n,)
        Regularization of each weight; ``0`` for one that is not regularized (an intercept).
    lb, ub : array_like of shape (n,) or scalar, optional
        Bounds of the weights.
    x0, options, dtype
        As in :func:`solve_qp`.

    Returns
    -------
    Result
        ``Result.x`` holds the weights ``w``.

    Examples
    --------
    >>> X = [[1.0, 0.0], [1.0, 1.0], [1.0, 3.0], [1.0, 4.0]]
    >>> w = solve_svm(X, [-1, -1, 1, 1], rho=[0.0, 0.1]).x
    >>> np.sign(np.asarray(X) @ w).tolist()
    [-1.0, -1.0, 1.0, 1.0]
    """
    Xd: FloatArray = np.asarray(
        require_real(X.toarray() if hasattr(X, "toarray") else X, "X"), dtype=dtype
    )
    if Xd.ndim != 2:
        raise ValueError(f"X must be a 2-D matrix, got shape {Xd.shape}")
    labels: FloatArray = np.asarray(require_real(y, "y"), dtype=dtype)
    if labels.shape != (Xd.shape[0],) or not np.all(np.abs(labels) == 1.0):
        raise ValueError(f"y must hold {Xd.shape[0]} labels -1 or +1")
    weights = np.broadcast_to(np.asarray(require_real(rho, "rho"), dtype=dtype), (Xd.shape[1],))
    if not np.all(weights >= 0.0):
        raise ValueError("rho must be non-negative")
    ridge = np.diag(weights)[weights > 0.0]
    k = ridge.shape[0]
    return solve_ls(
        np.vstack([labels[:, None] * Xd, ridge]),
        lb=lb, ub=ub, x0=x0, options=options, dtype=dtype,
        lbC=np.concatenate([np.ones(labels.size), np.zeros(k)]),
        ubC=np.concatenate([np.full(labels.size, np.inf), np.zeros(k)]),
    )  # fmt: skip


def solve_lp(
    f: ArrayLike,
    A: MatrixLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
    wx: ArrayLike | None = None,
    wA: ArrayLike | None = None,
    x0: ArrayLike | None = None,
    options: Options | None = None,
    presolve: bool = False,
    dtype: DType = np.float64,
) -> Result:
    """Solve the linear program ``min fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA``.

    The arguments and the result are those of :func:`solve_qp` without ``H``.
    ``INFEASIBLE`` and ``UNBOUNDED`` come with a verified certificate in
    ``Result.certificate``.

    Examples
    --------
    >>> r = solve_lp([-1.0, -1.0], A=[[1.0, 2.0]], ubA=3.0, lb=0.0)
    >>> r.status.name, np.round(r.x, 6).tolist()
    ('OPTIMAL', [3.0, 0.0])
    """
    problem = Problem(None, f, A, lb, ub, lbA, ubA, wx=wx, wA=wA, dtype=dtype)
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()
