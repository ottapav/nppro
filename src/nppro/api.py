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

from nppro._core import data, driver, engine, kernels, measure, metric, presolve_map, scaling
from nppro._core.workspace import (
    ATTEMPTS,
    CYCLED,
    EV_RELEASES,
    INTERRUPT,
    ITER,
    N_EVENTS,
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
from nppro.options import Options
from nppro.presolve import PresolvedProblem
from nppro.presolve import presolve as _presolve
from nppro.problem import Matrix, MatrixLike, Problem, to_dense
from nppro.result import Result, Status
from nppro.sparse import CsrMatrix

__all__ = ["NodeState", "Solver", "solve_lp", "solve_ls", "solve_qp"]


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
        The data ``f, lb, ub, lbA, ubA`` are copied into the solver; ``H`` and
        ``A`` are fixed for its lifetime. For a :class:`~nppro.PresolvedProblem`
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
        self._ls: tuple[Matrix, FloatArray] | None = None  # (C, d) to report the objective
        if problem.H is None:
            self._H: metric.Metric = self._H0
        elif C is not None:
            d: FloatArray = problem.d  # type: ignore[assignment]
            self._H = _factor_metric(to_dense(C, "C"), d, D, c, dt)  # the factor reads C dense
            self._ls = (C, d)
        elif isinstance(Hs, data.Csr):
            _scale_rows(Hs, D, D, c)
            self._H = Hs
        elif Hs is not None:
            self._H = np.empty((n, n), dtype=dt)
            kernels.scale_into(Hs, D, D, c, self._H)
        sparse_a = isinstance(As, data.Csr)
        self._w = Workspace.allocate(n, m_red, dt, dense_a=not sparse_a)
        w = self._w
        w.f[:n] = c * D * problem.f
        if isinstance(As, data.Csr):
            _scale_rows(As, E, D, 1.0)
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
        if problem.H is not None:
            self._rho, self._rho_retry, self._rho_last = self._proximal_weights()
        self._max_iter = self._opts._iteration_limit(n, m_red, proximal=self._rho > 0.0)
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
            prox_floor=o._shrink_floor(dt),
        )
        self._residuals = (math.inf, math.inf, math.inf)
        self._obj = math.inf
        self._has_cert = False
        self._inaccuracy = ""  # message of Status.SUBOPTIMAL
        self._counts = (0, 0, 0, 0, 0)
        # read-only views of the output buffers, made once (the buffers are static)
        self._x_view: FloatArray = _readonly(self._x_out)
        self._lam_x_view: FloatArray = _readonly(self._lam_x_out)
        self._lam_A_view: FloatArray = _readonly(self._lam_A_out)
        self._ws_view = _readonly(self._ws_out)
        self._cert_view: FloatArray = _readonly(self._cert_out)
        self._stats_view = _readonly(w.cnt[EV_RELEASES : EV_RELEASES + N_EVENTS])
        self._run_params = self._params
        self._checkpoints: list[tuple[NDArray[np.generic], ...]] = []  # reserve_checkpoints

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
    ) -> Solver:
        """Replace problem data in place (no allocation of workspace buffers).

        The previous solution and factor are kept, so the next :meth:`solve`
        is a warm start. ``H`` and ``A`` cannot change.

        ``d`` is the target of a least-squares problem, ``½‖Cx − d‖²``; ``C`` cannot
        change. For a ``C`` with more rows than columns the compressed target is
        recomputed from ``C`` and its triangular factor in ``O(mc·n + n²)``; if ``C``
        is near rank deficient, by a QR factorization of ``[C | d]`` as at setup.
        """
        w, n, m, dt = self._w, self._n, self._m, self._dtype
        target = None
        if d is not None:  # checked before anything is changed
            if self._ls is None:
                raise ValueError("d can only be updated for a least-squares problem")
            mc = self._ls[0].shape[0]
            target = np.array(d, dtype=np.float64)
            if target.ndim == 0:
                target = np.full(mc, target)
            if target.shape != (mc,):
                raise ValueError(f"d must have shape ({mc},), got {target.shape}")
            if not np.all(np.isfinite(target)):
                raise ValueError("d must be finite")
        if self._pm is None:
            targets = {"lb": w.lb, "ub": w.ub, "lbA": w.lbA, "ubA": w.ubA}
        else:  # bounds are kept at the size of the original problem
            targets = {"lb": self._data[0], "ub": self._data[1]}
            targets |= {"lbA": self._data[2], "ubA": self._data[3]}
        remap = False
        for name, value, size in (
            ("f", f, n),
            ("lb", lb, n),
            ("ub", ub, n),
            ("lbA", lbA, m),
            ("ubA", ubA, m),
        ):
            if value is None:
                continue
            arr = np.asarray(value, dtype=dt)
            if arr.ndim == 0:
                arr = np.full(size, arr)
            if arr.shape != (size,):
                raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
            if name == "f" and not np.all(np.isfinite(arr)):
                raise ValueError("f must be finite")
            if np.any(np.isnan(arr)):
                raise ValueError(f"{name} must not contain NaN")
            if name == "f":  # into the units of the scaled problem (exact: powers of two)
                np.multiply(arr, self._D, out=w.f[:n])
                w.f[:n] *= self._c
                continue
            targets[name][:size] = arr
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
        return self

    def _set_target(self, d: FloatArray) -> None:
        """Replace ``d`` in the metric of least squares (:func:`_factor_metric`)."""
        assert self._ls is not None
        F = self._H
        assert isinstance(F, metric.Factor)
        C = self._ls[0]
        if C.shape[0] > self._n:  # the factor holds the triangle of a tall C
            F.d[:] = _compressed_target(F.Ct.T, F.g, C, d, self._D, self._c)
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
            arr = np.broadcast_to(np.asarray(value, dtype=dt), ix.shape)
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
        x = np.asarray(state.x, dtype=self._dtype)
        if x.shape != (self._n,) or not np.all(np.isfinite(x)):
            raise ValueError(f"state.x must be a finite array of shape ({self._n},)")
        np.divide(x, self._D, out=self._w.x[: self._n])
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
        elif isinstance(self._H, data.Csr):  # shares the entries, not the scratch row
            new._H = self._H._replace(row=np.zeros_like(self._H.row))
        new._x_out = np.zeros(n, dtype=dt)
        new._ws_out = np.zeros(n + self._m, dtype=np.int8)
        new._cert_out = np.zeros(n + self._m, dtype=dt)
        new._lam_x_out = np.zeros(n, dtype=dt)
        new._lam_A_out = np.zeros(self._m, dtype=dt)
        new._x_view, new._lam_x_view = _readonly(new._x_out), _readonly(new._lam_x_out)
        new._lam_A_view, new._ws_view = _readonly(new._lam_A_out), _readonly(new._ws_out)
        new._cert_view = _readonly(new._cert_out)
        new._stats_view = _readonly(w.cnt[EV_RELEASES : EV_RELEASES + N_EVENTS])
        new._residuals = (math.inf, math.inf, math.inf)
        new._obj = math.inf
        new._has_cert = False
        new._inaccuracy = ""
        new._counts = (0, 0, 0, 0, 0)
        new._run_params = self._params
        new._checkpoints = []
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
        return self

    def checkpoint(self, slot: int) -> None:
        """Copy the whole solver state (iterate, working set, factor, bounds) into ``slot``.

        A copy of the workspace buffers, no update and no allocation; :meth:`rollback`
        returns to exactly this state. See :meth:`reserve_checkpoints`.
        """
        buffers = self._checkpoint_slot(slot)
        for dst, src in zip(buffers, self._state_arrays(), strict=True):
            np.copyto(dst, src)

    def rollback(self, slot: int) -> None:
        """Restore the state saved by :meth:`checkpoint` into ``slot`` (a copy, no rebuild)."""
        buffers = self._checkpoint_slot(slot)
        for src, dst in zip(buffers, self._state_arrays(), strict=True):
            np.copyto(dst, src)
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
            start = np.asarray(x0, dtype=dt)
            if start.shape != (n,) or not np.all(np.isfinite(start)):
                raise ValueError(f"x0 must be a finite array of shape ({n},)")
            np.divide(start, self._D, out=w.x[:n])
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
            code = driver.minimize_with_restart(
                self._H, self._H0, w, self._rho, self._rho_retry, self._rho_last,
                params, self._max_iter,
            )  # fmt: skip
            self._counts = self._read_counts()
            scales = self._finish(code)
            if code == engine.OPTIMAL:
                code = self._refine(scales)
        result = self._result(code, perf_counter() - t0)
        if self._opts.verbose:
            print(result.summary())
        return result

    # ------------------------------------------------------------------ internals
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

    def _proximal_weights(self) -> tuple[float, float, float]:
        """Return the proximal weights of the three attempts (:func:`driver.minimize_with_restart`).

        ``(0, ρ_1, ρ_2)`` if ``H`` is solved directly, else ``(ρ_1, ρ_2, ρ_3)``; the weights are
        ``Options._proximal_weights`` times ``max|H|``, ``ρ_1`` the small one, and
        ``ρ_3 = Options._last_weight·max|H|`` (0: no third attempt). Two Cholesky
        attempts on the workspace (ROADMAP D12): ``H + ρ_2 I`` decides whether ``H`` is convex
        to within the tolerance (``ValueError`` if it is not), ``H − δ·max|H|·I`` whether it
        is positive definite enough to be solved without a proximal term
        (``Options._direct_margin``; a numerical error falls back to the proximal loop). A
        given ``prox_rho`` asks for ``δ·max|H| = ρ/100``; a least-squares factor uses that too.

        Called once, on the fresh workspace: its factor is empty (``NF = K = 0``), so
        ``W`` and ``perm`` are scratch and the face needs no invalidation afterwards.
        """
        w = self._w
        if isinstance(self._H, metric.Factor):
            scale = float(np.max(self._H.cn))  # max|CᵀC| is on the diagonal
        else:
            scale = data.max_abs(self._H)
        first, rho = (r * scale for r in self._opts._proximal_weights(self._dtype))
        rho = max(first, rho)
        factor = isinstance(self._H, metric.Factor)
        delta = None if factor else self._opts._direct_margin(self._dtype)
        margin = PD_MARGIN * rho if delta is None else delta * scale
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


def _scale_rows(S: data.Csr, left: FloatArray, right: FloatArray, c: float) -> None:
    """Scale ``S`` in place as ``kernels.scale_into``: ``(c·left_i·s_ij)·right_j`` (κ unscaled)."""
    rows = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
    r = np.append(right.astype(np.float64), 1.0)  # κ's column (its slots are zero here)
    li = c * left.astype(np.float64)[rows]
    S.values[:] = (li * S.values.astype(np.float64)) * r[np.minimum(S.indices, r.size - 1)]


def _factor_metric(
    C: FloatArray, d: FloatArray, D: FloatArray, c: float, dt: DType
) -> metric.Factor:
    """Return the scaled least-squares metric: ``C̃ = √c·C·D``, ``d̃ = √c·d``.

    Then ``½‖C̃x̃ − d̃‖² = c·½‖Cx − d‖²`` for ``x = D x̃``, and ``C̃ᵀC̃ = c·DHD`` as for ``H``.
    A tall ``C̃`` (more rows than columns) is replaced by its dyadic QR ``U, G``
    (:func:`kernels.dyadic_qr`, no ``Q``) and ``d̃`` by the rotated target ``e``:
    ``½‖Cx − d‖² = ½‖G^½(Ux − e)‖² + const``, so the accuracy is the same and every read
    costs at most ``n`` instead of ``mc``.
    """
    Cs = (np.sqrt(c) * C.astype(np.float64) * D.astype(np.float64)).astype(dt)
    ds = (np.sqrt(c) * d.astype(np.float64)).astype(dt)
    mc, n = Cs.shape
    tri = mc > n
    if tri:
        U, g, e = _triangle(Cs, ds)
        Cs, ds, mc = U.astype(dt), e.astype(dt), n
        gs: FloatArray = g.astype(dt)
    else:
        gs = np.ones(mc, dtype=dt)
    absC = np.abs(Cs)
    return metric.Factor(
        Ct=np.ascontiguousarray(Cs.T),
        g=gs,
        d=ds,
        e=(absC.T @ (gs * np.abs(ds))).astype(dt),
        cn=np.einsum("q,qi,qi->i", gs, Cs, Cs).astype(dt),
        bn=(absC.T @ (gs * absC.sum(axis=1))).astype(dt),
        r=np.zeros(mc, dtype=dt),
        u=np.zeros(mc, dtype=dt),
        z=np.zeros(n, dtype=dt),
        s=np.zeros(n, dtype=dt),
        tri=tri,
    )


def _triangle(C: FloatArray, d: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``U, g, e`` of the dyadic QR of ``[C | d]``, computed in float64."""
    n = C.shape[1]
    M = np.ascontiguousarray(np.column_stack([C, d]).astype(np.float64))
    W = np.zeros((n, n + 1))
    kernels.dyadic_qr(M, n, W, np.zeros(n + 1))
    U = np.triu(W[:, :n], 1)
    np.fill_diagonal(U, 1.0)
    return U, np.diagonal(W).copy(), W[:, n].copy()


def _compressed_target(
    U: FloatArray, g: FloatArray, C: Matrix, d: FloatArray, D: FloatArray, c: float
) -> FloatArray:
    """Return the rotated target ``e`` for the factor ``U, g`` of ``C̃ = √c·C·D``, without ``Q``.

    ``UᵀGU = C̃ᵀC̃``, so ``e`` solves ``UᵀG e = C̃ᵀd̃`` (the seminormal equations), whose
    error grows with ``κ(C)²``. One correction from the residual of the fit ``x = U⁻¹e``
    brings it to ``κ(C)`` (Björck). The error left is about the square of the relative
    correction, so a correction above ``√ε`` (``C`` near rank deficient) is not trusted and
    ``e`` comes from the dyadic QR of ``[C̃ | d̃]``, as at setup.
    """
    scale, n = np.sqrt(c), U.shape[0]
    D = D.astype(np.float64)
    C = C.astype(np.float64)
    target = scale * d
    Ud = np.ascontiguousarray(U, dtype=np.float64)  # one compiled kernel per dtype

    def solve_t(v: FloatArray) -> FloatArray:  # (UᵀG)⁻¹ C̃ᵀ v
        out: FloatArray = scale * D * (C.T @ v)
        kernels.trsv_unit_t(Ud, n, out)
        out /= g
        return out

    if np.all(g > 0.0):
        e = solve_t(target)
        x = e.copy()
        kernels.trsv_unit(Ud, n, x)
        de = solve_t(target - scale * (C @ (D * x)))
        root = np.sqrt(g.astype(np.float64))
        tol = math.sqrt(np.finfo(U.dtype).eps)
        if np.linalg.norm(root * de) <= tol * np.linalg.norm(root * e):
            return e + de
    Cs = (scale * to_dense(C, "C") * D).astype(U.dtype)
    return _triangle(Cs, target.astype(U.dtype))[2]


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
    problem = Problem(H, f, A, lb, ub, lbA, ubA, dtype=dtype)
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()


def solve_ls(
    C: MatrixLike,
    d: ArrayLike,
    A: MatrixLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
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

    Parameters
    ----------
    C, d
        The fit: ``C`` of shape ``(mc, n)``, ``d`` of shape ``(mc,)``.
    A, lbA, ubA, lb, ub, x0, options, presolve, dtype
        As in :func:`solve_qp`.

    Returns
    -------
    Result
        As in :func:`solve_qp`: the multipliers follow ``Cᵀ(Cx − d) + lam_x + Aᵀ lam_A = 0``,
        and ``Result.objective`` is ``½‖Cx − d‖²``.

    Examples
    --------
    >>> r = solve_ls([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [1.0, 2.0, 2.0], lb=0.0)
    >>> r.status.name, np.round(r.x, 6).tolist()
    ('OPTIMAL', [0.666667, 1.666667])
    """
    # a sparse C is not an array: ask for its own shape
    shape: tuple[int, ...] = C.shape if hasattr(C, "shape") else np.asarray(C).shape
    if len(shape) != 2:
        raise ValueError(f"C must be a 2-D matrix, got shape {shape}")
    problem = Problem(None, np.zeros(shape[1]), A, lb, ub, lbA, ubA, C=C, d=d, dtype=dtype)
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()


def solve_lp(
    f: ArrayLike,
    A: MatrixLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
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
    problem = Problem(None, f, A, lb, ub, lbA, ubA, dtype=dtype)
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()
