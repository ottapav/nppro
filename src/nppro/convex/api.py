"""Public entry points (ROADMAP §3): ``Solver``, ``solve_qp``, ``solve_ls`` and ``solve_lp``.

``Solver`` owns the static workspace and makes one compiled call per
``solve()``. The one-shot functions are a ``Solver`` that is used once.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nppro.convex import _checks
from nppro.convex._engine_run import NO_RESULT, EngineRun
from nppro.convex._interrupt import sigint_flag
from nppro.convex.derivative import Derivative, Gradient, loss_gradient, solution_change
from nppro.convex.options import Options
from nppro.convex.presolve import PresolvedProblem
from nppro.convex.presolve import presolve as _presolve
from nppro.convex.problem import Matrix, MatrixLike, Problem, to_dense
from nppro.convex.result import Result, Status
from nppro.convex.sparse import CsrMatrix
from nppro.core import (
    data,
    engine,
    face,
    metric,
    presolve_map,
    scaling,
    settings,
    setup,
    workspace,
)
from nppro.core import rows as row_factor
from nppro.core.arrays import DType, FloatArray, Int8Array
from nppro.core.penalty import Penalties
from nppro.core.rows import RowFactor
from nppro.core.soft import SoftRows
from nppro.core.workspace import Workspace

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
    ws: Int8Array


# the event counters of a solve (Result.stats)
_EVENTS = slice(workspace.EV_RELEASES, workspace.EV_RELEASES + workspace.N_EVENTS)
_STATUS = {
    engine.OPTIMAL: (Status.OPTIMAL, "optimal"),
    engine.SUBOPTIMAL: (Status.SUBOPTIMAL, ""),  # the message names the limiting term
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
_NO_TARGET = "soft least squares has the ranges lbC and ubC, no target d"
_ONLY_SOFT = "lbC, ubC and wC can only be updated for soft least squares"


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
        (or nearly singular) one by a proximal loop around the same engine.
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
        is the proximal weight: ``1e-4`` (float32: ``1e-2``) times the largest entry of the
        scaled ``H``.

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
        H0 = np.zeros((0, 0), dtype=dt)  # writeable: one array type for every H (one compile)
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
        # scaling (docs/history.md M7): the workspace holds H̃ = c·DHD, f̃ = c·Df, Ã = EAD
        if self._opts.scaling:
            scale = scaling.compute(Hs, As, problem.qp_f)
        else:
            scale = scaling.identity(n, m_red)
        D, E, c = scale
        # H is copied (scaled), so the solver does not depend on the caller's array
        # (D, E and c are powers of two: the scaled entries are exact)
        C = problem.C  # least squares, H = CᵀC
        ls: tuple[Matrix, FloatArray] | None = None
        self._soft: SoftRows | None = None  # the rows of C, if they have ranges
        if C is None:
            H: metric.Metric = H0 if Hs is None else setup.scaled(Hs, D, D, c)
        elif problem.lbC is not None:
            self._soft = _soft_rows(problem, D, c)
            H = setup.triangular_metric(self._soft.R, dt)  # (every solve loads its rows)
        else:
            assert problem.d is not None
            H = setup.factor_metric(to_dense(C, "C"), problem.d, D, c, dt)  # reads C dense
            ls = (C, problem.d)
        w = Workspace.allocate(n, m_red, dt, dense_a=not isinstance(As, data.Csr))
        w.f[:n] = c * D * problem.f
        w = w._replace(A=setup.scaled(As, E, D, 1.0, w.A_dense))
        self._eng = eng = EngineRun(
            self._opts, w, H, H0, scaling.astype(scale, dt),
            presolved=self._pm is not None, m=m,
        )  # fmt: skip
        eng.ls = ls
        self._outcome = (presolve_map.OK, 0)  # of the data map; always OK without presolve
        if self._pm is None:
            w.lb[:n], w.ub[:n] = problem.lb, problem.ub
            w.lbA[:], w.ubA[:] = problem.lbA, problem.ubA
            scaling.apply_bounds(eng.D, eng.E, w.lb[:n], w.ub[:n], w.lbA, w.ubA)
        else:  # the solver keeps the original bounds and maps them into the workspace
            self._data = (
                problem.lb.copy(),
                problem.ub.copy(),
                problem.lbA.copy(),
                problem.ubA.copy(),
            )
            self._state = presolve_map.MapState.allocate(n, m_red)
            self._remap()
        self._penalties: Penalties | None = None  # bounds that may be violated at a price
        if not isinstance(problem, PresolvedProblem) and problem.is_penalized:
            self._set_penalties(problem.wx, problem.wA)
        eng.set_metric(H)
        eng.plan()
        self._started = False  # w.x holds a solution or a given start
        self._optimal = False  # the outputs are the solution of the current data
        self._rows_version = 0  # changes of A
        self._make_views()
        self._checkpoints: list[tuple[NDArray[np.generic], ...]] = []  # reserve_checkpoints
        self._checkpoint_metric: list[tuple[int, int]] = []

    def _make_views(self) -> None:
        """Make the read-only views of the output buffers, once (the buffers are static)."""
        self._x_view: FloatArray = _readonly(self._eng.x_out)
        self._lam_x_view: FloatArray = _readonly(self._eng.lam_x_out)
        self._lam_A_view: FloatArray = _readonly(self._eng.lam_A_out)
        self._ws_view = _readonly(self._eng.ws_out)
        self._cert_view: FloatArray = _readonly(self._eng.cert_out)
        self._stats_view = _readonly(self._eng.w.cnt[_EVENTS])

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
        eng = self._eng
        arrays = [eng.D, eng.E, eng.x_out, eng.ws_out, eng.cert_out,
                  eng.lam_x_out, eng.lam_A_out]  # fmt: skip
        if isinstance(eng.H, np.ndarray) and eng.H is not eng.H0:
            arrays.append(eng.H)
        extra = sum(a.nbytes for a in arrays)
        for S in (eng.H, eng.w.A):  # the factor of least squares, the matrices by rows
            if isinstance(S, (metric.Factor, data.Csr)):
                extra += sum(a.nbytes for a in S if isinstance(a, np.ndarray))
        extra += sum(o.nbytes for o in (eng.rows, self._soft) if o is not None)
        if self._pm is not None:
            extra += presolve_map.state_nbytes(self._n, self._m, eng.w.lbA.size, self._dtype)
            extra += eng.raw.lam_x.nbytes + eng.raw.lam_A.nbytes + eng.raw.cert.nbytes
        total: int = eng.w.total_bytes() + extra
        return total

    def update(
        self,
        *,
        f: ArrayLike | None = None,
        lb: ArrayLike | None = None,
        ub: ArrayLike | None = None,
        lbA: ArrayLike | None = None,
        ubA: ArrayLike | None = None,
        C: MatrixLike | None = None,
        d: ArrayLike | None = None,
        lbC: ArrayLike | None = None,
        ubC: ArrayLike | None = None,
        wC: ArrayLike | None = None,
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
        :meth:`update_hessian`. ``H = 0`` makes the problem an LP. Not for a presolved problem.

        ``d`` is the target of a least-squares problem, ``½‖Cx − d‖²``. For a ``C`` with
        more rows than columns the compressed target is
        recomputed from ``C`` and its triangular factor in ``O(mc·n + n²)``; if ``C``
        is near rank deficient, by a QR factorization of ``[C | d]`` as at setup.
        ``lbC`` and ``ubC`` are the ranges of soft least squares, ``wC`` the largest forces of
        its rows (``inf`` takes a limit away), ``wx`` and ``wA`` the weights of penalized bounds.

        A new ``C`` (Gauss-Newton: the Jacobian of the next step) keeps the solution, the
        working set and the scaling, as a new ``H`` does, and is factored as at setup. It may
        have another number of rows; ``d``, or ``lbC``, ``ubC`` and ``wC``, are then needed, and
        otherwise keep their values. It replaces all rows, those of :meth:`add_rows` too. To add
        or remove some rows use :meth:`add_rows` and :meth:`remove_rows`.
        """
        w, n = self._eng.w, self._n
        # all checked before any change
        fit = None if C is None else self._new_fit(C, d, lbC, ubC, wC)
        target = None if d is None or fit is not None else self._new_target(d)
        ranges = None if fit is not None else self._new_ranges(lbC, ubC, wC)
        vectors = self._new_vectors(f=f, lb=lb, ub=ub, lbA=lbA, ubA=ubA)
        weights = None if wx is None and wA is None else self._new_weights(wx, wA)
        self._check_penalized(dict(vectors), weights)
        if H is not None or A is not None:
            self._replace_matrices(H, A)  # the last step that can fail
        self._optimal = False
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
                np.multiply(arr, self._eng.D, out=w.f[:n])
                w.f[:n] *= self._eng.c
                continue
            targets[name][: arr.size] = arr
            remap = True
            if self._pm is None:
                if name in ("lb", "ub"):
                    np.divide(targets[name][:n], self._eng.D, out=targets[name][:n])
                else:
                    np.multiply(targets[name], self._eng.E, out=targets[name])
        if remap and self._pm is not None:
            self._remap()
        if fit is not None:
            self._replace_fit(fit)
        if target is not None:
            self._eng.set_target(target)
        if ranges is not None:
            assert self._soft is not None
            self._soft.lo[:], self._soft.hi[:], self._soft.cap[:] = ranges
        return self

    def _new_vectors(self, **values: ArrayLike | None) -> list[tuple[str, FloatArray]]:
        """Check the new ``f`` and bounds; return those given, at full size."""
        out = []
        for name, value in values.items():
            if value is None:
                continue
            if name == "f":
                arr = _checks.vector(value, name, self._n, self._dtype, finite=True)
            else:
                size = self._m if name in ("lbA", "ubA") else self._n
                arr = _checks.bound(value, name, size, self._dtype)
            out.append((name, arr))
        return out

    def _new_target(self, d: ArrayLike) -> FloatArray:
        """Check a new target of least squares."""
        if self._eng.rows is not None:
            raise ValueError("after add_rows or remove_rows the rows are not kept: d is fixed")
        if self._soft is not None:
            raise ValueError(_NO_TARGET)
        if self._eng.ls is None:
            raise ValueError("d can only be updated for a least-squares problem")
        return _checks.vector(d, "d", self._eng.ls[0].shape[0], finite=True, own=True)

    def _new_fit(
        self, C: MatrixLike, d: ArrayLike | None, lbC: ArrayLike | None, ubC: ArrayLike | None,
        wC: ArrayLike | None,
    ) -> Problem:  # fmt: skip
        """Check a new ``C`` of least squares with its target or ranges; those held by default."""
        eng = self._eng
        if self._soft is not None:
            if d is not None:
                raise ValueError(_NO_TARGET)
            lbC = self._soft.lo if lbC is None else lbC
            ubC = self._soft.hi if ubC is None else ubC
            if wC is None and np.isfinite(self._soft.cap).any():
                wC = self._soft.cap
        elif not isinstance(eng.H, metric.Factor):
            raise ValueError("C can only be updated for a least-squares problem")
        elif lbC is not None or ubC is not None or wC is not None:
            raise ValueError(_ONLY_SOFT)
        elif d is None:
            if eng.ls is None:
                raise ValueError("after add_rows or remove_rows a new C needs its target d")
            d = eng.ls[1]
        new = Problem(None, np.zeros(self._n), C=C, d=d, lbC=lbC, ubC=ubC, wC=wC, dtype=self._dtype)
        assert new.C is not None
        return new

    def _replace_fit(self, new: Problem) -> None:
        """Take the ``C`` of ``new`` with its target or ranges, in the scaling of the solver."""
        eng = self._eng
        assert new.C is not None
        if self._soft is not None:
            self._soft = _soft_rows(new, eng.D, eng.c)
            return
        assert new.d is not None
        eng.replace_fit(new.C, new.d)

    def _new_weights(self, wx: ArrayLike | None, wA: ArrayLike | None) -> list[FloatArray]:
        """Check new weights; the side not given keeps its values."""
        if self._pm is not None or self._soft is not None:
            raise ValueError("a presolved problem or soft rows cannot have penalized bounds")
        old, eng, n = self._penalties, self._eng, self._n
        weights = np.full(eng.w.val.size, np.inf) if old is None else old.weights
        given = []
        for name, value, held in (
            ("wx", wx, weights[:n] / (eng.c * eng.D)),
            ("wA", wA, weights[n + 1 :] * eng.E / eng.c),
        ):
            given.append(
                _checks.weights(held if value is None else value, name, held.size, self._dtype)
            )
        return given

    def _check_penalized(
        self, new: dict[str, FloatArray], weights: list[FloatArray] | None
    ) -> None:
        """Refuse new data that invert the range of a bound that may be violated."""
        if weights is None:
            if self._penalties is None:
                return
            held = self._penalties.weights
            weights = [held[: self._n], held[self._n + 1 :]]
        w, D, E = self._eng.w, self._eng.D, self._eng.E
        lb, ub = new.get("lb", w.lb[: self._n] * D), new.get("ub", w.ub[: self._n] * D)
        _checks.penalized("wx", weights[0], lb, ub)
        _checks.penalized("wA", weights[1], new.get("lbA", w.lbA / E), new.get("ubA", w.ubA / E))

    def _replace_matrices(self, H: MatrixLike | None, A: MatrixLike | None) -> None:
        """Take new ``H`` and ``A`` in the scaling of the solver; nothing changes if one is bad."""
        if self._pm is not None:
            raise ValueError("H and A cannot change in a presolved problem")
        eng = self._eng
        if H is not None and isinstance(eng.H, metric.Factor):
            raise ValueError("a least-squares problem has no H: use add_rows and remove_rows")
        if H is not None and not eng.has_hessian:
            raise ValueError("the problem is an LP: H cannot be added")
        new = Problem(H, np.zeros(self._n), A, dtype=self._dtype)  # checks shape, symmetry, values
        if A is not None and new.m != self._m:
            raise ValueError(f"A must have {self._m} rows, got {new.m}")
        for name, given, value, sparse in (
            ("H", new.H is not None, new.H, eng.sparse_hessian),
            ("A", A is not None, new.A, isinstance(eng.w.A, data.Csr)),
        ):
            if given and isinstance(value, CsrMatrix) != sparse:
                raise ValueError(f"{name} must stay dense or sparse, as at the setup")
        if new.H is not None:
            eng.replace_hessian(setup.scaled(_storage(new.H, kappa=False), eng.D, eng.D, eng.c))
        elif H is not None:
            eng.replace_hessian(eng.H0)  # it is 0: a linear program
        if A is not None:
            As = setup.scaled(_storage(new.A, kappa=True), eng.E, eng.D, 1.0, _array(eng.w.A))
            eng.w = eng.w._replace(A=As)
            self._rows_version += 1
        face.invalidate(eng.w)  # it holds the old matrices
        eng.plan()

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
        eng = self._eng
        if not isinstance(eng.H, np.ndarray) or not eng.has_hessian or eng.sparse_hessian:
            raise ValueError("update_hessian needs a dense H (least squares: use add_rows)")
        old = np.zeros((self._n, self._n), self._dtype) if eng.is_lp else eng.H
        vectors = _checks.rows(V, "V", self._n)
        weights = _checks.vector(g, "g", len(vectors), finite=True)
        vectors, weights = vectors[weights != 0.0], weights[weights != 0.0]
        order = np.argsort(weights < 0.0, kind="stable")  # what is added comes first
        scaled = (vectors * eng.D)[order].astype(self._dtype)
        gs = weights[order] * eng.c
        H = old + ((scaled.T * gs) @ scaled).astype(self._dtype)
        H = 0.5 * (H + H.T)
        zero = eng.is_lp  # the factor is that of an LP then
        definite = not zero and eng.weights.first == 0.0 and bool(np.all(gs > 0.0))
        kept = eng.replace_hessian(H, definite=definite)
        if zero:
            face.invalidate(eng.w)
        self._optimal = False
        eng.plan()  # the terms may fill in a sparse pattern
        if kept and eng.w.cnt[workspace.NF] > 0:
            row = np.zeros(self._n + 1, dtype=self._dtype)
            for v, weight in zip(scaled, gs, strict=True):
                row[:-1] = v
                if face.change_metric(eng.w, row, float(weight)) != face.OK:
                    face.invalidate(eng.w)
                    break
        return self

    def _new_ranges(
        self, lbC: ArrayLike | None, ubC: ArrayLike | None, wC: ArrayLike | None
    ) -> tuple[FloatArray, FloatArray, FloatArray] | None:
        """Check new ranges and limits of soft least squares; what is not given keeps its values."""
        if lbC is None and ubC is None and wC is None:
            return None
        if self._soft is None:
            raise ValueError(_ONLY_SOFT)
        out = []
        for name, value, old in (("lbC", lbC, self._soft.lo), ("ubC", ubC, self._soft.hi)):
            out.append(old if value is None else _checks.bound(value, name, old.size, own=True))
        lo, hi = out
        _checks.ranges(lo, hi)
        cap = self._soft.cap if wC is None else _checks.weights(wC, "wC", lo.size)
        return lo, hi, cap

    # -------------------------------------------------------- rows of a least-squares problem
    def add_rows(self, C: ArrayLike, d: ArrayLike, *, forget: float = 1.0) -> Solver:
        """Add rows to a least-squares problem: recursive least squares, under the constraints.

        The objective becomes ``forget·½‖Cx − d‖²`` of the rows so far plus ``½‖C_new x −
        d_new‖²``; ``f`` and the constraints stay. A row costs ``O(n²)`` whatever the number
        of rows before it, and rows are not stored: the solver keeps the triangular factor of
        ``[C | d]`` (:mod:`nppro.core.rows`). The next :meth:`solve` is a warm start.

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
            row_factor.forget(R, forget)
        setup.insert(R, rows, target)
        self._eng.replace_rows(R)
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
        if not setup.withdraw(R, rows, target):
            raise ValueError("without these rows C would be rank deficient; nothing was removed")
        self._eng.replace_rows(R)
        return self

    def _check_rows(self, C: ArrayLike, d: ArrayLike) -> tuple[FloatArray, FloatArray]:
        if self._soft is not None:
            raise ValueError("rows cannot be added to or removed from soft least squares")
        if self._eng.ls is None and self._eng.rows is None:
            raise ValueError("rows can only be added to or removed from a least-squares problem")
        rows = _checks.rows(C, "C", self._n)
        return rows, _checks.vector(d, "d", len(rows), finite=True)

    def _row_factor(self) -> RowFactor:
        """Return the factor of the rows; built from the data at the first change of rows."""
        eng = self._eng
        if eng.rows is not None:
            return eng.rows
        assert eng.ls is not None
        C, d = eng.ls
        return setup.row_factor(to_dense(C, "C"), d, eng.D, eng.c)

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
        n = self._n
        ix = np.atleast_1d(np.asarray(idx))
        if ix.size == 0:
            ix = ix.astype(np.intp)
        if ix.ndim != 1 or ix.dtype.kind not in "iu":
            raise ValueError("idx must be an integer index or a 1-d array of integer indices")
        if ix.size and (int(ix.min()) < 0 or int(ix.max()) >= n):
            raise ValueError(f"idx out of range for {n} variables")
        w, presolved = self._eng.w, self._pm is not None
        held = self._data[:2] if presolved else (w.lb, w.ub)
        scale = 1.0 if presolved else self._eng.D[ix]  # (powers of two: exact)
        new = [
            None if value is None else _checks.bound(value, name, ix.size, self._dtype) / scale
            for name, value in (("lb", lb), ("ub", ub))
        ]  # both checked before any change
        if self._penalties is not None:
            lo, hi = (h[ix] if v is None else v for h, v in zip(held, new, strict=True))
            _checks.penalized("wx", self._penalties.weights[ix], lo, hi)
        self._optimal = False
        for values, h in zip(new, held, strict=True):
            if values is not None:
                h[ix] = values
        if presolved:
            self._remap()
        return self

    def snapshot(self) -> NodeState:
        """Return the current iterate and working set (copies; ``O(n + m)``, no factor)."""
        w, n = self._eng.w, self._n
        return NodeState(w.x[:n] * self._eng.D, w.ws.copy())

    def restore(self, state: NodeState) -> Solver:
        """Make ``state`` the starting point of the next :meth:`solve`.

        The factor is not part of a node: the solve reaches the node's face from the factor
        the solver holds now, by updates when the face is near and by a rebuild when it is
        not (``face.transition``). Use :meth:`checkpoint` and :meth:`rollback` to also restore
        the factor.
        """
        x = _checks.vector(state.x, "state.x", self._n, self._dtype, finite=True)
        self._optimal = False
        np.divide(x, self._eng.D, out=self._eng.w.x[: self._n])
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
        new._eng = self._eng.fork()
        w = new._eng.w
        if self._soft is not None:  # its solves write the metric: an own one
            new._soft = self._soft.copy()
            new._eng.H = setup.triangular_metric(new._soft.R, self._dtype)
        if self._penalties is not None:
            new._penalties = self._penalties.copy()
        new._make_views()
        new._checkpoints, new._checkpoint_metric = [], []
        new._optimal = False
        if self._pm is not None:
            new._data = tuple(a.copy() for a in self._data)  # type: ignore[assignment]
            new._state = presolve_map.MapState.allocate(self._n, w.lbA.size)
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
        """Copy the state of the solver into ``slot``: iterate, working set, factor, ``f``, bounds.

        A copy of the workspace buffers, no update and no allocation; :meth:`rollback`
        returns to this state. See :meth:`reserve_checkpoints`.
        """
        buffers = self._checkpoint_slot(slot)
        for dst, src in zip(buffers, self._state_arrays(), strict=True):
            np.copyto(dst, src)
        self._checkpoint_metric[slot] = (self._eng.metric_version, self._rows_version)

    def rollback(self, slot: int) -> None:
        """Restore the state saved by :meth:`checkpoint` into ``slot`` (a copy, no rebuild).

        ``f`` and the bounds are those of the checkpoint. All other data are not part of it, and
        what was changed since stays: ``H``, the rows of a least-squares problem with their target,
        ranges and limits (``C``, ``d``, ``lbC``, ``ubC``, ``wC``, :meth:`add_rows`), and the
        weights ``wx`` and ``wA``. After a new ``H`` or new rows the factor is rebuilt. A
        checkpoint made before ``A`` changed is lost (``ValueError``).
        """
        buffers = self._checkpoint_slot(slot)
        if self._checkpoint_metric[slot][1] != self._rows_version:
            raise ValueError("A changed after this checkpoint")
        self._optimal = False
        for src, dst in zip(buffers, self._state_arrays(), strict=True):
            np.copyto(dst, src)
        if self._checkpoint_metric[slot][0] != self._eng.metric_version:
            face.invalidate(self._eng.w)  # the saved factor is that of another H
        if self._pm is not None:  # re-apply the restored original bounds (sets the outcome)
            self._remap()

    def _state_arrays(self) -> tuple[NDArray[np.generic], ...]:
        """Return the arrays that make up the state of this solver (what a checkpoint copies)."""
        w = self._eng.w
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
        w, n = self._eng.w, self._n
        if x0 is not None:
            start = _checks.vector(x0, "x0", n, self._dtype, finite=True)
            np.divide(start, self._eng.D, out=w.x[:n])
            self._started = True
        if self._outcome[0] == presolve_map.OK:
            code = self._run(t0)
            self._started = True
            if self._soft is not None and code == engine.UNBOUNDED:
                w.x[:n] = 0.0  # far out on the ray: no start to choose the first rows from
                self._started = False
            result = self._result(code, perf_counter() - t0)
        else:
            result = self._infeasible_data(perf_counter() - t0)
        self._optimal = result.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
        if self._opts.verbose:
            print(result.summary())
        return result

    def _run(self, t0: float) -> int:
        """Reset the counters and run the problem, interruptible and until the time limit."""
        w = self._eng.w
        params = self._eng.params
        if self._opts.time_limit is not None:
            params = params._replace(deadline=t0 + self._opts.time_limit)
        w.cnt[workspace.INTERRUPT] = 0
        w.cnt[workspace.TOTAL_UPDATES] = 0
        w.cnt[workspace.TOTAL_REFACTS] = 0
        w.cnt[_EVENTS] = 0
        # small problems finish in microseconds: not worth installing a handler (1.7 µs)
        with sigint_flag(
            w.cnt, enabled=self._n + self._m >= settings.INTERRUPTIBLE_SIZE
        ) as interruptible:
            params = params._replace(interruptible=interruptible)
            self._eng.run_params = params
            return self._run_problem()

    # ------------------------------------------------------------------ derivatives
    def _check_derivative(self) -> None:
        """Raise if the solution has no derivative."""
        if not self._optimal:
            raise ValueError("solve the problem first: there is no optimal solution of this data")
        if self._pm is not None or self._eng.rows is not None:
            raise ValueError(
                "derivatives are not available for a presolved problem or a least-squares "
                "problem after add_rows or remove_rows"
            )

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
        lbC: ArrayLike | None = None,
        ubC: ArrayLike | None = None,
        wC: ArrayLike | None = None,
    ) -> Derivative:
        """Return the first-order change of the solution for a change of the data.

        Each argument is the change of that data (``None``: none). One solve with the face
        factor of the last :meth:`solve`. ``d`` is the target of least squares, ``lbC`` and
        ``ubC`` the ranges of soft least squares and ``wC`` the largest forces of its rows; there
        ``H`` is not data. For many parameters
        and one scalar use :meth:`gradient`, which also says where the derivative exists and
        what raises.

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
        self._check_derivative()
        return solution_change(
            self._eng, self._soft, f=f, lb=lb, ub=ub, lbA=lbA, ubA=ubA, H=H, A=A, d=d, lbC=lbC,
            ubC=ubC, wC=wC,
        )  # fmt: skip

    def gradient(self, v: ArrayLike) -> Gradient:
        """Gradient of a scalar ``L(x*)`` with respect to all data, from ``v = ∂L/∂x*``.

        ``x*`` is the solution of the last :meth:`solve` as a function of ``H, f, A`` and the
        bounds (for least squares ``C`` and ``d``, or ``lbC``, ``ubC`` and ``wC``, in place of
        ``H``).
        One solve with the face factor that the solver holds, however many data there are
        (reverse mode): a fraction of the solve itself, for tuning a controller or training
        through a QP.

        The derivative is that of the final working set. It exists where that set stays the
        same for small changes; where an active constraint has a zero multiplier, or a soft row
        lies exactly at the end of its range or where its force reaches the limit, it is one of
        the one-sided derivatives.

        Raises
        ------
        ValueError
            If the last solve did not end optimal or the data changed since, if ``v`` asks for a
            part of the solution that is not unique, or if the problem is presolved or has rows
            added later.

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
        self._check_derivative()
        return loss_gradient(self._eng, self._soft, v)

    # ------------------------------------------------------------------ internals
    def _run_problem(self) -> int:
        """Run the loop around the engine that the problem needs, if any."""
        if self._soft is not None:
            return self._eng.run_soft(self._soft, warm=self._started)
        if self._penalties is not None:
            return self._eng.run_penalized(self._penalties)
        return self._eng.run()

    def _set_penalties(self, wx: FloatArray | None, wA: FloatArray | None) -> None:
        """Scale the weights of the bounds (``None``: hard) and take them."""
        n, w = self._n, self._eng.w
        weights = np.full(w.val.size, np.inf, dtype=self._dtype)
        if wx is not None:
            weights[:n] = wx * self._eng.c * self._eng.D
        if wA is not None:
            weights[n + 1 :] = wA * self._eng.c / self._eng.E
        soft = bool(np.isfinite(weights).any())
        self._penalties = Penalties.allocate(weights, n + 1) if soft else None

    def _remap(self) -> None:
        """Map the original bounds into the workspace (O(n + m), no allocation)."""
        assert self._pm is not None
        w, n = self._eng.w, self._n
        lb, ub, lbA, ubA = self._data
        self._outcome = presolve_map.apply(
            self._pm,
            self._state,
            lb,
            ub,
            lbA,
            ubA,
            w.lb[:n],
            w.ub[:n],
            w.lbA,
            w.ubA,
            self._eng.tol_p,
        )
        scaling.apply_bounds(self._eng.D, self._eng.E, w.lb[:n], w.ub[:n], w.lbA, w.ubA)

    def _infeasible_data(self, seconds: float) -> Result:
        """Return the result for bounds the data map found contradictory (no engine run)."""
        assert self._pm is not None
        n, w = self._n, self._eng.w
        outcome, index = self._outcome
        self._eng.lam_x_out[:] = 0.0
        self._eng.lam_A_out[:] = 0.0
        self._eng.ws_out[:] = 0
        proved = presolve_map.farkas(
            self._pm, self._state, self._data[2], outcome, index, n, self._eng.cert_out
        )
        message = (
            "the affine constraints admit no point"
            if proved
            else "the bounds are inconsistent (lb > ub or lbA > ubA)"
        )
        np.multiply(w.x[:n], self._eng.D, out=self._eng.x_out)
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

    def _judge(self, code: int) -> int:
        """Measure the point of a presolved problem on the original one; return its code."""
        assert self._pm is not None
        eng = self._eng
        primal, violation = presolve_map.postsolve_primal(self._pm, eng.w, eng.scaling, *self._data)
        eng.quality = eng.quality._replace(primal=primal, violation=violation)
        if code == engine.OPTIMAL and violation > eng.wanted.primal:
            return engine.SUBOPTIMAL
        return code

    def _result(self, code: int, seconds: float) -> Result:
        if self._pm is not None:
            code = self._judge(code)
        status, message = _STATUS[code]
        if status is Status.SUBOPTIMAL:
            message = self._eng.describe_miss()
        elif self._eng.w.cnt[workspace.STOPPED_INFEASIBLE]:  # stopped: limit, clock or Ctrl-C
            message += (
                ", before a feasible point was found: x violates a constraint beyond the "
                "tolerance (primal_residual)"
            )
        elif status is Status.NUMERICAL_ERROR and self._eng.w.cnt[workspace.CYCLED]:
            message = (
                "cycling: the working set and the iterate repeated exactly, so the run would "
                "never end (a degenerate vertex the anti-cycling rules did not resolve)"
            )
        has_cert = self._eng.has_cert and status in (
            Status.INFEASIBLE, Status.UNBOUNDED, Status.OPTIMAL, Status.SUBOPTIMAL
        )  # fmt: skip
        if status is Status.INFEASIBLE and not has_cert:
            message = "the bounds are inconsistent (lb > ub or lbA > ubA)"
        wants_cert = has_cert or status in (Status.OPTIMAL, Status.SUBOPTIMAL)
        if self._pm is not None:
            self._postsolve(status, wants_cert)
        quality = self._eng.quality
        if status in (Status.INFEASIBLE, Status.UNBOUNDED):
            quality = NO_RESULT
        counts = self._eng.counts
        updates, refacts = (
            int(self._eng.w.cnt[workspace.TOTAL_UPDATES]),
            int(self._eng.w.cnt[workspace.TOTAL_REFACTS]),
        )
        obj = math.inf if status is Status.INFEASIBLE else self._eng.obj
        if status is Status.UNBOUNDED:
            obj = -math.inf
        return Result(
            status=status,
            x=self._x_view,
            lam_x=self._lam_x_view,
            lam_A=self._lam_A_view,
            objective=obj,
            iterations=counts.iterations,
            outer_iterations=counts.passes,
            updates=updates,
            refactorizations=refacts,
            phase1_iterations=counts.phase1,
            restart_iterations=counts.discarded,
            restarts=counts.restarts,
            working_set=self._ws_view,
            stats=self._stats_view,
            certificate=self._cert_view if wants_cert else None,
            primal_residual=quality.primal,
            dual_residual=quality.dual,
            duality_gap=quality.gap,
            solve_time=seconds,
            message=message,
        )

    def _postsolve(self, status: Status, wants_cert: bool) -> None:
        """Map multipliers, working set and certificate back to the original problem."""
        assert self._pm is not None
        pm, ms, w, n = self._pm, self._state, self._eng.w, self._n
        lb, ub, lbA, ubA = self._data
        presolve_map.postsolve_ws(pm, ms, lb, ub, lbA, ubA, w.ws, w.dep, n + 1, self._eng.ws_out)
        presolve_map.postsolve_dual(
            pm,
            ms,
            self._eng.raw.lam_x,
            self._eng.raw.lam_A,
            self._eng.lam_x_out,
            self._eng.lam_A_out,
        )
        if not wants_cert:
            return
        z, y = self._eng.raw.cert[:n], self._eng.raw.cert[n:]
        out_z, out_y = self._eng.cert_out[:n], self._eng.cert_out[n:]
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


def _soft_rows(problem: Problem | PresolvedProblem, D: FloatArray, c: float) -> SoftRows:
    """Return the soft rows of a problem with ranges, for the scaling ``D``, ``c``."""
    assert problem.C is not None
    assert problem.lbC is not None
    assert problem.ubC is not None
    cap = np.full(problem.lbC.size, np.inf) if problem.wC is None else problem.wC
    C = to_dense(problem.C, "C")
    return SoftRows.allocate(C, problem.lbC, problem.ubC, cap, D, math.sqrt(c))


def _array(M: data.Matrix) -> FloatArray | None:
    """Return a dense matrix, ``None`` for a sparse one."""
    return M if isinstance(M, np.ndarray) else None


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
    wC: ArrayLike | None = None,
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
    (:class:`~nppro.Problem` with ``C``), up to ``κ(C)`` of about 1e13 (1e10 with several active
    rows). A rank-deficient ``C`` (fewer rows than variables, or dependent columns) is fine: the
    fit is minimal, and ``x`` is one of its solutions.

    With ``lbC`` and ``ubC`` instead of ``d`` the rows of ``C`` are *soft*: the objective is
    ``½ Σ dist(C_i x, [lbC_i, ubC_i])²``, so a row costs only when it leaves its range, and
    ``lbC_i = ubC_i`` is a target. Soft and hard constraints combine.

    With ``wC`` the fit is *robust*, for data with outliers: a row costs ``½·dist²`` up to the
    distance ``wC_i`` and goes on linearly beyond it (the loss of Huber), so that no row pulls
    with more than the force ``wC_i``.

    Parameters
    ----------
    C, d
        The fit: ``C`` of shape ``(mc, n)``, ``d`` of shape ``(mc,)``.
    lbC, ubC
        Ranges of the rows of ``C`` (shape ``(mc,)`` or scalar; a side not given is infinite).
    wC
        Largest forces of the rows of ``C`` (shape ``(mc,)`` or scalar; default ``inf``), next to
        targets or ranges.
    A, lbA, ubA, lb, ub, wx, wA, x0, options, presolve, dtype
        As in :func:`solve_qp`.

    Returns
    -------
    Result
        As in :func:`solve_qp`: the multipliers follow ``Cᵀ(Cx − d) + lam_x + Aᵀ lam_A = 0``,
        and ``Result.objective`` is ``½‖Cx − d‖²`` (soft rows: ``Cx`` minus its nearest point
        in the range takes the place of ``Cx − d``; with ``wC`` it is clipped to ``±wC`` in the
        multipliers, and the objective is the loss above).

    Examples
    --------
    >>> r = solve_ls([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [1.0, 2.0, 2.0], lb=0.0)
    >>> r.status.name, np.round(r.x, 6).tolist()
    ('OPTIMAL', [0.666667, 1.666667])

    A soft limit ``x ≤ 1`` next to the target ``x = 3``:

    >>> solve_ls([[1.0], [1.0]], lbC=[3.0, -np.inf], ubC=[3.0, 1.0]).x.tolist()
    [2.0]

    The mean of four numbers follows an outlier, the robust fit hardly does:

    >>> C, d = np.ones((4, 1)), [1.0, 2.0, 3.0, 50.0]
    >>> solve_ls(C, d).x.tolist(), solve_ls(C, d, wC=1.5).x.tolist()
    ([14.0], [2.5])
    """
    # a sparse C is not an array: ask for its own shape
    shape: tuple[int, ...] = C.shape if hasattr(C, "shape") else np.asarray(C).shape
    if len(shape) != 2:
        raise ValueError(f"C must be a 2-D matrix, got shape {shape}")
    if d is None and lbC is None and ubC is None:
        raise ValueError("give the targets d, or the ranges lbC and ubC")
    problem = Problem(
        None, np.zeros(shape[1]), A, lb, ub, lbA, ubA, C=C, d=d, lbC=lbC, ubC=ubC, wC=wC, wx=wx,
        wA=wA, dtype=dtype,
    )  # fmt: skip
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()


def solve_svm(
    X: MatrixLike,
    y: ArrayLike,
    rho: ArrayLike = 1.0,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    *,
    loss: Literal["squared_hinge", "hinge"] = "squared_hinge",
    x0: ArrayLike | None = None,
    options: Options | None = None,
    dtype: DType = np.float64,
) -> Result:
    """Train a linear support vector machine, by default with the **squared** hinge loss.

    With the hinge ``h_i = max(0, 1 − y_i X_iw)`` of sample ``i`` and ``lb ≤ w ≤ ub``:

    * ``loss="squared_hinge"``: ``min ½‖ρ∘w‖² + ½ Σ_i h_i²``, by :func:`solve_ls` with soft
      rows. The time grows slowly with the number of samples.
    * ``loss="hinge"``: ``min ½‖ρ∘w‖² + Σ_i h_i``, the standard machine, by :func:`solve_qp`
      with penalized rows. The influence of a sample is limited (``−lam_A`` holds the dual
      variables, from 0 to 1), so outliers weigh less. It takes about one iteration per
      sample: for up to a few thousand samples.

    The class of a new sample ``x`` is the sign of ``xᵀw``. The weight ``C`` of the losses in
    ``½‖w‖² + C Σ_i loss_i``, as other libraries define it (``loss_i = h_i²`` or ``h_i``), is
    ``C = 1/(2ρ²)`` for the squared hinge and ``C = 1/ρ²`` for the hinge.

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
    loss : {"squared_hinge", "hinge"}
        The loss of a sample, see above.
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
    if loss not in ("squared_hinge", "hinge"):
        raise ValueError(f"loss must be 'squared_hinge' or 'hinge', got {loss!r}")
    Xd = _checks.array(X.toarray() if hasattr(X, "toarray") else X, "X", dtype, finite=True)
    if Xd.ndim != 2:
        raise ValueError(f"X must be a 2-D matrix, got shape {Xd.shape}")
    labels = _checks.array(y, "y", dtype)
    if labels.shape != (Xd.shape[0],) or not np.all(np.abs(labels) == 1.0):
        raise ValueError(f"y must hold {Xd.shape[0]} labels -1 or +1")
    weights = _checks.weights(rho, "rho", Xd.shape[1], dtype)
    rows = labels[:, None] * Xd
    if loss == "hinge":
        H = np.diag(weights**2) if np.any(weights) else None  # nothing regularized: an LP
        problem = Problem(H, np.zeros(weights.size), rows, lb, ub, lbA=1.0, wA=1.0, dtype=dtype)
        return Solver(problem, options).solve(x0).copy()
    ridge = np.diag(weights)[weights > 0.0]
    k = ridge.shape[0]
    return solve_ls(
        np.vstack([rows, ridge]),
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
