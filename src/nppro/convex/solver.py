"""``nppro.Solver``: the C++ solver (``cpp/src/solver.hpp``) for Python.

The core holds the data and the state of a solver in one block of memory. This module checks what
the user gives, hands it over, and makes the result of what the core reports. What it does is
described in ``docs/decisions/M14-one-solver.md``; :mod:`nppro.convex._reference` is the same solver
in Python, for the tests.
"""

from __future__ import annotations

import threading
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from nppro.convex import _checks, _outcome
from nppro.convex._postsolve import BOUNDS, Original
from nppro.convex.derivative import Derivative, Gradient
from nppro.convex.options import Options
from nppro.convex.presolve import PresolvedProblem
from nppro.convex.problem import Matrix, MatrixLike, Problem, to_dense
from nppro.convex.result import NodeState, Result
from nppro.convex.sparse import CsrMatrix
from nppro.core import presolve_map, refinement
from nppro.core.arrays import DType, FloatArray, Int64Array
from nppro.core.backend import cpp
from nppro.core.measure import Measures

__all__ = ["Solver"]

#: The data of a problem, in the order in which the core reads them.
_DATA = ("H", "C", "A", "f", "lb", "ub", "lbA", "ubA", "d", "lbC", "ubC", "wC", "wx", "wA", "x0")
_MAIN = threading.main_thread


def _data(**given: Any) -> tuple[Any, ...]:
    return tuple(given.get(name) for name in _DATA)


def _core_class(dtype: DType) -> Any:
    assert cpp is not None  # (no NPPRO_BACKEND=numba)
    return cpp.solver.Solver64 if dtype is np.float64 else cpp.solver.Solver32


class Solver:
    """Solver for ``min ½xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA``.

    The memory is one block, allocated once from the sizes of the problem, so the
    footprint is known beforehand (:attr:`memory_footprint`).
    :meth:`update` changes the data in place, and :meth:`solve`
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
        self._opts = o = options or Options()
        self._n, self._m, self._dtype = problem.n, problem.m, problem.dtype
        self._mc = 0 if problem.C is None else int(problem.C.shape[0])
        self._fit = problem.C is not None
        self._has_h = problem.H is not None and not self._fit
        self._soft = problem.lbC is not None
        data = {name: getattr(problem, name, None) for name in _DATA[:-1]}
        self._original: Original | None = None  # the problem before presolve
        if isinstance(problem, PresolvedProblem):
            tolerance = o._internal_primal_tolerance(self._dtype)
            self._original = Original(problem, tolerance)
            data |= self._original.reduce() | {"A": problem.A_reduced}
        data["C"] = None if problem.C is None else to_dense(problem.C, "C")
        if not self._has_h:
            data["H"] = None
        self._sparse = isinstance(data["H"], CsrMatrix), isinstance(data["A"], CsrMatrix)
        self._limited = problem.wC is not None  # some force of a soft row
        self._rows_changed = False  # the fit is no longer that of a C and d
        self._core = _core_class(self._dtype)(
            _data(**data),
            (
                o.max_iter or 0, o.tol_primal or 0.0, o.tol_dual or 0.0,
                0.0 if o.tol_rel is None else o.tol_rel or -1.0,  # (0: the default)
                o.time_limit or 0.0, not o.predict, not o.scaling,
            ),
        )  # fmt: skip
        self._wanted = refinement.Tolerances(*self._core.tolerances)
        self._checkpoints: list[tuple[Int64Array, dict[str, FloatArray]]] = []
        self._make_views()

    def _make_views(self) -> None:
        """Make the views of what a solve writes to: at the setup, and when it has moved."""
        self._raw = self._views = _outcome.Views.of(*self._core.arrays())
        if self._original is not None:
            self._views = self._original.views(self._raw)

    def __getstate__(self) -> dict[str, object]:
        state = {k: v for k, v in self.__dict__.items() if k not in ("_raw", "_views")}
        return state | {"_core": self._core.dump()}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._core = _core_class(self._dtype).load(state["_core"])
        self._make_views()

    @staticmethod
    def estimate_footprint(
        n: int, m: int, dtype: DType = np.float64, *, qp: bool = True, m_reduced: int | None = None
    ) -> int:
        """Bytes of a solver for ``n`` variables and ``m`` rows, all dense.

        ``qp`` counts the scaled copy of ``H``; ``m_reduced`` is the number of rows after
        :func:`~nppro.presolve` (the arrays for the original problem are then included).
        """
        if m_reduced is None:
            return int(_core_class(dtype).footprint(n, m, qp))
        return int(_core_class(dtype).footprint(n, m_reduced, qp)) + Original.size(
            n, m, m_reduced, dtype
        )

    @property
    def memory_footprint(self) -> int:
        """Bytes held by the solver's arrays (known before solving: :meth:`estimate_footprint`).

        For a presolved problem this includes the buffers of the data map; the
        :class:`~nppro.PresolvedProblem` itself is shared and not counted.
        """
        own = int(self._core.bytes)
        if self._original is not None:
            own += Original.size(self._n, self._m, self._core.codes()[1].size, self._dtype)
        return own

    # ------------------------------------------------------------------ new data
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
        """Replace problem data in place.

        The previous solution and factor are kept, so the next :meth:`solve`
        is a warm start. If a value is refused (``ValueError``), nothing has changed. Data
        that need more memory than those of the setup (more rows ``C``, a sparse matrix with more
        entries, the first weights ``wx`` and ``wA``) move the solver into a larger block.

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
        n, m, dt = self._n, self._m, self._dtype
        data = {
            "f": f, "lb": lb, "ub": ub, "lbA": lbA, "ubA": ubA, "C": C, "d": d, "lbC": lbC,
            "ubC": ubC, "wC": wC, "H": H, "A": A, "wx": wx, "wA": wA,
        }  # fmt: skip
        given: dict[str, Any] = {name: value for name, value in data.items() if value is not None}
        new: dict[str, Any] = self._new_fit(given) if "C" in given else self._new_ranges(given)
        for name, value in given.items():
            if name == "f":
                new[name] = _checks.vector(value, name, n, dt, finite=True)
            elif name in ("lb", "ub"):
                new[name] = _checks.bound(value, name, n, dt)
            elif name in ("lbA", "ubA"):
                new[name] = _checks.bound(value, name, m, dt)
            elif name in ("wx", "wA"):
                if self._soft or self._original is not None:
                    raise ValueError(
                        "a presolved problem or soft rows cannot have penalized bounds"
                    )
                new[name] = _checks.weights(value, name, n if name == "wx" else m, dt)
        if "H" in given or "A" in given:
            new |= self._new_matrices(given.get("H"), given.get("A"))
        if self._original is not None:
            self._move_bounds(self._original, new)
        if self._core.update(_data(**new)):
            self._make_views()
        if "C" in new:
            self._mc, self._rows_changed = len(new["C"]), False
        if "wC" in new:
            self._limited = bool(np.isfinite(new["wC"]).any())
        return self

    @staticmethod
    def _move_bounds(original: Original, new: dict[str, Any]) -> None:
        """Replace original bounds in ``new`` by the reduced ones that follow from them."""
        moved = [name for name in BOUNDS if name in new]
        for name in moved:
            original.bounds[name][:] = new.pop(name)
        if moved:
            reduced = original.reduce()
            if original.outcome[0] == presolve_map.OK:  # else nothing is solved
                new |= reduced

    def _new_fit(self, given: dict[str, Any]) -> dict[str, Any]:
        """Check a new ``C`` with its target or ranges; what is not given stays."""
        fit = {k: given[k] for k in ("C", "d", "lbC", "ubC", "wC") if k in given}
        if not self._fit:
            raise ValueError("C can only be updated for a least-squares problem")
        if self._soft and "d" in fit:
            raise ValueError("soft least squares has the ranges lbC and ubC, no target d")
        if not self._soft and len(fit) > 1 + ("d" in fit):
            raise ValueError("lbC, ubC and wC can only be updated for soft least squares")
        if self._rows_changed and "d" not in fit:
            raise ValueError("after add_rows or remove_rows a new C needs its target d")
        # (what is held, for the checks: of the right size only if the number of rows stays)
        held = ["lbC", "ubC"] if self._soft else ["d"]
        if self._limited:
            held.append("wC")
        whole = {k: np.zeros(self._mc) for k in held} | fit
        p = Problem(None, np.zeros(self._n), dtype=self._dtype, **whole)
        assert p.C is not None
        new: dict[str, Any] = {"C": to_dense(p.C, "C")}
        for name in fit.keys() - {"C"}:
            value = getattr(p, name)
            new[name] = np.full(len(new["C"]), np.inf, self._dtype) if value is None else value
        return new

    def _new_ranges(self, given: dict[str, Any]) -> dict[str, Any]:
        """Check a new target ``d``, or new ranges and limits of soft rows."""
        new: dict[str, Any] = {}
        if "d" in given:
            if self._rows_changed:
                raise ValueError("after add_rows or remove_rows the rows are not kept: d is fixed")
            if self._soft:
                raise ValueError("soft least squares has the ranges lbC and ubC, no target d")
            if not self._fit:
                raise ValueError("d can only be updated for a least-squares problem")
            new["d"] = _checks.vector(given["d"], "d", self._mc, self._dtype, finite=True)
        for name in ("lbC", "ubC", "wC"):
            if name in given:
                if not self._soft:
                    raise ValueError("lbC, ubC and wC can only be updated for soft least squares")
                check = _checks.weights if name == "wC" else _checks.bound
                new[name] = check(given[name], name, self._mc, self._dtype)
        return new

    def _new_matrices(self, H: MatrixLike | None, A: MatrixLike | None) -> dict[str, Matrix]:
        if self._original is not None:
            raise ValueError("H and A cannot change in a presolved problem")
        if H is not None and self._fit:
            raise ValueError("a least-squares problem has no H: use add_rows and remove_rows")
        if H is not None and not self._has_h:
            raise ValueError("the problem is an LP: H cannot be added")
        p = Problem(H, np.zeros(self._n), A, dtype=self._dtype)  # checks shape, symmetry, values
        if A is not None and p.m != self._m:
            raise ValueError(f"A must have {self._m} rows, got {p.m}")
        new: dict[str, Matrix] = {}
        if H is not None:  # (a zero H is none in a Problem)
            zero = np.zeros((self._n, self._n), self._dtype)
            new["H"] = p.H if p.H is not None else zero
            if p.H is None and self._sparse[0]:
                new["H"] = CsrMatrix.from_dense(zero, self._dtype)
        if A is not None:
            new["A"] = p.A
        for (name, M), sparse in zip(
            ((k, new.get(k)) for k in ("H", "A")), self._sparse, strict=True
        ):
            if M is not None and isinstance(M, CsrMatrix) != sparse:
                raise ValueError(f"{name} must stay dense or sparse, as at the setup")
        return new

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
        if not self._has_h or self._sparse[0]:
            raise ValueError("update_hessian needs a dense H (least squares: use add_rows)")
        vectors = _checks.rows(V, "V", self._n).astype(self._dtype)
        self._core.update_hessian(
            vectors, _checks.vector(g, "g", len(vectors), self._dtype, finite=True)
        )
        return self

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
        if not 0.0 < forget <= 1.0:
            raise ValueError(f"forget must be in (0, 1], got {forget}")
        return self._change_rows(C, d, forget)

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
        return self._change_rows(C, d, 0.0)

    def _change_rows(self, C: ArrayLike, d: ArrayLike, forget: float) -> Solver:
        if self._soft:
            raise ValueError("rows cannot be added to or removed from soft least squares")
        if not self._fit:
            raise ValueError("rows can only be added to or removed from a least-squares problem")
        rows = _checks.rows(C, "C", self._n).astype(self._dtype)
        target = _checks.vector(d, "d", len(rows), self._dtype, finite=True)
        if self._core.change_rows(rows, target, forget):
            self._make_views()
        self._rows_changed = True
        return self

    # ------------------------------------------------------------------ the nodes of a tree
    def set_bounds(
        self, idx: ArrayLike, lb: ArrayLike | None = None, ub: ArrayLike | None = None
    ) -> Solver:
        """Change the bounds of the variables ``idx`` in place: one branching decision.

        ``lb`` and ``ub`` are scalars or arrays of the length of ``idx``, in the units of the
        problem. Cost ``O(len(idx))`` (``O(n + m)`` for a presolved problem, whose data map is
        re-applied). The solution and factor are kept, so the next :meth:`solve` is a warm
        start. A variable with ``lb > ub`` makes the next solve ``INFEASIBLE``.
        """
        ix = _checks.indices(idx, self._n).astype(np.int64)
        bounds = [
            None if value is None else _checks.bound(value, name, ix.size, self._dtype)
            for name, value in (("lb", lb), ("ub", ub))
        ]
        if self._original is None:
            self._core.set_bounds(ix, *bounds)
            return self
        new: dict[str, Any] = {}
        for name, value in zip(("lb", "ub"), bounds, strict=True):
            if value is not None:
                new[name] = self._original.bounds[name].copy()
                new[name][ix] = value
        self._move_bounds(self._original, new)
        self._core.update(_data(**new))
        return self

    def snapshot(self) -> NodeState:
        """Return the current iterate and working set (copies; ``O(n + m)``, no factor)."""
        x, ws = np.empty(self._n, self._dtype), np.empty_like(self._core.codes()[0])
        self._core.snapshot(x, ws)
        return NodeState(x, ws)

    def restore(self, state: NodeState) -> Solver:
        """Make ``state`` the starting point of the next :meth:`solve`.

        The factor is not part of a node: the solve reaches the node's face from the factor
        the solver holds now, by updates when the face is near and by a rebuild when it is
        not (``face.transition``). Use :meth:`checkpoint` and :meth:`rollback` to also restore
        the factor.
        """
        x = _checks.vector(state.x, "state.x", self._n, self._dtype, finite=True)
        self._core.update(_data(x0=x))
        return self

    def fork(self) -> Solver:
        """Return an independent copy of this solver, for one more worker.

        The copy has its own data, iterate, factor and result: it goes on from where this solver is.
        It has no checkpoints.
        """
        new = object.__new__(Solver)
        new.__dict__.update(self.__dict__)
        new._core = self._core.copy()
        new._checkpoints = []
        if self._original is not None:
            new._original = self._original.copy()
        new._make_views()
        return new

    def reserve_checkpoints(self, slots: int) -> Solver:
        """Allocate ``slots`` checkpoint slots now, so that :meth:`checkpoint` never allocates.

        Each slot has room for the state of the solver, most of it the factor. Calling it again
        replaces the pool.
        """
        if slots < 0:
            raise ValueError("slots must be non-negative")
        size = self._core.state_bytes // 8 + 1
        held = {} if self._original is None else self._original.bounds
        self._checkpoints = [
            (np.full(size, -1, np.int64), {name: a.copy() for name, a in held.items()})
            for _ in range(slots)
        ]
        return self

    def checkpoint(self, slot: int) -> None:
        """Copy the state of the solver into ``slot``: iterate, working set, factor, ``f``, bounds.

        A copy of the workspace buffers, no update and no allocation; :meth:`rollback`
        returns to this state. See :meth:`reserve_checkpoints`.
        """
        state, bounds = self._slot(slot)
        self._core.save(state)
        for name, a in bounds.items():
            assert self._original is not None
            a[:] = self._original.bounds[name]

    def rollback(self, slot: int) -> None:
        """Restore the state saved by :meth:`checkpoint` into ``slot`` (a copy, no rebuild).

        ``f`` and the bounds are those of the checkpoint. All other data are not part of it, and
        what was changed since stays: ``H``, the rows of a least-squares problem with their target,
        ranges and limits (``C``, ``d``, ``lbC``, ``ubC``, ``wC``, :meth:`add_rows`), and the
        weights ``wx`` and ``wA``. After a new ``H`` or new rows the factor is rebuilt. A
        checkpoint made before ``A`` changed is lost (``ValueError``).
        """
        state, bounds = self._slot(slot)
        if state[0] < 0:
            raise ValueError(f"checkpoint slot {slot} is empty")
        if not self._core.restore(state):
            raise ValueError("A changed after this checkpoint")
        if self._original is not None:
            new: dict[str, Any] = dict(bounds)
            self._move_bounds(self._original, new)
            self._core.update(_data(**new))

    def _slot(self, slot: int) -> tuple[Int64Array, dict[str, FloatArray]]:
        pool = self._checkpoints
        if not 0 <= slot < len(pool):
            raise ValueError(f"checkpoint slot {slot} not reserved (have {len(pool)})")
        return pool[slot]

    # ------------------------------------------------------------------ the solve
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
        if x0 is not None:
            self._core.update(_data(x0=_checks.vector(x0, "x0", self._n, self._dtype, finite=True)))
        original = self._original
        if original is not None and original.outcome[0] != presolve_map.OK:
            x = self.snapshot().x
            result = original.infeasible(x, self._views, perf_counter() - t0)
        else:
            result = self._solve(t0)
        if self._opts.verbose:
            print(result.summary())
        return result

    def _solve(self, t0: float) -> Result:
        """Run the core and return its result, for the original problem if there is one."""
        code, measures, has_cert, counts = self._core.solve(threading.current_thread() is _MAIN())
        report = refinement.Report(
            code, Measures(*measures), has_cert, refinement.Counts(*counts)
        )  # fmt: skip
        objective, original = report.measures.objective, self._original
        if original is not None:
            report = original.judge(self._core, report, self._wanted.primal)
        result = _outcome.result(report, objective, self._wanted, self._views, perf_counter() - t0)
        if original is not None:
            original.postsolve(self._core, self._raw, result)
        return result

    # ------------------------------------------------------------------ derivatives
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
        data = {
            "f": f, "lb": lb, "ub": ub, "lbA": lbA, "ubA": ubA, "H": H, "A": A, "d": d, "lbC": lbC,
            "ubC": ubC, "wC": wC,
        }  # fmt: skip
        given = {name: value for name, value in data.items() if value is not None}
        n, m, mc = self._n, self._m, self._mc
        shapes: dict[str, tuple[int, ...]] = {
            "f": (n,), "lb": (n,), "ub": (n,), "lbA": (m,), "ubA": (m,), "H": (n, n), "A": (m, n),
            "d": (mc,), "lbC": (mc,), "ubC": (mc,), "wC": (mc,),
        }  # fmt: skip
        if "H" in given and self._fit:
            raise ValueError("H is not data of a least-squares problem")
        if "d" in given and (self._soft or not self._fit):
            raise ValueError("d is only data of a least-squares problem with targets")
        if not self._soft and given.keys() & {"lbC", "ubC", "wC"}:
            raise ValueError("lbC, ubC and wC are only data of soft least squares")
        changes = {
            name: np.ascontiguousarray(_checks.change(value, name, shapes[name]), dtype=self._dtype)
            for name, value in given.items()
        }
        return Derivative(*self._core.derivative(_data(**changes)))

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
        weight = np.ascontiguousarray(_checks.change(v, "v", (self._n,)), dtype=self._dtype)
        f, lb, ub, lbA, ubA, d, lbC, ubC, wC, force = self._core.gradient(weight)
        return Gradient(
            f=f, lb=lb, ub=ub, lbA=lbA, ubA=ubA, d=None if self._soft else d, lbC=lbC, ubC=ubC,
            wC=wC, _x=self._raw.x.astype(np.float64), _lam_A=self._raw.lam_A.astype(np.float64),
            _row_force=lbA + ubA, _residual=force,
        )  # fmt: skip

    def _check_derivative(self) -> None:
        """Raise if the solution has no derivative."""
        if not self._core.optimal:
            raise ValueError("solve the problem first: there is no optimal solution of this data")
        if self._original is not None or self._rows_changed:
            raise ValueError(
                "derivatives are not available for a presolved problem or a least-squares "
                "problem after add_rows or remove_rows"
            )
