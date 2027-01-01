"""The complete solver in C++ (``cpp/src/solver.hpp``) with the interface of :class:`nppro.Solver`.

Step 6 of ``MASTER_PLAN.md`` §0.3: :class:`NativeSolver` will become ``nppro.Solver``, and the
set-up in Python (``api.py``, ``_engine_run.py``, ``core/setup.py``) the reference that the tests
compare it with. Until then only the tests use it.

This module checks what the user gives; the core takes the arrays as they are.
"""

from __future__ import annotations

import threading
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from nppro.convex import _checks, _outcome
from nppro.convex._postsolve import BOUNDS, Original
from nppro.convex.api import NodeState
from nppro.convex.derivative import Derivative, Gradient
from nppro.convex.options import Options
from nppro.convex.presolve import PresolvedProblem
from nppro.convex.problem import Matrix, MatrixLike, Problem, to_dense
from nppro.convex.result import Result
from nppro.convex.sparse import CsrMatrix
from nppro.core import presolve_map, refinement
from nppro.core.arrays import DType, FloatArray, Int64Array
from nppro.core.backend import cpp
from nppro.core.measure import Measures

__all__ = ["NativeSolver"]

#: The data of a problem, in the order in which the core reads them.
_DATA = ("H", "C", "A", "f", "lb", "ub", "lbA", "ubA", "d", "lbC", "ubC", "wC", "wx", "wA", "x0")
_MAIN = threading.main_thread


def _data(**given: Any) -> tuple[Any, ...]:
    return tuple(given.get(name) for name in _DATA)


def _core_class(dtype: DType) -> Any:
    assert cpp is not None  # (no NPPRO_BACKEND=numba)
    return cpp.solver.Solver64 if dtype is np.float64 else cpp.solver.Solver32


class NativeSolver:
    """A solver whose data and state are in the memory of the core (see :class:`nppro.Solver`)."""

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

    @property
    def memory_footprint(self) -> int:
        """Bytes of the solver, all of them allocated at the setup."""
        original = 0 if self._original is None else self._original.nbytes()
        return int(self._core.bytes) + original

    # ------------------------------------------------------------------ new data
    def update(self, **data: Any) -> NativeSolver:
        """Replace data of the problem (:meth:`nppro.Solver.update`)."""
        n, m, dt = self._n, self._m, self._dtype
        given = {name: value for name, value in data.items() if value is not None}
        unknown = given.keys() - set(_DATA[:-1])
        if unknown:
            raise TypeError(f"update() got an unexpected keyword argument {min(unknown)!r}")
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

    def update_hessian(self, V: ArrayLike, g: ArrayLike = 1.0) -> NativeSolver:
        """Add ``Σ g_k v_k v_kᵀ`` to ``H`` (:meth:`nppro.Solver.update_hessian`)."""
        if not self._has_h or self._sparse[0]:
            raise ValueError("update_hessian needs a dense H (least squares: use add_rows)")
        vectors = _checks.rows(V, "V", self._n).astype(self._dtype)
        self._core.update_hessian(
            vectors, _checks.vector(g, "g", len(vectors), self._dtype, finite=True)
        )
        return self

    def add_rows(self, C: ArrayLike, d: ArrayLike, *, forget: float = 1.0) -> NativeSolver:
        """Add rows to a least-squares problem (:meth:`nppro.Solver.add_rows`)."""
        if not 0.0 < forget <= 1.0:
            raise ValueError(f"forget must be in (0, 1], got {forget}")
        return self._change_rows(C, d, forget)

    def remove_rows(self, C: ArrayLike, d: ArrayLike) -> NativeSolver:
        """Remove rows from a least-squares problem (:meth:`nppro.Solver.remove_rows`)."""
        return self._change_rows(C, d, 0.0)

    def _change_rows(self, C: ArrayLike, d: ArrayLike, forget: float) -> NativeSolver:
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
    ) -> NativeSolver:
        """Change the bounds of the variables ``idx`` (:meth:`nppro.Solver.set_bounds`)."""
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
        """Return the iterate and the working set (:meth:`nppro.Solver.snapshot`)."""
        x, ws = np.empty(self._n, self._dtype), np.empty_like(self._core.codes()[0])
        self._core.snapshot(x, ws)
        return NodeState(x, ws)

    def restore(self, state: NodeState) -> NativeSolver:
        """Start the next solve from ``state`` (:meth:`nppro.Solver.restore`)."""
        x = _checks.vector(state.x, "state.x", self._n, self._dtype, finite=True)
        self._core.update(_data(x0=x))
        return self

    def fork(self) -> NativeSolver:
        """Return an independent copy, without the checkpoints (:meth:`nppro.Solver.fork`)."""
        new = object.__new__(NativeSolver)
        new.__dict__.update(self.__dict__)
        new._core = self._core.copy()
        new._checkpoints = []
        if self._original is not None:
            new._original = self._original.copy()
        new._make_views()
        return new

    def reserve_checkpoints(self, slots: int) -> NativeSolver:
        """Allocate ``slots`` checkpoints (:meth:`nppro.Solver.reserve_checkpoints`)."""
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
        """Save the state in ``slot`` (:meth:`nppro.Solver.checkpoint`)."""
        state, bounds = self._slot(slot)
        self._core.save(state)
        for name, a in bounds.items():
            assert self._original is not None
            a[:] = self._original.bounds[name]

    def rollback(self, slot: int) -> None:
        """Return to the state saved in ``slot`` (:meth:`nppro.Solver.rollback`)."""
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
        """Solve from ``x0`` or the previous solution (:meth:`nppro.Solver.solve`).

        Ctrl-C in the main thread, with the handler of Python, ends the solve with the status
        ``INTERRUPTED``; an exception of another handler is raised when the core has stopped.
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
    def derivative(self, **data: Any) -> Derivative:
        """Return the change of the solution with the data (:meth:`nppro.Solver.derivative`)."""
        self._check_derivative()
        given = {name: value for name, value in data.items() if value is not None}
        n, m, mc = self._n, self._m, self._mc
        shapes: dict[str, tuple[int, ...]] = {
            "f": (n,), "lb": (n,), "ub": (n,), "lbA": (m,), "ubA": (m,), "H": (n, n), "A": (m, n),
            "d": (mc,), "lbC": (mc,), "ubC": (mc,), "wC": (mc,),
        }  # fmt: skip
        unknown = given.keys() - shapes.keys()
        if unknown:
            raise TypeError(f"derivative() got an unexpected keyword argument {min(unknown)!r}")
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
        """Return the gradient of a scalar of ``x`` (:meth:`nppro.Solver.gradient`)."""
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
