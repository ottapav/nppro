"""The complete solver in C++ (``cpp/src/solver.hpp``) with the interface of :class:`nppro.Solver`.

Step 6 of ``MASTER_PLAN.md`` §0.3: :class:`NativeSolver` will become ``nppro.Solver``, and the
set-up in Python (``api.py``, ``_engine_run.py``, ``core/setup.py``) the reference that the tests
compare it with. Until it can do all that ``nppro.Solver`` does, only the tests use it. What is
missing: presolved problems and derivatives.

This module checks what the user gives; the core takes the arrays as they are.
"""

from __future__ import annotations

import threading
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from nppro.convex import _checks, _outcome
from nppro.convex.api import NodeState
from nppro.convex.options import Options
from nppro.convex.problem import Matrix, MatrixLike, Problem, to_dense
from nppro.convex.result import Result
from nppro.convex.sparse import CsrMatrix
from nppro.core import refinement
from nppro.core.arrays import DType, Int64Array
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

    def __init__(self, problem: Problem, options: Options | None = None) -> None:
        self._opts = o = options or Options()
        self._n, self._m, self._dtype = problem.n, problem.m, problem.dtype
        self._mc = 0 if problem.C is None else int(problem.C.shape[0])
        self._fit = problem.C is not None
        self._has_h = problem.H is not None and not self._fit
        self._sparse = isinstance(problem.H, CsrMatrix), isinstance(problem.A, CsrMatrix)
        self._soft, self._penalized = problem.is_soft, problem.is_penalized
        self._limited = problem.wC is not None  # some force of a soft row
        self._rows_changed = False  # the fit is no longer that of a C and d
        self._core = _core_class(self._dtype)(
            _data(
                H=problem.H if self._has_h else None,
                C=None if problem.C is None else to_dense(problem.C, "C"),
                **{name: getattr(problem, name) for name in _DATA[2:-1]},
            ),
            (
                o.max_iter or 0, o.tol_primal or 0.0, o.tol_dual or 0.0,
                0.0 if o.tol_rel is None else o.tol_rel or -1.0,  # (0: the default)
                o.time_limit or 0.0, not o.predict, not o.scaling,
            ),
        )  # fmt: skip
        self._wanted = refinement.Tolerances(*self._core.tolerances)
        self._checkpoints: list[Int64Array] = []
        self._make_views()

    def _make_views(self) -> None:
        """Make the views of what a solve writes to: at the setup, and when it has moved."""
        self._views = _outcome.Views.of(*self._core.arrays())

    def __getstate__(self) -> dict[str, object]:
        state = {k: v for k, v in self.__dict__.items() if k != "_views"}
        return state | {"_core": self._core.dump()}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._core = _core_class(self._dtype).load(state["_core"])
        self._make_views()

    @property
    def memory_footprint(self) -> int:
        """Bytes of the solver, all of them allocated at the setup."""
        return int(self._core.bytes)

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
                if self._soft:
                    raise ValueError(
                        "a presolved problem or soft rows cannot have penalized bounds"
                    )
                new[name] = _checks.weights(value, name, n if name == "wx" else m, dt)
        if "H" in given or "A" in given:
            new |= self._new_matrices(given.get("H"), given.get("A"))
        if self._core.update(_data(**new)):
            self._make_views()
        if "C" in new:
            self._mc, self._rows_changed = len(new["C"]), False
        if "wC" in new:
            self._limited = bool(np.isfinite(new["wC"]).any())
        return self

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
        self._core.set_bounds(ix, *bounds)
        return self

    def snapshot(self) -> NodeState:
        """Return the iterate and the working set (:meth:`nppro.Solver.snapshot`)."""
        x, ws = np.empty(self._n, self._dtype), np.empty(self._n + 1 + self._m, np.int8)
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
        new._make_views()
        return new

    def reserve_checkpoints(self, slots: int) -> NativeSolver:
        """Allocate ``slots`` checkpoints (:meth:`nppro.Solver.reserve_checkpoints`)."""
        if slots < 0:
            raise ValueError("slots must be non-negative")
        size = self._core.state_bytes // 8 + 1
        self._checkpoints = [np.full(size, -1, np.int64) for _ in range(slots)]
        return self

    def checkpoint(self, slot: int) -> None:
        """Save the state in ``slot`` (:meth:`nppro.Solver.checkpoint`)."""
        self._core.save(self._slot(slot))

    def rollback(self, slot: int) -> None:
        """Return to the state saved in ``slot`` (:meth:`nppro.Solver.rollback`)."""
        state = self._slot(slot)
        if state[0] < 0:
            raise ValueError(f"checkpoint slot {slot} is empty")
        if not self._core.restore(state):
            raise ValueError("A changed after this checkpoint")

    def _slot(self, slot: int) -> Int64Array:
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
        code, measures, has_cert, counts = self._core.solve(threading.current_thread() is _MAIN())
        quality = Measures(*measures)
        report = refinement.Report(code, quality, has_cert, refinement.Counts(*counts))
        result = _outcome.result(
            report, quality.objective, self._wanted, self._views, perf_counter() - t0
        )
        if self._opts.verbose:
            print(result.summary())
        return result
