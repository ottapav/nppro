"""The complete solver in C++ (``cpp/src/solver.hpp``) with the interface of :class:`nppro.Solver`.

Step 6 of ``MASTER_PLAN.md`` §0.3: :class:`NativeSolver` will become ``nppro.Solver``, and the
set-up in Python (``api.py``, ``_engine_run.py``, ``core/setup.py``) the reference that the tests
compare it with. Until it can do all that ``nppro.Solver`` does, only the tests use it. What is
missing: presolved problems, derivatives, the node operations, and data that need more memory than
those of the setup (more rows ``C``, more entries of a sparse matrix, the first weights).

This module checks what the user gives; the core takes the arrays as they are.
"""

from __future__ import annotations

import threading
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from nppro.convex import _checks, _outcome
from nppro.convex.options import Options
from nppro.convex.problem import Matrix, MatrixLike, Problem, to_dense
from nppro.convex.result import Result
from nppro.convex.sparse import CsrMatrix
from nppro.core import refinement
from nppro.core.arrays import FloatArray
from nppro.core.backend import cpp
from nppro.core.measure import Measures

__all__ = ["NativeSolver"]

#: The data of a problem, in the order in which the core reads them.
_DATA = ("H", "C", "A", "f", "lb", "ub", "lbA", "ubA", "d", "lbC", "ubC", "wC", "wx", "wA", "x0")
_MAIN = threading.main_thread


def _data(**given: Any) -> tuple[Any, ...]:
    return tuple(given.get(name) for name in _DATA)


class NativeSolver:
    """A solver whose data and state are in the memory of the core (see :class:`nppro.Solver`)."""

    def __init__(self, problem: Problem, options: Options | None = None) -> None:
        self._opts = o = options or Options()
        self._n, self._m, self._dtype = problem.n, problem.m, problem.dtype
        self._mc = 0 if problem.C is None else int(problem.C.shape[0])
        self._has_h = problem.H is not None and problem.C is None
        self._sparse = isinstance(problem.H, CsrMatrix), isinstance(problem.A, CsrMatrix)
        self._soft, self._penalized = problem.is_soft, problem.is_penalized
        self._rows_changed = False  # the fit is no longer that of a C and d
        assert cpp is not None  # (no NPPRO_BACKEND=numba)
        make = cpp.solver.Solver64 if self._dtype is np.float64 else cpp.solver.Solver32
        self._core = make(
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
        self._views = _outcome.Views.of(*self._core.arrays())
        self._wanted = refinement.Tolerances(*self._core.tolerances)

    @property
    def memory_footprint(self) -> int:
        """Bytes of the solver, all of them allocated at the setup."""
        return int(self._core.bytes)

    # ------------------------------------------------------------------ new data
    def update(self, **data: Any) -> NativeSolver:
        """Replace data of the problem (:meth:`nppro.Solver.update`)."""
        n, m, dt = self._n, self._m, self._dtype
        new: dict[str, Any] = {}
        for name, value in data.items():
            if value is None:
                continue
            if name in ("H", "A"):
                continue  # below, together
            if name == "C":
                new[name] = self._new_fit_rows(value)
            elif name == "f":
                new[name] = _checks.vector(value, name, n, dt, finite=True)
            elif name in ("lb", "ub"):
                new[name] = _checks.bound(value, name, n, dt)
            elif name in ("lbA", "ubA"):
                new[name] = _checks.bound(value, name, m, dt)
            elif name in ("wx", "wA"):
                if not self._penalized:
                    raise NotImplementedError("the first weights of a problem without penalties")
                new[name] = _checks.weights(value, name, n if name == "wx" else m, dt)
            elif name == "d":
                new[name] = self._new_target(value, "C" in data)
            elif name in ("lbC", "ubC", "wC"):
                if not self._soft:
                    raise ValueError("lbC, ubC and wC can only be updated for soft least squares")
                check = _checks.weights if name == "wC" else _checks.bound
                new[name] = check(value, name, self._mc, dt)
            else:
                raise TypeError(f"update() got an unexpected keyword argument {name!r}")
        H, A = data.get("H"), data.get("A")
        if H is not None or A is not None:
            new |= self._new_matrices(H, A)
        self._core.update(_data(**new))
        if "C" in new:
            self._rows_changed = False
        return self

    def _new_fit_rows(self, C: MatrixLike) -> FloatArray:
        if self._mc == 0:
            raise ValueError("C can only be updated for a least-squares problem")
        new = Problem(None, np.zeros(self._n), C=C, dtype=self._dtype).C
        assert new is not None
        if new.shape[0] != self._mc:
            raise NotImplementedError("a C with another number of rows")
        return to_dense(new, "C")

    def _new_target(self, d: ArrayLike, with_rows: bool) -> FloatArray:
        if self._soft:
            raise ValueError("soft least squares has the ranges lbC and ubC, no target d")
        if self._mc == 0:
            raise ValueError("d can only be updated for a least-squares problem")
        if self._rows_changed and not with_rows:
            raise ValueError("after add_rows or remove_rows the rows are not kept: d is fixed")
        return _checks.vector(d, "d", self._mc, self._dtype, finite=True)

    def _new_matrices(self, H: MatrixLike | None, A: MatrixLike | None) -> dict[str, Matrix]:
        if H is not None and self._mc:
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
        if self._mc == 0:
            raise ValueError("rows can only be added to or removed from a least-squares problem")
        if self._mc <= self._n:
            raise NotImplementedError("a change of the rows of a fit that began with n or fewer")
        rows = _checks.rows(C, "C", self._n).astype(self._dtype)
        target = _checks.vector(d, "d", len(rows), self._dtype, finite=True)
        self._core.change_rows(rows, target, forget)
        self._rows_changed = True
        return self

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
