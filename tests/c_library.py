"""The shared library with the interface of ``nppro.h``, called with ctypes.

For ``test_cpp_library.py``: :class:`CSolver` takes a :class:`~nppro.Problem` as ``nppro.Solver``
does, so that both can be compared.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, byref, c_double, c_int, c_int64, c_size_t, c_void_p
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from nppro import CsrMatrix, Options, Problem
from nppro.convex.problem import to_dense

CLOCK = ctypes.CFUNCTYPE(c_double, c_void_p)
ERRORS = ("NPPRO_OK", "NPPRO_BAD_ARGUMENT", "NPPRO_BAD_MEMORY", "NPPRO_NOT_CONVEX",
          "NPPRO_NOT_BUILT", "NPPRO_NO_DERIVATIVE")  # fmt: skip
STATUS = {0: "OPTIMAL", 1: "MAX_ITER", 2: "NUMERICAL_ERROR", 3: "INFEASIBLE", 4: "UNBOUNDED",
          5: "TIME_LIMIT", 7: "SUBOPTIMAL"}  # fmt: skip
VECTORS = ("f", "lb", "ub", "lbA", "ubA", "C", "d", "lbC", "ubC", "wC", "wx", "wA", "x0")


class CMatrix(ctypes.Structure):
    """``nppro_matrix``."""

    _fields_ = [("values", c_void_p), ("row_start", c_void_p), ("column", c_void_p)]


class CProblem(ctypes.Structure):
    """``nppro_problem``."""

    _fields_ = [
        ("n", c_int64), ("m", c_int64), ("mc", c_int64), ("H", CMatrix), ("f", c_void_p),
        ("A", CMatrix), *((name, c_void_p) for name in VECTORS[1:]),
    ]  # fmt: skip


class COptions(ctypes.Structure):
    """``nppro_options``."""

    _fields_ = [
        ("max_iter", c_int64), ("tol_primal", c_double), ("tol_dual", c_double),
        ("tol_rel", c_double), ("prox_rho", c_double), ("gamma_x", c_double),
        ("gamma_y", c_double), ("time_limit", c_double), ("clock", CLOCK), ("context", c_void_p),
        ("refactor_every", c_int64), ("no_prediction", c_int), ("no_scaling", c_int),
    ]  # fmt: skip


class CResult(ctypes.Structure):
    """``nppro_result``."""

    _fields_ = [
        ("status", c_int), ("x", c_void_p), ("lam_x", c_void_p), ("lam_A", c_void_p),
        ("working_set", c_void_p), ("certificate", c_void_p), ("objective", c_double),
        ("primal_residual", c_double), ("dual_residual", c_double), ("duality_gap", c_double),
        ("iterations", c_int64), ("newton_solves", c_int64),
    ]  # fmt: skip


DERIVATIVE = {"x": "n", "lam_x": "n", "lam_A": "m"}  # the fields and their sizes
GRADIENT = {"f": "n", "lb": "n", "ub": "n", "lbA": "m", "ubA": "m", "d": "mc", "lbC": "mc",
            "ubC": "mc", "wC": "mc", "force": "mc"}  # fmt: skip


class CError(ValueError):
    """An error code of the library."""


class Outcome(NamedTuple):
    """The result with its arrays copied."""

    status: str
    x: Any
    lam_x: Any
    lam_A: Any
    working_set: Any
    certificate: Any
    objective: float
    primal_residual: float
    dual_residual: float
    duality_gap: float
    iterations: int
    newton_solves: int


def options(o: Options, clock: Any = None) -> COptions:
    """Return the options of the solver in Python as those of the library."""
    out = COptions(no_prediction=not o.predict, no_scaling=not o.scaling)
    for name in ("max_iter", "tol_primal", "tol_dual", "prox_rho", "gamma_x", "gamma_y",
                 "time_limit", "refactor_every"):  # fmt: skip
        value = getattr(o, name)
        if value is not None:
            setattr(out, name, value)
    out.tol_rel = 0.0 if o.tol_rel is None else -1.0 if o.tol_rel == 0.0 else o.tol_rel
    if clock is not None:
        out.clock = CLOCK(lambda _: clock())
    return out


class CSolver:
    """A solver of the library ``path`` for ``problem``; :class:`CError` if it refuses."""

    def __init__(
        self, path: Path, problem: Problem, opts: Options | None = None, *, clock: Any = None,
        **change: Any,
    ) -> None:  # fmt: skip
        self.lib = ctypes.CDLL(str(path))
        self.dtype = problem.dtype
        self.n, self.m = problem.n, problem.m
        self.mc = 0 if problem.C is None else problem.C.shape[0]
        self.suffix = "" if problem.dtype is np.float64 else "_f32"
        self._size = self._function("size", c_size_t)
        self._error = {k: self._function(k, c_int) for k in (
            "setup", "update", "update_hessian", "add_rows", "remove_rows", "derivative",
            "gradient",
        )}  # fmt: skip
        self._solve = self._function("solve", c_int)
        keep: list[Any] = []
        data = self._problem(problem, keep)
        for name, value in change.items():
            setattr(data, name, self._pointer(value, keep) if name in VECTORS else value)
        self.options = options(opts or Options(), clock)
        self.bytes = int(self._size(byref(data), byref(self.options)))
        guard = 64  # bytes behind the memory of the solver that must stay as they are
        self.memory = np.full((self.bytes + guard) // 8 + 1, 0x5A5A5A5A5A5A5A5A, dtype=np.int64)
        self.solver = c_void_p()
        self._check(self._error["setup"](
            c_void_p(self.memory.ctypes.data), c_size_t(self.bytes), byref(data),
            byref(self.options), byref(self.solver),
        ))  # fmt: skip
        del keep, data  # the solver has copies

    def _function(self, name: str, result: Any) -> Any:
        f = getattr(self.lib, f"nppro_{name}{self.suffix}")
        f.restype = result
        return f

    @staticmethod
    def _check(code: int) -> None:
        if code != 0:
            raise CError(ERRORS[code])

    def _pointer(self, value: Any, keep: list[Any], dtype: Any = None) -> int | None:
        if value is None:
            return None
        keep.append(np.ascontiguousarray(value, dtype=dtype or self.dtype))
        return int(keep[-1].ctypes.data)

    def _matrix(self, M: Any, keep: list[Any]) -> CMatrix:
        if isinstance(M, CMatrix):
            return M
        if isinstance(M, CsrMatrix):
            return CMatrix(
                self._pointer(M.data, keep), self._pointer(M.indptr, keep, np.int64),
                self._pointer(M.indices, keep, np.int64),
            )  # fmt: skip
        return CMatrix(self._pointer(M, keep), None, None)

    def _problem(self, p: Problem, keep: list[Any]) -> CProblem:
        out = CProblem(n=p.n, m=p.m)
        if p.C is not None:
            out.mc = p.C.shape[0]
            out.C = self._pointer(to_dense(p.C, "C"), keep)
        elif p.H is not None:
            out.H = self._matrix(p.H, keep)
        out.A = self._matrix(p.A, keep)
        for name in VECTORS:
            if name not in ("C", "x0"):
                setattr(out, name, self._pointer(getattr(p, name), keep))
        return out

    def update(self, **data: Any) -> CSolver:
        """Call ``nppro_update``."""
        keep: list[Any] = []
        self._check(self._error["update"](self.solver, byref(self._changes(data, keep))))
        return self

    def _low_rank(self, name: str, rows: Any, values: Any, *more: Any) -> CSolver:
        keep: list[Any] = []
        rows = np.atleast_2d(rows)
        self._check(self._error[name](
            self.solver, c_int64(len(rows)), c_void_p(self._pointer(rows, keep)),
            c_void_p(self._pointer(values, keep)), *more,
        ))  # fmt: skip
        return self

    def update_hessian(self, V: Any, g: Any = None) -> CSolver:
        """Call ``nppro_update_hessian``."""
        return self._low_rank("update_hessian", V, g)

    def add_rows(self, C: Any, d: Any, forget: float = 1.0) -> CSolver:
        """Call ``nppro_add_rows``."""
        return self._low_rank("add_rows", C, d, c_double(forget))

    def remove_rows(self, C: Any, d: Any) -> CSolver:
        """Call ``nppro_remove_rows``."""
        return self._low_rank("remove_rows", C, d)

    def derivative(self, **data: Any) -> dict[str, Any]:
        """Call ``nppro_derivative`` for the changes ``data``."""
        keep: list[Any] = []
        return self._derived("derivative", byref(self._changes(data, keep)), DERIVATIVE)

    def gradient(self, v: Any) -> dict[str, Any]:
        """Call ``nppro_gradient``."""
        keep: list[Any] = []
        return self._derived("gradient", c_void_p(self._pointer(v, keep)), GRADIENT)

    def _derived(self, name: str, argument: Any, fields: dict[str, str]) -> dict[str, Any]:
        size = int(self._function("derivative_size", c_size_t)(self.solver))
        memory = np.full(size // 8 + 9, 0x5A5A5A5A5A5A5A5A, dtype=np.int64)
        out = (c_void_p * len(fields))()
        at = c_void_p(memory.ctypes.data)
        self._check(self._error[name](self.solver, at, c_size_t(size), argument, byref(out)))
        assert np.all(memory[-(-size // 8) :] == 0x5A5A5A5A5A5A5A5A), "wrote too far"
        return {
            k: self._take(p, getattr(self, count), self.dtype)
            for (k, count), p in zip(fields.items(), out, strict=True)
        }

    def _changes(self, data: dict[str, Any], keep: list[Any]) -> CProblem:
        changes = CProblem()
        for name, value in data.items():
            take = self._matrix if name in ("H", "A") else self._pointer
            setattr(changes, name, take(value, keep))
        return changes

    @staticmethod
    def _take(at: int | None, size: int, kind: Any) -> Any:
        if at is None:
            return None
        array = ctypes.cast(at, POINTER(ctypes.c_char * (size * np.dtype(kind).itemsize)))
        return np.frombuffer(array.contents, dtype=kind).copy()

    def solve(self) -> Outcome:
        """Call ``nppro_solve`` and copy the result."""
        r = CResult()
        status = self._solve(self.solver, byref(r))
        assert status == r.status
        assert np.all(self.memory[-(-self.bytes // 8) :] == 0x5A5A5A5A5A5A5A5A), "wrote too far"
        n, m, take = self.n, self.m, self._take
        numbers = [getattr(r, name) for name in Outcome._fields[6:]]
        return Outcome(
            STATUS[status], take(r.x, n, self.dtype), take(r.lam_x, n, self.dtype),
            take(r.lam_A, m, self.dtype), take(r.working_set, n + m, np.int8),
            take(r.certificate, n + m, self.dtype), *numbers,
        )  # fmt: skip
