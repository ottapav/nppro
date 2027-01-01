"""A presolved problem in front of its solver: original bounds in, original multipliers out.

The core solves the reduced problem. :class:`Original` keeps the bounds of the problem as given,
maps them to those of the reduced one (:mod:`nppro.core.presolve_map`) and maps its multipliers,
working set and certificate back.
"""

from __future__ import annotations

import math
from typing import Any, Self

import numpy as np

from nppro.convex._outcome import INCONSISTENT, Views
from nppro.convex.presolve import PresolvedProblem
from nppro.convex.result import Result, Status
from nppro.core import engine, presolve_map, refinement
from nppro.core.arrays import DType, FloatArray

__all__ = ["BOUNDS", "Original"]

BOUNDS = ("lb", "ub", "lbA", "ubA")


class Original:
    """The original problem of a presolved one: its bounds, and the arrays of its results."""

    def __init__(self, problem: PresolvedProblem, tolerance: float) -> None:
        n, m, dt = problem.n, problem.m, problem.dtype
        self.map = problem.map
        self.tolerance = tolerance
        self.bounds = {name: getattr(problem, name).copy() for name in BOUNDS}
        self.state = presolve_map.MapState.allocate(n, problem.m_reduced)
        self.reduced = [np.zeros(size, dt) for size in (n, n, problem.m_reduced, problem.m_reduced)]
        self.lam_x, self.lam_A = np.zeros(n, dt), np.zeros(m, dt)
        self.working_set, self.certificate = np.zeros(n + m, np.int8), np.zeros(n + m, dt)
        self.outcome = (presolve_map.OK, 0)

    def copy(self) -> Self:
        """Return one of its own; the map is shared."""
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.bounds = {name: a.copy() for name, a in self.bounds.items()}
        new.state = presolve_map.MapState(*(a.copy() for a in self.state))
        new.reduced = [a.copy() for a in self.reduced]
        for name in ("lam_x", "lam_A", "working_set", "certificate"):
            setattr(new, name, getattr(self, name).copy())
        return new

    @staticmethod
    def size(n: int, m: int, m_reduced: int, dtype: DType) -> int:
        """Return the bytes of its arrays, without the map (which is shared)."""
        numbers = 2 * (n + m) + 2 * (n + m_reduced) + 2 * (n + m)  # bounds; reduced; multipliers
        return numbers * int(np.dtype(dtype).itemsize) + 8 * (n + m_reduced) + (n + m)

    def views(self, core: Views) -> Views:
        """Return the arrays of a result: ``x`` and the counters are those of the core."""
        return Views.of(
            core.x, self.lam_x, self.lam_A, self.working_set, self.certificate, core.counters
        )

    def reduce(self) -> dict[str, FloatArray]:
        """Map the bounds; return those of the reduced problem. Sets ``outcome``."""
        b, (lb, ub, lbA, ubA) = self.bounds, self.reduced
        self.outcome = presolve_map.apply(
            self.map, self.state, b["lb"], b["ub"], b["lbA"], b["ubA"], lb, ub, lbA, ubA,
            self.tolerance,
        )  # fmt: skip
        return dict(zip(BOUNDS, self.reduced, strict=True))

    def judge(self, core: Any, report: refinement.Report, tolerance: float) -> refinement.Report:
        """Measure the point on the original bounds, which can show a larger violation."""
        primal, violation = core.violation(tuple(self.map), *self.bounds.values())
        code, quality, has_cert, counts = report
        if code == engine.OPTIMAL and violation > tolerance:
            code = engine.SUBOPTIMAL
        quality = quality._replace(primal=primal, violation=violation)
        return refinement.Report(code, quality, has_cert, counts)

    def postsolve(self, core: Any, raw: Views, result: Result) -> None:
        """Fill the arrays of ``result`` from those of the core (``raw``)."""
        pm, ms, n = self.map, self.state, raw.x.size
        ws, dep = core.codes()
        b = self.bounds
        presolve_map.postsolve_ws(
            pm, ms, b["lb"], b["ub"], b["lbA"], b["ubA"], ws, dep, n + 1, self.working_set
        )
        presolve_map.postsolve_dual(pm, ms, raw.lam_x, raw.lam_A, self.lam_x, self.lam_A)
        if result.certificate is None:
            return
        z, y = raw.certificate[:n], raw.certificate[n:]
        out_z, out_y = self.certificate[:n], self.certificate[n:]
        if result.status is Status.UNBOUNDED:
            presolve_map.postsolve_ray(pm, z, y, out_z, out_y)
        else:
            presolve_map.postsolve_dual(pm, ms, z, y, out_z, out_y)

    def infeasible(self, x: FloatArray, views: Views, seconds: float) -> Result:
        """Return the result for bounds that the map found contradictory: nothing is solved."""
        self.lam_x[:] = 0.0
        self.lam_A[:] = 0.0
        self.working_set[:] = 0
        proved = presolve_map.farkas(
            self.map, self.state, self.bounds["lbA"], *self.outcome, x.size, self.certificate
        )
        x.flags.writeable = False
        return Result(
            status=Status.INFEASIBLE,
            x=x,
            lam_x=views.lam_x,
            lam_A=views.lam_A,
            objective=math.inf,
            working_set=views.working_set,
            certificate=views.certificate if proved else None,
            solve_time=seconds,
            message="the affine constraints admit no point" if proved else INCONSISTENT,
        )
