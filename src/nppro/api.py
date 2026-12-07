"""Public entry points (ROADMAP §3): ``solve_qp`` (box and affine constraints, M3)."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from nppro._core import engine, start
from nppro._core.workspace import Workspace
from nppro._typing import DType
from nppro.options import Options
from nppro.problem import Problem
from nppro.result import Result, Status

__all__ = ["solve_qp"]

_STATUS = {
    engine.OPTIMAL: (Status.OPTIMAL, "optimal"),
    engine.MAX_ITER: (Status.MAX_ITER, "iteration limit reached"),
    engine.NUMERICAL_ERROR: (
        Status.NUMERICAL_ERROR,
        "the factorization broke down: H may not be positive definite, "
        "or the problem is too ill-conditioned for the working precision",
    ),
    engine.INFEASIBLE: (
        Status.INFEASIBLE,
        "the constraints are inconsistent (lb > ub or lbA > ubA)",
    ),
    engine.UNBOUNDED: (Status.UNBOUNDED, "the objective is unbounded below"),
}


def solve_qp(
    H: ArrayLike,
    f: ArrayLike,
    A: ArrayLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
    x0: ArrayLike | None = None,
    options: Options | None = None,
    dtype: DType = np.float64,
) -> Result:
    """Solve ``min ½ xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA`` with ``H ≻ 0``.

    Parameters
    ----------
    H, f
        Hessian (symmetric positive definite) and linear term.
    A, lbA, ubA
        Affine constraints ``lbA ≤ A x ≤ ubA`` (default: unbounded rows).
    lb, ub
        Box bounds (default: unbounded).
    x0
        Starting point. It is clipped into the box and, until the Phase I of
        milestone M4 exists, must then satisfy the affine constraints
        (default: the origin).
    options
        :class:`~nppro.Options`.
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
        For inconsistent or non-finite data (see :class:`~nppro.Problem`).
    NotImplementedError
        If the problem has no quadratic term (milestone M4), or the starting
        point violates the affine constraints (Phase I, milestone M4).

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
    return _solve(problem, x0, options or Options())


def _solve(problem: Problem, x0: ArrayLike | None, opts: Options) -> Result:
    if problem.H is None:
        raise NotImplementedError("linear programs are not supported yet (milestone M4)")
    t0 = perf_counter()
    n, m, dt = problem.n, problem.m, problem.dtype
    w = Workspace.allocate(n, m, dt)
    w.f[:n] = problem.f
    w.lb[:n] = problem.lb
    w.ub[:n] = problem.ub
    if m > 0:
        assert problem.A is not None
        w.A[:, :n] = problem.A
        w.lbA[:] = problem.lbA
        w.ubA[:] = problem.ubA
    if x0 is not None:
        start_point = np.asarray(x0, dtype=dt)
        if start_point.shape != (n,) or not np.all(np.isfinite(start_point)):
            raise ValueError(f"x0 must be a finite array of shape ({n},)")
        w.x[:n] = start_point
    tol_p = opts.primal_tolerance(dt)
    rows = start.row_start(w, n, tol_p) if start.box_start(w, n, tol_p) else start.ROWS_INCONSISTENT
    if rows == start.ROWS_VIOLATED:
        raise NotImplementedError(
            "x0 (clipped into the box) violates the affine constraints; the Phase I that finds "
            "a feasible start arrives in milestone M4, until then pass a feasible x0"
        )
    if rows == start.ROWS_OK:
        code = engine.run(
            problem.H,
            w,
            0.0,
            engine.TAU_DEP[dt.__name__],
            tol_p,
            opts.dual_tolerance(dt),
            opts.gamma_x,
            opts.gamma_y,
            opts.iteration_limit(n, m),
            opts.refactor_every,
        )
    else:
        code = engine.INFEASIBLE
    status, message = _STATUS[code]
    x = w.x[:n].copy()
    return Result(
        status=status,
        x=x,
        lam_x=w.lam_x.copy(),
        lam_A=w.lam_A.copy(),
        obj=problem.objective(x),
        iterations=int(w.cnt[2]),
        updates=int(w.cnt[3]),
        refactorizations=int(w.cnt[4]),
        working_set=np.concatenate([w.ws[:n], w.ws[n + 1 :]]),
        solve_time=perf_counter() - t0,
        message=message,
    )
