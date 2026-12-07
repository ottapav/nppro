"""Public entry points (ROADMAP §3): ``solve_qp`` (box constraints in M2)."""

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
    engine.INFEASIBLE: (Status.INFEASIBLE, "the box constraints are inconsistent (lb > ub)"),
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
    """Solve ``min ½ xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub`` with ``H`` positive definite.

    Parameters
    ----------
    H, f
        Hessian (symmetric positive definite) and linear term.
    A, lbA, ubA
        Affine constraints ``lbA ≤ A x ≤ ubA``. Not supported yet (milestone M3):
        passing a non-empty ``A`` raises ``NotImplementedError``.
    lb, ub
        Box bounds (default: unbounded).
    x0
        Starting guess. It is clipped into the box; the default is the origin.
    options
        :class:`~nppro.Options`.
    dtype
        ``numpy.float64`` (default) or ``numpy.float32``.

    Returns
    -------
    Result
        The solution with multipliers following ``H x + f + lam_x = 0``.
        The arrays are copies and can be kept.

    Raises
    ------
    ValueError
        For inconsistent or non-finite data (see :class:`~nppro.Problem`).
    NotImplementedError
        If the problem has affine constraints or no quadratic term.

    Examples
    --------
    >>> import numpy as np
    >>> r = solve_qp(np.eye(2), [-2.0, -2.0], ub=1.0)
    >>> r.status.name, r.x.tolist()
    ('OPTIMAL', [1.0, 1.0])
    """
    problem = Problem(H, f, A, lb, ub, lbA, ubA, dtype=dtype)
    return _solve_box_qp(problem, x0, options or Options())


def _solve_box_qp(problem: Problem, x0: ArrayLike | None, opts: Options) -> Result:
    if problem.m > 0:
        raise NotImplementedError("affine constraints are not supported yet (milestone M3)")
    if problem.H is None:
        raise NotImplementedError("linear programs are not supported yet (milestone M4)")
    t0 = perf_counter()
    n, dt = problem.n, problem.dtype
    w = Workspace.allocate(n, 0, dt)
    w.f[:n] = problem.f
    w.lb[:n] = problem.lb
    w.ub[:n] = problem.ub
    if x0 is not None:
        start_point = np.asarray(x0, dtype=dt)
        if start_point.shape != (n,) or not np.all(np.isfinite(start_point)):
            raise ValueError(f"x0 must be a finite array of shape ({n},)")
        w.x[:n] = start_point
    tol_p = opts.primal_tolerance(dt)
    if start.box_start(w, n, tol_p):
        code = engine.run(
            problem.H,
            w,
            0.0,
            engine.TAU_DEP[dt.__name__],
            tol_p,
            opts.dual_tolerance(dt),
            opts.gamma_x,
            opts.iteration_limit(n, 0),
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
        lam_A=np.zeros(0, dtype=dt),
        obj=problem.objective(x),
        iterations=int(w.cnt[2]),
        updates=int(w.cnt[3]),
        refactorizations=int(w.cnt[4]),
        working_set=w.ws[:n].copy(),
        solve_time=perf_counter() - t0,
        message=message,
    )
