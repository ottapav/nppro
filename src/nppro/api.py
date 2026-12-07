"""Public entry points (ROADMAP §3): ``Solver``, ``solve_qp`` and ``solve_lp``.

``Solver`` owns the static workspace and makes one compiled call per
``solve()``. The one-shot functions are a ``Solver`` that is used once.
"""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from nppro._core import engine, face, kernels
from nppro._core import solve as core
from nppro._core.workspace import ITER, PHASE1_ITER, REFACTS, UPDATES, Workspace
from nppro._typing import DType, FloatArray
from nppro.options import Options
from nppro.problem import Problem
from nppro.result import Result, Status

__all__ = ["Solver", "solve_lp", "solve_qp"]

_STATUS = {
    engine.OPTIMAL: (Status.OPTIMAL, "optimal"),
    engine.MAX_ITER: (Status.MAX_ITER, "iteration limit reached"),
    engine.NUMERICAL_ERROR: (
        Status.NUMERICAL_ERROR,
        "the factorization broke down, a certificate failed its check, or the problem is too "
        "ill-conditioned for the working precision",
    ),
    engine.INFEASIBLE: (Status.INFEASIBLE, "the constraints admit no point"),
    engine.UNBOUNDED: (Status.UNBOUNDED, "the objective is unbounded below"),
}


class Solver:
    """Solver for ``min ½xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA``.

    The workspace is allocated once from the sizes of the problem, so the
    memory footprint is known beforehand (:attr:`memory_footprint`).
    :meth:`update` changes the data without allocating, and :meth:`solve`
    starts from the previous solution and factor (a warm start).

    Parameters
    ----------
    problem : Problem
        The problem. ``H`` must be positive definite (or absent: a linear
        program). The data ``f, lb, ub, lbA, ubA`` are copied into the
        solver; ``H`` and ``A`` are fixed for its lifetime.
    options : Options, optional
        Solver settings.

    Raises
    ------
    ValueError
        If ``H`` is not positive definite to working precision (semidefinite
        problems arrive with milestone M5).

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

    def __init__(self, problem: Problem, options: Options | None = None) -> None:
        self._opts = options or Options()
        n, m, dt = problem.n, problem.m, problem.dtype
        self._n, self._m, self._dtype = n, m, dt
        self._H0 = np.zeros((0, 0), dtype=dt)
        self._H0.flags.writeable = False
        self._H: FloatArray = self._H0 if problem.H is None else problem.H
        self._w = Workspace.allocate(n, m, dt)
        w = self._w
        w.f[:n] = problem.f
        w.lb[:n] = problem.lb
        w.ub[:n] = problem.ub
        if m > 0:
            assert problem.A is not None
            w.A[:, :n] = problem.A
            w.lbA[:] = problem.lbA
            w.ubA[:] = problem.ubA
        self._tol_p = self._opts.primal_tolerance(dt)
        self._tol_d = self._opts.dual_tolerance(dt)
        self._tau = engine.TAU_DEP[dt.__name__]
        self._max_iter = self._opts.iteration_limit(n, m)
        # output buffers (the result holds read-only views of them)
        self._ws_out = np.zeros(n + m, dtype=np.int8)
        self._cert_out = np.zeros(n + m, dtype=dt)
        if problem.H is not None:
            self._check_positive_definite()

    # ------------------------------------------------------------------ public
    @property
    def memory_footprint(self) -> int:
        """Bytes held by the static workspace (known before solving, ROADMAP §5.1)."""
        return self._w.total_bytes()

    def update(
        self,
        *,
        f: ArrayLike | None = None,
        lb: ArrayLike | None = None,
        ub: ArrayLike | None = None,
        lbA: ArrayLike | None = None,
        ubA: ArrayLike | None = None,
    ) -> Solver:
        """Replace problem data in place (no allocation of workspace buffers).

        The previous solution and factor are kept, so the next :meth:`solve`
        is a warm start. ``H`` and ``A`` cannot change.
        """
        w, n, m, dt = self._w, self._n, self._m, self._dtype
        for name, value, target, size in (
            ("f", f, w.f, n),
            ("lb", lb, w.lb, n),
            ("ub", ub, w.ub, n),
            ("lbA", lbA, w.lbA, m),
            ("ubA", ubA, w.ubA, m),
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
            target[:size] = arr
        return self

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
            w.x[:n] = start
        o = self._opts
        code = core.solve(
            self._H, self._H0, w, 0.0, self._tau, self._tol_p, self._tol_d,
            o.gamma_x, o.gamma_y, self._max_iter, o.refactor_every,
        )  # fmt: skip
        return self._result(code, perf_counter() - t0)

    # ------------------------------------------------------------------ internals
    def _check_positive_definite(self) -> None:
        w, n = self._w, self._n
        for i in range(n):
            w.perm[i] = i
        info = kernels.chol_inplace(self._H, w.perm, n, 0.0, w.W)
        face.invalidate(w)
        if info != 0:
            raise ValueError(
                "H is not positive definite to working precision (a Cholesky factorization "
                f"failed at pivot {info}); semidefinite problems are supported from milestone M5, "
                "and a linear program is solved with solve_lp"
            )

    def _result(self, code: int, seconds: float) -> Result:
        w, n = self._w, self._n
        status, message = _STATUS[code]
        has_cert = status in (Status.INFEASIBLE, Status.UNBOUNDED, Status.OPTIMAL) and bool(
            np.any(w.cert)
        )
        if status is Status.INFEASIBLE and not has_cert:
            message = "the bounds are inconsistent (lb > ub or lbA > ubA)"
        self._ws_out[:n] = w.ws[:n]
        self._ws_out[n:] = w.ws[n + 1 :]
        certificate = None
        if has_cert or (status is Status.OPTIMAL):
            self._cert_out[:n] = w.cert[:n]
            self._cert_out[n:] = w.cert[n + 1 :]
            certificate = _readonly(self._cert_out)
        phase1 = int(w.cnt[PHASE1_ITER])
        if status is Status.INFEASIBLE and phase1 > 0:
            w.cnt[ITER] = 0
        return Result(
            status=status,
            x=_readonly(w.x[:n]),
            lam_x=_readonly(w.lam_x),
            lam_A=_readonly(w.lam_A),
            obj=self._objective(status),
            iterations=int(w.cnt[ITER]),
            updates=int(w.cnt[UPDATES]),
            refactorizations=int(w.cnt[REFACTS]),
            phase1_iterations=phase1,
            working_set=_readonly(self._ws_out),
            certificate=certificate,
            solve_time=seconds,
            message=message,
        )

    def _objective(self, status: Status) -> float:
        if status is Status.INFEASIBLE:
            return math.inf
        if status is Status.UNBOUNDED:
            return -math.inf
        w, n = self._w, self._n
        x, f = w.x[:n], w.f[:n]
        if self._H.shape[0] == 0:
            return float(x @ f)
        return float(0.5 * x @ (self._H @ x) + x @ f)


def _readonly[T: np.ndarray](a: T) -> T:
    view = a.view()
    view.flags.writeable = False
    return view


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
        Starting point (default: the origin). It is clipped into the box; if
        it violates the affine constraints, a Phase I finds a feasible start.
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
        For inconsistent or non-finite data (see :class:`~nppro.Problem`), or
        if ``H`` is not positive definite.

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
    return Solver(problem, options).solve(x0).copy()


def solve_lp(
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
    return Solver(problem, options).solve(x0).copy()
