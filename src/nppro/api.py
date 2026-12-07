"""Public entry points (ROADMAP §3): ``Solver``, ``solve_qp`` and ``solve_lp``.

``Solver`` owns the static workspace and makes one compiled call per
``solve()``. The one-shot functions are a ``Solver`` that is used once.
"""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from nppro._core import engine, face, kernels, premap
from nppro._core import solve as core
from nppro._core.workspace import ITER, OUTER_ITER, PHASE1_ITER, REFACTS, UPDATES, Workspace
from nppro._typing import DType, FloatArray
from nppro.options import Options
from nppro.presolve import PresolvedProblem
from nppro.presolve import presolve as _presolve
from nppro.problem import Problem
from nppro.result import Result, Status

__all__ = ["Solver", "solve_lp", "solve_qp"]

# H is solved directly if H ⪰ PD_MARGIN·ρ·I; ρ is the proximal weight (ROADMAP §6.6).
PD_MARGIN = 0.01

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
    problem : Problem or PresolvedProblem
        The problem. ``H`` must be positive semidefinite (or absent: a linear
        program). A positive definite ``H`` is solved directly, a semidefinite
        one by a proximal loop around the same engine (``Options.prox_rho``).
        The data ``f, lb, ub, lbA, ubA`` are copied into the solver; ``H`` and
        ``A`` are fixed for its lifetime. For a :class:`~nppro.PresolvedProblem`
        the workspace has the size of the reduced problem; data, solution,
        multipliers and certificates stay those of the original one.
    options : Options, optional
        Solver settings.

    Raises
    ------
    ValueError
        If ``H`` is not convex: it has an eigenvalue below ``−ρ``, where ``ρ``
        is the proximal weight (``Options.prox_rho`` times ``max|H|``).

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
        self._H0 = np.zeros((0, 0), dtype=dt)
        self._H0.flags.writeable = False
        self._H: FloatArray = self._H0 if problem.H is None else problem.H
        self._pm: premap.PresolveMap | None = None
        if isinstance(problem, PresolvedProblem):
            self._pm = problem.map
            A, m_red = problem.A_reduced, problem.m_reduced
        else:
            A, m_red = problem.A, m
        self._w = Workspace.allocate(n, m_red, dt)
        w = self._w
        w.f[:n] = problem.f
        w.A[:, :n] = A
        self._tol_p = self._opts.primal_tolerance(dt)
        self._tol_d = self._opts.dual_tolerance(dt)
        self._tau = engine.TAU_DEP[dt.__name__]
        self._rho = 0.0
        self._rho_retry = 0.0
        # output buffers (the result holds read-only views of them)
        self._ws_out = np.zeros(n + m, dtype=np.int8)
        self._cert_out = np.zeros(n + m, dtype=dt)
        self._lam_x_out = w.lam_x
        self._lam_A_out = w.lam_A
        self._outcome = (premap.OK, 0)  # of the data map; always OK without presolve
        if self._pm is None:
            w.lb[:n], w.ub[:n] = problem.lb, problem.ub
            w.lbA[:], w.ubA[:] = problem.lbA, problem.ubA
        else:  # the solver keeps the original bounds and maps them into the workspace
            self._data = (
                problem.lb.copy(),
                problem.ub.copy(),
                problem.lbA.copy(),
                problem.ubA.copy(),
            )
            self._state = premap.MapState.allocate(n, m_red)
            self._lam_x_out = np.zeros(n, dtype=dt)
            self._lam_A_out = np.zeros(m, dtype=dt)
            self._remap()
        if problem.H is not None:
            self._rho, self._rho_retry = self._proximal_weights()
        self._max_iter = self._opts.iteration_limit(n, m_red, proximal=self._rho > 0.0)

    # ------------------------------------------------------------------ public
    @property
    def memory_footprint(self) -> int:
        """Bytes held by the static workspace (known before solving, ROADMAP §5.1).

        For a presolved problem this includes the buffers of the data map; the
        :class:`~nppro.PresolvedProblem` itself is shared and not counted.
        """
        extra = 0
        if self._pm is not None:
            extra = premap.state_nbytes(self._n, self._m, self._w.lbA.size, self._dtype)
        return self._w.total_bytes() + extra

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
        if self._pm is None:
            targets = {"f": w.f, "lb": w.lb, "ub": w.ub, "lbA": w.lbA, "ubA": w.ubA}
        else:  # bounds are kept at the size of the original problem
            targets = {"f": w.f, "lb": self._data[0], "ub": self._data[1]}
            targets |= {"lbA": self._data[2], "ubA": self._data[3]}
        remap = False
        for name, value, size in (
            ("f", f, n),
            ("lb", lb, n),
            ("ub", ub, n),
            ("lbA", lbA, m),
            ("ubA", ubA, m),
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
            targets[name][:size] = arr
            remap = remap or name != "f"
        if remap and self._pm is not None:
            self._remap()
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
        if self._outcome[0] != premap.OK:
            return self._infeasible_data(perf_counter() - t0)
        o = self._opts
        code = core.solve(
            self._H, self._H0, w, self._rho, self._rho_retry, self._tau, self._tol_p,
            self._tol_d, o.gamma_x, o.gamma_y, self._max_iter, o.refactor_every,
        )  # fmt: skip
        return self._result(code, perf_counter() - t0)

    # ------------------------------------------------------------------ internals
    def _remap(self) -> None:
        """Map the original bounds into the workspace (O(n + m), no allocation)."""
        assert self._pm is not None
        w, n = self._w, self._n
        lb, ub, lbA, ubA = self._data
        self._outcome = premap.apply(
            self._pm, self._state, lb, ub, lbA, ubA, w.lb[:n], w.ub[:n], w.lbA, w.ubA, self._tol_p
        )

    def _infeasible_data(self, seconds: float) -> Result:
        """Return the result for bounds the data map found contradictory (no engine run)."""
        assert self._pm is not None
        n, w = self._n, self._w
        outcome, index = self._outcome
        self._lam_x_out[:] = 0.0
        self._lam_A_out[:] = 0.0
        self._ws_out[:] = 0
        proved = premap.farkas(
            self._pm, self._state, self._data[2], outcome, index, n, self._cert_out
        )
        message = (
            "the affine constraints admit no point"
            if proved
            else "the bounds are inconsistent (lb > ub or lbA > ubA)"
        )
        return Result(
            status=Status.INFEASIBLE,
            x=_readonly(w.x[:n]),
            lam_x=_readonly(self._lam_x_out),
            lam_A=_readonly(self._lam_A_out),
            obj=math.inf,
            iterations=0,
            outer_iterations=0,
            updates=0,
            refactorizations=0,
            phase1_iterations=0,
            working_set=_readonly(self._ws_out),
            certificate=_readonly(self._cert_out) if proved else None,
            solve_time=seconds,
            message=message,
        )

    def _proximal_weights(self) -> tuple[float, float]:
        """Return ``(0, 0)`` if ``H ⪰ ρ/100·I`` (solved directly), else ``(ρ, ρ_retry)``.

        The weights are ``Options.proximal_weights`` times ``max|H|``. Two Cholesky attempts
        on the workspace, both with the larger (retry) weight ρ (ROADMAP D12): ``H − ρ/100·I``
        decides whether the problem is positive definite with a condition number the
        direct solve handles (no proximal term, a single pass); ``H + ρI`` whether it
        is convex to within the tolerance. Raises ``ValueError`` if it is not.
        """
        w, n = self._w, self._n
        scale = float(np.max(np.abs(self._H)))
        first, rho = (r * scale for r in self._opts.proximal_weights(self._dtype))
        rho = max(first, rho)
        for i in range(n):
            w.perm[i] = i
        strict = kernels.chol_inplace(self._H, w.perm, n, -PD_MARGIN * rho, w.W) == 0
        convex = strict or kernels.chol_inplace(self._H, w.perm, n, rho, w.W) == 0
        face.invalidate(w)
        if not convex:
            raise ValueError(
                "H is not positive semidefinite: it has an eigenvalue below "
                f"-{rho:.3g} (prox_rho times the largest entry of H); only convex "
                "problems are supported"
            )
        return (0.0, 0.0) if strict else (first, rho)

    def _result(self, code: int, seconds: float) -> Result:
        w, n = self._w, self._n
        status, message = _STATUS[code]
        has_cert = status in (Status.INFEASIBLE, Status.UNBOUNDED, Status.OPTIMAL) and bool(
            np.any(w.cert)
        )
        if status is Status.INFEASIBLE and not has_cert:
            message = "the bounds are inconsistent (lb > ub or lbA > ubA)"
        wants_cert = has_cert or status is Status.OPTIMAL
        if self._pm is None:
            self._ws_out[:n] = w.ws[:n]
            self._ws_out[n:] = w.ws[n + 1 :]
            if wants_cert:
                self._cert_out[:n] = w.cert[:n]
                self._cert_out[n:] = w.cert[n + 1 :]
        else:
            self._postsolve(status, wants_cert)
        certificate = _readonly(self._cert_out) if wants_cert else None
        phase1 = int(w.cnt[PHASE1_ITER])
        if status is Status.INFEASIBLE and phase1 > 0:
            w.cnt[ITER] = 0
        return Result(
            status=status,
            x=_readonly(w.x[:n]),
            lam_x=_readonly(self._lam_x_out),
            lam_A=_readonly(self._lam_A_out),
            obj=self._objective(status),
            iterations=int(w.cnt[ITER]),
            outer_iterations=int(w.cnt[OUTER_ITER]),
            updates=int(w.cnt[UPDATES]),
            refactorizations=int(w.cnt[REFACTS]),
            phase1_iterations=phase1,
            working_set=_readonly(self._ws_out),
            certificate=certificate,
            solve_time=seconds,
            message=message,
        )

    def _postsolve(self, status: Status, wants_cert: bool) -> None:
        """Map multipliers, working set and certificate back to the original problem."""
        assert self._pm is not None
        pm, ms, w, n = self._pm, self._state, self._w, self._n
        lb, ub, lbA, ubA = self._data
        premap.postsolve_ws(pm, ms, lb, ub, lbA, ubA, w.ws, n + 1, self._ws_out)
        premap.postsolve_dual(pm, ms, w.lam_x, w.lam_A, self._lam_x_out, self._lam_A_out)
        if not wants_cert:
            return
        z, y = w.cert[:n], w.cert[n + 1 :]
        out_z, out_y = self._cert_out[:n], self._cert_out[n:]
        if status is Status.UNBOUNDED:
            premap.postsolve_ray(pm, z, y, out_z, out_y)
        else:
            premap.postsolve_dual(pm, ms, z, y, out_z, out_y)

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
    presolve: bool = False,
    dtype: DType = np.float64,
) -> Result:
    """Solve ``min ½ xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA`` with ``H ⪰ 0``.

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
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()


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
    problem = Problem(None, f, A, lb, ub, lbA, ubA, dtype=dtype)
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()
