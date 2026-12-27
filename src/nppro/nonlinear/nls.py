"""Nonlinear least squares under bounds and affine constraints: ``min ½‖r(x)‖²``.

A Gauss-Newton method with a trust region. The model of a step ``p`` is the fit
``½‖J p + r‖²`` under the constraints, a problem of :class:`~nppro.Solver`:

* The solver factors ``J`` and never forms ``JᵀJ``, so an ill-conditioned model keeps its digits.
* The trust region is a box, ``|D_i p_i| ≤ Δ`` with ``D_i`` the largest norm so far of column
  ``i`` of ``J``. It only tightens the bounds: a step tried again needs no new factor.
* All constraints are convex, so once a point satisfies them every step does.

Second derivatives of ``r`` are neglected: convergence is quadratic if the residual at the solution
is small and linear otherwise. The result is a stationary point, in practice a local minimum.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from nppro.convex import Problem, Solver, Status
from nppro.core.arrays import FloatArray

__all__ = ["NonlinearFit", "solve_nls"]

EPS = float(np.finfo(np.float64).eps)
#: Trust region: a step is taken if it gives ``ACCEPT`` of the reduction the model predicts. Below
#: ``POOR`` the region shrinks, above ``GOOD`` it may grow.
ACCEPT, POOR, GOOD = 1e-4, 0.25, 0.75
#: The first radius in units of ``‖D x‖``, and how fast it grows.
FIRST, GROW = 0.1, 2.0
#: A value of ``r`` carries this many eps of ``‖r‖ + ‖D x‖``, the size of the terms it is made of.
NOISE = 4.0
#: A reduction below this many times its rounding error is computed from the gradients instead.
COARSE = 1e4
#: Entries of the scaled Jacobian (columns of norm one at most) below this are zero: they do not
#: matter, and their products are subnormal numbers, with which a processor is many times slower.
NEGLIGIBLE = 1e-30
#: Without a ``jacobian``: central differences once the fit is this near to a stationary point.
REFINE = 1e-3

Function = Callable[[FloatArray], ArrayLike]


@dataclass(frozen=True, slots=True, kw_only=True)
class NonlinearFit:
    """Result of :func:`solve_nls`.

    Attributes
    ----------
    status : Status
        ``OPTIMAL``: a stationary point, in practice a *local* minimum. ``SUBOPTIMAL``: no step
        reduces the residual any more, but ``optimality`` misses the tolerance (rounding, a wrong
        ``jacobian``, or a residual that is not smooth). ``INFEASIBLE``: no point satisfies the
        constraints. ``MAX_ITER``: stopped by the limit. ``INTERRUPTED``: by Ctrl-C while a step was
        computed (in ``residual`` it raises ``KeyboardInterrupt``).
    x : ndarray of shape (n,)
        The best point found. It satisfies the constraints unless the status is ``INFEASIBLE``.
    residual : ndarray of shape (m,)
        ``r(x)``.
    jacobian : ndarray of shape (m, n)
        ``J(x)``, for the covariance of a fit or a check of the rank.
    lam_x, lam_A : ndarray
        Multipliers of the bounds and of the affine constraints: ``Jᵀr + lam_x + Aᵀ lam_A = 0`` at a
        stationary point, with the signs of :class:`~nppro.Result`.
    objective : float
        ``½‖r(x)‖²``.
    optimality : float
        The part of ``‖r‖`` that a step of the linearized fit would still remove, relative to
        ``‖r‖``: 0 at a stationary point, 1 if the model says that the residual can vanish.
    iterations : int
        Steps computed, those that were not taken included.
    evaluations : int
        Calls of ``residual``, those for finite differences included.
    message : str
        The outcome in words.
    """

    status: Status
    x: FloatArray
    residual: FloatArray
    jacobian: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    objective: float
    optimality: float
    iterations: int
    evaluations: int
    message: str


def solve_nls(
    residual: Function,
    x0: ArrayLike,
    jacobian: Function | None = None,
    A: ArrayLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> NonlinearFit:
    """Solve ``min ½‖r(x)‖²  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA`` from ``x0``.

    The result is a local minimum, which one depends on ``x0``. If ``x0`` violates the constraints,
    the nearest point that satisfies them is taken. ``residual`` is only called at points that
    satisfy the bounds and, to the accuracy of the solver (1e-9), the affine constraints.

    Parameters
    ----------
    residual : callable
        ``r(x)``, an array of shape ``(m,)``, for a fit ``model(x) - data``. A value that is not
        finite makes the method try a shorter step; at the start it raises ``ValueError``.
    x0 : array_like of shape (n,)
        The start.
    jacobian : callable, optional
        ``J(x)`` of shape ``(m, n)``, ``J[i, j] = ∂r_i/∂x_j``. Without it ``J`` is computed by
        differences: ``n`` more calls of ``residual`` a step, ``2n`` near the solution.
    A, lb, ub, lbA, ubA : array_like, optional
        The constraints, as in :func:`~nppro.solve_qp`.
    tol : float
        The method stops when ``NonlinearFit.optimality`` is below ``tol``. The relative error of
        the objective is then about ``tol²``.
    max_iter : int
        Limit of the steps computed.

    Examples
    --------
    >>> import numpy as np
    >>> from nppro import solve_nls
    >>> t = np.linspace(0.0, 1.0, 20)
    >>> y = 2.0 * np.exp(-3.0 * t)
    >>> fit = solve_nls(lambda x: x[0] * np.exp(-x[1] * t) - y, [1.0, 1.0], lb=0.0)
    >>> fit.status.name, fit.x.round(6).tolist()
    ('OPTIMAL', [2.0, 3.0])
    """
    x: FloatArray = np.array(x0, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"x0 must have shape (n,), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x0 must be finite")
    if not tol > 0.0:
        raise ValueError(f"tol must be positive, got {tol}")
    if max_iter < 0:
        raise ValueError(f"max_iter must be non-negative, got {max_iter}")
    size = np.where(x == 0.0, 1.0, np.abs(x))
    given = Problem(
        None, np.zeros(x.size), A, lb, ub, lbA, ubA, C=np.diag(1.0 / size), d=x / size
    )  # checks the constraints; its solution is the nearest point that satisfies them
    fun = _Residual(residual, jacobian, given)
    if not _satisfies(given, x):
        nearest = Solver(given).solve()
        if nearest.status is Status.INFEASIBLE:
            return _infeasible(x, given)
        x = np.clip(nearest.x, given.lb, given.ub)
    return _minimize(fun, given, x, tol, max_iter)


def _rows(P: Problem) -> FloatArray:
    return P.A if isinstance(P.A, np.ndarray) else P.A.toarray()


def _satisfies(P: Problem, x: FloatArray) -> bool:
    y: FloatArray = P.A @ x
    slack = 1e-9 * np.maximum(1.0, np.abs(y))
    return bool(
        np.all((P.lb <= x) & (x <= P.ub))
        and np.all((P.lbA - slack <= y) & (y <= P.ubA + slack))
    )  # fmt: skip


def _infeasible(x: FloatArray, P: Problem) -> NonlinearFit:
    return NonlinearFit(
        status=Status.INFEASIBLE, x=x, residual=np.zeros(0), jacobian=np.zeros((0, x.size)),
        lam_x=np.zeros(x.size), lam_A=np.zeros(P.m), objective=math.inf, optimality=math.inf,
        iterations=0, evaluations=0, message="the constraints admit no point",
    )  # fmt: skip


class _Residual:
    """``r(x)`` and ``J(x)`` with their shapes checked and the calls counted."""

    def __init__(self, residual: Function, jacobian: Function | None, P: Problem) -> None:
        self.residual, self.jacobian_function, self.P = residual, jacobian, P
        self.calls = 0
        self.m = -1
        self.central = False

    def __call__(self, x: FloatArray) -> FloatArray:
        """Return ``r(x)``, an array of its own: the function may use its buffer again."""
        self.calls += 1
        with np.errstate(all="ignore"):  # a value that is not finite is handled by the caller
            r = np.array(self.residual(x.copy()), dtype=np.float64)
        if r.ndim != 1 or (self.m >= 0 and r.size != self.m):
            expected = "(m,)" if self.m < 0 else f"({self.m},)"
            raise ValueError(f"residual must return shape {expected}, got {r.shape}")
        self.m = r.size
        return r

    def jacobian(self, x: FloatArray, r: FloatArray) -> FloatArray:
        """Return ``J(x)``; ``ValueError`` if it is not finite."""
        if self.jacobian_function is None:
            J = self._differences(x, r)
        else:
            with np.errstate(all="ignore"):
                J = np.array(self.jacobian_function(x.copy()), dtype=np.float64)
        if J.shape != (self.m, x.size):
            raise ValueError(f"jacobian must return shape {(self.m, x.size)}, got {J.shape}")
        if not np.all(np.isfinite(J)):
            raise ValueError(f"jacobian is not finite at x = {x}")
        return J

    def refine(self) -> bool:
        """Take the more accurate differences from now on; ``False`` if there is nothing to gain."""
        if self.jacobian_function is not None or self.central:
            return False
        self.central = True
        return True

    def _differences(self, x: FloatArray, r: FloatArray) -> FloatArray:
        """Forward or, after :meth:`refine`, central differences at points within the bounds."""
        J = np.zeros((self.m, x.size))
        for i in range(x.size):
            up, down = self.P.ub[i] - x[i], x[i] - self.P.lb[i]
            h = (EPS ** (1 / 3) if self.central else EPS**0.5) * (abs(x[i]) or 1.0)
            if self.central and min(up, down) >= h:
                (hi, r_hi), (lo, r_lo) = self._shifted(x, i, h), self._shifted(x, i, -h)
                J[:, i] = (r_hi - r_lo) / (hi - lo)
                continue
            side = 1.0 if up >= down else -1.0
            h = min(h, max(up, down) / 2.0)
            if h == 0.0:
                continue  # a fixed variable
            h1, r1 = self._shifted(x, i, side * h)
            J[:, i] = (r1 - r) / h1
            if self.central:  # two points on one side, of the same order
                h2, r2 = self._shifted(x, i, 2.0 * side * h)
                J[:, i] = (h2 * J[:, i] - h1 * (r2 - r) / h2) / (h2 - h1)
        return J

    def _shifted(self, x: FloatArray, i: int, h: float) -> tuple[float, FloatArray]:
        """Return the shift of ``x[i]`` by about ``h``, as rounding leaves it, and ``r`` there."""
        moved = x.copy()
        moved[i] = min(max(x[i] + h, self.P.lb[i]), self.P.ub[i])
        return float(moved[i] - x[i]), self(moved)


class _Step(NamedTuple):
    """A step of the linearized fit."""

    status: Status  # of the solver
    p: FloatArray
    size: float  # max |D p|
    inside: bool  # the trust region does not hold it back
    predicted: float  # reduction of ½‖r‖²
    lam_x: FloatArray  # multipliers of the bounds and rows, if the step is inside
    lam_A: FloatArray


class _Steps:
    """The steps of the linearized fit: one kept solver.

    Its variables are ``q = D p / ‖r‖``, its matrix has columns of norm one at most and its target
    has norm one: the tolerances of the solver then mean the same for every problem.
    """

    def __init__(self, P: Problem) -> None:
        self.P, self.rows = P, _rows(P)
        self.solver: Solver | None = None

    def linearize(
        self, x: FloatArray, r: FloatArray, norm: float, J: FloatArray, D: FloatArray
    ) -> None:
        """Take the model at ``x``."""
        P, self.norm, self.D = self.P, norm, D
        unit = D / norm
        y = self.rows @ x
        # q = 0 satisfies them: x does, but for rounding
        self.lb, self.ub = np.minimum((P.lb - x) * unit, 0.0), np.maximum((P.ub - x) * unit, 0.0)
        self.lbA = np.minimum((P.lbA - y) / norm, 0.0)
        self.ubA = np.maximum((P.ubA - y) / norm, 0.0)
        self.C, self.d, self.A = J / D, -r / norm, self.rows / D
        self.C[np.abs(self.C) < NEGLIGIBLE] = 0.0
        self.new = True

    def solve(self, radius: float) -> _Step:
        """Return the step within ``|D p| ≤ radius``."""
        n, size = self.D.size, radius / self.norm
        lb, ub = np.maximum(self.lb, -size), np.minimum(self.ub, size)
        if self.solver is None:
            zero = np.zeros(n)
            self.solver = Solver(
                Problem(None, zero, self.A, lb, ub, self.lbA, self.ubA, C=self.C, d=self.d)
            )
        elif self.new:
            A = self.A if self.P.m else None
            self.solver.update(C=self.C, d=self.d, A=A, lb=lb, ub=ub, lbA=self.lbA, ubA=self.ubA)
        else:
            self.solver.update(lb=lb, ub=ub)
        self.new = False
        result = self.solver.solve(np.zeros(n))
        q, change = result.x, self.C @ result.x
        reach = float(np.max(np.abs(q), initial=0.0))
        return _Step(
            status=result.status,
            p=q * (self.norm / self.D),
            size=reach * self.norm,
            inside=result.status is Status.OPTIMAL and reach < 0.999 * size,
            predicted=float(change @ self.d - 0.5 * (change @ change)) * self.norm**2,
            lam_x=result.lam_x * self.D * self.norm,
            lam_A=result.lam_A * self.norm,
        )


def _minimize(  # the loop of the method, told from top to bottom
    fun: _Residual, P: Problem, x: FloatArray, tol: float, max_iter: int
) -> NonlinearFit:
    r = fun(x)
    norm = _norm(r)
    if not math.isfinite(norm):
        raise ValueError("residual is not finite at the start, or too large to be squared")
    J = fun.jacobian(x, r)
    D: FloatArray = np.zeros(x.size)
    steps = _Steps(P)
    radius = optimality = math.inf
    lam_x: FloatArray = np.zeros(x.size)
    lam_A: FloatArray = np.zeros(P.m)
    k = 0
    status, message = Status.MAX_ITER, "the limit of steps was reached"
    fresh = True  # steps does not hold the model of x yet
    while True:
        if norm == 0.0:
            optimality, lam_x, lam_A = 0.0, np.zeros(x.size), np.zeros(P.m)
            status, message = Status.OPTIMAL, "the residual is zero"
            break
        if fresh:
            D = np.maximum(D, np.linalg.norm(J, axis=0))
            unit = np.where(D > 0.0, D, 1.0)
            steps.linearize(x, r, norm, J, unit)
            length = _norm(unit * x)
            noise = NOISE * EPS * (norm + length)  # in ‖r‖, and in ‖r + J p‖
            if k == 0:
                radius = FIRST * (length or norm)
            fresh = False
        if k >= max_iter:
            break
        k += 1
        step = steps.solve(radius)
        if not step.inside and step.predicted <= math.sqrt(tol) * norm * norm:
            whole = steps.solve(math.inf)  # near the end: what is left without the region?
        else:
            whole = step
        if Status.INTERRUPTED in (step.status, whole.status):
            status, message = Status.INTERRUPTED, "stopped by Ctrl-C"
            break
        if whole.inside:
            optimality = math.sqrt(2.0 * max(whole.predicted, 0.0)) / norm
            lam_x, lam_A = whole.lam_x, whole.lam_A
            if optimality <= tol:
                status, message = Status.OPTIMAL, "stationary to the tolerance"
                break
            if optimality * norm <= noise:
                status, message = Status.OPTIMAL, "stationary to working precision"
                break
            if optimality <= REFINE and fun.refine():
                J, fresh = fun.jacobian(x, r), True
                continue
        gain = -math.inf
        if step.predicted > 0.0:
            moved = np.clip(x + step.p, P.lb, P.ub)
            new = fun(moved)
            J_new = None
            if math.isfinite(_norm(new)):
                actual = 0.5 * float((r - new) @ (r + new))
                if step.predicted <= COARSE * noise * norm and actual >= -noise * norm:
                    # the difference has lost its digits, its derivative along p has not
                    J_new = fun.jacobian(moved, new)
                    actual = -0.5 * float((J @ step.p) @ r + (J_new @ step.p) @ new)
                gain = actual / step.predicted
        if gain > ACCEPT:
            if gain > GOOD:
                radius = max(radius, GROW * step.size)
            elif gain < POOR:
                radius = 0.5 * step.size
            x, r, norm, fresh = moved, new, _norm(new), True
            J = fun.jacobian(x, r) if J_new is None else J_new
            continue
        radius = 0.25 * min(radius, step.size)
        if radius <= EPS * length or not step.predicted > 0.0:
            if fun.refine():
                J, fresh, radius = fun.jacobian(x, r), True, FIRST * (length or norm)
                continue
            if step.predicted <= tol * norm * step.size:
                status = Status.OPTIMAL
                message = "the gradient is zero to the tolerance; the linearized fit is singular"
            else:
                status, message = Status.SUBOPTIMAL, "no step reduces the residual any more"
            break
    return NonlinearFit(
        status=status, x=x, residual=r, jacobian=J, lam_x=lam_x, lam_A=lam_A,
        objective=0.5 * norm * norm, optimality=optimality, iterations=k, evaluations=fun.calls,
        message=message,
    )  # fmt: skip


def _norm(v: FloatArray) -> float:
    """Return ``‖v‖``; ``inf`` or ``nan`` if an entry is not finite or its square is not."""
    with np.errstate(all="ignore"):
        return math.sqrt(float(v @ v))
