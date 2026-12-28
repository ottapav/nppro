"""Nonlinear least squares under bounds and affine constraints: ``min ½‖r(x)‖²``.

With limits ``wr`` on the forces of the residuals the fit is robust: the loss of Huber takes the
place of the squares (:class:`_Loss`), in the steps as ``wC`` of the solver.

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
#: A value of ``r`` carries this many eps of ``‖r‖`` and of the terms ``J_i x_i`` it is made of.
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
        ``r(x)``. In a robust fit the outliers are the entries larger than ``wr``.
    jacobian : ndarray of shape (m, n)
        ``J(x)``, for the covariance of a fit or a check of the rank.
    lam_x, lam_A : ndarray
        Multipliers of the bounds and of the affine constraints: ``Jᵀr + lam_x + Aᵀ lam_A = 0`` at a
        stationary point, with the signs of :class:`~nppro.Result`; with ``wr``, ``r`` is clipped to
        ``±wr`` in it.
    objective : float
        ``½‖r(x)‖²``, with ``wr`` the loss of Huber.
    optimality : float
        The part of ``‖r‖`` that a step of the linearized fit would still remove, relative to
        ``‖r‖`` (clipped to ``±wr``): 0 at a stationary point, 1 if the model says that the residual
        can vanish.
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
    wr: ArrayLike | None = None,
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
    wr : array_like of shape (m,) or scalar, optional
        The largest force of a residual, for data with outliers (the loss of Huber): ``r_i`` costs
        ``½ r_i²`` up to the size ``wr_i`` and goes on linearly beyond it, as
        ``wr_i |r_i| − ½ wr_i²``. About 1.5 times the noise of the data is a common choice, ``inf``
        (the default) is no limit.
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

    One wrong value spoils this fit, the robust one hardly changes:

    >>> y[10] += 1.0
    >>> def residual(x):
    ...     return x[0] * np.exp(-x[1] * t) - y
    >>> solve_nls(residual, [1.0, 1.0]).x.round(2).tolist()
    [1.94, 2.61]
    >>> solve_nls(residual, [1.0, 1.0], wr=0.01).x.round(2).tolist()
    [2.0, 3.0]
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
    return _minimize(fun, given, x, wr, tol, max_iter)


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


class _Loss:
    """The cost of a residual: ``½‖r‖²``, or with limits ``w`` the loss of Huber.

    Its derivative by ``r`` are the *forces*: ``r`` itself, clipped to ``±w``.
    """

    def __init__(self, w: FloatArray | None) -> None:
        self.w = w

    @classmethod
    def of(cls, wr: ArrayLike | None, m: int) -> _Loss:
        """Return the loss for the argument ``wr`` and ``m`` residuals."""
        if wr is None:
            return cls(None)
        w: FloatArray = np.asarray(wr, dtype=np.float64)
        if w.shape not in {(), (m,)}:
            raise ValueError(f"wr must be a number or have shape ({m},), got {w.shape}")
        if not np.all(w >= 0.0):
            raise ValueError("wr must be non-negative")
        return cls(np.full(m, w) if np.isfinite(w).any() else None)

    def forces(self, r: FloatArray) -> FloatArray:
        return r if self.w is None else np.clip(r, -self.w, self.w)

    def value(self, r: FloatArray) -> float:
        """Return the cost; ``inf`` or ``nan`` if ``r`` or its square is not finite."""
        force = self.forces(r)
        with np.errstate(all="ignore"):
            return 0.5 * float(force @ (2.0 * r - force))

    def decrease(self, a: FloatArray, b: FloatArray, at_a: FloatArray, at_b: FloatArray) -> float:
        """Return ``value(a) − value(b)`` from the change along the way, as it is at both ends.

        Both are ``b − a`` for a straight way. The trapezoidal rule is exact for a force that does
        not reach its limit on the way; the last term is what it misses otherwise.
        """
        fa, fb = self.forces(a), self.forces(b)
        out = float(at_a @ fa) + float(at_b @ fb)
        if self.w is not None:
            out += float((fb - fa) @ ((a - fa) + (b - fb)))
        return -0.5 * out


class _Step(NamedTuple):
    """A step of the linearized fit."""

    status: Status  # of the solver
    p: FloatArray
    size: float  # max |D p|
    inside: bool  # the trust region does not hold it back
    predicted: float  # reduction of the cost
    lam_x: FloatArray  # multipliers of the bounds and rows, if the step is inside
    lam_A: FloatArray


class _Steps:
    """The steps of the linearized fit: one kept solver.

    Its variables are ``q = s D p / ‖forces‖``. The largest column of its matrix ``J / (s D)`` and
    its forces have norm one: the scaling and the tolerances of the solver then fit every step.
    ``D`` keeps the proportions of the variables, so one that hardly matters now does not jump.
    """

    def __init__(self, P: Problem, loss: _Loss) -> None:
        self.P, self.rows, self.loss = P, _rows(P), loss
        self.solver: Solver | None = None

    def linearize(
        self, x: FloatArray, r: FloatArray, norm: float, J: FloatArray, D: FloatArray
    ) -> None:
        """Take the model at ``x``."""
        largest = float(np.max(np.linalg.norm(J / D, axis=0), initial=0.0))
        self.s = largest if largest > NEGLIGIBLE else 1.0
        P, self.norm, self.unit = self.P, norm, self.s * D
        unit = self.unit / norm
        y = self.rows @ x
        # q = 0 satisfies them: x does, but for rounding
        self.lb, self.ub = np.minimum((P.lb - x) * unit, 0.0), np.maximum((P.ub - x) * unit, 0.0)
        self.lbA = np.minimum((P.lbA - y) / norm, 0.0)
        self.ubA = np.maximum((P.ubA - y) / norm, 0.0)
        self.C, self.d, self.A = J / self.unit, -r / norm, self.rows / self.unit
        self.C[np.abs(self.C) < NEGLIGIBLE] = 0.0
        w = self.loss.w
        self.scaled = self.loss if w is None else _Loss(w / norm)
        self.fit = {"d": self.d} if w is None else {
            "lbC": self.d, "ubC": self.d, "wC": self.scaled.w
        }  # fmt: skip
        self.new = True

    def solve(self, radius: float) -> _Step:
        """Return the step within ``|D p| ≤ radius``."""
        n, size = self.unit.size, self.s * radius / self.norm
        lb, ub = np.maximum(self.lb, -size), np.minimum(self.ub, size)
        if self.solver is None:
            zero = np.zeros(n)
            self.solver = Solver(
                Problem(None, zero, self.A, lb, ub, self.lbA, self.ubA, C=self.C, **self.fit)
            )
        elif self.new:
            A = self.A if self.P.m else None
            self.solver.update(C=self.C, A=A, lb=lb, ub=ub, lbA=self.lbA, ubA=self.ubA, **self.fit)
        else:
            self.solver.update(lb=lb, ub=ub)
        self.new = False
        result = self.solver.solve(np.zeros(n))
        q, change = result.x, self.C @ result.x
        reach = float(np.max(np.abs(q), initial=0.0))
        return _Step(
            status=result.status,
            p=q * (self.norm / self.unit),
            size=reach * self.norm / self.s,
            inside=result.status is Status.OPTIMAL and reach < 0.999 * size,
            predicted=self.scaled.decrease(-self.d, change - self.d, change, change) * self.norm**2,
            lam_x=result.lam_x * self.unit * self.norm,
            lam_A=result.lam_A * self.norm,
        )


def _minimize(  # the loop of the method, told from top to bottom
    fun: _Residual, P: Problem, x: FloatArray, wr: ArrayLike | None, tol: float, max_iter: int
) -> NonlinearFit:
    r = fun(x)
    loss = _Loss.of(wr, r.size)
    cost, norm = loss.value(r), _norm(loss.forces(r))
    if not math.isfinite(cost):
        raise ValueError("residual is not finite at the start, or too large to be squared")
    J = fun.jacobian(x, r)
    D: FloatArray = np.zeros(x.size)
    steps = _Steps(P, loss)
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
            terms = _norm(np.linalg.norm(J, axis=0) * x)
            noise = NOISE * EPS * (norm + terms)  # in the forces at x, and at the end of a step
            blur = NOISE * EPS * (2.0 * cost + norm * terms)  # in the cost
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
            optimality = math.sqrt(2.0 * max(0.0, whole.predicted)) / norm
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
            if math.isfinite(loss.value(new)):
                actual = loss.decrease(r, new, new - r, new - r)
                if step.predicted <= COARSE * blur and actual >= -blur:
                    # the difference has lost its digits, its derivative along p has not
                    J_new = fun.jacobian(moved, new)
                    actual = loss.decrease(r, new, J @ step.p, J_new @ step.p)
                gain = actual / step.predicted
        if gain > ACCEPT:
            if gain > GOOD:
                radius = max(radius, GROW * step.size)
            elif gain < POOR:
                radius = 0.5 * step.size
            x, r, fresh = moved, new, True
            cost, norm = loss.value(r), _norm(loss.forces(r))
            J = fun.jacobian(x, r) if J_new is None else J_new
            continue
        radius = 0.25 * min(radius, step.size or math.inf)
        useless = not step.predicted > 0.0  # and if the solver failed, a smaller region may help
        if radius <= EPS * length or (useless and step.status is Status.OPTIMAL):
            if fun.refine():
                J, fresh, radius = fun.jacobian(x, r), True, FIRST * (length or norm)
                continue
            solved = step.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
            if solved and step.predicted <= tol * norm * step.size * steps.s:
                status = Status.OPTIMAL
                message = "the gradient is zero to the tolerance; the linearized fit is singular"
            else:
                status, message = Status.SUBOPTIMAL, "no step reduces the residual any more"
            break
    return NonlinearFit(
        status=status, x=x, residual=r, jacobian=J, lam_x=lam_x, lam_A=lam_A,
        objective=cost, optimality=optimality, iterations=k, evaluations=fun.calls,
        message=message,
    )  # fmt: skip


def _norm(v: FloatArray) -> float:
    """Return ``‖v‖``; ``inf`` or ``nan`` if an entry is not finite or its square is not."""
    with np.errstate(all="ignore"):
        return math.sqrt(float(v @ v))
