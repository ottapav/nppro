"""Soft least squares: rows ``lo ≤ Cx ≤ hi`` that cost ``½·dist²`` when they are violated.

``min ½ Σ_i dist(C_i x, [lo_i, hi_i])² + fᵀx`` over the hard constraints. A row with
``lo = hi`` is an ordinary least-squares row, so least squares and the squared-hinge support
vector machine (``lo = 1``, ``hi = ∞``) are special cases. The force of a row, the derivative of
its cost, may have a limit ``cap``: from the distance ``cap`` on the cost goes on linearly, as
``cap·dist − ½cap²``. That is the loss of Huber (1964): an outlier pulls with a bounded force.

The objective is convex, once differentiable and piecewise quadratic: a row *outside* its range
fits its nearest bound, one farther out than its limit pushes with a constant force, and a row
inside costs nothing. The method is Newton's on that function (finite Newton, Mangasarian 2002;
for Huber's loss Madsen and Nielsen 1990): solve the least-squares problem of the rows fitted now,
with the constant forces as a linear term and under all hard constraints, and move to its solution
or, if rows changed their piece on the way, to the exact minimizer of the objective on the segment.
Both ends are feasible, so the segment is. It ends when every row is, at the solution, on the piece
it was solved with.

Each step changes few rows, which enter and leave the row factor
(:class:`~nppro.core.rows.RowFactor`) one by one; the factor is the metric of the engine.
:func:`minimize` is the whole loop, one compiled call like :func:`refinement.minimize_refined`,
which it calls for each set of rows. Without hard constraints a step is two triangular solves
(:func:`_newton`) and the engine only confirms the solution.

The rows are held in float64 and in the units of the problem, whatever the engine works in.
"""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple, Self

import numpy as np

from nppro.core import (
    driver,
    engine,
    face,
    kernels,
    measure,
    metric,
    prox,
    refinement,
    rows,
    rules,
)
from nppro.core.arrays import FloatArray, Int8Array, Int64Array
from nppro.core.jit import FALSE, TRUE, clock, jit, jit_entry, plain_int
from nppro.core.measure import Measures, Output
from nppro.core.refinement import Report, Tolerances
from nppro.core.rows import RowFactor, Tree
from nppro.core.scaling import Scaling
from nppro.core.settings import FACTOR_RANK, INF, ROUNDING
from nppro.core.workspace import (
    EV_SOLVES,
    INTERRUPT,
    STOPPED_INFEASIBLE,
    Params,
    Workspace,
    eps_of,
    n_vars,
)

FITTED, PUSHED = plain_int(1), plain_int(2)  # a row outside: with its distance, or at the limit


class SoftRows(NamedTuple):
    """The rows ``lo ≤ Cx ≤ hi``, what each does now and the factor (:meth:`allocate`)."""

    C: FloatArray  # (mc, n), read-only
    lo: FloatArray  # (mc,)
    hi: FloatArray
    cap: FloatArray  # (mc,) the largest force of a row (inf: no limit)
    R: RowFactor  # of the rows that are fitted, with their targets
    active: Int8Array  # (mc,) FITTED, PUSHED or 0: inside its range, no force
    target: FloatArray  # (mc,) of a fitted row the bound it violates, of a pushed one its force
    fresh: Int64Array  # (1,) 1: the factor was built from its rows, 0: rows came and went since
    # scratch, float64
    on: Int8Array  # (mc,) what the rows are to be next, and their targets
    aim: FloatArray
    pick: Int64Array  # (mc,) row numbers
    f: FloatArray  # (n,) the linear term of the problem
    tilted: FloatArray  # (n,) and with the forces of the pushed rows
    x: FloatArray  # (n,) the current point, and y = C x
    y: FloatArray
    x_new: FloatArray  # the solution for the active rows
    y_new: FloatArray
    p: FloatArray  # (n,) a direction, and v = C p
    v: FloatArray
    r: FloatArray  # (mc,)
    grad: FloatArray  # (n,)
    breaks: FloatArray  # (4·mc,)
    tree: Tree

    @classmethod
    def allocate(
        cls, C: FloatArray, lo: FloatArray, hi: FloatArray, cap: FloatArray, scale: FloatArray,
        s: float,
    ) -> Self:  # fmt: skip
        """Return the rows with an empty factor of ``s·C·diag(scale)``; ``C`` is not copied."""
        mc, n = C.shape

        def z(size: int) -> FloatArray:
            return np.zeros(size)

        return cls(
            C=rows.readonly_rows(C), lo=np.array(lo, np.float64), hi=np.array(hi, np.float64),
            cap=np.array(cap, np.float64), R=RowFactor.allocate(scale, s),
            active=np.zeros(mc, np.int8), target=z(mc), fresh=np.ones(1, np.int64),
            on=np.zeros(mc, np.int8), aim=z(mc), pick=np.zeros(mc, np.int64), f=z(n), tilted=z(n),
            x=z(n), y=z(mc), x_new=z(n), y_new=z(mc), p=z(n), v=z(mc), r=z(mc), grad=z(n),
            breaks=z(4 * mc), tree=Tree.allocate(mc, n),
        )  # fmt: skip

    def state(self) -> dict[str, Any]:
        """Return all but the scratch, the arguments of :meth:`restore`."""
        names = ("C", "lo", "hi", "cap", "active", "target", "fresh")
        factor = {name: getattr(self.R, name) for name in ("scale", "s", "W")}
        return {name: getattr(self, name) for name in names} | factor

    @classmethod
    def restore(
        cls, C: FloatArray, lo: FloatArray, hi: FloatArray, cap: FloatArray, scale: FloatArray,
        s: float, W: FloatArray, active: Int8Array, target: FloatArray, fresh: Int64Array,
    ) -> Self:  # fmt: skip
        """Return the rows with a copy of the :meth:`state` of others."""
        new = cls.allocate(C, lo, hi, cap, scale, s)
        new.R.W[:], new.active[:], new.target[:], new.fresh[:] = W, active, target, fresh
        return new

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle through :meth:`allocate`: a loaded ``C`` would not be read-only."""
        return partial(type(self).restore, **self.state()), ()

    def copy(self) -> SoftRows:
        """Return an independent copy (``C`` is shared, it never changes)."""
        return SoftRows.restore(**self.state())

    @property
    def nbytes(self) -> int:
        """Bytes held (``C`` included)."""
        own = sum(int(a.nbytes) for a in self if isinstance(a, np.ndarray))
        return own + self.R.nbytes + int(self.tree.stack.nbytes + self.tree.level.nbytes)


# --------------------------------------------------------------------------- the line search
@jit
def _slope(
    y: FloatArray, v: FloatArray, lo: FloatArray, hi: FloatArray, cap: FloatArray, a0: float,
    t: float,
) -> float:  # fmt: skip
    """Return the derivative of the objective at ``y + t v`` along ``v`` (``a0``: of ``fᵀx``)."""
    s = a0
    for i in range(y.shape[0]):
        z = y[i] + t * v[i]
        if z < lo[i]:
            s += v[i] * max(z - lo[i], -cap[i])
        elif z > hi[i]:
            s += v[i] * min(z - hi[i], cap[i])
    return s


@jit
def _median(a: float, b: float, c: float) -> float:
    return max(min(a, b), min(max(a, b), c))


@jit
def line_search(
    y: FloatArray, v: FloatArray, lo: FloatArray, hi: FloatArray, cap: FloatArray, a0: float,
    tmax: float, breaks: FloatArray, eps: float,
) -> float:  # fmt: skip
    """Return the exact minimizer ``t`` in ``[0, tmax]`` of the objective along ``y + t v``.

    The derivative is continuous, nondecreasing and linear between the breakpoints, where a row
    reaches a bound, or the distance to it at which its force is at the limit. The two breakpoints
    around its zero are found by bisection over the breakpoints: the derivative at one of them (a
    median of three) rules out all on one side.
    ``tmax`` may be ``inf``, and so is the result if the objective falls forever. ``breaks`` is
    scratch for four numbers per row, ``eps`` the precision of the data.
    """
    if _slope(y, v, lo, hi, cap, a0, 0.0) >= 0.0:
        return 0.0
    if tmax < INF and _slope(y, v, lo, hi, cap, a0, tmax) <= 0.0:
        return tmax
    count = 0
    for i in range(y.shape[0]):
        if v[i] == 0.0:
            continue
        for bound in (lo[i] - cap[i], lo[i], hi[i], hi[i] + cap[i]):
            t = (bound - y[i]) / v[i]
            if 0.0 < t < tmax:
                breaks[count] = t
                count += 1
    left, right = 0.0, tmax  # slope < 0 at left, ≥ 0 at right (unknown if inf)
    while count > 0:
        t = _median(breaks[0], breaks[count // 2], breaks[count - 1])
        falling = _slope(y, v, lo, hi, cap, a0, t) < 0.0
        if falling:
            left = t
        else:
            right = t
        kept = 0
        for i in range(count):
            b = breaks[i]
            if b > t if falling else b < t:
                breaks[kept] = b
                kept += 1
        count = kept
    sa = _slope(y, v, lo, hi, cap, a0, left)
    if right < INF:
        return left - sa * ((right - left) / (_slope(y, v, lo, hi, cap, a0, right) - sa))
    # beyond all breakpoints a row outside pushes with its limit or, without one, adds curvature
    end, size, curvature = a0, abs(a0), 0.0
    for i in range(y.shape[0]):
        if (v[i] > 0.0 and hi[i] < INF) or (v[i] < 0.0 and lo[i] > -INF):
            if cap[i] == INF:
                curvature += v[i] * v[i]
            else:
                end += abs(v[i]) * cap[i]
                size += abs(v[i]) * cap[i]
    if curvature > 0.0:
        return left - sa / curvature
    return INF if end < -kernels.half_digits(eps) * size else left


@jit
def _search(S: SoftRows, tmax: float) -> float:
    """Return the exact step along ``S.p`` from ``S.x``; ``inf`` if the objective falls forever."""
    n = S.p.shape[0]
    eps = kernels.machine_eps(S.R.W)
    kernels.gemv(S.C, S.p, n, S.v)
    if tmax == INF:  # a ray: what is zero up to rounding does not end it
        noise = kernels.half_digits(eps)
        for q in range(S.v.shape[0]):
            size = 0.0
            for i in range(n):
                size += abs(S.C[q, i] * S.p[i])
            if abs(S.v[q]) <= noise * size:
                S.v[q] = 0.0
    a0 = 0.0
    for i in range(n):
        a0 += S.f[i] * S.p[i]
    return line_search(S.y, S.v, S.lo, S.hi, S.cap, a0, tmax, S.breaks, eps)


# --------------------------------------------------------------------------- which rows to fit
@jit
def outside(S: SoftRows, y: FloatArray) -> None:
    """Choose the rows to fit at ``y = Cx`` (outside, or ``lo = hi``) and the ones to push."""
    for q in range(y.shape[0]):
        lo, hi = S.lo[q], S.hi[q]
        bound = min(max(y[q], lo), hi)
        S.on[q], S.aim[q] = 0, 0.0
        if abs(y[q] - bound) > S.cap[q]:
            S.on[q], S.aim[q] = PUSHED, S.cap[q] if y[q] > bound else -S.cap[q]
        elif S.cap[q] > 0.0 and (y[q] != bound or lo == hi):
            S.on[q], S.aim[q] = FITTED, bound


@jit
def nearest(S: SoftRows, y: FloatArray) -> None:
    """Choose to fit every row with a finite bound, the one nearest to ``y``: a cold start."""
    for q in range(y.shape[0]):
        lo, hi = S.lo[q], S.hi[q]
        bound = lo if abs(y[q] - lo) <= abs(y[q] - hi) else hi
        fits = abs(bound) < INF and S.cap[q] > 0.0
        S.on[q] = FITTED if fits else 0
        S.aim[q] = bound if fits else 0.0


@jit
def are_active(S: SoftRows) -> bool:
    """Whether the rows are what they are chosen to be."""
    for q in range(S.on.shape[0]):
        if S.on[q] != S.active[q] or S.aim[q] != S.target[q]:
            return False
    return True


@jit
def activate(S: SoftRows, rebuild: bool) -> None:
    """Make the rows what they are chosen to be.

    The fitted ones go into ``R``, by row updates if they are fewer, else anew; the forces of the
    pushed ones join the linear term, ``tilted``.
    """
    mc, n = S.C.shape
    fitted = 0
    enter = 0
    leave = 0
    for q in range(mc):
        fitted += int(S.on[q] == FITTED)
        if S.on[q] != S.active[q] or S.aim[q] != S.target[q]:
            enter += int(S.on[q] == FITTED)
            leave += int(S.active[q] == FITTED)
    ok = False
    if not rebuild and enter + leave < fitted:
        e, k = 0, enter  # (both lists fit: there are fewer changes than rows)
        for q in range(mc):
            if S.on[q] != S.active[q] or S.aim[q] != S.target[q]:
                if S.on[q] == FITTED:
                    S.pick[e] = q
                    e += 1
                if S.active[q] == FITTED:
                    S.pick[k] = q
                    k += 1
        rows.add(S.R, S.C, S.aim, S.pick[:enter], S.tree)  # first: far from singular
        ok = rows.remove(S.R, S.C, S.target, S.pick[enter : enter + leave])
        if enter + leave > 0:
            S.fresh[0] = 0
    for q in range(mc):
        S.active[q] = S.on[q]
        S.target[q] = S.aim[q]
    if not ok:
        k = 0
        for q in range(mc):
            if S.on[q] == FITTED:
                S.pick[k] = q
                k += 1
        rows.clear(S.R)
        rows.add(S.R, S.C, S.aim, S.pick[:fitted], S.tree)
        S.fresh[0] = 1
    for i in range(n):
        S.tilted[i] = S.f[i]
    for q in range(mc):
        if S.active[q] == PUSHED:
            for i in range(n):
                S.tilted[i] += S.target[q] * S.C[q, i]


@jit
def repair(S: SoftRows) -> None:
    """Build the factor of the active rows anew: updates have let it drift."""
    for q in range(S.on.shape[0]):
        S.on[q] = S.active[q]
        S.aim[q] = S.target[q]
    activate(S, TRUE)


# --------------------------------------------------------------------------- steps
@jit
def _take_new(S: SoftRows) -> None:
    """``x ← x_new``, ``y ← y_new``."""
    for i in range(S.x.shape[0]):
        S.x[i] = S.x_new[i]
    for q in range(S.y.shape[0]):
        S.y[q] = S.y_new[q]


@jit
def _advance(S: SoftRows, t: float) -> None:
    """``x ← x + t·p``, ``y ← C x``."""
    for i in range(S.x.shape[0]):
        S.x[i] += t * S.p[i]
    kernels.gemv(S.C, S.x, S.x.shape[0], S.y)


@jit
def _toward_new(S: SoftRows) -> float:
    """Move from ``x`` toward ``x_new`` to the minimizer on the segment; return the part taken."""
    for i in range(S.x.shape[0]):
        S.p[i] = S.x_new[i] - S.x[i]
    t = _search(S, 1.0)
    if t == 1.0:
        _take_new(S)
    elif t > 0.0:
        _advance(S, t)
    return t


@jit
def _solve_active(S: SoftRows) -> bool:
    """Write the minimizer for the active rows, without constraints, into ``x_new`` and ``y_new``.

    ``x̃ = U⁻¹(e − D⁻¹U⁻ᵀf̃)`` with the row factor. ``False`` if its columns are dependent.
    """
    W, scale, s = S.R.W, S.R.scale, S.R.s
    n = scale.shape[0]
    z, size = S.p, S.grad  # size: ‖C̃[:, i]‖²
    for i in range(n):
        size[i] = W[i, i]
    for q in range(n):
        for i in range(q + 1, n):
            size[i] += W[q, q] * W[q, i] * W[q, i]
    least = (FACTOR_RANK * kernels.machine_eps(W)) ** 2
    for i in range(n):
        if W[i, i] <= least * size[i]:
            return False
        z[i] = S.tilted[i] * scale[i] * s * s
    kernels.trsv_unit_t(W, n, z)
    for i in range(n):
        z[i] = W[i, n] - z[i] / W[i, i]
    kernels.trsv_unit(W, n, z)
    for i in range(n):
        S.x_new[i] = z[i] * scale[i]
    kernels.gemv(S.C, S.x_new, n, S.y_new)
    return True


@jit
def _stopped(w: Workspace, p: Params) -> bool:
    """Whether a limit is reached or the user pressed Ctrl-C; if not, count one Newton solve."""
    if w.cnt[EV_SOLVES] >= p.max_solves:
        return True
    if p.deadline < INF or p.interruptible:
        now = clock()  # also lets Python run a pending signal handler
        if w.cnt[INTERRUPT] != 0 or now > p.deadline:
            return True
    w.cnt[EV_SOLVES] += 1
    return False


@jit
def _newton(w: Workspace, S: SoftRows, p: Params, max_iter: int, warm: bool) -> None:
    """Minimize without hard constraints from ``S.x``, fitting the active rows first.

    Ends at the minimizer, unless the fit of some set of rows was singular or the solve was
    stopped. The caller checks the point.
    """
    for number in range(max_iter):
        if _stopped(w, p) or not _solve_active(S):
            return
        outside(S, S.y_new)
        if are_active(S):
            _take_new(S)
            return
        if number == 0 and not warm:  # taken whole: the first fit is not of the rows outside at x
            _take_new(S)
        elif _toward_new(S) == 0.0:
            _take_new(S)
            return
        outside(S, S.y)
        activate(S, FALSE)


# --------------------------------------------------------------------------- the solve
@jit
def _forces(S: SoftRows, y: FloatArray) -> None:
    """``r``: the derivative of the cost of each row, its distance to the range or the limit."""
    for q in range(y.shape[0]):
        S.r[q] = min(max(y[q] - min(max(y[q], S.lo[q]), S.hi[q]), -S.cap[q]), S.cap[q])


@jit
def _gradient_error(w: Workspace, S: SoftRows, scaling: Scaling, room: float) -> float:
    """Return how far the engine's gradient is from that of the soft rows at ``x_new``.

    The engine's is that of the rows fitted, read from their factor, and of the forces in its
    linear term; the true one is ``Cᵀr`` of all rows (:func:`_forces`). If the difference exceeds
    ``room``, only what exceeds the rounding error of computing the latter counts, ``ROUNDING·ε``
    times the size of its terms, as least squares is measured on its factor too.
    """
    n, mc = S.x.shape[0], S.y.shape[0]
    D, c = scaling.D, scaling.c
    _forces(S, S.y_new)
    for i in range(n):
        S.grad[i] = 0.0
    kernels.gemv_t_add(S.C, S.r, n, S.grad)
    worst = 0.0
    for i in range(n):
        engine_term = np.float64(w.g[i]) / (c * np.float64(D[i])) - S.f[i]
        S.grad[i] = abs(S.grad[i] - engine_term)
        worst = max(worst, S.grad[i])
    if worst <= room:
        return worst
    eps, eps_x = kernels.machine_eps(S.R.W), eps_of(w)  # of C and of x
    for i in range(n):
        S.p[i] = 0.0
    for q in range(mc):
        if abs(S.r[q]) == S.cap[q]:
            continue  # exact
        size = 0.0
        for i in range(n):
            size += abs(S.C[q, i] * S.x_new[i])
        size = eps_x * size + eps * abs(S.y_new[q] - S.r[q])
        for i in range(n):
            S.p[i] += abs(S.C[q, i]) * size
    worst = 0.0
    for i in range(n):
        worst = max(worst, S.grad[i] - ROUNDING * S.p[i])
    return worst


@jit
def _objective(S: SoftRows) -> float:
    """Return the cost of the rows and ``fᵀx`` at ``x_new``."""
    _forces(S, S.y_new)
    out = 0.0
    for q in range(S.r.shape[0]):
        out += 0.5 * S.r[q] * S.r[q]
        if abs(S.r[q]) == S.cap[q]:  # beyond the limit the cost goes on linearly
            y = S.y_new[q]
            out += S.cap[q] * (abs(y - min(max(y, S.lo[q]), S.hi[q])) - S.cap[q])
    for i in range(S.x.shape[0]):
        out += S.f[i] * S.x_new[i]
    return out


@jit
def _start(w: Workspace, S: SoftRows, scaling: Scaling, warm: bool) -> bool:
    """Take ``w.x`` and ``w.f`` over and activate the first rows; return if constraints are hard.

    ``warm``: ``w.x`` is a solution or a given start, and the rows outside at it are fitted.
    """
    D, c = scaling.D, scaling.c
    n = S.x.shape[0]
    hard: bool = w.lbA.shape[0] > 0
    for i in range(n):
        lo, hi, d = np.float64(w.lb[i]), np.float64(w.ub[i]), np.float64(D[i])
        S.f[i] = np.float64(w.f[i]) / (c * d)  # exact: powers of two
        x = np.float64(w.x[i])
        S.x[i] = min(max(x if abs(x) < INF else 0.0, lo), hi) * d  # as start.box_start
        if lo > -INF or hi < INF:
            hard = True
    kernels.gemv(S.C, S.x, n, S.y)
    if warm:
        outside(S, S.y)
    else:
        nearest(S, S.y)
    activate(S, FALSE)
    return hard


@jit
def _set_linear_term(w: Workspace, f: FloatArray, scaling: Scaling) -> None:
    """Make ``f``, in the units of the problem, the linear term of the engine."""
    for i in range(f.shape[0]):
        w.f[i] = f[i] * scaling.c * scaling.D[i]


@jit
def _set_point(w: Workspace, S: SoftRows, scaling: Scaling) -> None:
    """Make ``S.x`` the point of the engine."""
    for i in range(S.x.shape[0]):
        w.x[i] = S.x[i] / scaling.D[i]


@jit
def _end_at_base(
    H: metric.Factor, w: Workspace, S: SoftRows, p: Params, scaling: Scaling, out: Output, code: int
) -> Report:  # fmt: skip
    """Make ``S.x``, a feasible point, the result of a solve that was stopped, and measure it there.

    The rows outside at ``S.x`` are fitted, so the residuals are those of the soft problem.
    """
    for i in range(S.x.shape[0]):
        S.x_new[i] = S.x[i]
    for q in range(S.y.shape[0]):
        S.y_new[q] = S.y[q]
    outside(S, S.y)
    activate(S, FALSE)
    _set_linear_term(w, S.tilted, scaling)
    metric.load_triangle(H, S.R.W)
    face.invalidate(w)
    _set_point(w, S, scaling)
    for i in range(w.fk.shape[0]):
        w.fk[i] = w.f[i]
    driver.settle(H, w, 0.0, p, FALSE)
    engine.finalize(H, w, 0.0, FALSE)
    has_cert = measure.write_outputs(w, scaling, FALSE, out)
    w.cnt[STOPPED_INFEASIBLE] = 0
    return Report(code, measure.residuals(H, w, scaling), has_cert, refinement.no_counts())


@jit_entry
def minimize(
    H: metric.Factor, H0: FloatArray, w: Workspace, S: SoftRows, policy: prox.Policy, p: Params,
    scaling: Scaling, out: Output, wanted: Tolerances, warm: bool,
) -> tuple[Report, prox.Weights]:  # fmt: skip
    """Solve with the soft rows ``S`` from ``w.x`` (the arguments of ``minimize_refined``).

    ``H`` is a triangular metric of the solver's own: every step loads the rows fitted into it
    and solves the least-squares problem under the hard constraints from the last point. The
    result is accepted if the gradient of the soft rows, computed from ``C``, is the one the
    engine worked with: then the rows fitted are the rows outside, the factor has not drifted, and
    the multipliers are those of the soft problem. ``warm``: ``w.x`` is a solution or a given
    start. If it is feasible, every step goes on only as far as the objective falls, and a solve
    that is stopped returns the best point it has. The measures of the report are those of the soft
    problem, the counters add up all steps.
    Also returns the proximal weights for the fit that ``H`` holds at the end.
    """
    n = n_vars(w) - 1
    hard = _start(w, S, scaling, warm)
    if not hard:
        _newton(w, S, p, policy.proximal_limit, warm)
    _set_point(w, S, scaling)
    # x is feasible: the base of the next line search, so the objective never rises
    based = not hard or (warm and rules.feasible(w, p.tol_primal))
    counts = refinement.no_counts()
    unit = 1.0
    code = engine.MAX_ITER
    report = Report(code, refinement.no_measures(), False, counts)
    weights = prox.Weights(0.0, 0.0, 0.0)
    dual = INF
    for _ in range(policy.proximal_limit):
        _set_linear_term(w, S.tilted, scaling)
        metric.load_triangle(H, S.R.W)
        face.invalidate(w)
        weights, unit, _ = prox.choose_weights(H, policy, unit, FALSE, w.perm, w.W)
        limit = policy.proximal_limit if weights.first > 0.0 else policy.limit
        report = refinement.minimize_refined(H, H0, w, weights, p, limit, scaling, out, wanted)
        counts = refinement.add_counts(counts, report.counts)
        code = report.code
        dual = report.measures.dual
        for i in range(n):
            S.x_new[i] = out.x[i]
        kernels.gemv(S.C, S.x_new, n, S.y_new)
        if code == engine.UNBOUNDED:  # with the rows fitted now: go there, then along the ray
            moved = 1.0
            if based:
                moved = _toward_new(S)
            else:
                _take_new(S)
            for i in range(n):
                S.p[i] = out.cert[i]
            t = _search(S, INF)
            if t == INF:
                break
            _advance(S, t)
            outside(S, S.y)
            if moved == 0.0 and t == 0.0 and are_active(S):  # nothing changes: no ray
                if S.fresh[0] != 0:
                    code = engine.NUMERICAL_ERROR
                    break
                repair(S)  # updates may have let the factor drift
                code = engine.MAX_ITER
                continue
        elif code in (engine.OPTIMAL, engine.SUBOPTIMAL):
            enough = wanted.dual + wanted.rel * report.measures.dual_scale
            dual += _gradient_error(w, S, scaling, enough - dual)
            if dual <= enough:
                break
            outside(S, S.y_new)
            settled = are_active(S)
            if not settled and not based:
                _take_new(S)
            elif settled or _toward_new(S) == 0.0:  # nothing changes but the drift of the factor
                if S.fresh[0] != 0:
                    code = engine.SUBOPTIMAL
                    break
                repair(S)
                code = engine.MAX_ITER
                continue
        elif code == engine.MAX_ITER and w.cnt[EV_SOLVES] < p.max_solves:
            # the engine came to no end with these rows, often few: go on from where it got to
            if report.measures.violation > p.tol_primal:
                break
            if based:
                _toward_new(S)
            else:
                _take_new(S)
            outside(S, S.y)
            if are_active(S):
                break
        else:
            break
        based = True
        code = engine.MAX_ITER  # if no step is left
        _set_point(w, S, scaling)  # feasible: on the segment between feasible points
        outside(S, S.y)
        activate(S, FALSE)
    stopped = code in (engine.MAX_ITER, engine.TIME_LIMIT, engine.INTERRUPTED)
    if based and (stopped or code == engine.NUMERICAL_ERROR):
        # x_new solves the fit of some rows: go toward it only as far as the objective falls
        if report.measures.violation <= p.tol_primal:
            _toward_new(S)
        report = _end_at_base(H, w, S, p, scaling, out, code)
        dual = report.measures.dual
    _set_linear_term(w, S.f, scaling)
    q = report.measures
    measures = Measures(
        q.primal, q.violation, dual, q.gap, q.dual_scale, q.gap_scale, _objective(S)
    )
    return Report(code, measures, report.has_cert and code == report.code, counts), weights
