"""Reference of the projected path search for QP with affine rows (numpy, no jit).

This is the oracle for the unified path (ROADMAP D4, M8 item 8) and, later, for its numba and C++
versions. It implements the search of the thesis (Alg. 3/4) along the Euclidean-projected path
``P(x + αd)`` for a face with free variables ``F`` and active rows ``T``:

* The path starts with the Newton direction ``d0`` of the face (``Ā d0 = 0``). The first segment
  has length 1; later segments end at the interior minimizer ``-slope/curvature``.
* Every time the path meets a constraint, the direction is projected onto its null space and the
  constraint stays active: a **variable** that reaches a bound is frozen (``d_j := 0``); an
  **inactive row** that reaches a bound joins ``T`` and the direction keeps ``a_r·d = 0``
  (or, with ``rows_end_path``, ends the path, as in the one-event-per-iteration route).
* The search stops at the first local minimizer: an interior minimizer, a non-negative slope
  after an event, or a vanished direction.

With ``S`` the variables still moving, ``Ā = A[T, S]`` and ``d_S`` the Newton direction ``d0``
restricted to ``S``, the direction after any number of events is the Euclidean projection of
``d0`` onto ``null([Ā; E_frozen])``. In range-space form: the smallest correction in the row
space of ``Ā`` that restores ``Ā d = 0``, found from the normal equations::

    d = d_S + Āᵀ μ,      (Ā Āᵀ) μ = -Ā d_S.

Two interchangeable backends compute it (the control flow is shared, :func:`_run`):

``dense``
    Recomputes the projection, the gradient and ``H̃ d`` at every segment (the oracle).
``updated``
    Keeps ``G = ĀĀᵀ``, ``N = H̃_SS Āᵀ``, ``Z = A[:, S]Āᵀ``, ``u = H̃_SS d_S`` and the gradient on
    ``S``, and changes them by one rank-one formula when a variable leaves ``S`` or a row joins
    ``T``. A production version would hold the UDU factor of ``G`` instead of the matrix; the
    reference keeps matrices so that each maintained quantity can be checked against a
    recomputation (``verify=True``).

:func:`solve` wraps the path in the outer loop (Newton direction, path, proportioning release) and
logs every step, so that a cost model can be applied to the event sequence
(``benchmarks/path_rows_study.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]
type Backend = Literal["dense", "updated"]

INF = float("inf")

__all__ = [
    "PathData",
    "PathResult",
    "Segment",
    "SolveResult",
    "Step",
    "dense_path",
    "newton_direction",
    "solve",
    "updated_path",
]


@dataclass(frozen=True)
class PathData:
    """One path search.

    Attributes
    ----------
    Ht
        Metric ``H + ρI`` of the face (n×n).
    g0, x0
        Gradient and point at the start of the path.
    lb, ub, A, la, ua
        Bounds of the variables and the rows ``la ≤ A x ≤ ua`` (m rows).
    free, rows
        Indices of the free variables ``F`` and of the active rows ``T`` of the face.
    d0
        Newton direction of the face: supported on ``free`` with ``A[rows] d0 = 0``.
    """

    Ht: FloatArray
    g0: FloatArray
    x0: FloatArray
    lb: FloatArray
    ub: FloatArray
    A: FloatArray
    la: FloatArray
    ua: FloatArray
    free: IntArray
    rows: IntArray
    d0: FloatArray


@dataclass
class Segment:
    """One linear piece of the path."""

    start: float  # cumulative step at the start of the piece
    step: float  # length of the piece
    slope: float  # directional derivative at its start
    curv: float  # curvature along it
    moving: int  # variables still moving
    event: tuple[str, int] | None  # ("var", j), ("row", r) or None for the interior minimizer


@dataclass
class PathResult:
    """Outcome of a path search."""

    x: FloatArray
    segments: list[Segment]
    fixed: list[tuple[int, int]]  # (variable, code -1 lower / +1 upper)
    hit_rows: list[tuple[int, int]]  # (row, code -1 lower / +1 upper)
    decrease: float
    stop: str  # "minimizer", "slope", "zero", "row" or "exhausted"
    state_error: float = 0.0  # updated backend, verify: largest deviation of the maintained state


@dataclass
class _Direction:
    slope: float
    curv: float
    norm2: float
    var_rate: FloatArray  # over the moving variables S
    row_rate: FloatArray  # over all m rows


class _Base:
    """State shared by the backends: the point, the row activities and the sets S and T."""

    def __init__(self, data: PathData) -> None:
        self.data = data
        self.S: IntArray = data.free.copy()
        self.T: IntArray = data.rows.copy()
        self.x: FloatArray = data.x0.copy()
        self.y: FloatArray = data.A @ data.x0
        self.dS: FloatArray = data.d0[self.S].copy()
        self.state_error = 0.0

    def advance(self, step: float, dr: _Direction) -> None:
        self.x[self.S] += step * dr.var_rate
        self.y += step * dr.row_rate

    def fix(self, pos: int, bound: float) -> None:
        raise NotImplementedError

    def hit(self, row: int) -> None:
        raise NotImplementedError

    def direction(self) -> _Direction:
        raise NotImplementedError


class _Dense(_Base):
    """Recomputes the projected direction, gradient and curvature from the data."""

    def direction(self) -> _Direction:
        d, S, T = self.data, self.S, self.T
        C = d.A[np.ix_(T, S)]
        dv = self.dS.copy()
        if len(T):
            dv -= C.T @ np.linalg.lstsq(C @ C.T, C @ self.dS, rcond=None)[0]
        g = d.g0 + d.Ht @ (self.x - d.x0)
        hd = d.Ht[np.ix_(S, S)] @ dv
        return _Direction(float(g[S] @ dv), float(dv @ hd), float(dv @ dv), dv, d.A[:, S] @ dv)

    def fix(self, pos: int, bound: float) -> None:
        self.x[self.S[pos]] = bound
        self.S = np.delete(self.S, pos)
        self.dS = np.delete(self.dS, pos)

    def hit(self, row: int) -> None:
        self.T = np.append(self.T, row)


class _Updated(_Base):
    """Maintains the data of the projection by rank-one updates.

    State (``S`` moving variables, ``T`` active rows, ``Ā = A[T, S]``)::

        AS = Ā          G = Ā Āᵀ           p = Ā d_S
        u = H̃_SS d_S   N = H̃_SS Āᵀ        gS = g_cur[S]
        ρ = A[:, S] d_S (m)                Z = A[:, S] Āᵀ (m×K)

    With ``μ = -G⁻¹p`` the direction is ``d = d_S + Āᵀμ``, ``H̃_SS d = u + Nμ`` (so the slope is
    ``gS·d`` and the curvature ``d·H̃_SS d``) and the rates of the rows are ``ρ + Zμ``.
    """

    def __init__(self, data: PathData, *, verify: bool = False) -> None:
        super().__init__(data)
        self.verify = verify
        S, T = self.S, self.T
        hss = data.Ht[np.ix_(S, S)]
        self.AS: FloatArray = data.A[np.ix_(T, S)]
        self.gS: FloatArray = data.g0[S].copy()
        self.u: FloatArray = hss @ self.dS
        self.G: FloatArray = self.AS @ self.AS.T
        self.p: FloatArray = self.AS @ self.dS
        self.N: FloatArray = hss @ self.AS.T
        self.rho: FloatArray = data.A[:, S] @ self.dS
        self.Z: FloatArray = data.A[:, S] @ self.AS.T
        self._mu: FloatArray = np.zeros(len(T))
        self._hd: FloatArray = np.zeros(len(S))

    def direction(self) -> _Direction:
        mu = np.linalg.lstsq(self.G, -self.p, rcond=None)[0] if len(self.T) else np.zeros(0)
        dv = self.dS + self.AS.T @ mu
        hd = self.u + self.N @ mu
        self._mu, self._hd = mu, hd
        if self.verify:
            self._check(dv, hd)
        return _Direction(
            float(self.gS @ dv), float(dv @ hd), float(dv @ dv), dv, self.rho + self.Z @ mu
        )

    def advance(self, step: float, dr: _Direction) -> None:
        super().advance(step, dr)
        self.gS += step * self._hd

    def fix(self, pos: int, bound: float) -> None:
        """Variable ``S[pos]`` reaches ``bound`` and leaves S (``d_j := 0``)."""
        data, S = self.data, self.S
        j = int(S[pos])
        self.x[j] = bound
        dj = float(self.dS[pos])
        hcol = data.Ht[S, j]
        aj = self.AS[:, pos].copy()
        arow = data.A[:, j]
        self.p -= aj * dj
        self.G -= np.outer(aj, aj)
        self.u = np.delete(self.u - dj * hcol, pos)
        self.N = np.delete(self.N - np.outer(hcol, aj), pos, axis=0)
        self.rho -= arow * dj
        self.Z -= np.outer(arow, aj)
        self.gS = np.delete(self.gS, pos)
        self.dS = np.delete(self.dS, pos)
        self.AS = np.delete(self.AS, pos, axis=1)
        self.S = np.delete(S, pos)

    def hit(self, row: int) -> None:
        """Inactive row ``row`` reaches a bound and joins T."""
        data, S = self.data, self.S
        a = data.A[row, S].copy()
        grow = self.Z[row, :].copy()  # Ā āᵣᵀ
        ncol = data.Ht[np.ix_(S, S)] @ a  # H̃_SS āᵣᵀ
        zcol = data.A[:, S] @ a
        self.G = np.block([[self.G, grow[:, None]], [grow[None, :], np.array([[a @ a]])]])
        self.p = np.append(self.p, self.rho[row])
        self.N = np.hstack([self.N, ncol[:, None]])
        self.Z = np.hstack([self.Z, zcol[:, None]])
        self.AS = np.vstack([self.AS, a[None, :]])
        self.T = np.append(self.T, row)

    def _check(self, dv: FloatArray, hd: FloatArray) -> None:
        """Compare the maintained state with a recomputation from the data."""
        d, S, T = self.data, self.S, self.T
        AS = d.A[np.ix_(T, S)]
        dS = d.d0[S]
        hss = d.Ht[np.ix_(S, S)]
        g = d.g0 + d.Ht @ (self.x - d.x0)
        ref = {
            "G": AS @ AS.T,
            "p": AS @ dS,
            "N": hss @ AS.T,
            "u": hss @ dS,
            "gS": g[S],
            "rho": d.A[:, S] @ dS,
            "Z": d.A[:, S] @ AS.T,
        }
        err = max(_rel(getattr(self, name), value) for name, value in ref.items())
        self.state_error = max(self.state_error, err, _rel(hd, hss @ dv))


def _rel(got: FloatArray, ref: FloatArray) -> float:
    if got.size == 0:
        return 0.0
    return float(np.abs(got - ref).max() / (1.0 + np.abs(ref).max()))


def _breakpoints(b: _Base, dr: _Direction, rate_tol: float) -> tuple[float, tuple[str, int] | None]:
    """Smallest step to the next variable bound or inactive row bound, with its event."""
    data = b.data
    xs = b.x[b.S]
    best, event = INF, None
    for pos, (xi, di) in enumerate(zip(xs, dr.var_rate, strict=True)):
        j = int(b.S[pos])
        if di < -rate_tol:
            t = (data.lb[j] - xi) / di
        elif di > rate_tol:
            t = (data.ub[j] - xi) / di
        else:
            continue
        t = max(t, 0.0)
        if t < best:
            best, event = t, ("var", pos)
    inactive = np.ones(len(data.la), dtype=bool)
    inactive[b.T] = False
    for r in np.flatnonzero(inactive):
        ar = dr.row_rate[r]
        if ar < -rate_tol:
            t = (data.la[r] - b.y[r]) / ar
        elif ar > rate_tol:
            t = (data.ua[r] - b.y[r]) / ar
        else:
            continue
        t = max(t, 0.0)
        if t < best:
            best, event = t, ("row", int(r))
    return best, event


def _run(b: _Base, *, rows_end_path: bool) -> PathResult:
    """Run the path search; the backend only supplies the algebra."""
    data = b.data
    rate_tol = 1e-13 * (1.0 + float(np.abs(data.d0).max(initial=0.0)))
    # A projected direction shorter than 1e-6·|d0| is treated as vanished. Below that the
    # updated norm (a difference of O(|d0|²) terms) cannot be told from rounding, and a tiny
    # direction still has a finite minimizer along it, so both backends must stop at the same
    # place. Stopping early costs only another outer iteration.
    zero_tol = 1e-12 * float(data.d0 @ data.d0)
    segments: list[Segment] = []
    fixed: list[tuple[int, int]] = []
    hit_rows: list[tuple[int, int]] = []
    start = decrease = 0.0
    first = True
    stop = "exhausted"
    while len(b.S):
        dr = b.direction()
        if dr.norm2 <= zero_tol:
            stop = "zero"
            break
        if dr.slope >= 0.0:
            stop = "slope"
            break
        a_star = 1.0 if first else (-dr.slope / dr.curv if dr.curv > 0.0 else INF)
        first = False
        t, event = _breakpoints(b, dr, rate_tol)
        if event is None or a_star <= t:
            if not np.isfinite(a_star):
                raise ValueError("unbounded path: no breakpoint and no curvature")
            segments.append(Segment(start, a_star, dr.slope, dr.curv, len(b.S), None))
            decrease -= a_star * dr.slope + 0.5 * a_star * a_star * dr.curv
            b.advance(a_star, dr)
            stop = "minimizer"
            break
        segments.append(Segment(start, t, dr.slope, dr.curv, len(b.S), _label(b, event)))
        decrease -= t * dr.slope + 0.5 * t * t * dr.curv
        start += t
        b.advance(t, dr)
        kind, idx = event
        if kind == "var":
            j = int(b.S[idx])
            up = dr.var_rate[idx] > 0
            fixed.append((j, 1 if up else -1))
            b.fix(idx, float(data.ub[j] if up else data.lb[j]))
        else:
            hit_rows.append((idx, 1 if dr.row_rate[idx] > 0 else -1))
            b.hit(idx)
            if rows_end_path:
                stop = "row"
                break
    return PathResult(b.x.copy(), segments, fixed, hit_rows, decrease, stop, b.state_error)


def _label(b: _Base, event: tuple[str, int]) -> tuple[str, int]:
    kind, idx = event
    return (kind, int(b.S[idx])) if kind == "var" else event


def dense_path(data: PathData, *, rows_end_path: bool = False) -> PathResult:
    """Projected path search by direct recomputation (the oracle)."""
    return _run(_Dense(data), rows_end_path=rows_end_path)


def updated_path(
    data: PathData, *, verify: bool = False, rows_end_path: bool = False
) -> PathResult:
    """Projected path search with rank-one updates of the projection data.

    With ``verify=True`` the maintained state is recomputed from the data at every segment and
    :attr:`PathResult.state_error` holds the largest relative deviation.
    """
    return _run(_Updated(data, verify=verify), rows_end_path=rows_end_path)


def newton_direction(
    Ht: FloatArray, g: FloatArray, A: FloatArray, free: IntArray, rows: IntArray
) -> FloatArray:
    """Newton direction of the face: min ½dᵀH̃d + gᵀd on ``free`` with ``A[rows] d = 0``."""
    d = np.zeros(len(g))
    n_f, k = len(free), len(rows)
    if n_f == 0:
        return d
    Af = A[np.ix_(rows, free)]
    kkt = np.block([[Ht[np.ix_(free, free)], Af.T], [Af, np.zeros((k, k))]])
    sol = np.linalg.lstsq(kkt, np.concatenate([-g[free], np.zeros(k)]), rcond=None)[0]
    d[free] = sol[:n_f]
    return d


@dataclass(frozen=True)
class Step:
    """One outer iteration: a path search or a block release."""

    kind: str  # "path" or "release"
    n_f: int  # free variables at the start of the step
    k: int  # active rows at the start of the step
    segments: int = 0
    var_events: int = 0
    row_events: int = 0
    released_vars: int = 0
    released_rows: int = 0
    moving: int = 0  # sum over the segments of the variables still moving
    event_moving: int = 0  # the same, over the segments that ended with a variable event


@dataclass
class SolveResult:
    """Outcome of :func:`solve`."""

    x: FloatArray
    steps: list[Step]

    @property
    def outer(self) -> int:
        """Outer iterations (a path search or a release)."""
        return len(self.steps)

    @property
    def var_events(self) -> int:
        """Variables frozen on paths."""
        return sum(s.var_events for s in self.steps)

    @property
    def row_events(self) -> int:
        """Rows that joined the active set on paths."""
        return sum(s.row_events for s in self.steps)


def solve(
    H: FloatArray,
    f: FloatArray,
    A: FloatArray,
    lb: FloatArray,
    ub: FloatArray,
    la: FloatArray,
    ua: FloatArray,
    *,
    backend: Backend = "updated",
    rows_end_path: bool = False,
    rho: float = 0.0,
    tol: float = 1e-9,
    max_outer: int = 500,
    observer: Callable[[PathData], None] | None = None,
) -> SolveResult:
    """Solve a QP from ``x = 0`` (which must be feasible) with the projected path.

    Outer iteration = Newton direction on the face plus a path search, or, at a face minimizer, a
    block release of every wrong-signed multiplier (proportioning). ``observer`` receives the data
    of every path search (for tests); the steps are logged in :attr:`SolveResult.steps`.
    """
    n, m = len(f), len(la)
    Ht = H + rho * np.eye(n)
    x = np.zeros(n)
    vcode = np.zeros(n, dtype=np.int64)
    rcode = np.zeros(m, dtype=np.int64)
    steps: list[Step] = []
    for _ in range(max_outer):
        g = H @ x + f
        F = np.flatnonzero(vcode == 0).astype(np.int64)
        R = np.flatnonzero(rcode != 0).astype(np.int64)
        n_f, k = len(F), len(R)
        d = newton_direction(Ht, g, A, F, R)
        if n_f == 0 or np.abs(d).max() <= tol * (1.0 + np.abs(x).max()):
            scale = tol * (1.0 + np.abs(g).max())
            sgn = np.where(rcode[R] == -1, 1.0, -1.0)
            kap = np.zeros(k)
            if k and n_f:
                kap = np.linalg.lstsq(A[np.ix_(R, F)].T * sgn, g[F], rcond=None)[0]
            gs = g - (A[R].T * sgn) @ kap if k else g.copy()
            mu_v = np.where(vcode == -1, gs, np.where(vcode == 1, -gs, 0.0))
            bad_v = (vcode != 0) & (mu_v < -scale)
            bad_r = R[kap < -scale] if k else np.zeros(0, dtype=np.int64)
            if not bad_v.any() and len(bad_r) == 0:
                return SolveResult(x, steps)
            steps.append(
                Step("release", n_f, k, released_vars=int(bad_v.sum()), released_rows=len(bad_r))
            )
            vcode[bad_v] = 0
            rcode[bad_r] = 0
            continue
        data = PathData(Ht, g, x, lb, ub, A, la, ua, F, R, d)
        if observer is not None:
            observer(data)
        if backend == "dense":
            res = dense_path(data, rows_end_path=rows_end_path)
        else:
            res = updated_path(data, rows_end_path=rows_end_path)
        x = res.x
        for j, code in res.fixed:
            vcode[j] = code
        for r, code in res.hit_rows:
            rcode[r] = code
        moving = sum(seg.moving for seg in res.segments)
        event_moving = sum(
            seg.moving for seg in res.segments if seg.event and seg.event[0] == "var"
        )
        steps.append(
            Step(
                "path",
                n_f,
                k,
                len(res.segments),
                len(res.fixed),
                len(res.hit_rows),
                moving=moving,
                event_moving=event_moving,
            )
        )
    raise RuntimeError("projected path did not converge")
