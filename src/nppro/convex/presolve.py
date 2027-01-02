"""Presolve as a separate, explicit step (ROADMAP D11, M6).

:func:`presolve` analyses the structure of ``A`` once and returns a
:class:`PresolvedProblem`, which :class:`~nppro.Solver` accepts in place of a
:class:`~nppro.Problem`. The solver itself never presolves. At solve time only an
``O(n + m)`` allocation-free data map runs (new bounds in, multipliers and
certificates out, :mod:`nppro.core.presolve_map`), so the cost of the analysis stays out
of the solve call and can even be paid offline (:meth:`PresolvedProblem.save`).

Variables are never removed, so ``x`` keeps its size and meaning. Only rows of ``A``
disappear or merge:

* an *empty* row (no non-zero) is checked against ``lbA ≤ 0 ≤ ubA`` and dropped;
* a *singleton* row ``a·x_k`` is merged into the box bounds of ``x_k``;
* *parallel* rows (multiples of one another) share one row of the reduced ``A``
  whose bounds are the intersection of the scaled bounds of its members;
* every remaining row is *normalized* to unit length.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from nppro.convex.problem import Matrix, Problem, qp_linear_term, to_dense
from nppro.convex.result import Status
from nppro.convex.sparse import CsrMatrix
from nppro.core import presolve_map, settings
from nppro.core.arrays import DType, FloatArray

if TYPE_CHECKING:
    from os import PathLike

__all__ = ["PresolveOptions", "PresolveStats", "PresolvedProblem", "presolve"]

_FORMAT = 2  # 2: with wC; a file of format 1 is read too
_PROBE_SEED = 0x9E3779B9


@dataclass(frozen=True, slots=True, kw_only=True)
class PresolveOptions:
    """Switches of the reductions done by :func:`presolve`.

    Parameters
    ----------
    empty_rows : bool
        Drop rows without non-zero entries (checked against ``lbA ≤ 0 ≤ ubA`` per solve).
    singleton_rows : bool
        Turn rows with one non-zero entry into bounds on the variable.
    normalize_rows : bool
        Scale every kept row of ``A`` to unit Euclidean length.
    parallel_rows : bool
        Merge rows that are multiples of each other into one row with the intersection
        of their bounds. Crossing bounds are reported as ``INFEASIBLE`` with a Farkas
        certificate over two rows; equal bounds make an equality.
    parallel_tol : float or None
        Largest entrywise difference of two unit row directions that still counts as
        parallel. ``None`` chooses ``64·eps`` of the problem's dtype.

    Raises
    ------
    ValueError
        If ``parallel_tol`` is not positive.

    Examples
    --------
    >>> PresolveOptions(parallel_rows=False).parallel_rows
    False
    """

    empty_rows: bool = True
    singleton_rows: bool = True
    normalize_rows: bool = True
    parallel_rows: bool = True
    parallel_tol: float | None = None

    def __post_init__(self) -> None:
        if self.parallel_tol is not None and not self.parallel_tol > 0.0:
            raise ValueError(f"parallel_tol must be positive, got {self.parallel_tol!r}")

    def _direction_tolerance(self, dtype: DType) -> float:
        """Return the effective ``parallel_tol`` for ``dtype``."""
        if self.parallel_tol is not None:
            return self.parallel_tol
        return 4.0 * settings.ROUNDING * float(np.finfo(dtype).eps)


@dataclass(frozen=True, slots=True)
class PresolveStats:
    """What :func:`presolve` did.

    Attributes
    ----------
    rows : int
        Rows of the original ``A``.
    empty : int
        Rows without non-zero entries.
    singleton : int
        Rows turned into variable bounds.
    merged : int
        Rows merged into a parallel row (all but one row of each group).
    reduced_rows : int
        Rows of the reduced ``A``.
    """

    rows: int
    empty: int
    singleton: int
    merged: int
    reduced_rows: int


class PresolvedProblem:
    """A problem whose rows of ``A`` were reduced once, ready for :class:`~nppro.Solver`.

    Created by :func:`presolve` or :meth:`load`; immutable. It keeps the *original* bounds
    (the solver starts from them and :meth:`Solver.update <nppro.Solver.update>` takes
    original-size data), the reduced matrix and the :class:`~nppro.core.presolve_map.PresolveMap`
    that relates the two. Solutions, multipliers and certificates always refer to the
    original problem.

    Examples
    --------
    >>> import numpy as np
    >>> from nppro import Problem, presolve
    >>> A = [[1.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    >>> p = Problem(np.eye(2), [-1.0, -1.0], A=A, ubA=[0.5, 1.0, 4.0])
    >>> pre = presolve(p)
    >>> pre.m, pre.m_reduced
    (3, 1)
    """

    __slots__ = (
        "A_reduced", "C", "H", "_reduced", "d", "dtype", "f", "lb", "lbA", "lbC", "map", "stats",
        "ub", "ubA", "ubC", "wC",
    )  # fmt: skip

    H: Matrix | None
    C: Matrix | None
    d: FloatArray | None
    lbC: FloatArray | None
    ubC: FloatArray | None
    wC: FloatArray | None
    f: FloatArray
    lb: FloatArray
    ub: FloatArray
    lbA: FloatArray
    ubA: FloatArray
    A_reduced: Matrix
    map: presolve_map.PresolveMap
    stats: PresolveStats
    dtype: DType

    def __init__(
        self,
        H: Matrix | None,
        f: FloatArray,
        lb: FloatArray,
        ub: FloatArray,
        lbA: FloatArray,
        ubA: FloatArray,
        A_reduced: Matrix,
        pmap: presolve_map.PresolveMap,
        stats: PresolveStats,
        *,
        C: Matrix | None = None,
        d: FloatArray | None = None,
        lbC: FloatArray | None = None,
        ubC: FloatArray | None = None,
        wC: FloatArray | None = None,
    ) -> None:
        self.dtype = f.dtype.type
        self.H, self.f, self.lb, self.ub = H, f, lb, ub
        self.C, self.d, self.lbC, self.ubC, self.wC = C, d, lbC, ubC, wC
        self.lbA, self.ubA, self.A_reduced = lbA, ubA, A_reduced
        self.map, self.stats = pmap, stats
        self._reduced: Problem | None = None
        for a in (H, C, d, lbC, ubC, wC, f, lb, ub, lbA, ubA, A_reduced, *pmap):
            if isinstance(a, np.ndarray):  # a CsrMatrix is read-only already
                a.flags.writeable = False

    # ------------------------------------------------------------------ properties
    @property
    def n(self) -> int:
        """Number of variables (unchanged by presolve)."""
        return int(self.f.size)

    @property
    def m(self) -> int:
        """Rows of the original ``A``."""
        return int(self.lbA.size)

    @property
    def m_reduced(self) -> int:
        """Rows of the reduced ``A``."""
        return int(self.A_reduced.shape[0])

    @property
    def is_lp(self) -> bool:
        """``True`` if the problem has no quadratic term."""
        return self.H is None

    @property
    def qp_f(self) -> FloatArray:
        """The linear term of the problem as a QP (:attr:`Problem.qp_f`)."""
        return qp_linear_term(self.f, self.C, self.d)

    @property
    def nbytes(self) -> int:
        """Bytes held by the arrays of this object."""
        arrays: list[np.ndarray[Any, Any] | None] = [
            self.d,
            self.lbC,
            self.ubC,
            self.wC,
            self.f,
            self.lb,
            self.ub,
            self.lbA,
            self.ubA,
            *self.map,
        ]
        for M in (self.H, self.C, self.A_reduced):
            if M is not None:
                arrays += [M.indptr, M.indices, M.data] if isinstance(M, CsrMatrix) else [M]
        return sum(int(a.nbytes) for a in arrays if a is not None)

    @property
    def status(self) -> Status | None:
        """``Status.INFEASIBLE`` if the stored bounds conflict (the reductions alone prove it).

        ``None`` otherwise: the problem may still turn out infeasible in the solver.
        """
        return None if self._data_map()[0] == presolve_map.OK else Status.INFEASIBLE

    @property
    def reduced(self) -> Problem:
        """The reduced problem (same ``H``, ``f``, reduced rows, merged bounds).

        Raises
        ------
        ValueError
            If :attr:`status` is ``INFEASIBLE``: there is no reduced problem.
        """
        if self._reduced is None:
            outcome, _, lb, ub, lbA, ubA = self._data_map()
            if outcome != presolve_map.OK:
                raise ValueError("the presolved problem is infeasible; it has no reduced problem")
            self._reduced = Problem(
                self.H if self.C is None else None, self.f, self.A_reduced, lb, ub, lbA, ubA,
                C=self.C, d=self.d, lbC=self.lbC, ubC=self.ubC, wC=self.wC, dtype=self.dtype,
            )  # fmt: skip
        return self._reduced

    def __repr__(self) -> str:
        kind = "LP" if self.is_lp else "QP"
        s = self.stats
        return (
            f"PresolvedProblem({kind}, n={self.n}, m={s.rows} -> {s.reduced_rows}, "
            f"empty={s.empty}, singleton={s.singleton}, merged={s.merged}, "
            f"dtype={self.dtype.__name__})"
        )

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | PathLike[str]) -> None:
        """Write the presolved problem to an ``.npz`` file (read back by :meth:`load`)."""
        arrays: dict[str, Any] = {
            "format": np.array(_FORMAT),
            "f": self.f, "lb": self.lb, "ub": self.ub, "lbA": self.lbA, "ubA": self.ubA,
            "kind": self.map.kind, "target": self.map.target, "scale": self.map.scale,
            "stats": np.array(
                [self.stats.rows, self.stats.empty, self.stats.singleton, self.stats.merged]
            ),
        }  # fmt: skip
        for name, M in (("H", self.H), ("C", self.C), ("A_reduced", self.A_reduced)):
            _pack(arrays, name, M)
        fit = {"d": self.d, "lbC": self.lbC, "ubC": self.ubC, "wC": self.wC}
        arrays |= {name: v for name, v in fit.items() if v is not None}
        with Path(path).open("wb") as fh:
            np.savez_compressed(fh, **arrays)

    @classmethod
    def load(cls, path: str | PathLike[str]) -> PresolvedProblem:
        """Read a problem written by :meth:`save`.

        Raises
        ------
        ValueError
            If the file was not written by :meth:`save` or by another format version.
        """
        with np.load(Path(path), allow_pickle=False) as data:
            if "format" not in data or not 1 <= int(data["format"]) <= _FORMAT:
                raise ValueError(f"{path!s} is not a presolved problem of format {_FORMAT}")
            arrays = {k: np.array(data[k]) for k in data.files}
        rows, empty, singleton, merged = (int(v) for v in arrays["stats"])
        n = arrays["f"].size
        A_reduced = _unpack(arrays, "A_reduced", n)
        assert A_reduced is not None
        reduced_rows = int(A_reduced.shape[0])
        return cls(
            _unpack(arrays, "H", n), arrays["f"], arrays["lb"], arrays["ub"], arrays["lbA"],
            arrays["ubA"], A_reduced,
            presolve_map.PresolveMap(arrays["kind"], arrays["target"], arrays["scale"]),
            PresolveStats(rows, empty, singleton, merged, reduced_rows),
            C=_unpack(arrays, "C", n), d=arrays.get("d"), lbC=arrays.get("lbC"),
            ubC=arrays.get("ubC"), wC=arrays.get("wC"),
        )  # fmt: skip

    # ------------------------------------------------------------------ internals
    def _data_map(self) -> tuple[int, int, FloatArray, FloatArray, FloatArray, FloatArray]:
        """Run the data map once on the stored bounds: ``(outcome, index, lb, ub, lbA, ubA)``."""
        n, mr, dt = self.n, self.m_reduced, self.dtype
        lb, ub = np.empty(n, dtype=dt), np.empty(n, dtype=dt)
        lbA, ubA = np.empty(mr, dtype=dt), np.empty(mr, dtype=dt)
        tol = float(np.sqrt(np.finfo(dt).eps))
        outcome, index = presolve_map.apply(
            self.map, presolve_map.MapState.allocate(n, mr), self.lb.copy(), self.ub.copy(),
            self.lbA.copy(), self.ubA.copy(), lb, ub, lbA, ubA, tol,
        )  # fmt: skip
        return outcome, index, lb, ub, lbA, ubA


def presolve(problem: Problem, options: PresolveOptions | None = None) -> PresolvedProblem:
    """Analyse the structure of ``A`` and return a problem for :class:`~nppro.Solver`.

    This is the only place where ``A`` is inspected as a whole; the solver afterwards
    maps new bounds through the result in ``O(n + m)`` and never allocates.

    Parameters
    ----------
    problem : Problem
        The problem to reduce.
    options : PresolveOptions, optional
        Which reductions to apply (all by default).

    Returns
    -------
    PresolvedProblem
        Pass it to :class:`~nppro.Solver`. Its ``stats`` say what was reduced.

    Examples
    --------
    >>> import numpy as np
    >>> from nppro import Problem, Solver, presolve
    >>> A = [[1.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    >>> p = Problem(np.eye(2), [-1.0, -1.0], A=A, ubA=[0.5, 1.0, 4.0])
    >>> pre = presolve(p)
    >>> pre.stats.singleton, pre.stats.merged
    (1, 1)
    >>> np.round(Solver(pre).solve().x, 6).tolist()
    [0.5, 0.5]
    """
    if problem.is_penalized:
        raise ValueError("presolve does not support penalized bounds (wx, wA)")
    opts = options or PresolveOptions()
    m, dt = problem.m, problem.dtype
    A = to_dense(problem.A, "A").astype(np.float64)  # rows are compared as a whole

    kind = np.full(m, presolve_map.KEPT, dtype=np.int8)
    target = np.zeros(m, dtype=np.int32)
    scale = np.ones(m, dtype=np.float64)

    nonzero = A != 0.0
    count = nonzero.sum(axis=1)
    if opts.empty_rows:
        kind[count == 0] = presolve_map.EMPTY
    if opts.singleton_rows:
        single = np.flatnonzero((count == 1) & (kind == presolve_map.KEPT))
        kind[single] = presolve_map.SINGLE
        cols = nonzero[single].argmax(axis=1) if single.size else single
        target[single] = cols
        scale[single] = A[single, cols]

    kept = np.flatnonzero(kind == presolve_map.KEPT)
    rows, scales, groups = _group_rows(A[kept], opts, dt)
    target[kept] = groups
    scale[kept] = scales

    stats = PresolveStats(
        rows=m,
        empty=int(np.sum(kind == presolve_map.EMPTY)),
        singleton=int(np.sum(kind == presolve_map.SINGLE)),
        merged=int(kept.size - rows.shape[0]),
        reduced_rows=int(rows.shape[0]),
    )
    reduced: FloatArray = np.ascontiguousarray(rows, dtype=dt)
    return PresolvedProblem(
        None if problem.H is None else problem.H.copy(),
        problem.f.copy(), problem.lb.copy(), problem.ub.copy(),
        problem.lbA.copy(), problem.ubA.copy(),
        CsrMatrix.from_dense(reduced, dt) if isinstance(problem.A, CsrMatrix) else reduced,
        presolve_map.PresolveMap(kind, target, scale.astype(dt)),
        stats,
        C=None if problem.C is None else problem.C.copy(),
        d=None if problem.d is None else problem.d.copy(),
        lbC=None if problem.lbC is None else problem.lbC.copy(),
        ubC=None if problem.ubC is None else problem.ubC.copy(),
        wC=None if problem.wC is None else problem.wC.copy(),
    )  # fmt: skip


# ---------------------------------------------------------------------- internals
def _pack(arrays: dict[str, Any], name: str, M: Matrix | None) -> None:
    """Add ``M`` to the arrays of a saved file: itself, or the three arrays of its rows."""
    if isinstance(M, CsrMatrix):
        arrays |= {f"{name}_indptr": M.indptr, f"{name}_indices": M.indices, f"{name}_data": M.data}
    elif M is not None:
        arrays[name] = M


def _unpack(arrays: dict[str, Any], name: str, n: int) -> Matrix | None:
    """Return the matrix :func:`_pack` added under ``name`` (``n`` columns), or ``None``."""
    if f"{name}_data" not in arrays:
        return arrays.get(name)
    indptr = arrays[f"{name}_indptr"]
    shape = (indptr.size - 1, n)
    return CsrMatrix(indptr, arrays[f"{name}_indices"], arrays[f"{name}_data"], shape)


def _group_rows(
    rows: FloatArray, opts: PresolveOptions, dtype: DType
) -> tuple[FloatArray, FloatArray, np.ndarray[Any, np.dtype[np.int32]]]:
    """Normalize and group the rows that stay. Returns ``(reduced rows, scales, group)``.

    Row ``i`` equals ``scales[i] · reduced[group[i]]`` up to ``parallel_tol`` (relative).
    """
    count = rows.shape[0]
    group = np.arange(count, dtype=np.int32)
    scales = np.ones(count, dtype=np.float64)
    if count == 0:
        return rows.reshape(0, rows.shape[1]), scales, group
    if not (opts.parallel_rows or opts.normalize_rows):
        return rows, scales, group

    # unit directions with a sign fixed by the largest entry: A_i = scales_i · direction_i
    peak = np.abs(rows).max(axis=1)
    safe = np.where(peak > 0.0, peak, 1.0)  # a zero row (empty_rows off) keeps scale 1
    shaped = rows / safe[:, None]  # entries in [-1, 1]: no overflow in the norm
    norms = np.where(peak > 0.0, safe * np.linalg.norm(shaped, axis=1), 1.0)
    sign = np.sign(rows[np.arange(count), np.abs(rows).argmax(axis=1)])
    sign[sign == 0.0] = 1.0
    direction = rows / (sign * norms)[:, None]
    scales = sign * norms

    if opts.parallel_rows:
        group = _parallel_groups(direction, opts._direction_tolerance(dtype))
    firsts = np.unique(group)  # one representative per group (the lowest row index)
    remap = np.empty(count, dtype=np.int32)
    remap[firsts] = np.arange(firsts.size, dtype=np.int32)
    reduced_group = remap[group]

    if opts.normalize_rows:
        return direction[firsts], scales, reduced_group
    # keep the original representative; every row is a multiple of it
    return rows[firsts], scales / scales[group], reduced_group


def _parallel_groups(direction: FloatArray, tol: float) -> np.ndarray[Any, np.dtype[np.int32]]:
    """Group rows whose directions agree within ``tol``; return each row's representative.

    Rows are sorted by their projection on a fixed random vector. Parallel rows have the
    same projection, so candidates are neighbours in the order, and each one is then verified
    entrywise. The grouping can miss parallel rows (never the reverse), which only costs
    the reduction.
    """
    count, n = direction.shape
    group = np.arange(count, dtype=np.int32)
    if count < 2:
        return group
    probe = np.random.default_rng(_PROBE_SEED).standard_normal(n)
    key = direction @ probe
    order = np.argsort(key, kind="stable")
    window = tol * float(np.abs(probe).sum())
    start = 0
    while start < count:
        end = start + 1
        while end < count and key[order[end]] - key[order[end - 1]] <= window:
            end += 1
        if end - start > 1:
            _verify_cluster(direction, order[start:end], group, tol)
        start = end
    return group


def _verify_cluster(
    direction: FloatArray, members: np.ndarray[Any, np.dtype[np.intp]], group: Any, tol: float
) -> None:
    """Assign each member the first earlier member (by row index) it is parallel to."""
    reps: list[int] = []
    for i in sorted(int(v) for v in members):
        for r in reps:
            if float(np.max(np.abs(direction[i] - direction[r]))) <= tol:
                group[i] = r
                break
        else:
            reps.append(i)
