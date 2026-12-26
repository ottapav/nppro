"""Problem data for NPPro.

The solver handles the convex problem of the NPPro paper (Otta et al., 2025)::

    minimize    ½ xᵀ H x + fᵀ x
    subject to  lb  ≤  x  ≤ ub        (box constraints)
                lbA ≤ A x ≤ ubA       (affine constraints)

with ``H`` symmetric positive definite (QP) or ``H = 0`` (LP). Missing bounds
are ``±inf``; an equality constraint is written as ``lbA[i] == ubA[i]``.
"""

import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from nppro._checks import require_real
from nppro._typing import DType, FloatArray
from nppro.sparse import CsrMatrix, SupportsToCsr, as_csr, is_sparse

Matrix = FloatArray | CsrMatrix  # a matrix of a problem: dense, or sparse by rows
MatrixLike = ArrayLike | CsrMatrix | SupportsToCsr  # what a matrix may be given as

__all__ = ["Problem", "SparseInputWarning"]

_SYMMETRY_RTOL = 1e-6


class Problem:
    """Validated, immutable problem data.

    Parameters
    ----------
    H : array_like or sparse matrix of shape (n, n), or None
        Symmetric Hessian. ``None`` (or an all-zero matrix) defines an LP.
    C, d : array_like (``C`` also sparse) of shapes (mc, n) and (mc,), optional (keywords)
        Least squares: the objective is ``½‖Cx − d‖² + fᵀx`` (``d`` defaults to zero). Give
        ``H`` or ``C``, not both. The solver keeps the factor: it computes the gradient as
        ``Cᵀ(Cx − d) + f`` and factors ``C`` by QR, so its accuracy depends on ``κ(C)``
        instead of ``κ(C)²``. ``H`` holds the formed ``CᵀC`` and :attr:`qp_f` the linear
        term ``f − Cᵀd`` of the same problem as a QP (presolve, certificates).
    lbC, ubC : array_like of shape (mc,) or scalar, optional
        Ranges of the rows of ``C`` instead of the targets ``d``: *soft* least squares,
        ``½ Σ dist(C_i x, [lbC_i, ubC_i])² + fᵀx``. A row costs only outside its range;
        ``lbC_i = ubC_i`` is an ordinary target, a missing side is infinite. ``H`` then
        holds ``CᵀC``, an upper bound of the curvature.
    f : array_like of shape (n,)
        Linear cost term.
    A : array_like or sparse matrix of shape (m, n), optional
        Constraint matrix.

        A sparse ``H``, ``A`` or ``C`` (a scipy sparse matrix or a :class:`~nppro.CsrMatrix`)
        is kept sparse, as a :class:`~nppro.CsrMatrix`, and the solver stores it by
        compressed rows; arrays are kept dense. The results are the same either way. A
        least-squares ``C`` is read dense by the solver, and :func:`~nppro.presolve` reads
        ``A`` dense while it works (with a :class:`SparseInputWarning` when it is large).
    lb, ub : array_like of shape (n,) or scalar, optional
        Box bounds on ``x``. Default: no bounds (``-inf`` / ``+inf``).
    lbA, ubA : array_like of shape (m,) or scalar, optional
        Bounds on ``A x``. Default: no bounds.
    wx, wA : array_like or scalar, optional
        Exact (L1) penalties: a bound of ``x`` or ``A x`` with a finite weight may be violated
        at the cost ``weight·distance``; ``inf`` (the default) is a hard bound. The solution
        satisfies such a bound exactly whenever that costs less than the weight. ``lb = ub = 0``
        with ``wx = μ`` is the term ``μ‖x‖₁``.
    dtype : numpy.float64 or numpy.float32, optional
        Working precision. Default ``numpy.float64``.

    Raises
    ------
    ValueError
        If shapes are inconsistent, data contain NaN, ``H``/``f``/``A`` contain
        infinite values, ``H`` is not symmetric (up to a relative 1e-6; the symmetric part
        is used), a lower bound is ``+inf`` or an upper bound is ``-inf``, both ``H``
        and ``C`` are given, or ``d`` without ``C``.

    Notes
    -----
    Bounds with ``lb > ub`` are *not* rejected here: such a problem is
    well-formed but infeasible, and the solver reports it as infeasible.

    All stored arrays are read-only copies, so a ``Problem`` can be shared
    safely between solver instances.

    Examples
    --------
    >>> import numpy as np
    >>> p = Problem(np.eye(2), [1.0, -1.0], A=[[1.0, 1.0]], ubA=1.0, lb=0.0)
    >>> p.n, p.m, p.is_lp
    (2, 1, False)
    >>> p.lbA
    array([-inf])
    """

    __slots__ = (
        "A",
        "C",
        "H",
        "d",
        "dtype",
        "f",
        "lb",
        "lbA",
        "lbC",
        "ub",
        "ubA",
        "ubC",
        "wA",
        "wx",
    )

    H: Matrix | None
    C: Matrix | None
    d: FloatArray | None
    lbC: FloatArray | None
    ubC: FloatArray | None
    f: FloatArray
    A: Matrix
    lb: FloatArray
    ub: FloatArray
    lbA: FloatArray
    ubA: FloatArray
    wx: FloatArray | None
    wA: FloatArray | None
    dtype: DType

    def __init__(
        self,
        H: MatrixLike | None,
        f: ArrayLike,
        A: MatrixLike | None = None,
        lb: ArrayLike | None = None,
        ub: ArrayLike | None = None,
        lbA: ArrayLike | None = None,
        ubA: ArrayLike | None = None,
        *,
        C: MatrixLike | None = None,
        d: ArrayLike | None = None,
        lbC: ArrayLike | None = None,
        ubC: ArrayLike | None = None,
        wx: ArrayLike | None = None,
        wA: ArrayLike | None = None,
        dtype: DType = np.float64,
    ) -> None:
        if dtype not in (np.float64, np.float32):
            raise ValueError(f"dtype must be numpy.float64 or numpy.float32, got {dtype!r}")

        f_arr = _as_array(f, "f", dtype)
        if f_arr.ndim != 1:
            raise ValueError(f"f must be a 1-D array, got shape {f_arr.shape}")
        _require_finite(f_arr, "f")
        n = f_arr.size

        H_arr: Matrix | None = None
        C_arr: Matrix | None = None
        d_arr: FloatArray | None = None
        if H is not None and C is not None:
            raise ValueError("give H or C (H = CᵀC), not both")
        if d is not None and C is None:
            raise ValueError("d is the target of the least-squares term ½‖Cx − d‖²: give C")
        soft = lbC is not None or ubC is not None
        if soft and (C is None or d is not None):
            raise ValueError("lbC and ubC are the ranges of the rows of C: give C, and not d")
        lo_arr: FloatArray | None = None
        hi_arr: FloatArray | None = None
        if C is not None:
            C_arr = _as_matrix(C, "C", dtype)
            if C_arr.ndim != 2 or C_arr.shape[1] != n:
                raise ValueError(f"C must have shape (mc, {n}), got {C_arr.shape}")
            mc = C_arr.shape[0]
            if soft:
                lo_arr = _bound(lbC, "lbC", mc, -np.inf, dtype)
                hi_arr = _bound(ubC, "ubC", mc, np.inf, dtype)
                if np.any(lo_arr > hi_arr):
                    raise ValueError("lbC must not exceed ubC")
            else:
                d_arr = np.zeros(mc, dtype=dtype) if d is None else _as_array(d, "d", dtype)
                if d_arr.shape != (mc,):
                    raise ValueError(f"d must have shape ({mc},), got {d_arr.shape}")
                _require_finite(d_arr, "d")
            if isinstance(C_arr, CsrMatrix) and C_arr.nnz:
                Cd = to_dense(C_arr, "C")  # CᵀC as for a dense C (the solver's factor is dense)
                H_arr = CsrMatrix.from_dense(Cd.T @ Cd, dtype)
            elif isinstance(C_arr, np.ndarray) and np.any(C_arr):
                H_arr = C_arr.T @ C_arr
            else:
                C_arr = d_arr = lo_arr = hi_arr = (
                    None  # an all-zero factor is an LP (the constant ½‖d‖² aside)
                )
        elif H is not None:
            H_arr = _as_matrix(H, "H", dtype)
            if H_arr.shape != (n, n):
                raise ValueError(f"H must have shape ({n}, {n}), got {H_arr.shape}")
            H_arr = _symmetric(H_arr)
            if not _any(H_arr):
                H_arr = None  # an all-zero Hessian is an LP

        A_arr: Matrix
        if A is None:
            A_arr = np.zeros((0, n), dtype=dtype)
        else:
            A_arr = _as_matrix(A, "A", dtype)
            if isinstance(A_arr, np.ndarray) and A_arr.ndim == 1 and A_arr.size == n:
                A_arr = A_arr.reshape(1, n)
            if A_arr.ndim != 2 or A_arr.shape[1] != n:
                raise ValueError(f"A must have shape (m, {n}), got {A_arr.shape}")
        m = A_arr.shape[0]

        self.dtype = dtype
        self.H = _freeze(H_arr)
        self.C = _freeze(C_arr)
        self.d = _freeze(d_arr)
        self.lbC = _freeze(lo_arr)
        self.ubC = _freeze(hi_arr)
        self.f = _freeze(f_arr)
        self.A = _freeze(A_arr)
        self.lb = _freeze(_bound(lb, "lb", n, -np.inf, dtype))
        self.ub = _freeze(_bound(ub, "ub", n, np.inf, dtype))
        self.lbA = _freeze(_bound(lbA, "lbA", m, -np.inf, dtype))
        self.ubA = _freeze(_bound(ubA, "ubA", m, np.inf, dtype))
        self.wx = _freeze(_weights(wx, "wx", n, self.lb, self.ub, dtype))
        self.wA = _freeze(_weights(wA, "wA", m, self.lbA, self.ubA, dtype))
        if soft and self.is_penalized:
            raise ValueError("wx and wA cannot be combined with soft rows lbC, ubC")

    # ------------------------------------------------------------------ properties
    @property
    def n(self) -> int:
        """Number of variables."""
        return int(self.f.size)

    @property
    def m(self) -> int:
        """Number of affine constraints (rows of ``A``)."""
        return int(self.A.shape[0])

    @property
    def is_lp(self) -> bool:
        """``True`` if the problem has no quadratic term."""
        return self.H is None

    @property
    def is_soft(self) -> bool:
        """``True`` for soft least squares: the rows of ``C`` have ranges, not targets."""
        return self.lbC is not None

    @property
    def is_penalized(self) -> bool:
        """``True`` if some bound may be violated at a price (``wx``, ``wA``)."""
        return self.wx is not None or self.wA is not None

    def penalty(self, x: ArrayLike) -> float:
        """Return ``Σ wx_i·dist(x_i, [lb_i, ub_i]) + Σ wA_j·dist(A_j x, [lbA_j, ubA_j])``."""
        x_arr = np.asarray(x, dtype=np.float64)
        total = 0.0
        for w, v, lo, hi in ((self.wx, x_arr, self.lb, self.ub),
                             (self.wA, self.A @ x_arr, self.lbA, self.ubA)):  # fmt: skip
            if w is not None:
                soft = np.isfinite(w)
                miss = np.abs(v - np.clip(v, lo, hi))[soft]
                total += float(w[soft].astype(np.float64) @ miss)
        return total

    @property
    def qp_f(self) -> FloatArray:
        """The linear term of the problem as a QP: ``f``, or ``f − Cᵀd`` for least squares.

        Soft least squares is not a QP in ``x`` alone; for it this is ``f``.
        """
        return qp_linear_term(self.f, self.C, self.d)

    # ------------------------------------------------------------------ helpers
    def objective(self, x: ArrayLike) -> float:
        """Evaluate ``½ xᵀHx + fᵀx`` (least squares: ``½‖Cx − d‖² + fᵀx``).

        Soft least squares: ``½ Σ dist(C_i x, [lbC_i, ubC_i])² + fᵀx``. Penalties
        (:meth:`penalty`) are added.
        """
        x_arr: FloatArray = np.asarray(x, dtype=self.dtype)
        val = float(np.dot(self.f, x_arr))
        if self.C is not None:
            res = fit_residual(self.C @ x_arr, self.d, self.lbC, self.ubC)
            val += 0.5 * float(np.dot(res, res))
        elif self.H is not None:
            val += 0.5 * float(np.dot(x_arr, self.H @ x_arr))
        return val + (self.penalty(x_arr) if self.is_penalized else 0.0)

    def __repr__(self) -> str:
        kind = "LP" if self.is_lp else "QP"
        if self.C is not None:
            soft = "soft " if self.is_soft else ""
            kind = f"{soft}least squares, mc={self.C.shape[0]}"
        return f"Problem({kind}, n={self.n}, m={self.m}, dtype={self.dtype.__name__})"


# ---------------------------------------------------------------------- internals
def fit_residual(
    y: FloatArray, d: FloatArray | None, lbC: FloatArray | None, ubC: FloatArray | None
) -> FloatArray:
    """Return the residual of ``y = Cx``: ``y − d``, or ``y − clip(y, lbC, ubC)`` for ranges."""
    out: FloatArray = y - (np.clip(y, lbC, ubC) if d is None else d)
    return out


def qp_linear_term(f: FloatArray, C: Matrix | None, d: FloatArray | None) -> FloatArray:
    """``f``, or ``f − Cᵀd`` for the least-squares term ``½‖Cx − d‖²``."""
    if C is None or d is None:
        return f
    ctd = C.astype(np.float64).T @ d.astype(np.float64)
    out: FloatArray = (f.astype(np.float64) - ctd).astype(f.dtype)
    return out


class SparseInputWarning(UserWarning):
    """A large sparse matrix was converted to a dense array (presolve, or no ``tocsr()``)."""


# Dense copies above this many elements warn (32 MB of float64); above the maximum they are
# refused (3.2 GB), because the solver would need several more matrices of that size.
SPARSE_WARN_ELEMENTS = 4_000_000
SPARSE_MAX_ELEMENTS = 400_000_000


def to_dense(M: Matrix, name: str) -> FloatArray:
    """Return ``M`` as an array: a :class:`CsrMatrix` densified (warning when large)."""
    if isinstance(M, CsrMatrix):
        out: FloatArray = _densify(
            M, name, M.dtype.type, " (presolve and least squares read it dense)"
        )
        return out
    return M


def _densify(value: Any, name: str, dtype: DType, why: str = "") -> Any:
    """Convert a scipy.sparse-like matrix to a dense array, warning or refusing if it is large."""
    shape = tuple(value.shape)
    elements = int(np.prod(shape, dtype=np.float64))
    gigabytes = elements * np.dtype(dtype).itemsize / 1e9
    if elements > SPARSE_MAX_ELEMENTS:
        raise ValueError(
            f"{name} is a sparse {shape[0]}x{shape[1]} matrix; as a dense array it needs "
            f"{gigabytes:.1f} GB, which is not supported yet{why}"
        )
    if elements > SPARSE_WARN_ELEMENTS:
        warnings.warn(
            f"{name} is a sparse {shape[0]}x{shape[1]} matrix and is converted to a dense array "
            f"({gigabytes:.2f} GB){why}",
            SparseInputWarning,
            stacklevel=4,
        )
    return value.toarray()


def _as_matrix(value: Any, name: str, dtype: DType) -> Matrix:
    """Return a sparse matrix as a canonical :class:`CsrMatrix`, anything else as an array."""
    if is_sparse(value):
        try:
            M = as_csr(value, dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} could not be converted to a float matrix: {exc}") from exc
        if np.isnan(M.data).any():
            raise ValueError(f"{name} contains NaN")
        _require_finite(M.data, name)
        return M
    arr = _as_array(value, name, dtype)
    _require_finite(arr, name)
    return arr


def _symmetric(H: Matrix) -> Matrix:
    """``H``, or its symmetric part if it is asymmetric at the rounding level; raise beyond."""
    if isinstance(H, CsrMatrix):
        Ht = H.transpose()
        rows = np.concatenate([H._row_indices(), Ht._row_indices()])
        cols = np.concatenate([H.indices, Ht.indices])
        diff = CsrMatrix.from_coo(
            rows, cols, np.concatenate([H.data, -Ht.data]), H.shape, H.dtype.type
        )
        scale = max(1.0, float(np.max(np.abs(H.data), initial=0.0)))
        asym = float(np.max(np.abs(diff.data), initial=0.0))
    else:
        scale = max(1.0, float(np.max(np.abs(H), initial=0.0)))
        asym = float(np.max(np.abs(H - H.T), initial=0.0))
    if asym > _SYMMETRY_RTOL * scale:
        raise ValueError("H must be symmetric")
    if asym == 0.0:
        return H
    if isinstance(H, CsrMatrix):  # a_ij + a_ji, then halved: the arithmetic of the dense case
        both = CsrMatrix.from_coo(
            rows, cols, np.concatenate([H.data, Ht.data]), H.shape, H.dtype.type
        )
        return CsrMatrix(both.indptr, both.indices, both.data / 2, H.shape)
    half: FloatArray = (H + H.T) / 2  # rounding-level asymmetry: use the symmetric part
    return half


def _any(M: Matrix) -> bool:
    return bool(M.nnz) if isinstance(M, CsrMatrix) else bool(np.any(M))


def _as_array(value: Any, name: str, dtype: DType) -> FloatArray:
    if hasattr(value, "toarray"):  # scipy.sparse and similar
        value = _densify(value, name, dtype)
    value = require_real(value, name)
    try:
        arr: FloatArray = np.array(value, dtype=dtype, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to a float array: {exc}") from exc
    if np.isnan(arr).any():
        raise ValueError(f"{name} contains NaN")
    return arr


def _require_finite(arr: FloatArray, name: str) -> None:
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains infinite values")


def _bound(
    value: ArrayLike | None, name: str, size: int, default: float, dtype: DType
) -> FloatArray:
    if value is None:
        return np.full(size, default, dtype=dtype)
    arr = _as_array(value, name, dtype)
    if arr.ndim == 0:
        arr = np.full(size, arr.item(), dtype=dtype)
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},) or be a scalar, got {arr.shape}")
    # A lower bound of +inf (or upper bound of -inf) is meaningless rather than infeasible; the
    # solver does not handle it (it would report OPTIMAL), so it is rejected here.
    bad = np.inf if default < 0 else -np.inf
    if np.any(arr == bad):
        raise ValueError(f"{name} must not contain {bad}")
    return arr


def _weights(
    value: ArrayLike | None, name: str, size: int, lo: FloatArray, hi: FloatArray, dtype: DType
) -> FloatArray | None:
    """Return the weights of the penalties, ``inf`` for hard bounds; ``None`` if all are hard."""
    if value is None:
        return None
    arr = _as_array(value, name, dtype)
    if arr.ndim == 0:
        arr = np.full(size, arr.item(), dtype=dtype)
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},) or be a scalar, got {arr.shape}")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must not be negative")
    if np.any(np.isfinite(arr) & (lo > hi)):
        raise ValueError(f"{name}: a bound that may be violated must have lower <= upper")
    return arr if np.isfinite(arr).any() else None


def _freeze[T: np.ndarray | CsrMatrix | None](arr: T) -> T:
    if isinstance(arr, np.ndarray):
        arr.flags.writeable = False
    return arr  # a CsrMatrix is read-only already
