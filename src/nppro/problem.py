"""Problem data for NPPro.

The solver handles the convex problem of the NPPro paper (Otta et al., 2025)::

    minimize    ½ xᵀ H x + fᵀ x
    subject to  lb  ≤  x  ≤ ub        (box constraints)
                lbA ≤ A x ≤ ubA       (affine constraints)

with ``H`` symmetric positive definite (QP) or ``H = 0`` (LP). Missing bounds
are ``±inf``; an equality constraint is written as ``lbA[i] == ubA[i]``.
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from nppro._typing import DType, FloatArray

__all__ = ["Problem"]

_SYMMETRY_RTOL = 1e-10


class Problem:
    """Validated, immutable problem data.

    Parameters
    ----------
    H : array_like of shape (n, n) or None
        Symmetric Hessian. ``None`` (or an all-zero matrix) defines an LP.
    f : array_like of shape (n,)
        Linear cost term.
    A : array_like of shape (m, n), optional
        Constraint matrix. Objects with a ``toarray()`` method (e.g. scipy
        sparse matrices) are converted to dense arrays.
    lb, ub : array_like of shape (n,) or scalar, optional
        Box bounds on ``x``. Default: no bounds (``-inf`` / ``+inf``).
    lbA, ubA : array_like of shape (m,) or scalar, optional
        Bounds on ``A x``. Default: no bounds.
    dtype : numpy.float64 or numpy.float32, optional
        Working precision. Default ``numpy.float64``.

    Raises
    ------
    ValueError
        If shapes are inconsistent, data contain NaN, ``H``/``f``/``A`` contain
        infinite values, ``H`` is not symmetric, a lower bound is ``+inf`` or
        an upper bound is ``-inf``.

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

    __slots__ = ("A", "H", "dtype", "f", "lb", "lbA", "ub", "ubA")

    H: FloatArray | None
    f: FloatArray
    A: FloatArray
    lb: FloatArray
    ub: FloatArray
    lbA: FloatArray
    ubA: FloatArray
    dtype: DType

    def __init__(
        self,
        H: ArrayLike | None,
        f: ArrayLike,
        A: ArrayLike | None = None,
        lb: ArrayLike | None = None,
        ub: ArrayLike | None = None,
        lbA: ArrayLike | None = None,
        ubA: ArrayLike | None = None,
        *,
        dtype: DType = np.float64,
    ) -> None:
        if dtype not in (np.float64, np.float32):
            raise ValueError(f"dtype must be numpy.float64 or numpy.float32, got {dtype!r}")

        f_arr = _as_array(f, "f", dtype)
        if f_arr.ndim != 1 or f_arr.size == 0:
            raise ValueError(f"f must be a non-empty 1-D array, got shape {f_arr.shape}")
        _require_finite(f_arr, "f")
        n = f_arr.size

        H_arr: FloatArray | None = None
        if H is not None:
            H_arr = _as_array(H, "H", dtype)
            if H_arr.shape != (n, n):
                raise ValueError(f"H must have shape ({n}, {n}), got {H_arr.shape}")
            _require_finite(H_arr, "H")
            scale = max(1.0, float(np.max(np.abs(H_arr))))
            if float(np.max(np.abs(H_arr - H_arr.T))) > _SYMMETRY_RTOL * scale:
                raise ValueError("H must be symmetric")
            if not np.any(H_arr):
                H_arr = None  # an all-zero Hessian is an LP

        if A is None:
            A_arr = np.zeros((0, n), dtype=dtype)
        else:
            A_arr = _as_array(A, "A", dtype)
            if A_arr.ndim == 1 and A_arr.size == n:
                A_arr = A_arr.reshape(1, n)
            if A_arr.ndim != 2 or A_arr.shape[1] != n:
                raise ValueError(f"A must have shape (m, {n}), got {A_arr.shape}")
            _require_finite(A_arr, "A")
        m = A_arr.shape[0]

        self.dtype = dtype
        self.H = _freeze(H_arr)
        self.f = _freeze(f_arr)
        self.A = _freeze(A_arr)
        self.lb = _freeze(_bound(lb, "lb", n, -np.inf, dtype))
        self.ub = _freeze(_bound(ub, "ub", n, np.inf, dtype))
        self.lbA = _freeze(_bound(lbA, "lbA", m, -np.inf, dtype))
        self.ubA = _freeze(_bound(ubA, "ubA", m, np.inf, dtype))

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

    # ------------------------------------------------------------------ helpers
    def objective(self, x: ArrayLike) -> float:
        """Evaluate ``½ xᵀHx + fᵀx``."""
        x_arr: FloatArray = np.asarray(x, dtype=self.dtype)
        val = float(np.dot(self.f, x_arr))
        if self.H is not None:
            val += 0.5 * float(np.dot(x_arr, np.dot(self.H, x_arr)))
        return val

    def __repr__(self) -> str:
        kind = "LP" if self.is_lp else "QP"
        return f"Problem({kind}, n={self.n}, m={self.m}, dtype={self.dtype.__name__})"


# ---------------------------------------------------------------------- internals
def _as_array(value: Any, name: str, dtype: DType) -> FloatArray:
    if hasattr(value, "toarray"):  # scipy.sparse and similar
        value = value.toarray()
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
    # A lower bound of +inf (or upper bound of -inf) is meaningless rather than infeasible.
    bad = np.inf if default < 0 else -np.inf
    if np.any(arr == bad):
        raise ValueError(f"{name} must not contain {bad}")
    return arr


def _freeze[T: np.ndarray | None](arr: T) -> T:
    if arr is not None:
        arr.flags.writeable = False
    return arr
