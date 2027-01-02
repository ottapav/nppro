"""Checks of the arrays a caller passes in: one rule for every entry point.

A value is converted once, must be real, free of NaN and of the right shape (a scalar stands for a
vector); ``ValueError`` names the argument otherwise. The result may share memory with the value,
unless the caller asks for a copy of its own (``own``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nppro.core.arrays import DType, FloatArray


def require_real(value: Any, name: str) -> Any:
    """Return ``value`` unchanged; raise if it is complex (a cast would drop the imaginary part)."""
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real, got complex values")
    return value


def values(arr: FloatArray, name: str, *, finite: bool = False) -> None:
    """Raise if ``arr`` holds a NaN or, with ``finite``, an infinity."""
    if np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN")
    if finite and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")


def array(
    value: Any, name: str, dtype: DType = np.float64, *, finite: bool = False, own: bool = False
) -> FloatArray:
    """Return ``value`` as an array of any shape."""
    require_real(value, name)
    try:
        arr: FloatArray = np.array(value, dtype=dtype, copy=True if own else None)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to an array of numbers: {exc}") from exc
    values(arr, name, finite=finite)
    return arr


def vector(
    value: ArrayLike, name: str, size: int, dtype: DType = np.float64, *,
    finite: bool = False, own: bool = False,
) -> FloatArray:  # fmt: skip
    """Return ``value`` as a vector of ``size`` entries."""
    arr = array(value, name, dtype, finite=finite, own=own)
    if arr.ndim == 0:
        return np.full(size, arr)
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
    return arr


def bound(
    value: ArrayLike | None, name: str, size: int, dtype: DType = np.float64, *, own: bool = False
) -> FloatArray:
    """Return ``value`` as a vector of lower (``lb…``) or upper (``ub…``) bounds.

    ``None`` stands for no bound. The other infinity is refused: no value satisfies it, and the
    solver would take it for a point at infinity.
    """
    none = -np.inf if name.startswith("lb") else np.inf
    arr = vector(none if value is None else value, name, size, dtype, own=own)
    if np.any(arr == -none):
        raise ValueError(f"{name} must not contain {-none}")
    return arr


def weights(
    value: ArrayLike, name: str, size: int, dtype: DType = np.float64, *, own: bool = False
) -> FloatArray:
    """Return ``value`` as a vector of non-negative weights."""
    arr = vector(value, name, size, dtype, own=own)
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return arr


def limits(value: ArrayLike, size: int, dtype: DType = np.float64) -> FloatArray | None:
    """Return the largest forces ``wC`` of the soft rows; ``None`` if no row has a limit."""
    arr = weights(value, "wC", size, dtype, own=True)
    return arr if np.isfinite(arr).any() else None


def penalized(name: str, w: FloatArray, lo: FloatArray, hi: FloatArray) -> None:
    """Raise if a bound that may be violated (a finite weight in ``name``) has ``lo > hi``."""
    if np.any(np.isfinite(w) & (lo > hi)):
        raise ValueError(f"{name}: a bound that may be violated must have lower <= upper")


def ranges(lo: FloatArray, hi: FloatArray) -> None:
    """Raise if a soft row has an inverted range."""
    if np.any(lo > hi):
        raise ValueError("lbC must not exceed ubC")


def indices(value: ArrayLike, n: int) -> NDArray[np.integer[Any]]:
    """Return ``value`` as a vector of indices of ``n`` variables; one may be given as a number."""
    ix = np.atleast_1d(np.asarray(value))
    if ix.size == 0:
        ix = ix.astype(np.intp)
    if ix.ndim != 1 or ix.dtype.kind not in "iu":
        raise ValueError("idx must be an integer index or a 1-d array of integer indices")
    if ix.size and (int(ix.min()) < 0 or int(ix.max()) >= n):
        raise ValueError(f"idx out of range for {n} variables")
    return ix


def rows(value: ArrayLike, name: str, n: int) -> FloatArray:
    """Return ``value`` as finite doubles of shape ``(k, n)``; one row may be given as a vector."""
    arr: FloatArray = np.atleast_2d(array(value, name, finite=True))
    if arr.ndim != 2 or arr.shape[1] != n:
        raise ValueError(f"{name} must have shape (k, {n}), got {arr.shape}")
    return arr


def change(value: ArrayLike | None, name: str, shape: tuple[int, ...]) -> FloatArray:
    """Return a change of data as finite doubles of ``shape`` (``None``: zeros, read-only)."""
    arr = array(0.0 if value is None else value, name, finite=True)
    if arr.shape not in ((), shape):
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return np.broadcast_to(arr, shape)
