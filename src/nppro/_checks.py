"""Checks of the arrays a caller passes in: one rule for every entry point.

A value is converted once, must be real, of the right shape (a scalar stands for a vector) and free
of NaN; ``ValueError`` names the argument otherwise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from nppro._typing import DType, FloatArray


def require_real(value: Any, name: str) -> Any:
    """Return ``value`` unchanged; raise if it is complex (a cast would drop the imaginary part)."""
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real, got complex values")
    return value


def vector(
    value: ArrayLike, name: str, size: int, dtype: DType = np.float64, *, finite: bool = False
) -> FloatArray:
    """Return ``value`` as a vector of ``size`` entries; it may share memory with ``value``."""
    arr: FloatArray = np.asarray(require_real(value, name), dtype=dtype)
    if arr.ndim == 0:
        arr = np.full(size, arr)
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
    if finite and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN")
    return arr


def no_bound(name: str) -> float:
    """Return the infinity that ``lb…`` (``+inf``) or ``ub…`` (``−inf``) must not contain.

    No value satisfies such a bound; the solver would take it for a point at infinity.
    """
    return np.inf if name.startswith("lb") else -np.inf


def bound(value: ArrayLike, name: str, size: int, dtype: DType = np.float64) -> FloatArray:
    """Return ``value`` as a vector of lower (``lb…``) or upper (``ub…``) bounds."""
    arr = vector(value, name, size, dtype)
    if np.any(arr == no_bound(name)):
        raise ValueError(f"{name} must not contain {no_bound(name)}")
    return arr


def penalized(name: str, weights: FloatArray, lo: FloatArray, hi: FloatArray) -> None:
    """Raise if a bound that may be violated (a finite weight ``name``) has ``lo > hi``."""
    if np.any(np.isfinite(weights) & (lo > hi)):
        raise ValueError(f"{name}: a bound that may be violated must have lower <= upper")


def rows(value: ArrayLike, name: str, n: int) -> FloatArray:
    """Return ``value`` as finite doubles of shape ``(k, n)``; one row may be given as a vector."""
    arr: FloatArray = np.atleast_2d(np.asarray(require_real(value, name), dtype=np.float64))
    if arr.ndim != 2 or arr.shape[1] != n:
        raise ValueError(f"{name} must have shape (k, {n}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def change(value: ArrayLike | None, name: str, shape: tuple[int, ...]) -> FloatArray:
    """Return a change of data as finite doubles of ``shape`` (``None``: zeros, read-only)."""
    arr = np.asarray(0.0 if value is None else require_real(value, name), dtype=np.float64)
    if arr.shape not in ((), shape):
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return np.broadcast_to(arr, shape)
