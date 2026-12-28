"""What was the compilation ahead of the first solve (:func:`nppro.compile`)."""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import numpy as np

from nppro.core.arrays import DType

__all__ = ["compile"]


def compile(dtypes: Iterable[DType] = (np.float64,), *, sparse: bool = False) -> float:
    """Do nothing and return 0: the package comes compiled.

    .. deprecated:: 2.0.0
        Up to 1.5.0 the first solve compiled the core, and this call did so ahead of it. It will be
        removed in 3.0.0.
    """
    warnings.warn(
        "nppro.compile() does nothing since nppro 2.0.0, which comes compiled: remove the call",
        DeprecationWarning,
        stacklevel=2,
    )
    return 0.0
