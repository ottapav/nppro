"""Shared type aliases."""

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.floating]
"""A floating-point numpy array (float64 or float32)."""

type Int8Array = NDArray[np.int8]
"""Codes and flags."""

type Int32Array = NDArray[np.int32]
"""Indices of variables and rows."""

type Int64Array = NDArray[np.int64]
"""Counters, and positions in the entries of a sparse matrix (there may be more than 2³¹)."""

type DType = type[np.float64] | type[np.float32]
"""Supported working precisions."""
