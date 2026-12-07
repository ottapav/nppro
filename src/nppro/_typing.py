"""Shared type aliases."""

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.floating]
"""A floating-point numpy array (float64 or float32)."""

type DType = type[np.float64] | type[np.float32]
"""Supported working precisions."""
