"""Load a Maros–Mészáros ``.mat`` file as an :class:`nppro.Problem`, rows two-sided as stored.

``MM_DATA`` names the data directory of the qpbenchmark Maros–Mészáros repository.
"""

from __future__ import annotations

import os

import numpy as np
import scipy.io as spio

import nppro

DATA = os.environ.get("MM_DATA", "/tmp/ts/maros_meszaros_qpbenchmark/data")


def load(name: str) -> nppro.Problem:
    """Return the problem ``name`` (``A = [C; I]`` in the file: the last ``n`` rows are the box)."""
    d = spio.loadmat(f"{DATA}/{name}.mat")
    n = int(d["n"].ravel()[0])
    lo = d["l"].ravel().astype(float)
    hi = d["u"].ravel().astype(float)
    lo[lo < -9e19] = -np.inf
    hi[hi > 9e19] = np.inf
    rows = d["A"].astype(float).toarray()[:-n]
    return nppro.Problem(
        d["P"].astype(float).toarray(), d["q"].ravel().astype(float), rows,
        lo[-n:], hi[-n:], lo[:-n], hi[:-n],
    )  # fmt: skip
