"""Plot the dyadic versus Cholesky + Givens stability table (values from README.md).

Usage: python experiments/dyadic/plot.py  ->  experiments/dyadic/stability.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANELS = {
    "float64": (
        ["1e2", "1e6", "1e10", "1e14"],
        [5.2e-15, 1.3e-11, 9.1e-08, 6.7e-04],
        [3.4e-15, 1.3e-11, 8.3e-08, 5.4e-04],
    ),
    "float32": (
        ["1e2", "1e4", "1e6"],
        [2.1e-06, 5.6e-05, 3.8e-03],
        [1.2e-06, 4.8e-05, 3.4e-03],
    ),
}

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, (name, (cond, chol, dya)) in zip(axes, PANELS.items(), strict=True):
    ax.plot(cond, chol, "o-", label="Cholesky + Givens")
    ax.plot(cond, dya, "s-", label="Dyadic UᵀDU")
    ax.set_yscale("log")
    ax.set_title(name)
    ax.set_xlabel("condition number of H")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("relative solve error (median of 5 seeds)")
axes[0].legend()
fig.suptitle("Maintained face factor after 300 fixes/frees, n = 60")
fig.tight_layout()
fig.savefig(Path(__file__).with_name("stability.png"), dpi=150)
