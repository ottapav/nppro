"""Distance of an active row from the factor rows: Euclidean, and in the face metric ``H̄⁻¹``.

``sin_E`` is the distance of ``a_j`` (restricted to the free variables ``F``) from the row
space of the factor rows ``Ā``, relative to ``‖a_j‖``. ``sin²_M`` is the squared relative
pivot the factor computes for the row, ``(aᵀMa − aᵀMĀᵀ(ĀMĀᵀ)⁻¹ĀMa)/aᵀMa`` with
``M = (H_FF + ρI)⁻¹``, evaluated here in 60-digit arithmetic (the true value, no rounding).

Two ways to get the face:

* ``python separation.py mm NAME MAX_ITER``: stop the Maros–Mészáros problem ``NAME`` with
  ``max_iter`` inside the loop (the run ends with MAX_ITER, no restart) and measure every
  active row outside the factor that is measured dependent or proven;
* ``python separation.py gen FACE_LINE SETTING SEED``: the ``FACE`` line that ``NPPRO_TRACE=1``
  prints (branch failure-modes) for a problem of ``generate.problem(30, 40, ...)``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import mpmath
import numpy as np

import nppro
from nppro._core import workspace as ws

sys.path.insert(0, str(Path(__file__).parent))


def separation(H: np.ndarray, A: np.ndarray, rho: float, F: list[int], R: list[int], j: int) -> str:
    """``sin_E``, ``sin²_M`` of row ``j`` and the condition of ``H̄`` and of the Schur complement."""
    nf = len(F)
    hbar = (H[np.ix_(F, F)] + rho * np.eye(nf)) if H.shape[0] else np.eye(nf)
    abar = A[np.ix_(R, F)]
    a = A[j, F]
    c = np.linalg.lstsq(abar.T, a, rcond=None)[0]
    sin_e = np.linalg.norm(a - abar.T @ c) / np.linalg.norm(a)
    mpmath.mp.dps = 60
    m = mpmath.inverse(mpmath.matrix(hbar.tolist()))
    am = mpmath.matrix(a.tolist())
    rm = mpmath.matrix(abar.tolist())
    ma = m * am
    t = rm * ma
    whole = (am.T * ma)[0]
    sin2_m = float((whole - (t.T * mpmath.lu_solve(rm * m * rm.T, t))[0]) / whole)
    cond_h = np.linalg.cond(hbar)
    cond_s = np.linalg.cond(abar @ np.linalg.solve(hbar, abar.T))
    return (f"row {j}: nF {nf} K {len(R)}  sin_E {sin_e:.2e}  sin²_M {sin2_m:.2e}  "
            f"cond(H̄) {cond_h:.1e}  cond(Schur) {cond_s:.1e}")  # fmt: skip


def from_mm(name: str, max_iter: int) -> None:
    """Stop ``name`` at ``max_iter`` and measure the rows measured dependent or proven."""
    from mm import load

    s = nppro.Solver(load(name), nppro.Options(max_iter=max_iter))
    r = s.solve()
    w = s._w
    n1 = w.W.shape[0]
    F = [int(i) for i in w.perm[: w.cnt[ws.NF]]]
    R = [int(j) for j in w.rows[: w.cnt[ws.K]]]
    print(name, r.status.name, "rho", s._rho)
    for j in range(w.A.shape[0]):
        active = w.ws[n1 + j] in (ws.LOWER, ws.UPPER, ws.FIXED)
        if active and w.rpos[j] < 0 and w.dep[j] in (ws.DEP_MEASURED, ws.DEP_PROVEN):
            print(separation(s._H, np.asarray(w.A), s._rho, F, R, j))


def from_trace(face_line: str, setting: str, seed: int) -> None:
    """Measure the row of a ``FACE`` trace line of a generated problem."""
    from generate import problem

    from run import SETTINGS

    j = int(face_line.split()[1])
    F = [int(v) for v in re.search(r"F \[([^\]]*)\]", face_line).group(1).split()]  # type: ignore[union-attr]
    R = [int(v) for v in re.search(r"R \[([^\]]*)\]", face_line).group(1).split()]  # type: ignore[union-attr]
    s = nppro.Solver(problem(30, 40, seed=seed, **SETTINGS[setting])[0])  # type: ignore[arg-type]
    print(separation(s._H, np.asarray(s._w.A), s._rho, F, R, j))


if __name__ == "__main__":
    if sys.argv[1] == "mm":
        from_mm(sys.argv[2], int(sys.argv[3]))
    else:
        from_trace(sys.argv[2], sys.argv[3], int(sys.argv[4]))
