"""Dense numpy reference for the face factor: the test oracle (ROADMAP D8, §7.4).

:class:`ReferenceFace` offers the same operations as :mod:`nppro._core.face` but
stores only the face (free variables and independent active rows) and rebuilds
everything from dense matrices on every call. It is slow and obviously correct.
Tests drive both with the same operation sequence and compare what the engine
can observe: the return codes and the results of ``solve``.
"""

from __future__ import annotations

import numpy as np

from nppro._core.face import DEPENDENT, INVALID, OK
from nppro._typing import FloatArray


class ReferenceFace:
    """Dense reference face. ``H = None`` selects the identity metric."""

    def __init__(
        self,
        H: FloatArray | None,
        A: FloatArray,
        rho: float,
        tau: float,
        gray: tuple[float, float] = (1e-14, 1e-3),
    ) -> None:
        self.H = None if H is None else np.asarray(H, dtype=np.float64)
        self.A = np.asarray(A, dtype=np.float64)  # (m, n'), includes the κ column
        self.rho = float(rho)
        self.tau = float(tau)
        self.free: list[int] = []
        self.rows: list[int] = []
        #: Set when a dependence decision fell into the gray zone ``gray`` (relative
        #: residual too large to be rounding noise, too small to be clearly
        #: independent). Tests discard such cases: either answer is acceptable.
        self.gray = gray
        self.ambiguous = False

    def _note(self, ratio: float) -> None:
        if self.gray[0] <= ratio <= self.gray[1]:
            self.ambiguous = True

    # ----------------------------------------------------------------- helpers
    def _hbar(self, free: list[int]) -> FloatArray:
        if self.H is None:
            return np.eye(len(free))
        idx = np.asarray(free, dtype=np.intp)
        return np.asarray(self.H[np.ix_(idx, idx)] + self.rho * np.eye(len(free)))

    def _gram(self, free: list[int], rows: list[int]) -> FloatArray:
        """``Ā H̄⁻¹ Āᵀ`` (the Schur complement) for the given face."""
        a = self.A[np.ix_(np.asarray(rows, dtype=np.intp), np.asarray(free, dtype=np.intp))]
        return np.asarray(a @ np.linalg.solve(self._hbar(free), a.T))

    def _independent(self, rows: list[int], j: int) -> bool:
        """Return whether row ``j`` is independent of ``rows`` on the free set (``ρ² > τ² zᵀz``)."""
        free = self.free
        if not free:
            return False
        hbar = self._hbar(free)
        chol = np.linalg.cholesky(hbar)  # hbar = L Lᵀ, R = Lᵀ, X = L⁻¹ Āᵀ
        a_j = self.A[j, free]
        z = np.linalg.solve(chol, a_j)
        zz = float(z @ z)
        if rows:
            ab = self.A[np.ix_(np.asarray(rows, dtype=np.intp), np.asarray(free, dtype=np.intp))]
            x = np.linalg.solve(chol, ab.T)
            q, _ = np.linalg.qr(x)
            rho2 = zz - float(np.sum((q.T @ z) ** 2))
        else:
            rho2 = zz
        self._note(rho2 / zz if zz > 0.0 else 0.0)
        return bool(rho2 > self.tau**2 * zz)

    # ----------------------------------------------------------------- face construction
    def reset(self, free: list[int], active_rows: list[int]) -> list[int]:
        """Build the face, inserting the rows in the given order; return those found dependent."""
        self.free = sorted(free)
        self.rows = []
        dependent: list[int] = []
        for j in active_rows:
            if self._independent(self.rows, j):
                self.rows.append(j)
            else:
                dependent.append(j)
        return dependent

    # ----------------------------------------------------------------- the four updates
    def add_row(self, j: int) -> int:
        if j in self.rows:
            return INVALID
        if not self._independent(self.rows, j):
            return DEPENDENT
        self.rows.append(j)
        return OK

    def remove_row(self, j: int) -> int:
        if j not in self.rows:
            return INVALID
        self.rows.remove(j)
        return OK

    def fix_var(self, i: int) -> int:
        if i not in self.free:
            return INVALID
        new_free = [v for v in self.free if v != i]
        code = OK
        if self.rows:
            # alpha² = det(S') / det(S) is what the rank-one downdate of R_S tests.
            s_old = self._gram(self.free, self.rows)
            s_new = self._gram(new_free, self.rows) if new_free else np.zeros_like(s_old)
            ld_old = np.linalg.slogdet(s_old)[1]
            sign, ld_new = np.linalg.slogdet(s_new)
            alpha2 = float(np.exp(ld_new - ld_old)) if sign > 0 else 0.0
            self._note(alpha2)
            if not alpha2 > self.tau**2:
                # the factor keeps the rows that stay independent, in its order (face.fix_var)
                self.free = new_free
                kept: list[int] = []
                for j in self.rows:
                    if self._independent(kept, j):
                        kept.append(j)
                self.rows = kept
                return code
        self.free = new_free
        return code

    def free_var(self, i: int) -> int:
        if i in self.free:
            return INVALID
        self.free = [*self.free, i]
        return OK

    # ----------------------------------------------------------------- solve
    def solve(self, g: FloatArray) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
        """Newton direction on the face: ``(d, hd, lam)`` keyed by variable / row."""
        free, rows = self.free, self.rows
        nf, kk = len(free), len(rows)
        hbar = self._hbar(free)
        gf = np.asarray(g, dtype=np.float64)[free]
        if kk:
            ab = self.A[np.ix_(np.asarray(rows, dtype=np.intp), np.asarray(free, dtype=np.intp))]
            kkt = np.block([[hbar, ab.T], [ab, np.zeros((kk, kk))]])
            sol = np.linalg.solve(kkt, np.concatenate([-gf, np.zeros(kk)]))
            d, lam = sol[:nf], sol[nf:]
        else:
            d, lam = np.linalg.solve(hbar, -gf), np.zeros(0)
        hd = hbar @ d
        return (
            {v: float(d[r]) for r, v in enumerate(free)},
            {v: float(hd[r]) for r, v in enumerate(free)},
            {j: float(lam[q]) for q, j in enumerate(rows)},
        )
