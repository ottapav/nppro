# ruff: noqa: D103  (experiment script)
"""Patch a copy of ``src/nppro`` with a residual-based refinement of the face solve.

    python experiments/face_refinement/refine_patch.py DEST STEPS STATS

copies ``src`` to ``DEST/src`` and adds ``face.refine`` (``STEPS`` steps of iterative
refinement of the face KKT system with the stored factors) after ``face.newton_direction`` in the
engine. With ``STATS=1`` the componentwise backward error of the face solve is recorded
before and after refinement in extra slots of ``Workspace.prof`` (diagnostic only: the
iterates are the same with and without it). Each variant gets its own copy so numba's
on-disk cache, which freezes module constants, stays separate.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REFINE_CODE = '''

# ---------------------------------------------------------------- experiment: refinement
REFINE_STEPS = __STEPS__
REFINE_STATS = __STATS__
STATS0 = 2 * N_PARTS  # slots of w.prof used by the statistics (see experiments/face_refinement)


@jit
def face_residual(H: FloatArray, A: FloatArray, w: Workspace, rho: float) -> float:
    """Residual of the face system into ``w.w`` (stationarity) and ``w.t`` (``Ā d``).

    ``r = −g_F − M d − Āᵀλ`` with ``M = H_FF + ρI`` (``I`` in the identity metric) and
    ``Ā d`` (zero for an exact solve). Returns the normwise backward error of the face KKT
    system ``[M Āᵀ; Ā 0](d, λ) = (−g_F, 0)`` in the ∞-norm (Rigal–Gaches):
    ``‖(r, Ā d)‖ / (‖K‖·‖(d, λ)‖ + ‖g_F‖)``. (A componentwise measure is meaningless
    here: at a vertex, entries of ``d`` are rounding noise of size 1e-30 and give 1.)
    """
    hm = H.shape[0] > 0
    nF = w.cnt[NF]
    kk = w.cnt[K]
    d = w.d
    lam = w.lam
    r = w.w
    rs = w.tmp  # row sums of |K| for the first block
    gn = 0.0
    for i in range(nF):
        pi = w.perm[i]
        s = -w.g[pi]
        gn = max(gn, abs(w.g[pi]))
        a = 0.0
        if hm:
            s -= rho * d[i]
            a += rho
            for j in range(nF):
                hij = H[pi, w.perm[j]]
                s -= hij * d[j]
                a += abs(hij)
        else:
            s -= d[i]
            a += 1.0
        r[i] = s
        rs[i] = a
    kn = 0.0
    for q in range(kk):
        row = w.rows[q]
        lq = lam[q]
        s = 0.0
        a = 0.0
        for i in range(nF):
            aqi = A[row, w.perm[i]]
            r[i] -= aqi * lq
            rs[i] += abs(aqi)
            s += aqi * d[i]
            a += abs(aqi)
        w.t[q] = s
        kn = max(kn, a)
    res = 0.0
    zn = 0.0
    for i in range(nF):
        kn = max(kn, rs[i])
        res = max(res, abs(r[i]))
        zn = max(zn, abs(d[i]))
    for q in range(kk):
        res = max(res, abs(w.t[q]))
        zn = max(zn, abs(lam[q]))
    den = kn * zn + gn
    return res / den if den > 0.0 else 0.0


@jit
def face_correct(H: FloatArray, A: FloatArray, w: Workspace) -> float:
    """One refinement step from the residual left by :func:`face_residual`.

    Solves ``M δd + Āᵀδλ = r``, ``Ā δd = −Ā d`` with the stored factors
    (``ŵ = R⁻ᵀr``, ``δλ = (XᵀX)⁻¹(Xᵀŵ + Ā d)``, ``δd = R⁻¹(ŵ − X δλ)``), adds the
    correction and keeps ``hd = −g_F − Āᵀλ``. Returns ``‖δd‖∞ / ‖d‖∞``.
    """
    hm = H.shape[0] > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    r = w.w
    dl = w.t
    u = w.u
    e = w.tmp
    if hm:
        k.trsv_upper_t(W, nF, r)
    if kk > 0:
        k.gemv_xt(W, nF, kk, r, u)
        for q in range(kk):
            dl[q] += u[q]
        k.trsv_upper_t(w.RS, kk, dl)
        k.trsv_upper(w.RS, kk, dl)
        k.gemv_x(W, nF, kk, dl, e)
        for i in range(nF):
            e[i] = r[i] - e[i]
    else:
        for i in range(nF):
            e[i] = r[i]
    if hm:
        k.trsv_upper(W, nF, e)
    dn = 0.0
    en = 0.0
    for i in range(nF):
        dn = max(dn, abs(w.d[i]))
        en = max(en, abs(e[i]))
        w.d[i] += e[i]
    for q in range(kk):
        w.lam[q] += dl[q]
    if hm:
        for q in range(kk):
            lq = dl[q]
            row = w.rows[q]
            for i in range(nF):
                w.hd[i] -= A[row, w.perm[i]] * lq
    else:
        for i in range(nF):
            w.hd[i] = w.d[i]
    return en / dn if dn > 0.0 else 0.0


@jit
def refine(H: FloatArray, A: FloatArray, w: Workspace, rho: float) -> None:
    """``REFINE_STEPS`` refinement steps of the last :func:`solve` (and statistics)."""
    s0 = STATS0
    if REFINE_STATS:
        om = face_residual(H, A, w, rho)
        w.prof[s0] += 1.0
        w.prof[s0 + 1] += math.log10(max(om, 1e-20))
        w.prof[s0 + 2] = max(w.prof[s0 + 2], om)
    for _ in range(REFINE_STEPS):
        face_residual(H, A, w, rho)
        rel = face_correct(H, A, w)
        if REFINE_STATS:
            w.prof[s0 + 6] = max(w.prof[s0 + 6], rel)
            w.prof[s0 + 7] += math.log10(max(rel, 1e-20))
    if REFINE_STATS and REFINE_STEPS > 0:
        om = face_residual(H, A, w, rho)
        w.prof[s0 + 3] += math.log10(max(om, 1e-20))
        w.prof[s0 + 4] = max(w.prof[s0 + 4], om)
'''


def main() -> None:
    dest, steps, stats = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    root = Path(__file__).resolve().parents[2]
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root / "src", dest / "src", ignore=shutil.ignore_patterns("__pycache__"))
    core = dest / "src" / "nppro" / "_core"
    face = core / "face.py"
    s = face.read_text()
    s += REFINE_CODE.replace("__STEPS__", str(steps)).replace("__STATS__", str(stats))
    if "N_PARTS" not in s.split("REFINE_STEPS")[0]:
        s = s.replace(
            "from nppro._core.workspace import (",
            "from nppro._core.workspace import (\n    N_PARTS,",
            1,
        )
    face.write_text(s)
    eng = core / "engine.py"
    s = eng.read_text()
    old = "            face.newton_direction(H, w.A, w)\n"
    assert old in s
    s = s.replace(old, old + "            face.refine(H, w.A, w, rho)\n")
    eng.write_text(s)
    ws = core / "workspace.py"
    s = ws.read_text()
    old = "prof=np.zeros(2 * N_PARTS)"
    assert old in s
    ws.write_text(s.replace(old, "prof=np.zeros(2 * N_PARTS + 8)"))


if __name__ == "__main__":
    main()
