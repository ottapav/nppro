"""The face factor ``W = [R | X]`` with ``R_S`` and its operations (ROADMAP §4, §7.4).

The face is described by the free variables ``F`` (``perm[:nF]``) and the
independent active affine rows (``rows[:K]``). With ``H̄ = H[F,F] + ρI`` and
``Ā = A[rows, F]`` the factor stores

* ``R``  (``nF × nF`` upper triangular), ``RᵀR = H̄``,
* ``X``  (``nF × K``), ``RᵀX = Āᵀ`` (``X = R⁻ᵀĀᵀ``), sharing its rows with ``R``,
* ``RS`` (``K × K`` upper triangular), ``RSᵀRS = XᵀX = Ā H̄⁻¹ Āᵀ``.

When ``H`` has no rows (shape ``(0, 0)``) the metric is the identity: ``R ≡ I``
is not stored, ``X = Āᵀ``, and all steps that involve ``R`` are skipped.

The working set ``w.ws`` is the single source of truth about which face is
wanted. The four update operations change the factor only; :func:`reset` and
:func:`transition` read ``ws`` (and write ``DEPENDENT`` into it).

A ``DEPENDENT`` row is active: it lies in the span of the factor rows on the
current face, so every direction of the face keeps it at its bound. It is not in
the factor and has no multiplier. When the face grows (a variable freed, a row
removed) it may become independent; :func:`transition` and :func:`reset` re-test
it and put it into the factor with its active code again.

All functions return a status code and never allocate.
"""

from __future__ import annotations

import math

from nppro._core import kernels as k
from nppro._core._jit import jit
from nppro._core.workspace import DEPENDENT as WS_DEPENDENT
from nppro._core.workspace import (
    FIXED,
    FREE,
    LOWER,
    NF,
    REFACTS,
    SINCE_REFACT,
    UPDATES,
    UPPER,
    K,
    Workspace,
)
from nppro._typing import FloatArray

# Return codes.
OK: int = 0
DEPENDENT: int = 1  # add_row: the row lies in the span of the factor rows (factor unchanged)
BREAKDOWN: int = 2  # numerical failure: the caller must call reset()
INVALID: int = 3  # the requested change does not match the factor state


@jit
def row_active(code: int) -> bool:
    """Return True for the working-set codes of an active affine row."""
    return code in (LOWER, UPPER, FIXED)


# --------------------------------------------------------------------------- internal operations
@jit
def _add_row(A: FloatArray, w: Workspace, j: int, tau: float, hm: bool) -> int:
    """Add affine row ``j`` to the factor, or report it dependent (no counters)."""
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    n1 = W.shape[0]
    if j < 0 or j >= A.shape[0] or w.rpos[j] >= 0:
        return INVALID
    if kk >= w.RS.shape[0]:
        return DEPENDENT  # K = p = n': the rows already span every direction
    z = w.tmp
    for r in range(nF):
        z[r] = A[j, w.perm[r]]
    if hm:
        k.trsv_upper_t(W, nF, z)
    zz = 0.0
    for r in range(nF):
        zz += z[r] * z[r]
    t = w.t
    k.gemv_xt(W, nF, kk, z, t)
    k.trsv_upper_t(w.RS, kk, t)
    tt = 0.0
    for q in range(kk):
        tt += t[q] * t[q]
    rho2 = zz - tt
    if not (rho2 > k.dep_tol2(w.RS, kk, tau, k.eps_of(W)) * zz):
        return DEPENDENT
    for r in range(nF):
        W[r, n1 + kk] = z[r]
    for q in range(kk):
        w.RS[q, kk] = t[q]
    w.RS[kk, kk] = math.sqrt(rho2)
    w.rows[kk] = j
    w.rpos[j] = kk
    w.cnt[K] = kk + 1
    return OK


@jit
def _active_code(w: Workspace, j: int) -> int:
    """Working-set code of a row that rejoins the factor: the bound it sits at."""
    lo = w.lbA[j]
    hi = w.ubA[j]
    if lo == hi:
        return FIXED
    y = w.y[j]
    return LOWER if abs(y - lo) <= abs(hi - y) else UPPER


@jit
def _retest_dependent(H: FloatArray, A: FloatArray, w: Workspace, tau: float, budget: int) -> None:
    """Put up to ``budget`` ``DEPENDENT`` rows that are independent on this face into the factor.

    Freeing a variable or removing a row raises the rank of the active rows on the face
    by at most one, so ``budget`` is the number of such changes just made.
    """
    hm = H.shape[0] > 0
    n1 = w.W.shape[0]
    for j in range(A.shape[0]):
        if budget <= 0:
            return
        if w.ws[n1 + j] != WS_DEPENDENT:
            continue
        if _add_row(A, w, j, tau, hm) == OK:
            w.ws[n1 + j] = _active_code(w, j)
            _count(w)
            budget -= 1


@jit
def _count(w: Workspace) -> None:
    w.cnt[UPDATES] += 1
    w.cnt[SINCE_REFACT] += 1


# --------------------------------------------------------------------------- public operations
@jit
def add_row(H: FloatArray, A: FloatArray, w: Workspace, j: int, tau: float) -> int:
    """Affine row ``j`` becomes active.

    Returns ``OK``, ``DEPENDENT`` (factor unchanged) or ``INVALID``.
    """
    code = _add_row(A, w, j, tau, H.shape[0] > 0)
    if code == OK:
        _count(w)
    return code


@jit
def remove_row(H: FloatArray, w: Workspace, j: int) -> int:
    """Affine row ``j`` is released: delete its column of ``X`` and of ``RS``."""
    kk = w.cnt[K]
    nF = w.cnt[NF]
    q = w.rpos[j] if 0 <= j < w.rpos.shape[0] else -1
    if q < 0:
        return INVALID
    W = w.W
    c0 = W.shape[0]
    for r in range(nF):
        for qq in range(q, kk - 1):
            W[r, c0 + qq] = W[r, c0 + qq + 1]
    k.delete_col_triu(w.RS, q, kk)
    k.givens_sweep(w.RS, q, kk - 1, kk - 1, w.RS, 0, 0)
    w.rpos[j] = -1
    for qq in range(q, kk - 1):
        jj = w.rows[qq + 1]
        w.rows[qq] = jj
        w.rpos[jj] = qq
    w.cnt[K] = kk - 1
    _count(w)
    return OK


@jit
def fix_var(H: FloatArray, w: Workspace, i: int, tau: float) -> int:
    """Variable ``i`` becomes active (leaves the free set).

    Returns ``OK``, ``BREAKDOWN`` (the remaining active rows became dependent: the
    caller must :func:`reset`) or ``INVALID``.
    """
    hm = H.shape[0] > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    c0 = W.shape[0]
    p = w.pos[i] if 0 <= i < w.pos.shape[0] else -1
    if p < 0:
        return INVALID
    t = w.t
    if hm:
        k.delete_col_triu(W, p, nF)
        k.givens_sweep(W, p, nF - 1, nF - 1, W, c0, c0 + kk)
        for q in range(kk):
            t[q] = W[nF - 1, c0 + q]
    else:
        for q in range(kk):
            t[q] = W[p, c0 + q]
        for r in range(p, nF - 1):
            for q in range(kk):
                W[r, c0 + q] = W[r + 1, c0 + q]
    for r in range(p, nF - 1):
        pv = w.perm[r + 1]
        w.perm[r] = pv
        w.pos[pv] = r
    w.pos[i] = -1
    w.cnt[NF] = nF - 1
    _count(w)
    if kk > 0 and k.chdd(w.RS, kk, t, w.u, w.v, k.dep_tol2(w.RS, kk, tau, k.eps_of(W))) != 0:
        return BREAKDOWN
    return OK


@jit
def free_var(H: FloatArray, A: FloatArray, w: Workspace, i: int, rho: float) -> int:
    """Variable ``i`` is released: append it to the free set (position ``nF``).

    Returns ``OK``, ``BREAKDOWN`` (the new pivot is not positive; the factor is
    unchanged) or ``INVALID``.
    """
    hm = H.shape[0] > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    c0 = W.shape[0]
    if i < 0 or i >= w.pos.shape[0] or w.pos[i] >= 0 or nF >= c0 or (hm and i >= H.shape[0]):
        return INVALID
    t = w.t
    if hm:
        u = w.tmp
        for r in range(nF):
            u[r] = H[w.perm[r], i]
        k.trsv_upper_t(W, nF, u)
        d0 = H[i, i] + rho
        uu = 0.0
        for r in range(nF):
            uu += u[r] * u[r]
        v2 = d0 - uu
        if not (d0 > 0.0 and v2 > k.eps_of(W) * d0):
            return BREAKDOWN
        v = math.sqrt(v2)
        for r in range(nF):
            W[r, nF] = u[r]
        W[nF, nF] = v
        k.gemv_xt(W, nF, kk, u, t)
        for q in range(kk):
            xq = (A[w.rows[q], i] - t[q]) / v
            W[nF, c0 + q] = xq
            t[q] = xq
    else:
        for q in range(kk):
            xq = A[w.rows[q], i]
            W[nF, c0 + q] = xq
            t[q] = xq
    w.perm[nF] = i
    w.pos[i] = nF
    w.cnt[NF] = nF + 1
    if kk > 0:
        k.chud(w.RS, kk, t)
    _count(w)
    return OK


@jit
def reset(H: FloatArray, A: FloatArray, w: Workspace, rho: float, tau: float) -> int:
    """Rebuild the factor for the face given by ``w.ws`` (start, refactorization).

    Free variables are those with ``ws == FREE``; active rows are added in index
    order and written back as ``DEPENDENT`` if they turn out dependent. Rows
    already marked ``DEPENDENT`` are tested again and rejoin with their active
    code if they are independent on this face. Returns ``OK``, ``BREAKDOWN``
    (``H[F,F] + ρI`` is not positive definite) or ``INVALID`` (κ free with the
    ``H`` metric).
    """
    hm = H.shape[0] > 0
    n1 = w.W.shape[0]
    for i in range(n1):
        w.pos[i] = -1
    for j in range(w.rpos.shape[0]):
        w.rpos[j] = -1
    nF = 0
    for i in range(n1):
        if w.ws[i] == FREE:
            if hm and i >= H.shape[0]:
                w.cnt[NF] = 0
                w.cnt[K] = 0
                return INVALID
            w.perm[nF] = i
            w.pos[i] = nF
            nF += 1
    w.cnt[NF] = nF
    w.cnt[K] = 0
    if hm and k.chol_inplace(H, w.perm, nF, rho, w.W) != 0:
        return BREAKDOWN
    for j in range(A.shape[0]):
        c = w.ws[n1 + j]
        if row_active(c) or c == WS_DEPENDENT:
            code = _add_row(A, w, j, tau, hm)
            if code == DEPENDENT:
                w.ws[n1 + j] = WS_DEPENDENT
            elif code != OK:
                return code
            elif c == WS_DEPENDENT:
                w.ws[n1 + j] = _active_code(w, j)
    w.cnt[REFACTS] += 1
    w.cnt[SINCE_REFACT] = 0
    return OK


@jit
def transition(H: FloatArray, A: FloatArray, w: Workspace, rho: float, tau: float) -> int:
    """Move the factor to the face described by ``w.ws``.

    Applies the differences through the four update operations (rows out,
    variables fixed, variables freed, rows in, so dependency is tested on the
    final face), or calls :func:`reset` when there are more than
    ``max(1, (nF + K) // 4)`` changes or an update breaks down.
    """
    n1 = w.W.shape[0]
    m = A.shape[0]
    changes = 0
    for i in range(n1):
        if (w.ws[i] == FREE) != (w.pos[i] >= 0):
            changes += 1
    for j in range(m):
        if row_active(w.ws[n1 + j]) != (w.rpos[j] >= 0):
            changes += 1
    if changes == 0:
        return OK
    limit = (w.cnt[NF] + w.cnt[K]) // 4
    if limit < 1:
        limit = 1
    if changes > limit:
        return reset(H, A, w, rho, tau)
    grown = 0  # variables freed and rows removed: each may make one DEPENDENT row independent
    for q in range(w.cnt[K] - 1, -1, -1):
        j = w.rows[q]
        if not row_active(w.ws[n1 + j]):
            remove_row(H, w, j)
            grown += 1
    for i in range(n1):
        if w.ws[i] != FREE and w.pos[i] >= 0 and fix_var(H, w, i, tau) != OK:
            return reset(H, A, w, rho, tau)
    for i in range(n1):
        if w.ws[i] == FREE and w.pos[i] < 0:
            if free_var(H, A, w, i, rho) != OK:
                return reset(H, A, w, rho, tau)
            grown += 1
    for j in range(m):
        if row_active(w.ws[n1 + j]) and w.rpos[j] < 0:
            code = add_row(H, A, w, j, tau)
            if code == DEPENDENT:
                w.ws[n1 + j] = WS_DEPENDENT
            elif code != OK:
                return reset(H, A, w, rho, tau)
    if grown > 0:
        _retest_dependent(H, A, w, tau, grown)
    return OK


@jit
def _refine_projection(w: Workspace, nF: int, kk: int) -> None:
    """Project ``d`` once more onto the null space of the active rows (identity metric).

    The projection goes through the normal equations, so ``Ā d`` keeps an
    error of ``eps·κ`` relative to ``|d|``. An LP step has no length cap, and
    that error would accumulate as drift in the active rows over a long step.
    One correction ``d ← d − X (XᵀX)⁻¹ Xᵀ d`` brings it to ``eps`` (the
    "twice is enough" rule); ``λ`` takes the same correction.
    """
    W = w.W
    d = w.d
    t = w.dy  # scratch of size m ≥ kk, rebuilt by the ratio test
    xt = w.w  # scratch of size ≥ nF; the right-hand side is no longer needed
    k.gemv_xt(W, nF, kk, d, t)
    k.trsv_upper_t(w.RS, kk, t)
    k.trsv_upper(w.RS, kk, t)
    k.gemv_x(W, nF, kk, t, xt)
    for r in range(nF):
        d[r] -= xt[r]
    for q in range(kk):
        w.lam[q] += t[q]


@jit
def solve(H: FloatArray, A: FloatArray, w: Workspace) -> None:
    """Newton direction on the face from the gradient ``w.g`` (by variable).

    Writes, by factor position: ``w.d`` (direction with ``Ā d = 0`` minimizing
    the quadratic model), ``w.hd`` (``(H + ρI) d`` on ``F``, equal to
    ``−g_F − Āᵀλ``; ``d`` itself in the identity metric) and ``w.lam`` (the
    multipliers of the active rows).
    """
    hm = H.shape[0] > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    g = w.g
    ww = w.w
    d = w.d
    for r in range(nF):
        ww[r] = -g[w.perm[r]]
    if hm:
        k.trsv_upper_t(W, nF, ww)
    lam = w.lam
    if kk > 0:
        k.gemv_xt(W, nF, kk, ww, lam)
        k.trsv_upper_t(w.RS, kk, lam)
        k.trsv_upper(w.RS, kk, lam)
        k.gemv_x(W, nF, kk, lam, d)
        for r in range(nF):
            d[r] = ww[r] - d[r]
        _refine_projection(w, nF, kk)
    else:
        for r in range(nF):
            d[r] = ww[r]
    if hm:
        k.trsv_upper(W, nF, d)
        hd = w.hd
        for r in range(nF):
            hd[r] = -g[w.perm[r]]
        for q in range(kk):
            lq = lam[q]
            row = w.rows[q]
            for r in range(nF):
                hd[r] -= A[row, w.perm[r]] * lq
    else:
        for r in range(nF):
            w.hd[r] = d[r]


@jit
def restore(H: FloatArray, A: FloatArray, w: Workspace) -> bool:
    """Move ``x`` back onto the bounds of the active rows of the factor (no allocation).

    Rows activated within the Harris tolerance, and the rounding of long steps,
    leave ``Ā x`` off the bounds ``b̄``. The correction ``δ`` of least ``H̄``-norm with
    ``Ā δ = b̄ − Ā x`` is ``δ = H̄⁻¹Āᵀ(Ā H̄⁻¹Āᵀ)⁻¹(b̄ − Ā x) = R⁻¹ X (R_SᵀR_S)⁻¹(b̄ − Ā x)``,
    one solve with the factor. Free variables are clipped into their box
    afterwards (the correction is of the size of the tolerance). ``w.y`` is not
    updated: the caller recomputes it. Returns ``False``, and leaves ``x`` alone,
    if every row is already on its bound to within the rounding of ``A_j x``.
    """
    nF = w.cnt[NF]
    kk = w.cnt[K]
    if kk == 0:
        return False
    n1 = w.W.shape[0]
    eps = k.eps_of(w.W)
    t = w.t
    off = False
    for q in range(kk):
        j = w.rows[q]
        b = w.ubA[j] if w.ws[n1 + j] == UPPER else w.lbA[j]
        s = 0.0
        size = abs(b)
        for i in range(n1):
            a = A[j, i] * w.x[i]
            s += a
            size += abs(a)
        t[q] = b - s
        if abs(t[q]) > 4.0 * eps * size:
            off = True
    if not off:
        return False
    k.trsv_upper_t(w.RS, kk, t)
    k.trsv_upper(w.RS, kk, t)
    v = w.w
    k.gemv_x(w.W, nF, kk, t, v)
    if H.shape[0] > 0:
        k.trsv_upper(w.W, nF, v)
    for r in range(nF):
        i = w.perm[r]
        xi = w.x[i] + v[r]
        if xi < w.lb[i]:
            xi = w.lb[i]
        elif xi > w.ub[i]:
            xi = w.ub[i]
        w.x[i] = xi
    return True


@jit
def invalidate(w: Workspace) -> None:
    """Forget the factor (empty face), e.g. after the metric or the columns of ``A`` changed.

    The next :func:`transition` rebuilds it from ``ws``.
    """
    for i in range(w.pos.shape[0]):
        w.pos[i] = -1
    for j in range(w.rpos.shape[0]):
        w.rpos[j] = -1
    w.cnt[NF] = 0
    w.cnt[K] = 0
    w.cnt[SINCE_REFACT] = 0


@jit
def noise_level(H: FloatArray, w: Workspace) -> float:
    """Relative size of the rounding noise in ``A d`` for a direction from :func:`solve`.

    ``16·eps·max(1, κ_R², κ_S²)``, where ``κ_R`` and ``κ_S`` are the diagonal
    ratios of ``R`` and ``R_S`` (lower bounds of their condition numbers). The
    direction is ``H̄⁻¹`` applied to the gradient, and ``Ā d = 0`` is enforced
    through the Schur complement, whose conditioning is that of ``R_S``
    squared. Rows whose ``|A_j d|`` is below this fraction of the size of its
    terms do not move (ROADMAP §7.5).
    """
    kr = k.diag_ratio(w.W, w.cnt[NF]) if H.shape[0] > 0 else 1.0
    ks = k.diag_ratio(w.RS, w.cnt[K])
    c = max(1.0, kr * kr, ks * ks)
    return 16.0 * k.eps_of(w.W) * c
