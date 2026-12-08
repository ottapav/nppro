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

import numpy as np

from nppro._core import kernels as k
from nppro._core._jit import FALSE, PROFILE, TRACE, TRUE, clock, jit, plain_int
from nppro._core.workspace import DEPENDENT as WS_DEPENDENT
from nppro._core.workspace import (
    FIXED,
    FREE,
    LOWER,
    N_PARTS,
    NF,
    REFACTS,
    ROW_BLOCK,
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


# Parts of transition timed with NPPRO_PROFILE=1 (indices into workspace.PROFILE_PARTS).
P_FIX, P_FREE, P_ADD, P_REMOVE, P_RETEST = map(plain_int, range(15, 20))  # see engine.P_*
NO_COLS = plain_int(0)  # empty column range of givens_sweep (int64: see engine.P_*)


@jit
def timer_start() -> float:
    """Start a timer (``NPPRO_PROFILE=1``; otherwise compiled to nothing)."""
    if PROFILE:
        return clock()
    return 0.0


@jit
def timer_stop(w: Workspace, part: int, t0: float) -> None:
    """Add the time since ``t0`` and one call to ``part`` of ``w.prof`` (``NPPRO_PROFILE=1``)."""
    if PROFILE:
        w.prof[part] += clock() - t0
        w.prof[N_PARTS + part] += 1.0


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
    eps = k.machine_eps(W)
    if w.moved[j] != 0 and kk > 0:  # proven independent (rules.activate_rows)
        tol2 = k.evidenced_tol2(k.diag_ratio(w.RS, kk), eps)
    else:
        tol2 = k.dependent_tol2(w.RS, kk, tau, eps)
    if not (rho2 > tol2 * zz):
        if TRACE and w.moved[j] != 0:
            print("ADD reject moved", j, "rho2/zz", rho2 / zz, "tol2", tol2, "K", kk)
        if w.moved[j] > 0:
            w.moved[j] = -1  # measured dependent on this face (rules.max_step_rows)
        return DEPENDENT
    w.moved[j] = 0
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
def _sym(S: FloatArray, i: int, j: int) -> float:
    """``S[i, j]`` of a symmetric matrix of which the upper triangle is stored."""
    return float(S[i, j] if i <= j else S[j, i])


@jit
def _sym_set(S: FloatArray, i: int, j: int, value: float) -> None:
    """Set ``S[i, j]`` (and so ``S[j, i]``) of a symmetric matrix stored as its upper triangle."""
    if i <= j:
        S[i, j] = value
    else:
        S[j, i] = value


@jit
def _add_rows(A: FloatArray, w: Workspace, tau: float, hm: bool, retest: bool, budget: int) -> int:
    """Insert candidate rows into the factor in index order, ``ROW_BLOCK`` at a time.

    Candidates are the ``DEPENDENT`` rows (``retest``) or every active and ``DEPENDENT``
    row (rebuild, empty ``X``).
    The result is that of :func:`_add_row` called for each candidate in turn: the same
    vectors ``z = R⁻ᵀ āᵀ`` and ``t = R_S⁻ᵀ Xᵀ z``, the same
    pivot ``‖z‖² − ‖t‖²`` against the same threshold ``dependent_tol2·‖z‖²``. A block of rows
    is organized as level-3 work: one pass over ``R`` solves for all its ``z``, one pass
    over ``X`` forms all its ``t``, and the rank tests are the pivots of a Cholesky
    factorization of the block's Schur complement ``ZᵀZ − TᵀT`` in which a rejected
    column (a dependent row) is skipped. ``Z``, ``T`` and the Schur complement live in
    the contiguous buffers ``zb``, ``tb``, ``sb`` (columns of ``W`` are a page apart: the
    block's rows would cost a TLB miss each); accepted columns are then written into the
    factor, rejected ones marked ``DEPENDENT``;
    rows that were ``DEPENDENT`` and join get their active code. At most ``budget`` rows
    join. Returns the number that joined.
    """
    W = w.W
    RS = w.RS
    n1 = W.shape[0]
    p = RS.shape[0]
    m = A.shape[0]
    nF = w.cnt[NF]
    eps = k.machine_eps(W)
    t2 = tau * tau
    joined = 0
    j = 0
    while j < m and joined < budget:
        K0 = w.cnt[K]
        room = min(ROW_BLOCK, p - K0)
        b = 0
        while j < m and b < max(room, 1):
            c = w.ws[n1 + j]
            if c == WS_DEPENDENT or (not retest and row_active(c)):
                if room == 0:  # K = p: the rows already span every direction
                    w.ws[n1 + j] = WS_DEPENDENT
                else:
                    w.rows[K0 + b] = j
                    b += 1
            j += 1
        if b == 0:
            continue
        zb = w.zb
        tb = w.tb
        sb = w.sb
        # Z = R⁻ᵀ Āᵀ for the block, in the contiguous buffer zb (one forward substitution
        # for all columns; R is read once per block)
        for r in range(nF):
            pr = w.perm[r]
            for c in range(b):
                zb[r, c] = A[w.rows[K0 + c], pr]
        if hm:
            for i in range(nF):
                inv = 1.0 / W[i, i]
                zi = zb[i]
                for c in range(b):
                    zi[c] *= inv
                rowi = W[i]
                for r in range(i + 1, nF):
                    rir = rowi[r]
                    if rir != 0.0:
                        zr = zb[r]
                        for c in range(b):
                            zr[c] -= rir * zi[c]
        # T = R_S⁻ᵀ Xᵀ Z in tb (X is read once per block)
        for q in range(K0):
            for c in range(b):
                tb[q, c] = 0.0
        for r in range(nF):
            zr = zb[r]
            for q in range(K0):
                x = W[r, n1 + q]
                if x != 0.0:
                    tq = tb[q]
                    for c in range(b):
                        tq[c] += x * zr[c]
        for q in range(K0):
            inv = 1.0 / RS[q, q]
            for c in range(b):
                tb[q, c] *= inv
            for q2 in range(q + 1, K0):
                v = RS[q, q2]
                if v != 0.0:
                    for c in range(b):
                        tb[q2, c] -= v * tb[q, c]
        # Schur complement S = ZᵀZ − TᵀT of the block (upper triangle) and ‖z‖², each sum
        # in the order of the column-wise formula
        for c in range(b):
            for c2 in range(c, b):
                sb[c, c2] = 0.0
        for r in range(nF):
            for c in range(b):
                zc = zb[r, c]
                if zc != 0.0:
                    for c2 in range(c, b):
                        sb[c, c2] += zc * zb[r, c2]
        for c in range(b):
            w.u[c] = sb[c, c]  # ‖z_c‖²
        for q in range(K0):
            for c in range(b):
                tc = tb[q, c]
                if tc != 0.0:
                    for c2 in range(c, b):
                        sb[c, c2] -= tc * tb[q, c2]
        # Pivoted Cholesky of S (rank-revealing): each step takes, among the columns left,
        # the one with the largest relative pivot S_cc/‖z_c‖², and tests it as _add_row
        # does (a failed column is dependent; one with a lower floor may still pass,
        # kernels.evidenced_tol2). Which rows of a
        # nearly dependent set join the factor is decided by conditioning, not by their
        # index (as QR with column pivoting). v[c] = order of acceptance + 1, 0: dependent;
        # v[c] = -1: still a candidate. sb is symmetric, upper triangle stored: _sym.
        dmax = 0.0
        dmin = 0.0
        if K0 > 0:
            dmax = RS[0, 0]
            dmin = RS[0, 0]
            for q in range(1, K0):
                dmax = max(dmax, RS[q, q])
                dmin = min(dmin, RS[q, q])
        for c in range(b):
            w.v[c] = -1.0
        kk = K0
        accepted = 0
        while joined < budget:
            best = -1
            ratio = 0.0
            for c in range(b):
                if w.v[c] < 0.0 and w.u[c] > 0.0:
                    rc = sb[c, c] / w.u[c]
                    if best < 0 or rc > ratio:
                        best = c
                        ratio = rc
            if best < 0:
                break
            c = best
            piv = sb[c, c]
            if kk == 0:
                dep2 = t2
            elif w.moved[w.rows[K0 + c]] > 0:  # blocked a step (rules.activate_rows)
                dep2 = k.evidenced_tol2(dmax / dmin, eps)
            else:
                dep2 = k.dependent_tol2_from_kappa(dmax / dmin, tau, eps)
            if not (piv > dep2 * w.u[c]):
                w.v[c] = 0.0  # dependent; a candidate with a lower floor may still pass
                continue
            w.moved[w.rows[K0 + c]] = 0
            d = math.sqrt(piv)
            sb[c, c] = d
            if kk == 0:
                dmax = d
                dmin = d
            else:
                dmax = max(dmax, d)
                dmin = min(dmin, d)
            kk += 1
            joined += 1
            accepted += 1
            w.v[c] = float(accepted)
            inv = 1.0 / d
            for x in range(b):
                if w.v[x] < 0.0:
                    _sym_set(sb, c, x, _sym(sb, c, x) * inv)
            for x in range(b):
                if w.v[x] < 0.0:
                    lx = _sym(sb, c, x)
                    if lx != 0.0:
                        for y in range(x, b):
                            if w.v[y] < 0.0:
                                sb[x, y] -= lx * _sym(sb, c, y)
        # write the accepted columns into the factor at positions K0, K0+1, ... in the order
        # of acceptance (the candidate rows are read from tmp: rows[K0:] is overwritten)
        for c in range(b):
            w.tmp[c] = float(w.rows[K0 + c])
        for a in range(accepted):
            c = -1
            for x in range(b):
                if w.v[x] == float(a + 1):
                    c = x
            row = int(w.tmp[c])
            for r in range(nF):
                W[r, n1 + K0 + a] = zb[r, c]
            for q in range(K0):
                RS[q, K0 + a] = tb[q, c]
            for x in range(b):
                o = w.v[x]
                if o >= 1.0 and o < float(a + 1):
                    RS[K0 + int(o) - 1, K0 + a] = _sym(sb, x, c)
            RS[K0 + a, K0 + a] = sb[c, c]
            w.rows[K0 + a] = row
            w.rpos[row] = K0 + a
            if w.ws[n1 + row] == WS_DEPENDENT or retest:
                w.ws[n1 + row] = _active_code(w, row)
        for c in range(b):
            if w.v[c] < 1.0:
                row = int(w.tmp[c])
                w.ws[n1 + row] = WS_DEPENDENT
                if w.moved[row] > 0:
                    w.moved[row] = -1  # measured dependent on this face (rules.max_step_rows)
        w.cnt[K] = K0 + accepted
    return joined


@jit
def _forget_measured(w: Workspace) -> None:
    """Drop the dependencies measured on the current face (``w.moved < 0``).

    A row in the span of the factor rows stays in it when rows are added or variables
    fixed; only a growing face (a variable freed, a row removed) can make it independent.
    """
    for j in range(w.moved.shape[0]):
        if w.moved[j] < 0:
            w.moved[j] = 0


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
    joined = _add_rows(A, w, tau, H.shape[0] > 0, TRUE, budget)
    for _ in range(joined):
        _count(w)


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
    k.givens_sweep(w.RS, q, kk - 1, kk - 1, w.RS, NO_COLS, NO_COLS)
    w.rpos[j] = -1
    for qq in range(q, kk - 1):
        jj = w.rows[qq + 1]
        w.rows[qq] = jj
        w.rpos[jj] = qq
    w.cnt[K] = kk - 1
    _count(w)
    return OK


@jit
def remove_rows(w: Workspace) -> int:
    """Release every factor row whose working-set code is no longer active, in one pass.

    The result is that of :func:`remove_row` for each such row in decreasing factor
    position: ``R_S`` gets the same column deletions and Givens sweeps in the same order,
    and ``X`` loses the same columns. The columns of ``X`` are compacted in one pass over
    ``W`` instead of one shift per removed row. Returns the number of removed rows.
    """
    W = w.W
    c0 = W.shape[0]
    nF = w.cnt[NF]
    kk0 = w.cnt[K]
    keep = w.u  # scratch of size p: 1 for a kept column
    removed = 0
    kk = kk0
    for q in range(kk0 - 1, -1, -1):
        j = w.rows[q]
        if row_active(w.ws[c0 + j]):
            keep[q] = 1.0
            continue
        keep[q] = 0.0
        k.delete_col_triu(w.RS, q, kk)
        k.givens_sweep(w.RS, q, kk - 1, kk - 1, w.RS, NO_COLS, NO_COLS)
        kk -= 1
        removed += 1
        _count(w)
    if removed == 0:
        return 0
    for r in range(nF):
        a = 0
        for q in range(kk0):
            if keep[q] != 0.0:
                W[r, c0 + a] = W[r, c0 + q]
                a += 1
    a = 0
    for q in range(kk0):
        j = w.rows[q]
        if keep[q] != 0.0:
            w.rows[a] = j
            w.rpos[j] = a
            a += 1
        else:
            w.rpos[j] = -1
    w.cnt[K] = kk
    return removed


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
    if (
        kk > 0
        and k.chol_downdate(
            w.RS, kk, t, w.u, w.v, k.dependent_tol2(w.RS, kk, tau, k.machine_eps(W))
        )
        != 0
    ):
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
        if not (d0 > 0.0 and v2 > k.machine_eps(W) * d0):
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
        k.chol_update(w.RS, kk, t)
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
    nF = np.int64(0)  # not a literal: chol_inplace below compiles once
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
    if hm and k.chol_inplace(H, w.perm, nF, rho, w.W) != 0:  # type: ignore[arg-type]
        return BREAKDOWN
    _add_rows(A, w, tau, hm, FALSE, A.shape[0] + 1)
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
        _forget_measured(w)
        return reset(H, A, w, rho, tau)
    grown = 0  # variables freed and rows removed: each may make one DEPENDENT row independent
    t0 = timer_start()
    grown += remove_rows(w)
    timer_stop(w, P_REMOVE, t0)
    for i in range(n1):
        if w.ws[i] != FREE and w.pos[i] >= 0:
            t0 = timer_start()
            code = fix_var(H, w, i, tau)
            timer_stop(w, P_FIX, t0)
            if code != OK:
                return reset(H, A, w, rho, tau)
    for i in range(n1):
        if w.ws[i] == FREE and w.pos[i] < 0:
            t0 = timer_start()
            code = free_var(H, A, w, i, rho)
            timer_stop(w, P_FREE, t0)
            if code != OK:
                return reset(H, A, w, rho, tau)
            grown += 1
    if grown > 0:
        _forget_measured(w)
    for j in range(m):
        if row_active(w.ws[n1 + j]) and w.rpos[j] < 0:
            t0 = timer_start()
            code = add_row(H, A, w, j, tau)
            timer_stop(w, P_ADD, t0)
            if code == DEPENDENT:
                w.ws[n1 + j] = WS_DEPENDENT
            elif code != OK:
                return reset(H, A, w, rho, tau)
    if grown > 0:
        t0 = timer_start()
        _retest_dependent(H, A, w, tau, grown)
        timer_stop(w, P_RETEST, t0)
    return OK


@jit
def newton_direction(H: FloatArray, A: FloatArray, w: Workspace) -> None:
    """Newton direction on the face from the gradient ``w.g`` (by variable).

    Writes, by factor position: ``w.d`` (direction with ``Ā d = 0`` minimizing
    the quadratic model), ``w.hd`` (``(H + ρI) d`` on ``F``, equal to
    ``−g_F − Āᵀλ``; ``d`` itself in the identity metric) and ``w.lam`` (the
    multipliers of the active rows).

    With ``ŵ = R⁻ᵀ(−g_F)``: ``λ = (XᵀX)⁻¹Xᵀŵ``, ``d̃ = ŵ − Xλ``, one more projection
    of ``d̃`` onto the null space of ``Xᵀ`` ("twice is enough": the projection goes
    through the normal equations, so ``Xᵀd̃`` keeps an error of ``eps·κ`` that an LP step
    of unbounded length would turn into drift; ``λ`` takes the same correction), and
    ``d = R⁻¹d̃``. The work is organized as three passes over the rows of ``W = [R | X]``,
    which at the sizes of interest does not fit in the cache: forward substitution
    with ``Xᵀŵ`` accumulated alongside, ``d̃`` with ``Xᵀd̃`` alongside, and back
    substitution with the correction ``X t`` inside. Each entry is computed with the
    same operations in the same order as by the separate kernels.
    """
    hm = H.shape[0] > 0
    W = w.W
    c0 = W.shape[0]
    nF = w.cnt[NF]
    kk = w.cnt[K]
    g = w.g
    ww = w.w
    d = w.d
    lam = w.lam
    t = w.dy  # scratch of size m ≥ kk, rebuilt by the ratio test
    for r in range(nF):
        ww[r] = -g[w.perm[r]]
    for q in range(kk):
        lam[q] = 0.0
    # pass 1: ŵ = R⁻ᵀ(−g_F) (row axpy form) and Xᵀŵ
    for i in range(nF):
        if hm:
            wi = ww[i] / W[i, i]
            ww[i] = wi
            rowi = W[i, i + 1 : nF]
            tail = ww[i + 1 : nF]
            for j in range(tail.shape[0]):
                tail[j] -= rowi[j] * wi
        else:
            wi = ww[i]
        xi = W[i, c0 : c0 + kk]
        lk = lam[:kk]
        for q in range(xi.shape[0]):
            lk[q] += xi[q] * wi
    if kk > 0:
        k.trsv_upper_t(w.RS, kk, lam)
        k.trsv_upper(w.RS, kk, lam)
        # pass 2: d̃ = ŵ − Xλ and Xᵀd̃
        for q in range(kk):
            t[q] = 0.0
        i = 0
        while i + 3 < nF:  # four rows at a time: independent sums, each in its order
            x0 = W[i, c0 : c0 + kk]
            x1 = W[i + 1, c0 : c0 + kk]
            x2 = W[i + 2, c0 : c0 + kk]
            x3 = W[i + 3, c0 : c0 + kk]
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            s3 = 0.0
            for q in range(kk):
                lq = lam[q]
                s0 += x0[q] * lq
                s1 += x1[q] * lq
                s2 += x2[q] * lq
                s3 += x3[q] * lq
            d0 = ww[i] - s0
            d1 = ww[i + 1] - s1
            d2 = ww[i + 2] - s2
            d3 = ww[i + 3] - s3
            d[i] = d0
            d[i + 1] = d1
            d[i + 2] = d2
            d[i + 3] = d3
            for q in range(kk):
                tq = t[q] + x0[q] * d0
                tq += x1[q] * d1
                tq += x2[q] * d2
                t[q] = tq + x3[q] * d3
            i += 4
        for i2 in range(i, nF):
            xi = W[i2, c0 : c0 + kk]
            s = 0.0
            for q in range(kk):
                s += xi[q] * lam[q]
            di = ww[i2] - s
            d[i2] = di
            for q in range(kk):
                t[q] += xi[q] * di
        k.trsv_upper_t(w.RS, kk, t)
        k.trsv_upper(w.RS, kk, t)
        for q in range(kk):
            lam[q] += t[q]
    else:
        for i in range(nF):
            d[i] = ww[i]
    # pass 3: d = R⁻¹(d̃ − X t) (back substitution, row dot form)
    for i in range(nF - 1, -1, -1):
        s = d[i]
        if kk > 0:
            xt = 0.0
            xi = W[i, c0 : c0 + kk]
            for q in range(xi.shape[0]):
                xt += xi[q] * t[q]
            s -= xt
        if hm:
            for j in range(i + 1, nF):
                s -= W[i, j] * d[j]
            s /= W[i, i]
        d[i] = s
    if hm:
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
    eps = k.machine_eps(w.W)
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
    return 16.0 * k.machine_eps(w.W) * c
