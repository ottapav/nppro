"""The face factor ``W = [R | X]`` with ``R_S`` and its operations (ROADMAP §4, §7.4).

The face is described by the free variables ``F`` (``perm[:nF]``) and the
independent active affine rows (``rows[:K]``). With ``H̄ = H[F,F] + ρI`` and
``Ā = A[rows, F]`` the factor stores

* ``R``  (``nF × nF`` upper triangular), ``RᵀR = H̄``,
* ``X``  (``nF × K``), ``RᵀX = Āᵀ`` (``X = R⁻ᵀĀᵀ``), sharing its rows with ``R``,
* ``RS`` (``K × K`` upper triangular), ``RSᵀRS = XᵀX = Ā H̄⁻¹ Āᵀ``.

When ``H`` has no rows (shape ``(0, 0)``) the metric is the identity: ``R ≡ I``
is not stored, ``X = Āᵀ``, and all steps that involve ``R`` are skipped.

The working set ``w.ws`` is the single source of truth about which constraints are
active and at which bound (``LOWER``, ``UPPER``, ``FIXED``; ``FREE`` = inactive); it is
coupled to the iterate: an active constraint sits at that bound of ``x``
(``invariants.check``). The factor is derived from it: the independent active rows, chosen
canonically (:func:`_add_rows`), are in the factor (``rpos >= 0``); the other active rows
are *dependent*: they keep their code and their bound, have no multiplier, and ``w.dep``
says what was measured about them on this face (``workspace.DEP_*``). When the face grows
(a variable freed, a row removed) a dependent row may become independent; :func:`transition`
and :func:`reset` re-test it. The four update operations change the factor only.

All functions return a status code and never allocate.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from nppro._core import kernels as k
from nppro._core._jit import PROFILE, clock, jit, plain_int
from nppro._core.workspace import (
    DEP_BLOCKED,
    DEP_FLOOR,
    DEP_MEASURED,
    DEP_NONE,
    DEP_PROVEN,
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

type DepArray = NDArray[np.int8]

# Return codes.
OK: int = 0
DEPENDENT: int = 1  # add_row: the row lies in the span of the factor rows (factor unchanged)
BREAKDOWN: int = 2  # numerical failure: the caller must call reset()
INVALID: int = 3  # the requested change does not match the factor state


@jit
def row_active(code: int) -> bool:
    """Return True for the working-set codes of an active affine row."""
    return code in (LOWER, UPPER, FIXED)


@jit
def wants_factor(code: int, dep: int) -> bool:
    """Whether a row with working-set ``code`` and ``dep`` is a candidate for the factor.

    Scalar arguments, not the workspace: helpers called once per row must not take the
    ``Workspace`` tuple, which numba passes by value (about 45 array descriptors).
    """
    return row_active(code) and dep in (DEP_NONE, DEP_BLOCKED, DEP_PROVEN)


@jit
def _reject(w: Workspace, j: int) -> None:
    """Record that active row ``j`` was found dependent on this face."""
    d = w.dep[j]
    w.dep[j] = DEP_MEASURED if d in (DEP_BLOCKED, DEP_PROVEN) else max(d, DEP_FLOOR)


@jit
def forget_measured(w: Workspace) -> None:
    """Forget the measured dependencies: the face grew, those rows may be independent now."""
    for j in range(w.dep.shape[0]):
        if w.dep[j] == DEP_MEASURED:
            w.dep[j] = DEP_FLOOR


@jit
def any_measured(dep: DepArray) -> bool:
    """Whether some row is ``DEP_MEASURED`` (the array alone: cheap to call every iteration)."""
    for j in range(dep.shape[0]):  # noqa: SIM110  (a loop: no generator, no allocation)
        if dep[j] == DEP_MEASURED:
            return True
    return False


@jit
def prove(H: FloatArray, A: FloatArray, w: Workspace, noise: float) -> int:
    """Check the rows measured dependent against the direction ``d`` of :func:`newton_direction`.

    A row is measured dependent (``DEP_MEASURED``) when its pivot is below the rounding
    floor ``16·eps·κ``: on an ill-conditioned face that means the pivot cannot be told from
    0, not that it is 0. The direction tells: if ``A_j = Σ c_q A_q`` over the factor rows,
    then ``A_j d = Σ c_q (A_q d)``, the error of ``d`` on the factor rows carried over. ``c``
    is the least-squares solution ``R_S⁻¹R_S⁻ᵀXᵀR⁻ᵀa_j`` (exact for a dependent row), and a
    motion ``A_j d − Σ c_q A_q d`` beyond the noise of both products (``noise`` times the
    sizes of their terms, ``noise_level``) is the row's own: it is not in the span. Such a
    row becomes ``DEP_PROVEN`` and joins the factor under the rounding test of its pivot
    alone (``_add_rows``); ignored, the step would carry it past its bound. Only rows that
    move are solved for (one solve with the factor each). Returns the number proven.
    """
    nF = w.cnt[NF]
    kk = w.cnt[K]
    hm = H.shape[0] > 0
    z = w.w  # scratch (position-indexed), free after the direction
    c = w.t
    e = w.u  # A_q d of the factor rows, computed once when needed
    ea = w.v  # sizes of their terms
    have_e = False
    proven = 0
    for j in range(A.shape[0]):
        if w.dep[j] != DEP_MEASURED or w.rpos[j] >= 0:
            continue
        s = 0.0
        sa = 0.0
        for r in range(nF):
            t = A[j, w.perm[r]] * w.d[r]
            s += t
            sa += abs(t)
        if abs(s) <= noise * sa:
            continue  # not moving
        if not have_e:
            for q in range(kk):
                row = w.rows[q]
                eq = 0.0
                eqa = 0.0
                for r in range(nF):
                    t = A[row, w.perm[r]] * w.d[r]
                    eq += t
                    eqa += abs(t)
                e[q] = eq
                ea[q] = eqa
            have_e = True
        for r in range(nF):
            z[r] = A[j, w.perm[r]]
        if hm:
            k.trsv_upper_t(w.W, nF, z)
        k.gemv_xt(w.W, nF, kk, z, c)
        k.trsv_upper_t(w.RS, kk, c)
        k.trsv_upper(w.RS, kk, c)
        carried = 0.0
        size = sa
        for q in range(kk):
            carried += c[q] * e[q]
            size += abs(c[q]) * ea[q]
        if abs(s - carried) > noise * size:
            w.dep[j] = DEP_PROVEN
            proven += 1
    return proven


# Parts of transition timed with NPPRO_PROFILE=1 (indices into workspace.PROFILE_PARTS).
P_FIX, P_FREE, P_ADD, P_REMOVE, P_RETEST = map(plain_int, range(15, 20))  # see engine.P_*
# Candidate classes of _add_rows, in the order every path inserts them (numpy scalars: see
# engine.P_*): the rows of the factor before a rebuild (w.order, kept in their order), the
# rows that became active (pivoted), the DEPENDENT rows (pivoted).
ROWS_KEPT, ROWS_NEW, ROWS_DEPENDENT = map(plain_int, range(3))
NO_COUNT = plain_int(0)  # the count argument of the classes other than ROWS_KEPT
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
    if not (rho2 > k.dependent_tol2(w.RS, kk, tau, k.machine_eps(W)) * zz):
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
def _add_rows(
    A: FloatArray, w: Workspace, tau: float, hm: bool, kind: int, budget: int, count: int
) -> int:
    """Insert one class of candidate rows into the factor, ``ROW_BLOCK`` at a time.

    ``kind`` is ``ROWS_KEPT`` (the ``count`` rows in ``w.order`` that are still active, in
    that order: the factor before a rebuild), ``ROWS_NEW`` (active rows not in the factor)
    or ``ROWS_DEPENDENT``. The last two are inserted rank-revealing, largest relative pivot
    first, so which rows of a nearly dependent set join the factor is decided by
    conditioning; every path (``transition``, ``reset``) inserts the classes in this order,
    so an updated factor and a rebuilt one choose the same rows.
    For a candidate order, the result is that of :func:`_add_row` called for each in turn: the same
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
    pivot = kind != ROWS_KEPT
    end = count if kind == ROWS_KEPT else m
    joined = 0
    idx = 0
    while idx < end and joined < budget:
        K0 = w.cnt[K]
        room = min(ROW_BLOCK, p - K0)
        b = 0
        while idx < end and b < max(room, 1):
            j = w.order[idx] if kind == ROWS_KEPT else idx
            idx += 1
            candidate = row_active(w.ws[n1 + j]) and w.rpos[j] < 0
            if kind == ROWS_NEW:
                candidate = candidate and wants_factor(w.ws[n1 + j], w.dep[j])
            elif kind == ROWS_DEPENDENT:
                candidate = candidate and not wants_factor(w.ws[n1 + j], w.dep[j])
            if candidate:
                if room == 0:  # K = p: the rows already span every direction
                    _reject(w, j)
                else:
                    w.rows[K0 + b] = j
                    b += 1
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
        # does (per row: a blocked row has the lower evidenced floor). Which rows of a
        # nearly dependent set join the factor is decided by conditioning, not by their
        # index (as QR with column pivoting). v[c] = order of acceptance + 1, 0: dependent;
        # v[c] = -1: still a candidate. sb is symmetric, upper triangle stored: S[i, j] is
        # sb[min(i, j), max(i, j)].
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
            best = b  # none yet
            ratio = 0.0
            for c in range(b):
                if w.v[c] < 0.0 and w.u[c] > 0.0:
                    rc = sb[c, c] / w.u[c]
                    if best == b or (pivot and rc > ratio):
                        best = c
                        ratio = rc
            if best == b:
                break
            c = best
            piv = sb[c, c]
            if kk == 0:
                dep2 = t2
            elif w.dep[w.rows[K0 + c]] == DEP_BLOCKED:  # evidence: it blocked a step
                dep2 = k.evidenced_tol2(dmax / dmin, eps)
            elif w.dep[w.rows[K0 + c]] == DEP_PROVEN:  # proof: the direction moves it (prove)
                dep2 = eps
            else:
                dep2 = k.dependent_tol2_from_kappa(dmax / dmin, tau, eps)
            if not (piv > dep2 * w.u[c]):
                w.v[c] = 0.0  # dependent; a column with a lower floor may still pass
                continue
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
                    sb[min(c, x), max(c, x)] = sb[min(c, x), max(c, x)] * inv
            for x in range(b):
                if w.v[x] < 0.0:
                    lx = sb[min(c, x), max(c, x)]
                    if lx != 0.0:
                        for y in range(x, b):
                            if w.v[y] < 0.0:
                                sb[x, y] -= lx * sb[min(c, y), max(c, y)]
        # write the accepted columns into the factor at positions K0, K0+1, ... in the order
        # of acceptance (the candidate rows are read from tmp: rows[K0:] is overwritten)
        for c in range(b):
            w.tmp[c] = float(w.rows[K0 + c])
        for a in range(accepted):
            c = b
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
                    RS[K0 + int(o) - 1, K0 + a] = sb[min(x, c), max(x, c)]
            RS[K0 + a, K0 + a] = sb[c, c]
            w.rows[K0 + a] = row
            w.rpos[row] = K0 + a
            w.dep[row] = DEP_NONE
        for c in range(b):
            if w.v[c] < 1.0:
                _reject(w, int(w.tmp[c]))
        w.cnt[K] = K0 + accepted
    return joined


@jit
def _retest_dependent(H: FloatArray, A: FloatArray, w: Workspace, tau: float, budget: int) -> None:
    """Put up to ``budget`` ``DEPENDENT`` rows that are independent on this face into the factor.

    Freeing a variable or removing a row raises the rank of the active rows on the face
    by at most one, so ``budget`` is the number of such changes just made.
    """
    joined = _add_rows(A, w, tau, H.shape[0] > 0, ROWS_DEPENDENT, budget, NO_COUNT)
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
def _left(w: Workspace, j: int) -> None:
    """Row ``j`` left the factor: if it was released, recompute ``y_j = A_j x`` exactly.

    In the factor a row does not move (``rules.directions`` gives it ``dv = 0``) and its
    ``y`` stays at the bound it was activated at, as a fixed variable stays at its bound.
    A row that is still active (now dependent) keeps that value; a released row takes up
    its exact activity, from which ``y`` is advanced with every step.
    """
    if row_active(w.ws[w.x.shape[0] + j]):
        return
    s = 0.0
    for i in range(w.x.shape[0]):
        s += w.A[j, i] * w.x[i]
    w.y[j] = s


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
    _left(w, j)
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
            _left(w, j)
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

    Free variables are those with ``ws == FREE``. The rows go in by class
    (:func:`_add_rows`): first the rows of the factor before the rebuild that are still
    active, in their order, then the other active rows that want the factor, then the
    dependent ones, the last two largest relative pivot first, as :func:`transition` inserts
    them (the same choice of rows: tests/test_face.py). The rebuild may follow a change of
    the face, so dependencies measured after a block are forgotten first. Returns ``OK``,
    ``BREAKDOWN`` (``H[F,F] + ρI`` is not positive definite) or ``INVALID`` (κ free with the
    ``H`` metric).
    """
    hm = H.shape[0] > 0
    n1 = w.W.shape[0]
    kept = w.cnt[K]  # the rows of the factor go in first, in their order (canonical choice)
    for q in range(kept):
        w.order[q] = w.rows[q]
    forget_measured(w)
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
    big = A.shape[0] + 1
    _add_rows(A, w, tau, hm, ROWS_KEPT, big, kept)
    _add_rows(A, w, tau, hm, ROWS_NEW, big, NO_COUNT)
    _add_rows(A, w, tau, hm, ROWS_DEPENDENT, big, NO_COUNT)
    for q in range(kept):
        if w.rpos[w.order[q]] < 0:
            _left(w, w.order[q])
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
        if w.rpos[j] >= 0:
            if not row_active(w.ws[n1 + j]):  # released
                changes += 1
        elif wants_factor(
            w.ws[n1 + j], w.dep[j]
        ):  # newly active, or a dependent row that blocked a step
            changes += 1
    if changes == 0:
        return OK
    limit = (w.cnt[NF] + w.cnt[K]) // 4
    if limit < 1:
        limit = 1
    if changes > limit:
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
        forget_measured(w)
    t0 = timer_start()
    joined = _add_rows(A, w, tau, H.shape[0] > 0, ROWS_NEW, m + 1, NO_COUNT)
    for _ in range(joined):
        _count(w)
    timer_stop(w, P_ADD, t0)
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
