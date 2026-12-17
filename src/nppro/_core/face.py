"""The dyadic face factor ``W = [U | V]`` with ``U_S`` and its operations (ROADMAP §4, §7.4).

The face is described by the free variables ``F`` (``perm[:nF]``) and the
independent active affine rows (``rows[:K]``). With ``H̄ = H[F,F] + ρI`` and
``Ā = A[rows, F]`` the factor is square-root free (``UᵀDU``, the NPPro paper's
appendix A; :mod:`nppro._core.kernels`) and stores

* ``U, D`` (``nF × nF``, unit upper triangular, ``D`` on its diagonal), ``UᵀDU = H̄``,
* ``V`` (``nF × K``) and ``U_S, D_S`` (``K × K`` in ``RS``, ``U_S`` unit upper triangular,
  ``D_S`` on its diagonal) with ``X = V U_S`` and ``VᵀDV = D_S``, where
  ``X = D⁻¹U⁻ᵀĀᵀ`` (``UᵀD X = Āᵀ``, the paper's eq. 17b). ``V`` shares its rows with ``U``.

``V`` is the orthogonal factor of the QR factorization of ``D^½X`` in dyadic form: its
columns are ``D``-orthogonal, with squared ``D``-norms ``D_S``, and ``R = D_S^½U_S``. So
``U_SᵀD_SU_S = XᵀDX = Ā H̄⁻¹ Āᵀ``, the Schur complement, as in the paper, but it is never
formed: a new row is orthogonalized against ``V`` (twice, CGS2) and its pivot is the
squared norm of the residual, a sum of squares; the Newton direction projects with ``V``.
A row is resolved down to a relative residual of ``O(eps·κ)`` instead of the ``O(√eps·κ)``
of the normal equations (docs/decisions/M13-orthogonal-row-factor.md).

The rows of ``[U | V]`` with their weights form a dyadic sum; a change of the free set is a
sequence of dyadic rotations that keeps it, so ``UᵀDU = H̄`` and ``UᵀD V U_S = Āᵀ`` hold,
followed by a rank-one change of the Gram matrix of ``V`` that restores ``VᵀDV = D_S``
(:func:`kernels.rank_one_apply`). The Cholesky factors of the same matrices are ``D^½U`` and
``D_S^½U_S``.

When ``H`` has no rows (shape ``(0, 0)``) the metric is the identity: ``U ≡ I``, ``D ≡ I``
are not stored, ``X = Āᵀ``, and all steps that involve ``U`` are skipped.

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

from nppro._core import data
from nppro._core import kernels as k
from nppro._core._jit import jit, plain_int
from nppro._core.kernels import IntArray
from nppro._core.profile import P_ADD, P_FIX, P_FREE, P_REMOVE, P_RETEST, timer_start, timer_stop
from nppro._core.workspace import (
    DEP_BLOCKED,
    DEP_FLOOR,
    DEP_MEASURED,
    DEP_NONE,
    DEP_PROVEN,
    DEP_UNRESOLVED,
    FIXED,
    FREE,
    LOWER,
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
DEPENDENT: int = (
    1  # a row insertion: the row lies in the span of the factor rows (factor unchanged)
)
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
    """Record that active row ``j`` was found dependent on this face.

    A proven row (:func:`prove`) that is still rejected has its pivot below ``eps`` times its
    size, where the Schur complement cannot tell it from 0: it becomes ``DEP_UNRESOLVED``,
    which :func:`prove` does not try again. As ``DEP_MEASURED`` it would be proven and
    rejected at every iteration, with no change of the iterate, until the cycle detector
    stopped the run.
    """
    d = w.dep[j]
    if d == DEP_PROVEN:
        w.dep[j] = DEP_UNRESOLVED
    else:
        w.dep[j] = DEP_MEASURED if d == DEP_BLOCKED else max(d, DEP_FLOOR)


@jit
def forget_measured(w: Workspace) -> None:
    """Forget the measured dependencies: the face grew, those rows may be independent now.

    Both ``DEP_MEASURED`` and ``DEP_UNRESOLVED`` go back to ``DEP_FLOOR``.
    """
    for j in range(w.dep.shape[0]):
        if w.dep[j] in (DEP_MEASURED, DEP_UNRESOLVED):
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
    is the least-squares solution ``(XᵀDX)⁻¹XᵀU⁻ᵀa_j`` (exact for a dependent row), and a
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
        s, sa = data.row_dot_gather_abs(A, np.int64(j), w.perm, w.d, nF)
        if abs(s) <= noise * sa:
            continue  # not moving
        if not have_e:
            for q in range(kk):
                row = w.rows[q]
                eq, eqa = data.row_dot_gather_abs(A, np.int64(row), w.perm, w.d, nF)
                e[q] = eq
                ea[q] = eqa
            have_e = True
        data.row_gather(A, np.int64(j), w.perm, nF, z)
        if hm:
            k.trsv_unit_t(w.W, nF, z)
        k.gemv_xt(w.W, nF, kk, z, c)  # c = U_S⁻¹D_S⁻¹Vᵀz
        k.div_diag(w.RS, kk, c)
        k.trsv_unit(w.RS, kk, c)
        carried = 0.0
        size = sa
        for q in range(kk):
            carried += c[q] * e[q]
            size += abs(c[q]) * ea[q]
        if abs(s - carried) > noise * size:
            w.dep[j] = DEP_PROVEN
            proven += 1
    return proven


# A residual that kept more than this fraction of its squared norm in a projection is
# orthogonal to working precision after it (the loss of orthogonality is about eps·‖x‖/‖r‖,
# here at most 1e3·eps); below it the projection is repeated once ("twice is enough").
REORTH = 1e-6

# Candidate classes of _add_rows, in the order every path inserts them (numpy scalars: see
# profile.py): the rows of the factor before a rebuild (w.order, kept in their order), the
# rows that became active (pivoted), the DEPENDENT rows (pivoted).
ROWS_KEPT, ROWS_NEW, ROWS_DEPENDENT = map(plain_int, range(3))
NO_COUNT = plain_int(0)  # the count argument of the classes other than ROWS_KEPT
NO_COLS = plain_int(0)  # empty column range of dyadic_delete (int64: see profile.py)


# --------------------------------------------------------------------------- internal operations
@jit
def _block_y(
    A: FloatArray, W: FloatArray, zb: FloatArray, perm: IntArray, rows: IntArray, K0: int,
    b: int, nF: int, hm: bool,
) -> None:  # fmt: skip
    """``Y = U⁻ᵀĀᵀ`` for the block's ``b`` rows ``rows[K0:K0+b]``, in ``zb`` (by position).

    One forward substitution for all columns: ``U`` is read once per block. In the identity
    metric (``hm`` false) ``Y = Āᵀ``.
    """
    for r in range(nF):
        pr = perm[r]
        for c in range(b):
            zb[r, c] = A[rows[K0 + c], pr]
    if hm:
        for i in range(nF):
            zi = zb[i]
            rowi = W[i]
            for r in range(i + 1, nF):
                rir = rowi[r]
                if rir != 0.0:
                    zr = zb[r]
                    for c in range(b):
                        zr[c] -= rir * zi[c]


@jit
def _block_project(
    W: FloatArray, RS: FloatArray, zb: FloatArray, tb: FloatArray, cb: FloatArray,
    znorm2: FloatArray, res2: FloatArray, order: FloatArray, K0: int, b: int, nF: int,
    hm: bool,
) -> None:  # fmt: skip
    """Residuals of the block's columns against ``V``, reorthogonalized once (CGS2).

    ``zb`` holds ``Y = U⁻ᵀĀᵀ``; it becomes ``x = D⁻¹y`` (the column of ``X`` the row would
    have) and then the residual ``r = x − V c``, ``c = D_S⁻¹VᵀDx`` in ``tb``; a second pass
    projects ``r`` once more ("twice is enough") and adds its coefficients to ``c`` (``cb``
    is scratch), for the columns that lost more than half of their squared norm in the first.
    ``znorm2[c] = xᵀDx = yᵀD⁻¹y``, the scale of each rank test, ``res2[c] = rᵀDr``. Each pass
    reads ``V`` row by row, once per block (``order`` is scratch).
    """
    n1 = W.shape[0]
    for c in range(b):
        znorm2[c] = 0.0
    for r in range(nF):
        dr = W[r, r] if hm else 1.0
        zr = zb[r]
        for c in range(b):
            x = zr[c] / dr
            zr[c] = x
            znorm2[c] += dr * x * x
    need = order  # scratch: 1 for a column that needs the second projection
    for c in range(b):
        need[c] = 1.0
    for sweep in range(2):
        cc = tb if sweep == 0 else cb
        for q in range(K0):
            for c in range(b):
                cc[q, c] = 0.0
        # c = VᵀD r, four rows of V at a time (four multiply-adds per load and store of c)
        r = 0
        while r + 3 < nF:
            d0 = W[r, r] if hm else 1.0
            d1 = W[r + 1, r + 1] if hm else 1.0
            d2 = W[r + 2, r + 2] if hm else 1.0
            d3 = W[r + 3, r + 3] if hm else 1.0
            z0, z1, z2, z3 = zb[r], zb[r + 1], zb[r + 2], zb[r + 3]
            w0 = W[r, n1 : n1 + K0]
            w1 = W[r + 1, n1 : n1 + K0]
            w2 = W[r + 2, n1 : n1 + K0]
            w3 = W[r + 3, n1 : n1 + K0]
            for q in range(K0):
                v0 = w0[q] * d0
                v1 = w1[q] * d1
                v2 = w2[q] * d2
                v3 = w3[q] * d3
                if v0 == 0.0 and v1 == 0.0 and v2 == 0.0 and v3 == 0.0:
                    continue  # V is often sparse (rows of disjoint support stay orthogonal)
                cq = cc[q]
                for c in range(b):
                    cq[c] += (v0 * z0[c] + v1 * z1[c] + v2 * z2[c] + v3 * z3[c]) * need[c]
            r += 4
        for r1 in range(r, nF):
            dr = W[r1, r1] if hm else 1.0
            zr = zb[r1]
            for q in range(K0):
                vq = W[r1, n1 + q] * dr
                if vq != 0.0:
                    cq = cc[q]
                    for c in range(b):
                        cq[c] += vq * zr[c] * need[c]
        for q in range(K0):  # c ← D_S⁻¹ c
            inv = 1.0 / RS[q, q]
            for c in range(b):
                cc[q, c] *= inv
        for c in range(b):
            res2[c] = 0.0
        for r in range(nF):  # r −= V c (four columns of V at a time), and its squared D-norm
            dr = W[r, r] if hm else 1.0
            zr = zb[r]
            wr = W[r, n1 : n1 + K0]
            q = 0
            while q + 3 < K0:
                v0, v1, v2, v3 = wr[q], wr[q + 1], wr[q + 2], wr[q + 3]
                q += 4
                if v0 == 0.0 and v1 == 0.0 and v2 == 0.0 and v3 == 0.0:
                    continue
                c0, c1, c2, c3 = cc[q - 4], cc[q - 3], cc[q - 2], cc[q - 1]
                for c in range(b):
                    zr[c] -= v0 * c0[c] + v1 * c1[c] + v2 * c2[c] + v3 * c3[c]
            for q1 in range(q, K0):
                vq = wr[q1]
                if vq != 0.0:
                    cq = cc[q1]
                    for c in range(b):
                        zr[c] -= vq * cq[c]
            for c in range(b):
                res2[c] += dr * zr[c] * zr[c]
        if sweep == 1:
            for q in range(K0):
                for c in range(b):
                    tb[q, c] += cb[q, c]
            break
        # one projection leaves r orthogonal to V up to about eps·‖x‖/‖r‖ (Parlett, "twice is
        # enough"): a column that kept more than REORTH of its squared norm needs no second one
        again = False
        for c in range(b):
            need[c] = 1.0 if res2[c] < REORTH * znorm2[c] else 0.0
            again = again or need[c] != 0.0
        if not again or K0 == 0:
            break


@jit
def _block_orthogonalize(
    W: FloatArray, RS: FloatArray, zb: FloatArray, sb: FloatArray, znorm2: FloatArray,
    res2: FloatArray, order: FloatArray, rows: IntArray, dep: DepArray, K0: int, b: int,
    budget: int, pivot: bool, tau: float, eps: float, nF: int, hm: bool,
) -> int:  # fmt: skip
    """Gram–Schmidt of the block's residuals with the rank test of each pivot.

    The squared ``D``-norm of a residual, ``ρ² = rᵀDr`` (``res2``, from
    :func:`_block_project`), is a sum of squares: the rank test ``ρ² > dep2·‖z‖²`` judges it
    without the cancellation of a difference of squares. Each step takes, among the columns
    left, the one with the largest relative residual ``ρ²/‖z‖²`` (the first one left if not
    ``pivot``) and tests it as a single insertion does (per row: a blocked row has the lower
    evidenced floor, a proven one the floor ``eps``). An accepted column ``r_c`` is projected
    out of the columns left, with the coefficients ``l_cx`` in ``sb[c, x]`` (the block's part
    of ``U_S``), and their ``ρ²`` are recomputed; a column that loses more than half of its
    ``ρ²`` is projected once more. Which rows of a nearly dependent set join the factor is
    decided by conditioning, not by their index (QR with column pivoting).

    Writes ``order[c]``: order of acceptance + 1, ``0`` dependent, and the accepted ``ρ²`` in
    ``sb[c, c]``. At most ``budget`` columns are accepted. Returns their number.
    """
    t2 = tau * tau
    dmax = 0.0  # extreme weights of R_S (κ² = dmax/dmin)
    dmin = 0.0
    if K0 > 0:
        dmax = RS[0, 0]
        dmin = RS[0, 0]
        for q in range(1, K0):
            dmax = max(dmax, RS[q, q])
            dmin = min(dmin, RS[q, q])
    for c in range(b):
        order[c] = -1.0  # still a candidate
    kk = K0
    accepted = 0
    while accepted < budget:
        best = b  # none yet
        ratio = 0.0
        for c in range(b):
            if order[c] < 0.0 and znorm2[c] > 0.0:
                rc = res2[c] / znorm2[c]
                if best == b or (pivot and rc > ratio):
                    best = c
                    ratio = rc
        if best == b:
            break
        c = best
        piv = res2[c]
        if kk == 0:
            dep2 = t2
        elif dep[rows[K0 + c]] == DEP_BLOCKED:  # evidence: it blocked a step
            dep2 = k.evidenced_tol2(math.sqrt(dmax / dmin), eps)
        elif dep[rows[K0 + c]] == DEP_PROVEN:  # proof: the direction moves it (prove)
            dep2 = eps
        else:
            dep2 = k.dependent_tol2_from_kappa(math.sqrt(dmax / dmin), tau, eps)
        if not (piv > dep2 * znorm2[c]):
            order[c] = 0.0  # dependent; a column with a lower floor may still pass
            continue
        if kk == 0:
            dmax = piv
            dmin = piv
        else:
            dmax = max(dmax, piv)
            dmin = min(dmin, piv)
        kk += 1
        accepted += 1
        order[c] = float(accepted)
        inv = 1.0 / piv
        left = False
        for x in range(b):
            sb[c, x] = 0.0
            left = left or order[x] < 0.0
        if not left:
            sb[c, c] = piv
            continue
        live = sb[b]  # scratch row b of sb (ROW_BLOCK + 1 rows): 1 for a column left
        coef = sb[b + 1]  # the coefficients of the sweep, 0 for the others
        for x in range(b):
            live[x] = 1.0 if order[x] < 0.0 else 0.0
        for _ in range(2):  # the columns left lose their part along r_c
            for x in range(b):
                coef[x] = 0.0
            for r in range(nF):
                dr = W[r, r] if hm else 1.0
                rc = zb[r, c] * dr
                zr = zb[r, :b]
                for x in range(b):
                    coef[x] += rc * zr[x]
            again = False
            for x in range(b):
                coef[x] *= inv * live[x]
                sb[c, x] += coef[x]
                if live[x] != 0.0:
                    sb[x, x] = res2[x]  # scratch: ρ² before this sweep
                res2[x] = 0.0
            for r in range(nF):
                dr = W[r, r] if hm else 1.0
                zc = zb[r, c]
                zr = zb[r, :b]
                for x in range(b):
                    v = zr[x] - coef[x] * zc
                    zr[x] = v
                    res2[x] += dr * v * v
            for x in range(b):
                if order[x] < 0.0 and res2[x] < REORTH * sb[x, x]:
                    again = True
            if not again:
                break
        sb[c, c] = piv
    return accepted


@jit
def _block_write(
    W: FloatArray, RS: FloatArray, zb: FloatArray, tb: FloatArray, sb: FloatArray,
    order: FloatArray, cand: FloatArray, rows: IntArray, rpos: IntArray,
    dep: DepArray, K0: int, b: int, accepted: int, nF: int,
) -> None:  # fmt: skip
    """Write the accepted columns into the factor at ``K0, K0+1, …``, in the order of acceptance.

    Column ``K0 + a`` of ``V`` is the residual, of ``U_S`` its coefficients against the
    columns of ``V`` before (``tb``) and within the block (``sb``), its weight ``ρ²``.
    ``cand`` holds the candidate rows (``rows[K0:]`` is overwritten here).
    """
    n1 = W.shape[0]
    for a in range(accepted):
        c = b
        for x in range(b):
            if order[x] == float(a + 1):
                c = x
        row = int(cand[c])
        for r in range(nF):
            W[r, n1 + K0 + a] = zb[r, c]
        for q in range(K0):
            RS[q, K0 + a] = tb[q, c]
        for x in range(b):
            o = order[x]
            if o >= 1.0 and o < float(a + 1):
                RS[K0 + int(o) - 1, K0 + a] = sb[x, c]
        RS[K0 + a, K0 + a] = sb[c, c]
        rows[K0 + a] = row
        rpos[row] = K0 + a
        dep[row] = DEP_NONE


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
    For a candidate order, the result is that of inserting the rows one at a time: the same
    vectors ``y = U⁻ᵀ āᵀ`` (the new column of ``X`` is ``D⁻¹y``) and ``s = U_S⁻ᵀ Xᵀ y`` (the
    new column of ``U_S`` is ``D_S⁻¹s``), the same pivot ``‖z‖² − ‖t‖² = yᵀD⁻¹y − sᵀD_S⁻¹s``
    against the same threshold ``dependent_tol2·‖z‖²``; the pivot is the weight of the new
    row of ``R_S`` (no square root). A block of rows is organized as level-3 work: one pass
    over ``U`` solves for all its ``y``, one pass over ``X`` forms all its ``s``, and the rank
    tests are the pivots of a pivoted ``LDLᵀ`` factorization of the block's Schur complement
    ``YᵀD⁻¹Y − SᵀD_S⁻¹S`` in which a rejected column (a dependent row) is skipped. ``Y``,
    ``S`` and the Schur complement live in
    the contiguous buffers ``zb``, ``tb``, ``sb`` (columns of ``W`` are a page apart: the
    block's rows would cost a TLB miss each); accepted columns are then written into the
    factor, rejected ones marked ``DEPENDENT``;
    rows that were ``DEPENDENT`` and join get their active code. At most ``budget`` rows
    join. Returns the number that joined.
    """
    n1 = w.W.shape[0]
    p = w.RS.shape[0]
    m = A.shape[0]
    nF = w.cnt[NF]
    eps = k.machine_eps(w.W)
    end = count if kind == ROWS_KEPT else m
    joined = 0
    idx = 0
    while idx < end and joined < budget:
        # the next block of candidates, in rows[K0:K0+b]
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
        # level-3 work on the block: Y, S, the Schur complement, its pivoted factorization
        nb = int(b)  # (a counter from 0: a literal type would compile a second copy)
        _block_y(A, w.W, w.zb, w.perm, w.rows, K0, nb, nF, hm)
        _block_project(w.W, w.RS, w.zb, w.tb, w.cb, w.u, w.t, w.v, K0, nb, nF, hm)
        accepted = _block_orthogonalize(
            w.W, w.RS, w.zb, w.sb, w.u, w.t, w.v, w.rows, w.dep, K0, nb, int(budget - joined),
            kind != ROWS_KEPT, tau, eps, nF, hm,
        )  # fmt: skip
        joined += accepted
        for c in range(b):  # the candidates (rows[K0:] is overwritten by the write)
            w.tmp[c] = float(w.rows[K0 + c])
        _block_write(
            w.W, w.RS, w.zb, w.tb, w.sb, w.v, w.tmp, w.rows, w.rpos, w.dep, K0, nb, int(accepted),
            nF,
        )  # fmt: skip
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
def _left(w: Workspace, j: int) -> None:
    """Row ``j`` left the factor: if it was released, recompute ``y_j = A_j x`` exactly.

    In the factor a row does not move (``rules.directions`` gives it ``dv = 0``) and its
    ``y`` stays at the bound it was activated at, as a fixed variable stays at its bound.
    A row that is still active (now dependent) keeps that value; a released row takes up
    its exact activity, from which ``y`` is advanced with every step.
    """
    if row_active(w.ws[w.x.shape[0] + j]):
        return
    w.y[j] = data.row_dot(w.A, np.int64(j), w.x, w.x.shape[0])


@jit
def remove_rows(w: Workspace) -> int:
    """Release every factor row whose working-set code is no longer active.

    Each such row is deleted from ``U_S`` (a column deletion with dyadic rotations,
    :func:`kernels.dyadic_delete_cols`, in decreasing factor position); the rotations are
    recorded and applied to the columns of ``V`` in one pass over its rows per batch
    (``zb`` is the record), and a released row takes up its exact activity (:func:`_left`).
    Returns the number of removed rows.
    """
    W = w.W
    c0 = W.shape[0]
    nF = w.cnt[NF]
    kk0 = w.cnt[K]
    removed = 0
    kk = kk0
    rec = w.zb.reshape(-1)  # the rotations for V, applied in batches (one pass over V each)
    end: int = np.int64(0)  # type: ignore[assignment]  # not a literal: one signature
    for q in range(kk0 - 1, -1, -1):  # decreasing: the positions below q do not move
        j = w.rows[q]
        if row_active(w.ws[c0 + j]):
            continue
        if end + 4 * (kk - q) > rec.shape[0]:
            k.apply_col_rotations(W, nF, c0, rec, end)
            end = 0
        end = k.dyadic_delete_cols(w.RS, q, kk, rec, end)
        for q2 in range(q, kk - 1):
            w.rows[q2] = w.rows[q2 + 1]
        kk -= 1
        removed += 1
        w.rpos[j] = -1
        _left(w, j)
        _count(w)
    if end > 0:
        k.apply_col_rotations(W, nF, c0, rec, end)
    if removed == 0:
        return 0
    for q in range(kk):
        w.rpos[w.rows[q]] = q
    w.cnt[K] = kk
    return removed


@jit
def fix_var(H: FloatArray, w: Workspace, i: int, tau: float) -> int:
    """Variable ``i`` becomes active (leaves the free set).

    Its column leaves ``U`` (dyadic rotations of the rows of ``[U | V]``,
    :func:`kernels.dyadic_delete`); the row ``t`` of ``V`` left over with its weight ``g``
    leaves the Gram matrix of ``V``, ``D_S − g ttᵀ = MᵀD̄M``, and ``V M⁻¹``, ``M U_S`` restore
    ``VᵀDV = D_S`` (:func:`kernels.rank_one_downdate_coef`, :func:`kernels.rank_one_apply`).
    If the active rows lose their rank on the smaller face (``1 − g tᵀD_S⁻¹t`` below the
    rank test), the first factor row at which the prefix sums of that quantity do becomes
    dependent: its column is deleted (:func:`kernels.dyadic_delete_cols`, the row left over
    rotated with ``V``) and the downdate is tried again. These are the rows a rebuild in the
    factor order would reject, found without one (ROADMAP M8: rebuilds after ``fix_var``
    were most of the time of QGROW15). Returns ``OK`` or ``INVALID``.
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
    if hm:  # the carry row nF - 1 is the row of V left over
        g = k.dyadic_delete(W, p, nF, W, c0, c0 + kk)
    else:
        g = 1.0
        for q in range(kk):
            t[q] = W[p, c0 + q]
        for r in range(p, nF - 1):
            for q in range(kk):
                W[r, c0 + q] = W[r + 1, c0 + q]
        for q in range(kk):
            W[nF - 1, c0 + q] = t[q]
    for r in range(p, nF - 1):
        pv = w.perm[r + 1]
        w.perm[r] = pv
        w.pos[pv] = r
    w.pos[i] = -1
    w.cnt[NF] = nF - 1
    _count(w)
    eps = k.machine_eps(W)
    rec = w.zb.reshape(-1)
    while kk > 0:
        for q in range(kk):
            t[q] = W[nF - 1, c0 + q]
        tau2 = k.dependent_tol2(w.RS, kk, tau, eps)
        if k.rank_one_downdate_coef(w.RS, kk, t, g, w.u, w.v, tau2) == 0:
            k.rank_one_apply(w.RS, kk, t, w.u, w.v, W, nF - 1, c0, rec[:kk])
            break
        # the rows lose their rank: the first factor row whose prefix does (the rows before it
        # stay independent) becomes dependent, as a rebuild in the factor order would decide
        j = kk - 1
        acc = 0.0
        for q in range(kk):
            acc += t[q] * t[q] / w.RS[q, q]
            if not (1.0 - g * acc > tau2):
                j = q
                break
        end = k.dyadic_delete_cols(w.RS, j, kk, rec, np.int64(0))  # type: ignore[arg-type]
        k.apply_col_rotations(W, nF, c0, rec, end)  # with the row left over
        row = w.rows[j]
        for q in range(j, kk - 1):
            w.rows[q] = w.rows[q + 1]
            w.rpos[w.rows[q]] = q
        kk -= 1
        w.cnt[K] = kk
        w.rpos[row] = -1
        _reject(w, np.int64(row))  # type: ignore[arg-type]
        _count(w)
    return OK


@jit
def free_var(H: FloatArray, A: FloatArray, w: Workspace, i: int, rho: float) -> int:
    """Variable ``i`` is released: append it to the free set (position ``nF``).

    The new row of ``[U | V]`` has weight ``g``, the pivot of ``H̄`` bordered by the new
    column; its ``V`` part ``t`` adds ``g ttᵀ`` to the Gram matrix of ``V``, and ``V M⁻¹``,
    ``M U_S`` with ``D_S + g ttᵀ = MᵀD̄M`` restore ``VᵀDV = D_S``.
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
    g = 1.0
    for q in range(kk):
        t[q] = A[w.rows[q], i]
    k.trsv_unit_t(w.RS, kk, t)  # U_S⁻ᵀ ā (ā the new entries of the factor rows)
    if hm:
        u = w.tmp  # U⁻ᵀ h = D u (u the new column of U)
        for r in range(nF):
            u[r] = H[w.perm[r], i]
        k.trsv_unit_t(W, nF, u)
        d0 = H[i, i] + rho
        uu = 0.0
        for r in range(nF):
            uu += u[r] * u[r] / W[r, r]
        g = d0 - uu
        if not (d0 > 0.0 and g > k.machine_eps(W) * d0):
            return BREAKDOWN
        k.gemv_xt(W, nF, kk, u, w.u)  # Vᵀu = VᵀD (new column of U)
        for r in range(nF):
            W[r, nF] = u[r] / W[r, r]
        W[nF, nF] = g
        for q in range(kk):  # the new row of V: U_S⁻ᵀ(ā − Xᵀu)/g = (U_S⁻ᵀā − Vᵀu)/g
            t[q] = (t[q] - w.u[q]) / g
    for q in range(kk):
        W[nF, c0 + q] = t[q]
    w.perm[nF] = i
    w.pos[i] = nF
    w.cnt[NF] = nF + 1
    if kk > 0:
        k.rank_one_update_coef(w.RS, kk, t, g, w.u, w.v)
        k.rank_one_apply(w.RS, kk, t, w.u, w.v, W, nF + 1, c0, w.zb.reshape(-1)[:kk])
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
    nF = np.int64(0)  # not a literal: ldl_inplace below compiles once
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
    if hm and k.ldl_inplace(H, w.perm, nF, rho, w.W) != 0:  # type: ignore[arg-type]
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
    ``max(1, (nF + K) // 4)`` changes, when the row removals would rotate more than ``K²/2``
    columns of ``V`` (a rebuild is then cheaper), or when an update breaks down.
    """
    n1 = w.W.shape[0]
    m = A.shape[0]
    kk = w.cnt[K]
    changes = 0
    shifted = 0  # columns of V the row removals rotate: Σ (K − q) over the removed rows
    for i in range(n1):
        if (w.ws[i] == FREE) != (w.pos[i] >= 0):
            changes += 1
    for j in range(m):
        if w.rpos[j] >= 0:
            if not row_active(w.ws[n1 + j]):  # released
                changes += 1
                shifted += kk - w.rpos[j]
        elif wants_factor(
            w.ws[n1 + j], w.dep[j]
        ):  # newly active, or a dependent row that blocked a step
            changes += 1
    if changes == 0:
        return OK
    limit = (w.cnt[NF] + kk) // 4
    if limit < 1:
        limit = 1
    # a rebuild orthogonalizes all K rows (about K² columns of V read); removals that rotate
    # more columns than that are dearer than the rebuild
    if changes > limit or shifted > kk * kk // 2:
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
def _forward(W: FloatArray, ww: FloatArray, lam: FloatArray, nF: int, kk: int, hm: bool) -> None:
    """Pass 1 over ``W``: ``y = U⁻ᵀww`` (row axpy form) with ``Xᵀy`` into ``lam``; ``ww ← D⁻¹y``."""
    c0 = W.shape[0]
    for q in range(kk):
        lam[q] = 0.0
    for i in range(nF):
        wi = ww[i]
        if hm:
            rowi = W[i, i + 1 : nF]
            tail = ww[i + 1 : nF]
            for j in range(tail.shape[0]):
                tail[j] -= rowi[j] * wi
        xi = W[i, c0 : c0 + kk]
        lk = lam[:kk]
        for q in range(xi.shape[0]):
            lk[q] += xi[q] * wi
        if hm:
            ww[i] = wi / W[i, i]


@jit
def _project(
    W: FloatArray, ww: FloatArray, lam: FloatArray, d: FloatArray, t: FloatArray, nF: int,
    kk: int, hm: bool,
) -> None:  # fmt: skip
    """Pass 2 over ``W``: ``d̃ = D⁻¹y − Xλ`` into ``d``, and ``XᵀDd̃`` into ``t``.

    Four rows at a time: independent sums, each in its order.
    """
    c0 = W.shape[0]
    for q in range(kk):
        t[q] = 0.0
    i = 0
    while i + 3 < nF:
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
        if hm:
            d0 *= W[i, i]
            d1 *= W[i + 1, i + 1]
            d2 *= W[i + 2, i + 2]
            d3 *= W[i + 3, i + 3]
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
        if hm:
            di *= W[i2, i2]
        for q in range(kk):
            t[q] += xi[q] * di


@jit
def _backward(W: FloatArray, d: FloatArray, t: FloatArray, nF: int, kk: int, hm: bool) -> None:
    """Pass 3 over ``W``: ``d = U⁻¹(d̃ − Xt)`` (back substitution, row dot form, unit diagonal)."""
    c0 = W.shape[0]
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
        d[i] = s


@jit
def newton_direction(H: FloatArray, A: FloatArray, w: Workspace) -> None:
    """Newton direction on the face from the gradient ``w.g`` (by variable).

    Writes, by factor position: ``w.d`` (direction with ``Ā d = 0`` minimizing
    the quadratic model), ``w.hd`` (``(H + ρI) d`` on ``F``, equal to
    ``−g_F − Āᵀλ``; ``d`` itself in the identity metric) and ``w.lam`` (the
    multipliers of the active rows).

    With ``y = U⁻ᵀ(−g_F)``: ``c = D_S⁻¹Vᵀy``, ``d̃ = D⁻¹y − Vc`` (the ``D``-orthogonal
    projection onto the complement of the span of ``V``, which is that of ``X``), one more
    projection (``t = D_S⁻¹VᵀDd̃``; "twice is enough": an LP step of unbounded length would
    turn the rounding left in ``VᵀDd̃`` into drift; ``c`` takes the same correction),
    ``d = U⁻¹(d̃ − Vt)`` and ``λ = U_S⁻¹c`` (``X = V U_S``). The work is organized as three
    passes over the rows of ``W = [U | V]``, which at the sizes of interest does not fit in
    the cache: forward substitution with ``Vᵀy`` accumulated alongside, ``d̃`` with
    ``VᵀDd̃`` alongside, and back substitution with the correction ``V t`` inside.
    """
    hm = H.shape[0] > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    g = w.g
    ww = w.w
    d = w.d
    lam = w.lam
    t = w.dy  # scratch of size m ≥ kk, rebuilt by the ratio test
    for r in range(nF):
        ww[r] = -g[w.perm[r]]
    _forward(W, ww, lam, nF, kk, hm)
    if kk > 0:
        k.div_diag(w.RS, kk, lam)  # c = D_S⁻¹Vᵀy
        _project(W, ww, lam, d, t, nF, kk, hm)
        k.div_diag(w.RS, kk, t)  # the second projection ("twice is enough")
        for q in range(kk):
            lam[q] += t[q]
    else:
        for i in range(nF):
            d[i] = ww[i]
    _backward(W, d, t, nF, kk, hm)
    k.trsv_unit(w.RS, kk, lam)  # λ = U_S⁻¹c
    hd = w.hd  # H̃d on F: −g_F − Āᵀλ (d itself in the identity metric)
    if hm:
        for r in range(nF):
            hd[r] = -g[w.perm[r]]
        for q in range(kk):
            data.row_gather_axpy(A, np.int64(w.rows[q]), w.perm, -lam[q], hd, nF)
    else:
        for r in range(nF):
            hd[r] = d[r]


@jit
def restore(H: FloatArray, A: FloatArray, w: Workspace) -> bool:
    """Move ``x`` back onto the bounds of the active rows of the factor (no allocation).

    Rows activated within the Harris tolerance, and the rounding of long steps,
    leave ``Ā x`` off the bounds ``b̄``. The correction ``δ`` of least ``H̄``-norm with
    ``Ā δ = b̄ − Ā x`` is ``δ = H̄⁻¹Āᵀ(Ā H̄⁻¹Āᵀ)⁻¹(b̄ − Ā x) = U⁻¹ V D_S⁻¹U_S⁻ᵀ(b̄ − Ā x)``,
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
        s, size = data.row_dot_abs(A, np.int64(j), w.x, n1, abs(b))
        t[q] = b - s
        if abs(t[q]) > 4.0 * eps * size:
            off = True
    if not off:
        return False
    k.trsv_unit_t(w.RS, kk, t)  # X S⁻¹ = V U_S (U_SᵀD_SU_S)⁻¹ = V D_S⁻¹U_S⁻ᵀ
    k.div_diag(w.RS, kk, t)
    v = w.w
    k.gemv_x(w.W, nF, kk, t, v)
    if H.shape[0] > 0:
        k.trsv_unit(w.W, nF, v)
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
    ratios of ``D^½U`` and ``D_S^½U_S`` (lower bounds of their condition numbers; the
    ratio of the weights ``D`` is ``κ²``). The
    direction is ``H̄⁻¹`` applied to the gradient, and ``Ā d = 0`` is enforced
    through the Schur complement, whose conditioning is that of ``R_S``
    squared. Rows whose ``|A_j d|`` is below this fraction of the size of its
    terms do not move (ROADMAP §7.5).
    """
    kr2 = k.diag_ratio(w.W, w.cnt[NF]) if H.shape[0] > 0 else 1.0
    ks2 = k.diag_ratio(w.RS, w.cnt[K])
    c = max(1.0, kr2, ks2)
    return 16.0 * k.machine_eps(w.W) * c
