"""The dyadic face factor ``W = [U | X]`` with ``R_S`` and its operations (ROADMAP §4, §7.4).

The face is described by the free variables ``F`` (``perm[:nF]``) and the
independent active affine rows (``rows[:K]``). With ``H̄ = H[F,F] + ρI`` and
``Ā = A[rows, F]`` the factor is square-root free (``UᵀDU``, the NPPro paper's
appendix A; :mod:`nppro._core.kernels`) and stores

* ``U, D`` (``nF × nF``, unit upper triangular, ``D`` on its diagonal), ``UᵀDU = H̄``,
* ``X``  (``nF × K``), ``UᵀD X = Āᵀ`` (``X = D⁻¹U⁻ᵀĀᵀ``, the paper's eq. 17b), sharing its
  rows with ``U``,
* ``RS`` (``K × K``, the dyadic factor ``U_S, D_S``), ``U_SᵀD_SU_S = XᵀDX = Ā H̄⁻¹ Āᵀ``.

The rows of ``[U | X]`` with their weights form a dyadic sum; every update is a sequence of
dyadic rotations that keeps it, so ``UᵀDU = H̄`` and ``UᵀD X = Āᵀ`` hold through all
updates. The Cholesky factors of the same matrices are ``D^½U``, ``D^½X`` and ``D_S^½U_S``.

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

from nppro._core import data, metric
from nppro._core import kernels as k
from nppro._core._jit import FALSE, TRUE, jit, plain_int
from nppro._core.data import Matrix
from nppro._core.kernels import IntArray
from nppro._core.metric import Metric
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
def prove(H: Metric, A: Matrix, w: Workspace, noise: float) -> int:
    """Check the rows measured dependent against the direction ``d`` of :func:`newton_direction`.

    A row is measured dependent (``DEP_MEASURED``) when its pivot is below the rounding
    floor ``ROUNDING·eps·κ``: on an ill-conditioned face that means the pivot cannot be told from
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
    hm = metric.rows(H) > 0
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
        k.gemv_xt(w.W, nF, kk, z, c)
        k.ldl_solve(w.RS, kk, c)
        carried = 0.0
        size = sa
        for q in range(kk):
            carried += c[q] * e[q]
            size += abs(c[q]) * ea[q]
        if abs(s - carried) > noise * size:
            w.dep[j] = DEP_PROVEN
            proven += 1
    return proven


# Candidate classes of _add_rows, in the order every path inserts them (numpy scalars: see
# profile.py): the rows of the factor before a rebuild (w.order, kept in their order), the
# rows that became active (pivoted), the DEPENDENT rows (pivoted).
ROWS_KEPT, ROWS_NEW, ROWS_DEPENDENT = map(plain_int, range(3))
NO_COUNT = plain_int(0)  # the count argument of the classes other than ROWS_KEPT
NO_COLS = plain_int(0)  # empty column range of dyadic_delete (int64: see profile.py)


# --------------------------------------------------------------------------- internal operations
@jit
def _block_y(
    A: Matrix, W: FloatArray, zb: FloatArray, perm: IntArray, rows: IntArray, K0: int,
    b: int, nF: int, hm: bool,
) -> None:  # fmt: skip
    """``Y = U⁻ᵀĀᵀ`` for the block's ``b`` rows ``rows[K0:K0+b]``, in ``zb`` (by position).

    One forward substitution for all columns: ``U`` is read once per block, four of its rows
    at a time. In the identity metric (``hm`` false) ``Y = Āᵀ``.
    """
    for c in range(b):
        j = rows[K0 + c]
        data.load_row(A, j)
        for r in range(nF):
            zb[r, c] = data.loaded(A, j, perm[r])
        data.unload_row(A, j)
    if not hm:
        return
    for i0 in range(0, nF, 4):
        i1 = min(i0 + 4, nF)
        for i in range(i0, i1):  # the four rows among themselves
            zi = zb[i]
            for r in range(i + 1, i1):
                rir = W[i, r]
                if rir != 0.0:
                    zr = zb[r]
                    for c in range(b):
                        zr[c] -= rir * zi[c]
        for r in range(i1, nF):  # their terms in the rows below (empty if fewer than four)
            a0 = W[i0, r]
            a1 = W[i0 + 1, r]
            a2 = W[i0 + 2, r]
            a3 = W[i0 + 3, r]
            if a0 != 0.0 or a1 != 0.0 or a2 != 0.0 or a3 != 0.0:
                zr = zb[r, :b]
                z0 = zb[i0, :b]
                z1 = zb[i0 + 1, :b]
                z2 = zb[i0 + 2, :b]
                z3 = zb[i0 + 3, :b]
                for c in range(zr.shape[0]):  # the four terms in order, zr read once
                    zr[c] = (((zr[c] - a0 * z0[c]) - a1 * z1[c]) - a2 * z2[c]) - a3 * z3[c]


@jit
def _block_s(
    W: FloatArray, RS: FloatArray, zb: FloatArray, tb: FloatArray, K0: int, b: int, nF: int
) -> None:
    """``S = U_S⁻ᵀXᵀY`` for the block, in ``tb`` (``XᵀY = XᵀDz``; ``X`` read once per block)."""
    n1 = W.shape[0]
    for q in range(K0):
        for c in range(b):
            tb[q, c] = 0.0
    for r in range(0, nF - 3, 4):  # four rows of X at a time
        for q in range(K0):
            a0 = W[r, n1 + q]
            a1 = W[r + 1, n1 + q]
            a2 = W[r + 2, n1 + q]
            a3 = W[r + 3, n1 + q]
            if a0 != 0.0 or a1 != 0.0 or a2 != 0.0 or a3 != 0.0:
                tq = tb[q, :b]
                z0 = zb[r, :b]
                z1 = zb[r + 1, :b]
                z2 = zb[r + 2, :b]
                z3 = zb[r + 3, :b]
                for c in range(tq.shape[0]):  # the four terms in order, tq read once
                    tq[c] = (((tq[c] + a0 * z0[c]) + a1 * z1[c]) + a2 * z2[c]) + a3 * z3[c]
    for r in range(nF - nF % 4, nF):
        zr = zb[r]
        for q in range(K0):
            x = W[r, n1 + q]
            if x != 0.0:
                tq = tb[q]
                for c in range(b):
                    tq[c] += x * zr[c]
    for q in range(K0):
        for q2 in range(q + 1, K0):
            v = RS[q, q2]
            if v != 0.0:
                for c in range(b):
                    tb[q2, c] -= v * tb[q, c]


@jit
def _block_schur(
    W: FloatArray, RS: FloatArray, zb: FloatArray, tb: FloatArray, sb: FloatArray,
    znorm2: FloatArray, K0: int, b: int, nF: int, hm: bool,
) -> None:  # fmt: skip
    """Form the block's Schur complement ``YᵀD⁻¹Y − SᵀD_S⁻¹S`` (upper triangle of ``sb``), ``‖z‖²``.

    ``znorm2[c] = y_cᵀD⁻¹y_c``, the scale of each rank test. Every sum runs in the order of the
    column-wise formula, so a block gives the numbers of single insertions.
    """
    for c in range(b):
        for c2 in range(c, b):
            sb[c, c2] = 0.0
    for r in range(nF):
        dinv = 1.0 / W[r, r] if hm else 1.0
        for c in range(b):
            zc = zb[r, c] * dinv
            if zc != 0.0:
                upper = sb[c, c:b]
                z = zb[r, c:b]
                for c2 in range(upper.shape[0]):
                    upper[c2] += zc * z[c2]
    for c in range(b):
        znorm2[c] = sb[c, c]
    for q in range(K0):
        dinv = 1.0 / RS[q, q]
        for c in range(b):
            tc = tb[q, c] * dinv
            if tc != 0.0:
                for c2 in range(c, b):
                    sb[c, c2] -= tc * tb[q, c2]


@jit
def _block_ldl(
    RS: FloatArray, sb: FloatArray, znorm2: FloatArray, order: FloatArray, rows: IntArray,
    dep: DepArray, K0: int, b: int, budget: int, pivot: bool, tau: float, eps: float,
) -> int:  # fmt: skip
    """Pivoted ``LDLᵀ`` of the block's Schur complement with the rank test of each pivot.

    Each step takes, among the columns left, the one with the largest relative pivot
    ``S_cc/‖z_c‖²`` (the first one left if not ``pivot``) and tests it as a single insertion
    does (per row: a blocked row has the lower evidenced floor, a proven one the floor ``eps``).
    Which rows of a nearly dependent set join the factor is decided by conditioning, not by
    their index (as QR with column pivoting). ``sb`` is symmetric, upper triangle stored:
    ``S[i, j]`` is ``sb[min(i, j), max(i, j)]``; an accepted pivot is eliminated from the
    columns left, and its row becomes the row of ``U_S`` (``l_cx = S_cx / d``).

    Writes ``order[c]``: order of acceptance + 1, ``0`` dependent. At most ``budget`` columns
    are accepted. Returns their number.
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
                rc = sb[c, c] / znorm2[c]
                if best == b or (pivot and rc > ratio):
                    best = c
                    ratio = rc
        if best == b:
            break
        c = best
        piv = sb[c, c]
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
        d = piv  # the weight of the new row of R_S
        if kk == 0:
            dmax = d
            dmin = d
        else:
            dmax = max(dmax, d)
            dmin = min(dmin, d)
        kk += 1
        accepted += 1
        order[c] = float(accepted)
        inv = 1.0 / d
        for x in range(b):  # eliminate: S_xy −= S_cx S_cy / d (row c still unscaled)
            if order[x] < 0.0:
                sx = sb[min(c, x), max(c, x)]
                if sx != 0.0:
                    lx = sx * inv
                    for y in range(x, b):
                        if order[y] < 0.0:
                            sb[x, y] -= lx * sb[min(c, y), max(c, y)]
        for x in range(b):  # row c becomes the row of U_S: l_cx = S_cx / d
            if order[x] < 0.0:
                sb[min(c, x), max(c, x)] = sb[min(c, x), max(c, x)] * inv
    return accepted


@jit
def _x_solve(RS: FloatArray, cb: FloatArray, K0: int, b: int) -> None:
    """``cb ← U_S⁻¹D_S⁻¹cb``: the coefficients in ``X`` of the projections ``s`` in ``cb``."""
    for q in range(K0):
        inv = 1.0 / RS[q, q]
        for c in range(b):
            cb[q, c] *= inv
    for q in range(K0 - 1, -1, -1):
        row = RS[q]
        cq = cb[q]
        for q2 in range(q + 1, K0):
            v = row[q2]
            if v != 0.0:
                c2 = cb[q2]
                for c in range(b):
                    cq[c] -= v * c2[c]


@jit
def _x_subtract(W: FloatArray, rb: FloatArray, cb: FloatArray, K0: int, b: int, nF: int) -> None:
    """``rb ← rb − X cb`` (``X`` is sparse when ``Ā`` is: its zeros are skipped)."""
    n1 = W.shape[0]
    for r in range(nF):
        rr = rb[r]
        wr = W[r]
        for q in range(K0):
            x = wr[n1 + q]
            if x != 0.0:
                cq = cb[q]
                for c in range(b):
                    rr[c] -= x * cq[c]


@jit
def _block_residual(
    W: FloatArray, RS: FloatArray, zb: FloatArray, tb: FloatArray, rb: FloatArray,
    cb: FloatArray, znorm2: FloatArray, res2: FloatArray, K0: int, b: int, nF: int, hm: bool,
) -> None:  # fmt: skip
    """Residuals ``r = x − Xc`` of the block's columns ``x = D⁻¹y`` against ``X``, in ``rb``.

    The coefficients solve the seminormal equations ``U_SᵀD_SU_S c = XᵀDx``, ``s = U_S⁻ᵀXᵀDx``
    being ``tb`` (:func:`_block_s`); one correction (Björck's corrected seminormal equations)
    solves them again for the residual, ``s₂ = U_S⁻ᵀXᵀDr``, adds ``s₂`` to ``tb`` and
    subtracts ``X c₂`` from ``r``. The pivot of a row is then a sum of squares,
    ``res2[c] = rᵀDr``, not the difference ``‖z‖² − ‖t‖²`` of two nearly equal numbers;
    its accuracy is that of a QR factorization while ``eps·κ(R_S)²`` is well below 1.
    ``znorm2[c] = xᵀDx``, the scale of each rank test. ``X`` is read three times more than by
    the difference formula, with its zeros skipped.
    """
    n1 = W.shape[0]
    for c in range(b):
        znorm2[c] = 0.0
    for r in range(nF):
        dr = W[r, r] if hm else 1.0
        zr = zb[r]
        rr = rb[r]
        for c in range(b):
            x = zr[c] / dr
            rr[c] = x
            znorm2[c] += dr * x * x
    if K0 > 0:
        for q in range(K0):
            for c in range(b):
                cb[q, c] = tb[q, c]
        _x_solve(RS, cb, K0, b)
        _x_subtract(W, rb, cb, K0, b, nF)
        for q in range(K0):  # the correction: s₂ = U_S⁻ᵀXᵀDr
            for c in range(b):
                cb[q, c] = 0.0
        for r in range(nF):
            dr = W[r, r] if hm else 1.0
            rr = rb[r]
            wr = W[r]
            for q in range(K0):
                x = wr[n1 + q]
                if x != 0.0:
                    xd = x * dr
                    cq = cb[q]
                    for c in range(b):
                        cq[c] += xd * rr[c]
        for q in range(K0):
            for q2 in range(q + 1, K0):
                v = RS[q, q2]
                if v != 0.0:
                    for c in range(b):
                        cb[q2, c] -= v * cb[q, c]
        for q in range(K0):
            for c in range(b):
                tb[q, c] += cb[q, c]
        _x_solve(RS, cb, K0, b)
        _x_subtract(W, rb, cb, K0, b, nF)
    for c in range(b):
        res2[c] = 0.0
    for r in range(nF):
        dr = W[r, r] if hm else 1.0
        rr = rb[r]
        for c in range(b):
            res2[c] += dr * rr[c] * rr[c]


# a pivot of the difference formula below this part of ``‖z‖²`` has cancelled: its relative
# error, about ``2·eps·κ(R_S)/CANCEL``, may decide the rank test. A row it accepts on such a
# pivot may be dependent (QCAPRI: rows with residual 1e-46 had pivots 5e-12 > τ²), so the
# block is decided on residuals (_block_residual) instead. A row it rejects stays rejected:
# a dependency verdict is checked against the direction (prove), and the dependent rows
# re-tested at every transition would otherwise all take the residual path.
CANCEL: float = 1e-4

# a column that keeps less than this part of its squared norm after the projection on a row of
# its own block is projected once more on every accepted row of the block ("twice is enough")
REORTH: float = 1e-6


@jit
def _block_project(
    W: FloatArray, rb: FloatArray, sb: FloatArray, res2: FloatArray, mask: FloatArray,
    lx: FloatArray, a: int, b: int, nF: int, hm: bool,
) -> None:  # fmt: skip
    """Project the columns ``x`` of ``rb`` with ``mask[x] = 1`` on the accepted column ``a``.

    The coefficients go to ``sb[a, x]`` (added); ``res2`` follows the squared ``D``-norms of
    the projected columns by the change of each row's square, over the rows where column
    ``a`` is not zero. Two passes over the rows of ``rb``, each vectorized over the block's
    columns; ``lx`` is scratch.
    """
    for x in range(b):
        lx[x] = 0.0
    for r in range(nF):
        dr = W[r, r] if hm else 1.0
        rr = rb[r]
        ra = rr[a] * dr
        if ra != 0.0:
            for x in range(b):
                lx[x] += ra * rr[x]
    inv = 1.0 / sb[a, a]
    for x in range(b):
        lx[x] *= inv * mask[x]
        sb[a, x] += lx[x]
    for r in range(nF):  # rows where column a is zero do not change (residuals are sparse)
        rr = rb[r]
        ra = rr[a]
        if ra != 0.0:
            dr = W[r, r] if hm else 1.0
            for x in range(b):
                old = rr[x]
                v = old - lx[x] * ra
                rr[x] = v
                res2[x] += dr * (v * v - old * old) * mask[x]


@jit
def _block_pivot(
    W: FloatArray, RS: FloatArray, rb: FloatArray, sb: FloatArray, znorm2: FloatArray,
    res2: FloatArray, order: FloatArray, scratch: FloatArray, rows: IntArray, dep: DepArray,
    K0: int, b: int, budget: int, pivot: bool, tau: float, eps: float, nF: int, hm: bool,
) -> int:  # fmt: skip
    """Pivoted Gram–Schmidt of the block's residuals with the rank test of each pivot.

    Each step takes, among the columns left, the one with the largest relative pivot
    ``res2[c]/‖x_c‖²`` (the first one left if not ``pivot``) and tests it as a single
    insertion does (per row: a blocked row has the lower evidenced floor, a proven one the
    floor ``eps``). Which rows of a nearly dependent set join the factor is decided by
    conditioning, not by their index (as QR with column pivoting). An accepted column
    ``c`` is projected out of the columns left (``sb[c, x]`` its coefficient in column ``x``,
    the entry of ``U_S``; ``sb[c, c]`` its pivot, the weight of the new row of ``R_S``) and
    their pivots are summed again, as squares; a column that lost all but ``REORTH`` of its
    squared norm is projected once more on every accepted column of the block.

    Writes ``order[c]``: order of acceptance + 1, ``0`` dependent. At most ``budget`` columns
    are accepted. Returns their number. ``scratch`` holds at least ``3·b`` entries.
    """
    mask = scratch[:b]
    before = scratch[b : 2 * b]
    lx = scratch[2 * b : 3 * b]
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
        for x in range(b):
            sb[c, x] = 0.0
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
        sb[c, c] = piv
        for x in range(b):
            mask[x] = 1.0 if order[x] < 0.0 else 0.0
            before[x] = res2[x]
        _block_project(W, rb, sb, res2, mask, lx, c, b, nF, hm)
        again = False  # columns that lost all but REORTH of their squared norm: once more
        for x in range(b):
            mask[x] = 1.0 if order[x] < 0.0 and res2[x] < REORTH * before[x] else 0.0
            again = again or mask[x] != 0.0
        if again:
            for a in range(b):
                if order[a] >= 1.0:
                    _block_project(W, rb, sb, res2, mask, lx, a, b, nF, hm)
    return accepted


@jit
def _block_write(
    W: FloatArray, RS: FloatArray, zb: FloatArray, tb: FloatArray, sb: FloatArray,
    order: FloatArray, cand: FloatArray, rows: IntArray, rpos: IntArray,
    dep: DepArray, K0: int, b: int, accepted: int, nF: int, hm: bool, sym: bool,
) -> None:  # fmt: skip
    """Write the accepted columns into the factor at ``K0, K0+1, …``, in the order of acceptance.

    Column ``K0 + a`` of ``X`` is ``D⁻¹y`` (``y`` in the identity metric), of ``U_S``
    ``D_S⁻¹s`` (``s`` corrected) and the coefficients of the block's columns accepted
    before it (``sb[x, c]``; ``sb[min(x, c), max(x, c)]`` if ``sym``: :func:`_block_ldl`), its
    weight the pivot. ``cand`` holds the candidate rows (``rows[K0:]`` is overwritten here).
    """
    n1 = W.shape[0]
    for a in range(accepted):
        c = b
        for x in range(b):
            if order[x] == float(a + 1):
                c = x
        row = int(cand[c])
        for r in range(nF):
            W[r, n1 + K0 + a] = zb[r, c] / W[r, r] if hm else zb[r, c]
        for q in range(K0):
            RS[q, K0 + a] = tb[q, c] / RS[q, q]
        for x in range(b):
            o = order[x]
            if o >= 1.0 and o < float(a + 1):
                RS[K0 + int(o) - 1, K0 + a] = sb[min(x, c), max(x, c)] if sym else sb[x, c]
        RS[K0 + a, K0 + a] = sb[c, c]
        rows[K0 + a] = row
        rpos[row] = K0 + a
        dep[row] = DEP_NONE


@jit
def _add_rows(
    A: Matrix, w: Workspace, tau: float, hm: bool, kind: int, budget: int, count: int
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
        _block_s(w.W, w.RS, w.zb, w.tb, K0, nb, nF)
        # the difference formula first; its pivots are accurate unless they cancel
        _block_schur(w.W, w.RS, w.zb, w.tb, w.sb, w.u, K0, nb, nF, hm)
        accepted = _block_ldl(
            w.RS, w.sb, w.u, w.v, w.rows, w.dep, K0, nb, int(budget - joined), kind != ROWS_KEPT,
            tau, eps,
        )  # fmt: skip
        sym = TRUE
        for c in range(b):
            if w.v[c] >= 1.0 and w.sb[c, c] < CANCEL * w.u[c]:
                sym = FALSE  # an accepted pivot lost digits: decide the block on residuals
        if not sym:
            _block_residual(w.W, w.RS, w.zb, w.tb, w.rb, w.cb, w.u, w.t, K0, nb, nF, hm)
            accepted = _block_pivot(
                w.W, w.RS, w.rb, w.sb, w.u, w.t, w.v, w.cb.reshape(-1), w.rows, w.dep, K0, nb,
                int(budget - joined), kind != ROWS_KEPT, tau, eps, nF, hm,
            )  # fmt: skip
        joined += accepted
        for c in range(b):  # the candidates (rows[K0:] is overwritten by the write)
            w.tmp[c] = float(w.rows[K0 + c])
        _block_write(
            w.W, w.RS, w.zb, w.tb, w.sb, w.v, w.tmp, w.rows, w.rpos, w.dep, K0, nb, int(accepted),
            nF, hm, sym,
        )  # fmt: skip
        for c in range(b):
            if w.v[c] < 1.0:
                _reject(w, int(w.tmp[c]))
        w.cnt[K] = K0 + accepted
    return joined


@jit
def _retest_dependent(H: Metric, A: Matrix, w: Workspace, tau: float, budget: int) -> None:
    """Put up to ``budget`` ``DEPENDENT`` rows that are independent on this face into the factor.

    Freeing a variable or removing a row raises the rank of the active rows on the face
    by at most one, so ``budget`` is the number of such changes just made.
    """
    joined = _add_rows(A, w, tau, metric.rows(H) > 0, ROWS_DEPENDENT, budget, NO_COUNT)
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
    """Release every factor row whose working-set code is no longer active, in one pass.

    Each such row is deleted from ``R_S`` (a column deletion with dyadic rotations, in
    decreasing factor position), the columns of ``X`` are compacted in one pass over ``W``,
    and a released row takes up its exact activity (:func:`_left`). Returns the number of
    removed rows.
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
        k.dyadic_delete(w.RS, q, kk, w.RS, NO_COLS, NO_COLS)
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
def fix_var(H: Metric, w: Workspace, i: int, tau: float) -> int:
    """Variable ``i`` becomes active (leaves the free set).

    Its column leaves ``U`` (dyadic rotations, :func:`kernels.dyadic_delete`); the row of
    ``X`` left over with its weight ``g`` leaves the Schur complement (``ldl_downdate``).
    Returns ``OK``, ``BREAKDOWN`` (the remaining active rows became dependent: the
    caller must :func:`reset`) or ``INVALID``.
    """
    hm = metric.rows(H) > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    c0 = W.shape[0]
    p = w.pos[i] if 0 <= i < w.pos.shape[0] else -1
    if p < 0:
        return INVALID
    t = w.t
    if hm:
        g = k.dyadic_delete(W, p, nF, W, c0, c0 + kk)
        for q in range(kk):
            t[q] = W[nF - 1, c0 + q]
    else:
        g = 1.0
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
        and k.ldl_downdate(
            w.RS, kk, t, g, w.u, w.v, k.dependent_tol2(w.RS, kk, tau, k.machine_eps(W))
        )
        != 0
    ):
        return BREAKDOWN
    return OK


@jit
def free_var(H: Metric, A: Matrix, w: Workspace, i: int, rho: float) -> int:
    """Variable ``i`` is released: append it to the free set (position ``nF``).

    The new row of ``[U | X]`` has weight ``g``, the pivot of ``H̄`` bordered by the new
    column; its ``X`` part adds ``g xxᵀ`` to the Schur complement (``ldl_update``).
    Returns ``OK``, ``BREAKDOWN`` (the new pivot is not positive; the factor is
    unchanged) or ``INVALID``.
    """
    hm = metric.rows(H) > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    c0 = W.shape[0]
    if i < 0 or i >= w.pos.shape[0] or w.pos[i] >= 0 or nF >= c0 or (hm and i >= metric.rows(H)):
        return INVALID
    t = w.t
    g = 1.0
    if hm:
        u = w.tmp  # U⁻ᵀ h = D u (u the new column of U)
        for r in range(nF):
            u[r] = metric.entry(H, w.perm[r], i)
        k.trsv_unit_t(W, nF, u)
        d0 = metric.entry(H, i, i) + rho
        uu = 0.0
        for r in range(nF):
            uu += u[r] * u[r] / W[r, r]
        g = metric.join_pivot(H, i, w.perm, nF, W, u, rho, d0 - uu)
        if not (d0 > 0.0 and g > k.machine_eps(W) * d0):
            return BREAKDOWN
        k.gemv_xt(W, nF, kk, u, t)  # XᵀD u
        for r in range(nF):
            W[r, nF] = u[r] / W[r, r]
        W[nF, nF] = g
        for q in range(kk):
            xq = (data.entry(A, w.rows[q], i) - t[q]) / g
            W[nF, c0 + q] = xq
            t[q] = xq
    else:
        for q in range(kk):
            xq = data.entry(A, w.rows[q], i)
            W[nF, c0 + q] = xq
            t[q] = xq
    w.perm[nF] = i
    w.pos[i] = nF
    w.cnt[NF] = nF + 1
    if kk > 0:
        k.ldl_update(w.RS, kk, t, g)
    _count(w)
    return OK


@jit
def change_metric(w: Workspace, v: FloatArray, g: float, tau: float) -> int:
    """Follow the change ``H + g vvᵀ`` of the metric (``v`` by variable, ``g`` of either sign).

    ``v`` enters or leaves the factor as a row ``[v_F | 0]`` with weight ``|g|``: ``UᵀDU`` changes
    by ``g v_F v_Fᵀ`` and ``UᵀDX = Āᵀ`` stays. What the row leaves in the columns of ``X`` is the
    rank-one change of the Schur complement. ``O(n_F² + n_F k + k²)``. Returns ``OK`` or
    ``BREAKDOWN`` (too many digits lost: the caller must :func:`reset`).
    """
    n1 = w.W.shape[0]
    nF, kk = w.cnt[NF], w.cnt[K]
    row, left = w.vslack[: n1 + kk], w.mu[: n1 + kk]  # scratch between solves
    for r in range(nF):
        row[r] = v[w.perm[r]]
    for r in range(nF, n1 + kk):
        row[r] = 0.0
    eps = k.machine_eps(w.W)
    if g > 0.0:
        weight = k.dyadic_add_row(w.W, nF, row, g)
        for q in range(kk):
            w.t[q] = row[n1 + q]
        if kk > 0 and weight > 0.0:
            tau2 = k.dependent_tol2(w.RS, kk, tau, eps)
            if k.ldl_downdate(w.RS, kk, w.t, weight, w.u, w.v, tau2) != 0:
                return BREAKDOWN
        return OK
    alpha2 = k.dyadic_remove_row(w.W, nF, row, -g, left, w.w, np.sqrt(eps))
    if not alpha2 > 0.0:
        return BREAKDOWN
    for q in range(kk):
        w.t[q] = left[n1 + q]
    if kk > 0:
        k.ldl_update(w.RS, kk, w.t, -g / alpha2)
    return OK


@jit
def reset(H: Metric, A: Matrix, w: Workspace, rho: float, tau: float) -> int:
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
    hm = metric.rows(H) > 0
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
            if hm and i >= metric.rows(H):
                w.cnt[NF] = 0
                w.cnt[K] = 0
                return INVALID
            w.perm[nF] = i
            w.pos[i] = nF
            nF += 1
    w.cnt[NF] = nF
    w.cnt[K] = 0
    if hm and metric.ldl_inplace(H, w.perm, nF, rho, w.W) != 0:  # type: ignore[arg-type]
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
def transition(H: Metric, A: Matrix, w: Workspace, rho: float, tau: float) -> int:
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
    joined = _add_rows(A, w, tau, metric.rows(H) > 0, ROWS_NEW, m + 1, NO_COUNT)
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
def newton_direction(H: Metric, A: Matrix, w: Workspace) -> None:
    """Newton direction on the face from the gradient ``w.g`` (by variable).

    Writes, by factor position: ``w.d`` (direction with ``Ā d = 0`` minimizing
    the quadratic model), ``w.hd`` (``(H + ρI) d`` on ``F``, equal to
    ``−g_F − Āᵀλ``; ``d`` itself in the identity metric) and ``w.lam`` (the
    multipliers of the active rows).

    With ``y = U⁻ᵀ(−g_F)``: ``λ = (XᵀDX)⁻¹Xᵀy``, ``d̃ = D⁻¹y − Xλ``, one more projection
    of ``d̃`` onto the ``D``-orthogonal complement of ``X`` (``t = (XᵀDX)⁻¹XᵀDd̃``; "twice
    is enough": the projection goes through the normal equations, so ``XᵀDd̃`` keeps an
    error of ``eps·κ`` that an LP step of unbounded length would turn into drift; ``λ``
    takes the same correction), and ``d = U⁻¹(d̃ − Xt)``. In the Cholesky form
    (``R = D^½U``) these are the same ``λ`` and ``d``. The work is organized as three passes
    over the rows of ``W = [U | X]``, which at the sizes of interest does not fit in the
    cache: forward substitution with ``Xᵀy`` accumulated alongside, ``d̃`` with ``XᵀDd̃``
    alongside, and back substitution with the correction ``X t`` inside.
    """
    hm = metric.rows(H) > 0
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
        k.ldl_solve(w.RS, kk, lam)  # λ = (XᵀDX)⁻¹Xᵀy
        _project(W, ww, lam, d, t, nF, kk, hm)
        k.ldl_solve(w.RS, kk, t)  # the second projection ("twice is enough")
        for q in range(kk):
            lam[q] += t[q]
    else:
        for i in range(nF):
            d[i] = ww[i]
    _backward(W, d, t, nF, kk, hm)
    hd = w.hd  # H̃d on F: −g_F − Āᵀλ (d itself in the identity metric)
    if hm:
        for r in range(nF):
            hd[r] = -g[w.perm[r]]
        for q in range(kk):
            data.row_gather_axpy(A, np.int64(w.rows[q]), w.perm, -lam[q], hd, nF)
    else:
        for r in range(nF):
            hd[r] = d[r]


# restore() acts on a row residual above RESTORE_FLOOR·eps times the size of its terms, below
# kernels.ROUNDING: a correction costs one solve and moves x by about the residual, so acting on
# a residual of rounding size does no harm, while leaving a real one makes the residuals of the
# solution miss (ROUNDING here loses QSHARE1B at 1e-9: SUBOPTIMAL instead of OPTIMAL).
RESTORE_FLOOR: float = 4.0


@jit
def restore(H: Metric, A: Matrix, w: Workspace) -> bool:
    """Move ``x`` back onto the bounds of the active rows of the factor (no allocation).

    Rows activated within the Harris tolerance, and the rounding of long steps,
    leave ``Ā x`` off the bounds ``b̄``. The correction ``δ`` of least ``H̄``-norm with
    ``Ā δ = b̄ − Ā x`` is ``δ = H̄⁻¹Āᵀ(Ā H̄⁻¹Āᵀ)⁻¹(b̄ − Ā x) = U⁻¹ X (U_SᵀD_SU_S)⁻¹(b̄ − Ā x)``,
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
        if abs(t[q]) > RESTORE_FLOOR * eps * size:
            off = True
    if not off:
        return False
    k.ldl_solve(w.RS, kk, t)
    v = w.w
    k.gemv_x(w.W, nF, kk, t, v)
    if metric.rows(H) > 0:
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
def noise_level(H: Metric, w: Workspace) -> float:
    """Relative size of the rounding noise in ``A d`` for a direction from :func:`solve`.

    ``ROUNDING·eps·max(1, κ_R², κ_S²)``, where ``κ_R`` and ``κ_S`` are the diagonal
    ratios of ``D^½U`` and ``D_S^½U_S`` (lower bounds of their condition numbers; the
    ratio of the weights ``D`` is ``κ²``). The
    direction is ``H̄⁻¹`` applied to the gradient, and ``Ā d = 0`` is enforced
    through the Schur complement, whose conditioning is that of ``R_S``
    squared. Rows whose ``|A_j d|`` is below this fraction of the size of its
    terms do not move (ROADMAP §7.5).
    """
    kr2 = k.diag_ratio(w.W, w.cnt[NF]) if metric.rows(H) > 0 else 1.0
    ks2 = k.diag_ratio(w.RS, w.cnt[K])
    c = max(1.0, kr2, ks2)
    return k.ROUNDING * k.machine_eps(w.W) * c
