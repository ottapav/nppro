"""The dyadic face factor ``W = [U | X]`` with ``R_S`` and its operations (ROADMAP §4, §7.4).

The face is described by the free variables ``F`` (``perm[:nF]``) and the
independent active affine rows (``rows[:K]``). With ``H̄ = H[F,F] + ρI`` and
``Ā = A[rows, F]`` the factor is square-root free (``UᵀDU``, the NPPro paper's
appendix A; :mod:`nppro.core.kernels`) and stores

* ``U, D`` (``nF × nF``, unit upper triangular, ``D`` on its diagonal), ``UᵀDU = H̄``,
* ``X``  (``nF × K``), ``UᵀD X = Āᵀ`` (``X = D⁻¹U⁻ᵀĀᵀ``, the paper's eq. 17b), sharing its
  rows with ``U``,
* ``RS`` (``K × K``, the dyadic factor ``U_S, D_S``), ``U_SᵀD_SU_S = XᵀDX = Ā H̄⁻¹ Āᵀ``.

There is no orthogonal basis of ``X``: a projection on the rows goes through ``RS`` and is repeated
until only rounding is left of its error (:func:`_clean`, :func:`_solve_multipliers`;
docs/decisions/M14-projections-on-demand.md).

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

import numpy as np

from nppro.core import data, kernels, metric
from nppro.core.arrays import FloatArray, Int32Array
from nppro.core.data import Matrix
from nppro.core.jit import FALSE, TRUE, jit, jit_entry, plain_int
from nppro.core.metric import Metric
from nppro.core.profile import P_ADD, P_FIX, P_FREE, P_REMOVE, P_RETEST, timer_start, timer_stop
from nppro.core.settings import (
    INF,
    REFINE_GAIN,
    ROUNDING,
)
from nppro.core.workspace import (
    DEP_BLOCKED,
    DEP_FLOOR,
    DEP_MEASURED,
    DEP_NONE,
    EV_FACTORIZATIONS,
    FIXED,
    FREE,
    LOWER,
    NF,
    REFACTS,
    ROW_BLOCK,
    UPDATES,
    UPPER,
    K,
    Workspace,
    eps_of,
    n_vars,
)

# Return codes.
OK: int = 0
BREAKDOWN: int = 1  # numerical failure: the caller must call reset()
INVALID: int = 2  # the requested change does not match the factor state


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
    return row_active(code) and dep in (DEP_NONE, DEP_BLOCKED)


@jit
def _reject(w: Workspace, j: int) -> None:
    """Record that active row ``j`` was found dependent on this face."""
    d = w.dep[j]
    w.dep[j] = DEP_MEASURED if d == DEP_BLOCKED else max(d, DEP_FLOOR)


@jit
def forget_measured(w: Workspace) -> None:
    """Forget the measured dependencies: the face grew, those rows may be independent now.

    ``DEP_MEASURED`` goes back to ``DEP_FLOOR``, an equality to ``DEP_BLOCKED``
    (:func:`wset.set_code`).
    """
    n1 = n_vars(w)
    for j in range(w.dep.shape[0]):
        if w.dep[j] == DEP_MEASURED:
            w.dep[j] = DEP_BLOCKED if w.ws[n1 + j] == FIXED else DEP_FLOOR


# ----------------------------------------------------- projections on the rows of the factor
# The factor keeps X and the triangle of XᵀDX, not an orthogonal basis of X. One projection through
# the triangle leaves an error of about eps·κ(X) of what it is applied to, so it is repeated until
# the error is rounding of the result. For rows far from dependent that is after two.
_GAIN2: float = REFINE_GAIN * REFINE_GAIN  # of the squared length that a repetition takes away


@jit
def _noise(W: FloatArray, nF: int, hm: bool) -> float:
    """Return the relative length below which a row of the face is rounding: ``16·eps·κ(U)``."""
    kappa = kernels.kappa(W, nF) if hm else 1.0
    return ROUNDING * kernels.machine_eps(W) * kappa


@jit
def _norm2(W: FloatArray, x: FloatArray, nF: int, hm: bool) -> float:
    """``xᵀDx`` for ``x`` by position."""
    total = 0.0
    for r in range(nF):
        v = np.float64(x[r])
        total += (W[r, r] if hm else 1.0) * v * v
    return total


@jit
def _take_out(
    W: FloatArray, RS: FloatArray, x: FloatArray, s: FloatArray, z: FloatArray, xd: FloatArray,
    v: FloatArray, kk: int, nF: int, hm: bool,
) -> float:  # fmt: skip
    """One projection ``x ← x − X(XᵀDX)⁻¹XᵀDx``; returns the squared length it took away.

    Adds ``U_S⁻ᵀXᵀDx`` to ``s``. ``z`` (``K``), ``xd`` and ``v`` (``nF``) are scratch.
    """
    for r in range(nF):
        xd[r] = x[r] * W[r, r] if hm else x[r]
    kernels.gemv_xt(W, nF, kk, xd, z)
    kernels.trsv_unit_t(RS, kk, z)
    for q in range(kk):
        s[q] += z[q]
    taken = kernels.div_diag(RS, kk, z)
    kernels.trsv_unit(RS, kk, z)
    kernels.gemv_x(W, nF, kk, z, v)
    for r in range(nF):
        x[r] -= v[r]
    return taken


@jit
def _clean(w: Workspace, x: FloatArray, s: FloatArray, kk: int, hm: bool, least: float) -> float:
    """Project ``x`` on the ``D``-complement of ``X`` until that changes only its rounding.

    Ends as well if a repetition does not halve the length it takes away, or if no more than
    ``least`` of ``xᵀDx`` is left. Returns ``xᵀDx``; the coordinates are added to ``s``
    (:func:`_take_out`). ``w.v``, ``w.hd`` and ``w.tmp`` are scratch.
    """
    nF = w.cnt[NF]
    eps = ROUNDING * eps_of(w)
    last = INF
    left = _norm2(w.W, x, nF, hm)
    while kk > 0:
        taken = _take_out(w.W, w.RS, x, s, w.v, w.hd, w.tmp, kk, nF, hm)
        left = _norm2(w.W, x, nF, hm)
        if left <= least or not taken < last / _GAIN2:
            break
        rest = taken if last == INF else taken * (taken / last)  # what the next one would take
        if rest <= eps * eps * left:
            break
        last = taken
    return left


# Candidate classes of _add_rows, in the order every path inserts them (numpy scalars: see
# profile.py): the rows of the factor before a rebuild (w.order, kept in their order), the
# rows that became active (pivoted), the rows found dependent (pivoted).
ROWS_KEPT, ROWS_NEW, ROWS_DEPENDENT = map(plain_int, range(3))
NO_COUNT = plain_int(0)  # the count argument of the classes other than ROWS_KEPT
NO_COLS = plain_int(0)  # empty column range of dyadic_delete (int64: see profile.py)


# --------------------------------------------------------------------------- internal operations
@jit
def _block_y(
    A: Matrix, W: FloatArray, zb: FloatArray, perm: Int32Array, cand: Int32Array, b: int,
    nF: int, hm: bool,
) -> None:  # fmt: skip
    """``Y = U⁻ᵀĀᵀ`` for the block's ``b`` rows ``cand[:b]``, in ``zb`` (by position).

    One forward substitution for all columns: ``U`` is read once per block, four of its rows
    at a time. In the identity metric (``hm`` false) ``Y = Āᵀ``.
    """
    for c in range(b):
        j = cand[c]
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
def _us_solve_t(RS: FloatArray, cb: FloatArray, K0: int, b: int) -> None:
    """``cb ← U_S⁻ᵀcb`` for ``b`` right-hand sides (columns)."""
    for q in range(K0):
        for q2 in range(q + 1, K0):
            v = RS[q, q2]
            if v != 0.0:
                for c in range(b):
                    cb[q2, c] -= v * cb[q, c]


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
    _us_solve_t(RS, tb, K0, b)


@jit
def _rows_alone(
    A: Matrix, w: Workspace, cand: Int32Array, K0: int, b: int, nF: int, hm: bool
) -> None:
    """Do :func:`_block_y` and :func:`_block_s` for a few rows, one after the other.

    The same bits, and faster: the loops run along a vector and not over the few columns of the
    block.
    """
    y = w.rb.reshape(-1)  # free until _block_residual
    s = w.cb.reshape(-1)
    for c in range(b):
        data.row_gather(A, np.int64(cand[c]), w.perm, nF, y)
        if hm:
            kernels.trsv_unit_t(w.W, nF, y)
        kernels.gemv_xt(w.W, nF, K0, y, s)
        kernels.trsv_unit_t(w.RS, K0, s)
        for r in range(nF):
            w.zb[r, c] = y[r]
        for q in range(K0):
            w.tb[q, c] = s[q]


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


LEFT: int = -1  # acc of a column that is still a candidate (_next_pivot)


@jit
def _next_pivot(
    res2: FloatArray, znorm2: FloatArray, acc: Int32Array, b: int, pivot: bool
) -> int:  # fmt: skip
    """Return the column left with the largest relative pivot ``res2[c]/znorm2[c]``.

    The first one left if not ``pivot``; ``b`` if there is none.
    """
    best = b
    ratio = 0.0
    for c in range(b):
        if acc[c] == LEFT and znorm2[c] > 0.0:
            rc = res2[c] / znorm2[c]
            if best == b or (pivot and rc > ratio):
                best = c
                ratio = rc
    return best


@jit
def _block_ldl(
    sb: FloatArray, znorm2: FloatArray, res2: FloatArray, acc: Int32Array, b: int, budget: int,
    pivot: bool,
) -> bool:  # fmt: skip
    """Pivoted ``LDLᵀ`` of the block's Schur complement, while its pivots keep their digits.

    Each step takes, among the columns left, the one with the largest relative pivot
    ``S_cc/‖z_c‖²`` (the first one left if not ``pivot``). Which rows of a nearly dependent
    set join the factor is decided by conditioning, not by their index (as QR with column
    pivoting). ``sb`` is symmetric, upper triangle stored: ``S[i, j]`` is
    ``sb[min(i, j), max(i, j)]``; an accepted pivot is eliminated from the columns left, and its
    row becomes the row of ``U_S`` (``l_cx = S_cx / d``).

    Writes ``acc[c]``: the order of acceptance from 1, at most ``budget`` columns. Returns
    ``False`` if a pivot lost more than half of its digits: a difference cannot tell how
    near that row is to the others (:func:`_block_careful`). ``res2`` is scratch (the pivots).
    """
    half = kernels.half_digits(kernels.machine_eps(sb))
    for c in range(b):
        acc[c] = LEFT
    accepted = 0
    while accepted < budget:
        for x in range(b):
            res2[x] = sb[x, x]
        c = _next_pivot(res2, znorm2, acc, b, pivot)
        if c == b:
            break
        piv = res2[c]
        if not piv >= half * znorm2[c]:
            return False
        accepted += 1
        acc[c] = accepted
        inv = 1.0 / piv
        for x in range(b):  # eliminate: S_xy −= S_cx S_cy / d (row c still unscaled)
            if acc[x] < 0:
                sx = sb[min(c, x), max(c, x)]
                if sx != 0.0:
                    lx = sx * inv
                    for y in range(x, b):
                        if acc[y] < 0:
                            sb[x, y] -= lx * sb[min(c, y), max(c, y)]
        for x in range(b):  # row c becomes the row of U_S: l_cx = S_cx / d
            if acc[x] < 0:
                sb[min(c, x), max(c, x)] = sb[min(c, x), max(c, x)] * inv
    return True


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
    ``res2[c] = rᵀDr``, not the difference ``‖z‖² − ‖t‖²`` of two nearly equal numbers.
    :func:`_clean` goes on where two projections do not do. ``znorm2[c] = xᵀDx``, the scale of each
    rank test. ``X`` is read three times more than by the difference formula, with its zeros
    skipped.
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
        _us_solve_t(RS, cb, K0, b)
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
def _write_column(
    w: Workspace, acc: Int32Array, cand: Int32Array, K0: int, c: int, b: int, hm: bool, sym: bool
) -> None:
    """Write the accepted column ``c`` of the block into the factor, in its order of acceptance.

    The column of ``X`` is ``D⁻¹y`` (``y`` in the identity metric), that of ``U_S`` is ``D_S⁻¹s``
    and the coefficients of the columns of the block accepted before it (``sb[x, c]``;
    ``sb[min(x, c), max(x, c)]`` if ``sym``: :func:`_block_ldl`), its weight the pivot.
    """
    n1 = n_vars(w)
    at = K0 + acc[c] - 1
    row = cand[c]
    for r in range(w.cnt[NF]):
        w.W[r, n1 + at] = w.zb[r, c] / w.W[r, r] if hm else w.zb[r, c]
    for q in range(K0):
        w.RS[q, at] = w.tb[q, c] / w.RS[q, q]
    for x in range(b):
        if 0 < acc[x] < acc[c]:
            w.RS[K0 + acc[x] - 1, at] = w.sb[min(x, c), max(x, c)] if sym else w.sb[x, c]
    w.RS[at, at] = w.sb[c, c]
    w.rows[at] = row
    w.rpos[row] = at
    w.dep[row] = DEP_NONE
    w.cnt[K] = at + 1


@jit
def _row_norm2(A: Matrix, j: int, perm: Int32Array, nF: int) -> float:
    """``‖a_j‖²`` over the free variables."""
    total = 0.0
    data.load_row(A, j)
    for r in range(nF):
        v = np.float64(data.loaded(A, j, perm[r]))
        total += v * v
    data.unload_row(A, j)
    return total


@jit
def _block_careful(
    A: Matrix, w: Workspace, acc: Int32Array, cand: Int32Array, K0: int, b: int, budget: int,
    pivot: bool, hm: bool,
) -> None:  # fmt: skip
    """Pivoted Gram–Schmidt of the block's residuals: insert the rows that differ from the others.

    Each step takes, among the columns left, the one with the largest relative pivot
    ``res2[c]/‖x_c‖²`` (the first one left if not ``pivot``). A column whose pivot lost half
    of its digits since the last projection is projected again on every row in the factor
    (:func:`_clean`), then tested. An accepted column is written, and projected out of the columns
    left: ``sb[c, x]`` is its coefficient in column ``x``, the entry of ``U_S``.

    A row counts as dependent if what is left of it is rounding (:func:`_noise`), or if it is
    nearer to the others than ``√eps`` of its length (``H̄⁻¹ ≥ 1/max D``, so ``‖v‖²/max D`` bounds
    the pivot of a row at the distance ``v``). Nearer rows can be held as well, but the multipliers
    that keep both reach ``1/distance``, and their rounding exceeds what the row is missed by.

    Writes ``acc[c]``: the order of acceptance from 1, ``0`` dependent. At most ``budget``
    columns are accepted.
    """
    nF = w.cnt[NF]
    p = w.RS.shape[0]
    znorm2 = w.u
    res2 = w.t
    _block_residual(w.W, w.RS, w.zb, w.tb, w.rb, w.cb, znorm2, res2, K0, b, nF, hm)
    free = w.cb.reshape(-1)  # p·ROW_BLOCK entries, b ≤ p
    s = free[:p]
    mask = free[p : p + b]
    lx = free[p + b : p + 2 * b]
    cleaned = free[p + 2 * b : p + 3 * b]  # the pivot after its last projection on every row
    least = free[p + 3 * b : p + 4 * b]
    x = w.w
    noise = _noise(w.W, nF, hm)
    eps = eps_of(w)
    half = kernels.half_digits(eps)
    dmax = 0.0 if hm else 1.0
    if hm:
        for r in range(nF):
            dmax = max(dmax, w.W[r, r])
    for c in range(b):
        acc[c] = LEFT
        cleaned[c] = znorm2[c]
        near = eps * _row_norm2(A, np.int64(cand[c]), w.perm, nF) / dmax  # type: ignore[arg-type]
        least[c] = max(noise * noise * znorm2[c], near)
        for c2 in range(b):
            w.sb[c, c2] = 0.0
    accepted = 0
    while accepted < budget and K0 + accepted < nF:
        c = _next_pivot(res2, znorm2, acc, b, pivot)
        if c == b:
            break
        kk = K0 + accepted
        if least[c] < res2[c] < half * cleaned[c]:
            for r in range(nF):
                x[r] = w.rb[r, c]
            for q in range(kk):
                s[q] = 0.0
            res2[c] = _clean(w, x, s, kk, hm, np.float64(least[c]))
            cleaned[c] = res2[c]
            for r in range(nF):
                w.rb[r, c] = x[r]
            for q in range(K0):
                w.tb[q, c] += s[q]
            for c2 in range(b):
                if acc[c2] > 0:
                    q = K0 + acc[c2] - 1
                    w.sb[c2, c] += s[q] / w.RS[q, q]
        if not res2[c] > least[c]:
            acc[c] = 0
            continue
        accepted += 1
        acc[c] = accepted
        w.sb[c, c] = res2[c]
        _write_column(w, acc, cand, K0, c, b, hm, FALSE)
        for c2 in range(b):
            mask[c2] = 1.0 if acc[c2] < 0 else 0.0
        _block_project(w.W, w.rb, w.sb, res2, mask, lx, c, b, nF, hm)


@jit
def _still(w: Workspace, hm: bool) -> float:
    """Write into ``w.d`` (by position) a direction that moves no row of the factor.

    A fixed vector of numbers without a pattern, projected. A row that it does not move
    (:func:`_moves`) is dependent: one product instead of a projection of the row. Returns the
    length ``‖d‖``.
    """
    nF = w.cnt[NF]
    s = w.cb.reshape(-1)
    for q in range(w.cnt[K]):
        s[q] = 0.0
    for r in range(nF):
        w.d[r] = 2.0 * kernels.scattered(np.int64(w.perm[r])) - 1.0  # type: ignore[arg-type]
    _clean(w, w.d, s, w.cnt[K], hm, 0.0)
    if hm:
        kernels.trsv_unit(w.W, nF, w.d)
    return np.sqrt(_norm2(w.W, w.d, nF, FALSE))  # type: ignore[no-any-return]


@jit
def _moves(
    A: Matrix, j: int, perm: Int32Array, d: FloatArray, nF: int, noise: float, length: float
) -> bool:
    """Whether row ``j`` moves with ``d``, ``‖d‖ = length``, by more than rounding.

    Rounding of its own terms, or of ``‖a_j‖·‖d‖``: with one direction left on the face, most
    entries of ``d`` are 0, and all that a row has there is rounding.
    """
    moved, size = data.row_dot_gather_abs(A, j, perm, d, nF)
    if abs(moved) <= noise * size:
        return False
    return abs(moved) > noise * np.sqrt(_row_norm2(A, j, perm, nF)) * length  # type: ignore[no-any-return]


@jit
def _rest_moves(
    A: Matrix, w: Workspace, acc: Int32Array, cand: Int32Array, b: int, noise: float, hm: bool
) -> bool:
    """Whether a column that :func:`_block_ldl` left over is not that of a dependent row.

    The accepted ones are in the factor. The columns left have cancelled, as those of dependent
    rows do, and those of rows near to the others. Only the second kind needs the residuals.
    """
    nF = w.cnt[NF]
    if w.cnt[K] >= nF:
        return False
    length = _still(w, hm)
    for c in range(b):
        if acc[c] < 0 and _moves(A, np.int64(cand[c]), w.perm, w.d, nF, noise, length):  # type: ignore[arg-type]
            return True
    return False


@jit
def _add_rows(A: Matrix, w: Workspace, hm: bool, kind: int, budget: int, count: int) -> int:
    """Insert one class of candidate rows into the factor, ``ROW_BLOCK`` at a time.

    ``kind`` is ``ROWS_KEPT`` (the ``count`` rows in ``w.order`` that are still active, in
    that order: the factor before a rebuild), ``ROWS_NEW`` (active rows not in the factor)
    or ``ROWS_DEPENDENT``. The last two are inserted rank-revealing, largest relative pivot
    first, so which rows of a nearly dependent set join the factor is decided by
    conditioning; every path (``transition``, ``reset``) inserts the classes in this order,
    so an updated factor and a rebuilt one choose the same rows.

    For a candidate order, the result is that of inserting the rows one at a time: the same
    vectors ``y = U⁻ᵀ āᵀ`` (the new column of ``X`` is ``D⁻¹y``) and ``s = U_S⁻ᵀ Xᵀ y`` (the
    new column of ``U_S`` is ``D_S⁻¹s``), and the same pivot ``yᵀD⁻¹y − sᵀD_S⁻¹s``, the weight of
    the new row of ``R_S`` (no square root). A block of rows is organized as level-3 work: one pass
    over ``U`` solves for all its ``y``, one pass over ``X`` forms all its ``s``, and the pivots
    are those of a pivoted ``LDLᵀ`` factorization of the block's Schur complement
    ``YᵀD⁻¹Y − SᵀD_S⁻¹S`` (:func:`_block_ldl`). If one of them cancels, the rows left are dependent,
    or some are only near to that (:func:`_rest_moves`); then the block is decided on residuals
    (:func:`_block_careful`). ``Y``, ``S`` and the Schur complement live in
    the contiguous buffers ``zb``, ``tb``, ``sb`` (columns of ``W`` are a page apart: the
    block's rows would cost a TLB miss each); accepted columns are then written into the
    factor, rejected ones marked by a ``DEP_*`` state. At most ``budget`` rows join. Returns the
    number that joined.

    Of the rows found dependent before, all but the first are tested only if they move with a
    direction that the rows of the factor do not hinder (:func:`_still`).
    """
    n1 = n_vars(w)
    p = w.RS.shape[0]
    m = A.shape[0]
    nF = w.cnt[NF]
    noise = _noise(w.W, nF, hm)
    cand = w.block[0]
    acc = w.block[1]
    end = count if kind == ROWS_KEPT else m
    before = w.cnt[K]
    known = 0  # rows known to be dependent on the face before
    length = 0.0
    idx = 0
    while idx < end and w.cnt[K] - before < budget:
        K0 = w.cnt[K]
        b = 0  # the next block of candidates
        while idx < end and b < max(1, min(ROW_BLOCK, p - K0)):
            j = w.order[idx] if kind == ROWS_KEPT else idx
            idx += 1
            if not row_active(w.ws[n1 + j]) or w.rpos[j] >= 0:
                continue
            if kind != ROWS_KEPT and wants_factor(w.ws[n1 + j], w.dep[j]) != (kind == ROWS_NEW):
                continue
            if nF <= K0:  # the rows of the factor span every direction
                _reject(w, j)
                continue
            if w.dep[j] != DEP_NONE:
                known += 1
            if w.dep[j] != DEP_NONE and known > 1:  # a single one costs less by itself
                if known == 2:
                    length = _still(w, hm)
                if not _moves(A, np.int64(j), w.perm, w.d, nF, noise, length):  # type: ignore[arg-type]
                    _reject(w, j)
                    continue
            cand[b] = j
            b += 1
        if b == 0:
            break
        nb = int(b)  # (a counter from 0: a literal type would compile a second copy)
        if nb <= ROW_BLOCK // 2:
            _rows_alone(A, w, cand, K0, nb, nF, hm)
        else:
            _block_y(A, w.W, w.zb, w.perm, cand, nb, nF, hm)
            _block_s(w.W, w.RS, w.zb, w.tb, K0, nb, nF)
        _block_schur(w.W, w.RS, w.zb, w.tb, w.sb, w.u, K0, nb, nF, hm)
        left = int(budget - (K0 - before))
        done = _block_ldl(w.sb, w.u, w.t, acc, nb, left, kind != ROWS_KEPT)
        for a in range(1, b + 1):
            for c in range(b):
                if acc[c] == a:
                    _write_column(w, acc, cand, K0, c, nb, hm, TRUE)
        if not done and _rest_moves(A, w, acc, cand, nb, noise, hm):  # again, on residuals
            for q in range(K0, w.cnt[K]):
                w.rpos[w.rows[q]] = -1
            w.cnt[K] = K0
            _block_careful(A, w, acc, cand, K0, nb, left, kind != ROWS_KEPT, hm)
        for c in range(b):
            if acc[c] <= 0:
                _reject(w, np.int64(cand[c]))  # type: ignore[arg-type]
    return int(w.cnt[K] - before)


@jit
def _retest_dependent(H: Metric, A: Matrix, w: Workspace, budget: int) -> None:
    """Put up to ``budget`` rows found dependent, but independent now, into the factor.

    Freeing a variable or removing a row raises the rank of the active rows on the face
    by at most one, so ``budget`` is the number of such changes just made.
    """
    joined = _add_rows(A, w, metric.rows(H) > 0, ROWS_DEPENDENT, budget, NO_COUNT)
    for _ in range(joined):
        _count(w)


@jit
def _count(w: Workspace) -> None:
    w.cnt[UPDATES] += 1


# --------------------------------------------------------------------------- public operations
@jit
def _left(w: Workspace, j: int) -> None:
    """Row ``j`` left the factor: if it was released, recompute ``y_j = A_j x`` exactly.

    In the factor a row does not move (``rules.directions`` gives it ``dv = 0``) and its
    ``y`` stays at the bound it was activated at, as a fixed variable stays at its bound.
    A row that is still active (now dependent) keeps that value; a released row takes up
    its exact activity, from which ``y`` is advanced with every step.
    """
    if row_active(w.ws[n_vars(w) + j]):
        return
    w.y[j] = data.row_dot(w.A, np.int64(j), w.x, n_vars(w))


@jit
def remove_rows(w: Workspace) -> int:
    """Release every factor row whose working-set code is no longer active, in one pass.

    Each such row is deleted from ``R_S`` (a column deletion with dyadic rotations, in
    decreasing factor position), the columns of ``X`` are compacted in one pass over ``W``,
    and a released row takes up its exact activity (:func:`_left`). Returns the number of
    removed rows.
    """
    W = w.W
    n1 = n_vars(w)
    nF = w.cnt[NF]
    kk0 = w.cnt[K]
    keep = w.order  # scratch: 1 for a kept column
    removed = 0
    kk = kk0
    for q in range(kk0 - 1, -1, -1):
        j = w.rows[q]
        if row_active(w.ws[n1 + j]):
            keep[q] = 1
            continue
        keep[q] = 0
        kernels.dyadic_delete(w.RS, q, kk, w.RS, NO_COLS, NO_COLS)
        kk -= 1
        removed += 1
        _count(w)
    if removed == 0:
        return 0
    for r in range(nF):
        a = 0
        for q in range(kk0):
            if keep[q] != 0:
                W[r, n1 + a] = W[r, n1 + q]
                a += 1
    a = 0
    for q in range(kk0):
        j = w.rows[q]
        if keep[q] != 0:
            w.rows[a] = j
            w.rpos[j] = a
            a += 1
        else:
            w.rpos[j] = -1
            _left(w, j)
    w.cnt[K] = kk
    return removed


@jit
def _schur_loses(w: Workspace, x: FloatArray, g: float) -> bool:
    """Take ``g xxᵀ`` out of ``U_SᵀD_SU_S``; ``False`` and no change if too few digits are left."""
    kk = w.cnt[K]
    if kk == 0 or g == 0.0:
        return True
    tau2 = kernels.half_digits(eps_of(w))
    return kernels.dyadic_remove_row(w.RS, kk, x[:kk], g, w.u, w.v, tau2) > 0.0


@jit
def fix_var(H: Metric, w: Workspace, i: int) -> int:
    """Variable ``i`` becomes active (leaves the free set).

    Its column leaves ``U`` (dyadic rotations, :func:`kernels.dyadic_delete`); the row of
    ``X`` left over with its weight ``g`` leaves the Schur complement (``dyadic_remove_row``).
    Returns ``OK``, ``BREAKDOWN`` (the remaining active rows became dependent: the
    caller must :func:`reset`) or ``INVALID``.
    """
    hm = metric.rows(H) > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    n1 = n_vars(w)
    p = w.pos[i] if 0 <= i < w.pos.shape[0] else -1
    if p < 0:
        return INVALID
    t = w.t
    if hm:
        g = kernels.dyadic_delete(W, p, nF, W, n1, n1 + kk)
        for q in range(kk):
            t[q] = W[nF - 1, n1 + q]
    else:
        g = 1.0
        for q in range(kk):
            t[q] = W[p, n1 + q]
        for r in range(p, nF - 1):
            for q in range(kk):
                W[r, n1 + q] = W[r + 1, n1 + q]
    for r in range(p, nF - 1):
        pv = w.perm[r + 1]
        w.perm[r] = pv
        w.pos[pv] = r
    w.pos[i] = -1
    w.cnt[NF] = nF - 1
    _count(w)
    return OK if _schur_loses(w, t, g) else BREAKDOWN


@jit
def free_var(H: Metric, A: Matrix, w: Workspace, i: int, rho: float) -> int:
    """Variable ``i`` is released: append it to the free set (position ``nF``).

    The new row of ``[U | X]`` has weight ``g``, the pivot of ``H̄`` bordered by the new
    column; its ``X`` part adds ``g xxᵀ`` to the Schur complement (``dyadic_add_row``).
    Returns ``OK``, ``BREAKDOWN`` (the new pivot is not positive; the factor is
    unchanged) or ``INVALID``.
    """
    hm = metric.rows(H) > 0
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    n1 = n_vars(w)
    if i < 0 or i >= w.pos.shape[0] or w.pos[i] >= 0 or nF >= n1 or (hm and i >= metric.rows(H)):
        return INVALID
    t = w.t
    g = 1.0
    if hm:
        u = w.tmp  # U⁻ᵀ h = D u (u the new column of U)
        for r in range(nF):
            u[r] = metric.entry(H, w.perm[r], i)
        kernels.trsv_unit_t(W, nF, u)
        d0 = metric.entry(H, i, i) + rho
        uu = 0.0
        for r in range(nF):
            uu += u[r] * u[r] / W[r, r]
        g = metric.join_pivot(H, i, w.perm, nF, W, u, rho, d0 - uu)
        if not (d0 > 0.0 and g > metric.rank_floor(H, kernels.machine_eps(W)) * d0):
            return BREAKDOWN
        kernels.gemv_xt(W, nF, kk, u, t)  # XᵀD u
        for r in range(nF):
            W[r, nF] = u[r] / W[r, r]
        W[nF, nF] = g
        for q in range(kk):
            xq = (data.entry(A, w.rows[q], i) - t[q]) / g
            W[nF, n1 + q] = xq
            t[q] = xq
    else:
        for q in range(kk):
            xq = data.entry(A, w.rows[q], i)
            W[nF, n1 + q] = xq
            t[q] = xq
    w.perm[nF] = i
    w.pos[i] = nF
    w.cnt[NF] = nF + 1
    if kk > 0:
        kernels.dyadic_add_row(w.RS, kk, t[:kk], g)
    _count(w)
    return OK


@jit_entry
def change_metric(w: Workspace, v: FloatArray, g: float) -> int:
    """Follow the change ``H + g vvᵀ`` of the metric (``v`` by variable, ``g`` of either sign).

    ``v`` enters or leaves the factor as a row ``[v_F | 0]`` with weight ``|g|``: ``UᵀDU`` changes
    by ``g v_F v_Fᵀ`` and ``UᵀDX = Āᵀ`` stays. What the row leaves in the columns of ``X`` is the
    rank-one change of the Schur complement. ``O(n_F² + n_F k + k²)``. Returns ``OK`` or
    ``BREAKDOWN`` (too many digits lost: the caller must :func:`reset`).
    """
    n1 = n_vars(w)
    nF, kk = w.cnt[NF], w.cnt[K]
    row, left = w.vslack[: n1 + kk], w.mu[: n1 + kk]  # scratch between solves
    for r in range(nF):
        row[r] = v[w.perm[r]]
    for r in range(nF, n1 + kk):
        row[r] = 0.0
    eps = eps_of(w)
    if g > 0.0:
        weight = kernels.dyadic_add_row(w.W, nF, row, g)
        for q in range(kk):
            w.t[q] = row[n1 + q]
        return OK if _schur_loses(w, w.t, weight) else BREAKDOWN
    alpha2 = kernels.dyadic_remove_row(w.W, nF, row, -g, left, w.w, kernels.half_digits(eps))
    if alpha2 == 0.0:
        return BREAKDOWN
    for q in range(kk):
        w.t[q] = left[n1 + q]
    if kk > 0:
        kernels.dyadic_add_row(w.RS, kk, w.t[:kk], -g / alpha2)
    return OK


@jit
def reset(H: Metric, A: Matrix, w: Workspace, rho: float) -> int:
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
    n1 = n_vars(w)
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
    w.cnt[EV_FACTORIZATIONS] += 1
    if hm and metric.ldl_inplace(H, w.perm, nF, rho, w.W) != 0:  # type: ignore[arg-type]
        return BREAKDOWN
    big = A.shape[0] + 1
    _add_rows(A, w, hm, ROWS_KEPT, big, kept)
    _add_rows(A, w, hm, ROWS_NEW, big, NO_COUNT)
    _add_rows(A, w, hm, ROWS_DEPENDENT, big, NO_COUNT)
    for q in range(kept):
        if w.rpos[w.order[q]] < 0:
            _left(w, w.order[q])
    w.cnt[REFACTS] += 1
    return OK


@jit
def transition(H: Metric, A: Matrix, w: Workspace, rho: float) -> int:
    """Move the factor to the face described by ``w.ws``.

    Applies the differences through the four update operations (rows out,
    variables fixed, variables freed, rows in, so dependency is tested on the
    final face), or calls :func:`reset` when there are more than
    ``max(1, (nF + K) // 4)`` changes or an update breaks down.
    """
    n1 = n_vars(w)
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
        return reset(H, A, w, rho)
    grown = 0  # variables freed and rows removed: each may make one dependent row independent
    t0 = timer_start()
    grown += remove_rows(w)
    timer_stop(w, P_REMOVE, t0)
    for i in range(n1):
        if w.ws[i] != FREE and w.pos[i] >= 0:
            t0 = timer_start()
            code = fix_var(H, w, i)
            timer_stop(w, P_FIX, t0)
            if code != OK:
                return reset(H, A, w, rho)
    for i in range(n1):
        if w.ws[i] == FREE and w.pos[i] < 0:
            t0 = timer_start()
            code = free_var(H, A, w, i, rho)
            timer_stop(w, P_FREE, t0)
            if code != OK:
                return reset(H, A, w, rho)
            grown += 1
    if grown > 0:
        forget_measured(w)
    t0 = timer_start()
    joined = _add_rows(A, w, metric.rows(H) > 0, ROWS_NEW, m + 1, NO_COUNT)
    for _ in range(joined):
        _count(w)
    timer_stop(w, P_ADD, t0)
    if grown > 0:
        t0 = timer_start()
        _retest_dependent(H, A, w, grown)
        timer_stop(w, P_RETEST, t0)
    return OK


@jit
def _forward(W: FloatArray, ww: FloatArray, lam: FloatArray, nF: int, kk: int, hm: bool) -> None:
    """Pass 1 over ``W``: ``y = U⁻ᵀww`` (row axpy form) with ``Xᵀy`` into ``lam``; ``ww ← D⁻¹y``."""
    n1 = W.shape[0]
    for q in range(kk):
        lam[q] = 0.0
    for i in range(nF):
        wi = ww[i]
        if hm:
            rowi = W[i, i + 1 : nF]
            tail = ww[i + 1 : nF]
            for j in range(tail.shape[0]):
                tail[j] -= rowi[j] * wi
        xi = W[i, n1 : n1 + kk]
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
    n1 = W.shape[0]
    for q in range(kk):
        t[q] = 0.0
    i = 0
    while i + 3 < nF:
        x0 = W[i, n1 : n1 + kk]
        x1 = W[i + 1, n1 : n1 + kk]
        x2 = W[i + 2, n1 : n1 + kk]
        x3 = W[i + 3, n1 : n1 + kk]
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
        xi = W[i2, n1 : n1 + kk]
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
    n1 = W.shape[0]
    for i in range(nF - 1, -1, -1):
        s = d[i]
        if kk > 0:
            xt = 0.0
            xi = W[i, n1 : n1 + kk]
            for q in range(xi.shape[0]):
                xt += xi[q] * t[q]
            s -= xt
        if hm:
            for j in range(i + 1, nF):
                s -= W[i, j] * d[j]
        d[i] = s


@jit
def _solve_multipliers(w: Workspace, hm: bool) -> bool:
    """Multipliers of the rows in the factor for the gradient ``−w.w`` on the free variables.

    Writes ``w.lam``, and ``w.d`` and ``w.dy`` (scratch of size ``m ≥ K``, rebuilt by the ratio
    test), from which :func:`_backward` makes the direction. Overwrites ``w.w``.

    Projects twice, and again while the next projection would take away more than rounding of
    ``d̃``, or of the first half of the digits of ``D⁻¹y`` if ``d̃`` is less than that. Each
    projection takes away the error of the one before, which tells how good the factor is.
    Returns ``False`` if that stopped to halve while it was more than rounding of ``D⁻¹y`` and than
    half of the digits of ``‖d̃‖²``: the triangle is not that of ``XᵀDX`` any more.
    """
    W = w.W
    nF = w.cnt[NF]
    kk = w.cnt[K]
    ww = w.w
    d = w.d
    lam = w.lam
    t = w.dy
    _forward(W, ww, lam, nF, kk, hm)
    if kk == 0:
        for i in range(nF):
            d[i] = ww[i]
        return True
    eps = eps_of(w)
    noise2 = (ROUNDING * eps) * (ROUNDING * eps)
    whole = _norm2(W, ww, nF, hm)
    last = kernels.ldl_solve(w.RS, kk, lam)  # λ = (XᵀDX)⁻¹Xᵀy
    _project(W, ww, lam, d, t, nF, kk, hm)
    taken = kernels.ldl_solve(w.RS, kk, t)  # the second projection ("twice is enough")
    for q in range(kk):
        lam[q] += t[q]
    while (
        taken < last / _GAIN2
        and taken * (taken / last) > noise2 * eps * whole
        and taken * (taken / last) > noise2 * _norm2(W, d, nF, hm)
    ):
        _project(W, d, t, d, ww, nF, kk, hm)
        last = taken
        taken = kernels.ldl_solve(w.RS, kk, ww)
        for q in range(kk):
            t[q] = ww[q]
            lam[q] += t[q]
    if taken < last / _GAIN2:
        return True
    # the repetitions stopped to help: at rounding of D⁻¹y, or with half of the digits of d̃ right?
    return bool(taken <= max(noise2 * whole, kernels.half_digits(eps) * _norm2(W, d, nF, hm)))


@jit
def correct_multipliers(H: Metric, w: Workspace) -> None:
    """Correct ``w.lam`` by the free part of ``g + Aᵀλ`` (``w.tmp``), one solve with the factor.

    At the minimizer of the face, exact multipliers would leave none. The old multipliers are kept
    in ``w.u``; ``w.d`` is overwritten.
    """
    kk = w.cnt[K]
    for q in range(kk):
        w.u[q] = w.lam[q]
    for r in range(w.cnt[NF]):
        w.w[r] = -w.tmp[w.perm[r]]
    _solve_multipliers(w, metric.rows(H) > 0)
    for q in range(kk):
        w.lam[q] += w.u[q]


@jit
def reduced_gradient(A: Matrix, w: Workspace) -> None:
    """Write ``ĝ = g + Āᵀλ`` (by variable) into ``w.tmp``, with ``λ = w.lam`` of the active rows.

    On the free variables ``ĝ`` is the free residual ``φ``; on the fixed ones it is minus their
    multiplier.
    """
    n1 = w.g.shape[0]
    for i in range(n1):
        w.tmp[i] = w.g[i]
    for q in range(w.cnt[K]):
        lq = w.lam[q]
        if lq != 0.0:
            row = w.rows[q]
            for p in range(data.row_begin(A, row), data.row_end(A, row, n1)):
                w.tmp[data.row_col(A, row, p)] += data.row_val(A, row, p) * lq


@jit
def newton_direction(H: Metric, A: Matrix, w: Workspace) -> bool:
    """Newton direction on the face from the gradient ``w.g`` (by variable).

    Returns ``False`` if the factor turned out not to fit its rows (:func:`_solve_multipliers`):
    the caller must :func:`reset` it and ask again.

    Writes, by factor position: ``w.d`` (direction with ``Ā d = 0`` minimizing
    the quadratic model), ``w.hd`` (``(H + ρI) d`` on ``F``, equal to
    ``−g_F − Āᵀλ``; ``d`` itself in the identity metric) and ``w.lam`` (the
    multipliers of the active rows). ``w.tmp`` is then the reduced gradient
    (:func:`reduced_gradient`).

    With ``y = U⁻ᵀ(−g_F)``: ``λ = (XᵀDX)⁻¹Xᵀy``, ``d̃ = D⁻¹y − Xλ``, one more projection
    of ``d̃`` onto the ``D``-orthogonal complement of ``X`` (``t = (XᵀDX)⁻¹XᵀDd̃``; the first
    one goes through the triangle, so ``XᵀDd̃`` keeps an
    error of ``eps·κ`` that an LP step of unbounded length would turn into drift; ``λ``
    takes the same correction), and ``d = U⁻¹(d̃ − Xt)``. Between nearly dependent rows ``κ`` is
    large, and :func:`_solve_multipliers` projects as often as that needs. In the Cholesky form
    (``R = D^½U``) these are the same ``λ`` and ``d``. The work is organized as three passes
    over the rows of ``W = [U | X]``, which at the sizes of interest does not fit in the
    cache: forward substitution with ``Xᵀy`` accumulated alongside, ``d̃`` with ``XᵀDd̃``
    alongside, and back substitution with the correction ``X t`` inside.
    """
    hm = metric.rows(H) > 0
    nF = w.cnt[NF]
    kk = w.cnt[K]
    g = w.g
    d = w.d
    for r in range(nF):
        w.w[r] = -g[w.perm[r]]
    fits = _solve_multipliers(w, hm)
    _backward(w.W, d, w.dy, nF, kk, hm)
    reduced_gradient(A, w)
    hd = w.hd  # H̃d on F: −g_F − Āᵀλ (d itself in the identity metric)
    for r in range(nF):
        hd[r] = 0.0 - w.tmp[w.perm[r]] if hm else d[r]
    return fits


# What correction() found: every row is on its bound, the step that puts them there, or no step.
ON_ROWS, STEP, MISFIT = map(plain_int, range(3))


@jit
def correction(H: Metric, A: Matrix, w: Workspace) -> int:
    """Write into ``w.d`` the step that puts ``x`` back onto the bounds of the active rows.

    Rows activated within the Harris tolerance, and the rounding of long steps,
    leave ``Ā x`` off the bounds ``b̄``. The correction ``δ`` of least ``H̄``-norm with
    ``Ā δ = b̄ − Ā x`` is ``δ = H̄⁻¹Āᵀ(Ā H̄⁻¹Āᵀ)⁻¹(b̄ − Ā x) = U⁻¹ X (U_SᵀD_SU_S)⁻¹(b̄ − Ā x)``,
    one solve with the factor. It is repeated for what it leaves of ``b̄ − Ā x``, by the rule of the
    projections (:func:`_solve_multipliers`): while its length, in ``H̄``, at least halves, down to
    half of the digits of the first one (what is left moves ``x`` by rounding).

    Returns ``STEP``, or ``MISFIT`` if it stopped to halve: the factor does not fit its rows, and
    ``w.d`` is not to be used. Returns ``ON_ROWS`` if every row is on its bound to one ``eps`` of
    the size of its terms. That is less than other tests allow for rounding (``settings.ROUNDING``):
    the correction costs one solve and moves ``x`` by about the residual, so acting on rounding does
    no harm, while a residual that is left can make the solution miss the tolerance.
    """
    nF = w.cnt[NF]
    kk = w.cnt[K]
    if kk == 0:
        return ON_ROWS
    n1 = n_vars(w)
    eps = eps_of(w)
    miss = w.t
    lam = w.v
    part = w.w
    full = w.dv
    d = w.d
    off = False
    for q in range(kk):
        j = w.rows[q]
        b = w.ubA[j] if w.ws[n1 + j] == UPPER else w.lbA[j]
        s, size = data.row_dot_abs(A, np.int64(j), w.x, n1, abs(b))
        miss[q] = b - s
        if abs(miss[q]) > eps * size:
            off = True
    if not off:
        return ON_ROWS
    for r in range(nF):
        d[r] = 0.0
    for i in range(n1):
        full[i] = 0.0
    for q in range(kk):
        lam[q] = miss[q]
    taken = kernels.ldl_solve(w.RS, kk, lam)
    whole = taken
    while True:
        kernels.gemv_x(w.W, nF, kk, lam, part)
        if metric.rows(H) > 0:
            kernels.trsv_unit(w.W, nF, part)
        for r in range(nF):
            d[r] += part[r]
            full[w.perm[r]] = part[r]
        for q in range(kk):
            miss[q] = miss[q] - data.row_dot(A, np.int64(w.rows[q]), full, n1)
            lam[q] = miss[q]
        last = taken
        taken = kernels.ldl_solve(w.RS, kk, lam)
        if not taken < last / _GAIN2:
            return MISFIT
        if taken <= eps * whole:
            return STEP


@jit
def shift(w: Workspace, length: float) -> None:
    """``x ← x + length·d``, ``d`` by position; the free variables stay in their box.

    ``w.y`` is not updated: the caller recomputes it.
    """
    for r in range(w.cnt[NF]):
        i = w.perm[r]
        w.x[i] = min(max(w.x[i] + length * np.float64(w.d[r]), w.lb[i]), w.ub[i])


@jit_entry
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
