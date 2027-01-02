"""Feasible start (ROADMAP §6.5, §6.7): clip, classify, forcing rows, Phase I setup.

The Phase I LP itself runs in :mod:`nppro.core.driver`, through the same engine
as every other solve; this module only prepares and restores the workspace
around it.
"""

from __future__ import annotations

import numpy as np

from nppro.core import certificate, data, rules, wset
from nppro.core.jit import FALSE, TRUE, jit
from nppro.core.settings import INF
from nppro.core.workspace import (
    FIXED,
    FREE,
    LOWER,
    UPPER,
    Workspace,
    eps_of,
    n_vars,
)
from nppro.core.wset import margin


@jit
def box_start(w: Workspace, n: int, tol: float) -> bool:
    """Clip ``x`` into the box and derive the working set from the clipped point.

    Variables within ``tol·max(1, |bound|)`` of a bound become active (and are
    snapped to it), equalities (``lb == ub``) become ``FIXED``, the rest are
    free. An entry that is not finite counts as 0. The κ slot (index ``n``) is pinned at
    zero and ``FIXED``. Returns ``False`` if some ``lb > ub`` (the problem is infeasible).
    """
    for i in range(n):
        lo = w.lb[i]
        hi = w.ub[i]
        if lo > hi:
            return False
        xi = w.x[i]
        if not abs(xi) < INF:  # left by a solve that broke down
            xi = 0.0
        if xi < lo:
            xi = lo
        elif xi > hi:
            xi = hi
        code = FREE
        if lo == hi:
            code = FIXED
        elif lo > -INF and xi <= lo + margin(tol, lo):
            code = LOWER
            xi = lo
        elif hi < INF and xi >= hi - margin(tol, hi):
            code = UPPER
            xi = hi
        w.x[i] = xi
        wset.set_code(w, i, code)
    w.x[n] = 0.0
    w.lb[n] = 0.0
    w.ub[n] = 0.0
    wset.set_code(w, n, wset.TO_FIXED)
    return True


ROWS_OK: int = 0
ROWS_VIOLATED: int = 1  # x is outside some row bound: a Phase I is needed
ROWS_INCONSISTENT: int = 2  # some lbA > ubA: the problem is infeasible
ROWS_INFEASIBLE: int = 3  # a row's activity range misses its bounds (certificate in w.cert)


@jit
def _reaches_beyond(w: Workspace, j: int, n: int, upper: bool, tol: float, size: float) -> bool:
    """Return True if the activity range of row ``j`` surely ends beyond the bound it has to reach.

    ``upper = False``: ``U > lbA``, else ``L < ubA``, by more than the tolerance of
    :func:`_forcing_rows` and all rounding. ``w.y`` is ``A x``, and ``size`` bounds the sum of the
    magnitudes of the terms. From the activity at ``x`` to that end of the range every variable adds
    ``|a_ji|·|end_i − x_i| ≥ 0``, so mostly the activity or a few terms decide.
    """
    bound = np.float64(w.ubA[j] if upper else w.lbA[j])
    if abs(bound) == INF:
        return True
    enough = 2.0 * (tol + n * eps_of(w)) * max(1.0, abs(bound), size)
    slack = bound - w.y[j] if upper else w.y[j] - bound
    if slack > enough:
        return True
    for p in range(data.row_begin(w.A, j), data.row_end(w.A, j, n)):
        a = data.row_val(w.A, j, p)
        if a == 0.0:
            continue
        i = data.row_col(w.A, j, p)
        end = w.lb[i] if (a > 0.0) == upper else w.ub[i]
        slack += abs(np.float64(a) * (np.float64(end) - np.float64(w.x[i])))
        if slack > enough:
            return True
    return False


@jit
def _largest_activity(w: Workspace, n: int) -> float:
    """Return a bound on ``Σ|a_ji|·|v_i|`` for any row, with ``v_i`` ``x_i`` or a finite bound."""
    out = 0.0
    for i in range(n):
        for v in (w.lb[i], w.ub[i], w.x[i]):
            if out < abs(v) < INF:
                out = np.float64(abs(v))
    return 2.0 * n * np.float64(data.max_abs(w.A)) * out


@jit
def _forcing_rows(w: Workspace, n: int, tol: float) -> int:
    """Find rows whose activity range ``[L, U]`` misses or touches their bounds.

    ``U < lbA`` or ``L > ubA`` proves infeasibility (one-row Farkas
    certificate, returned as ``ROWS_INFEASIBLE``). ``U = lbA`` or ``L = ubA``
    within tolerance makes the row an implicit equality: it and its variables
    are fixed (:func:`certificate.force_row`) and the certificates add up in
    ``w.cert``. Returns ``ROWS_OK``, with ``w.y = A x``, or ``ROWS_INFEASIBLE``.

    A row whose range surely ends beyond its bounds is neither: few rows need their whole range.
    """
    n1 = n + 1
    rules.row_activity(w)
    largest = _largest_activity(w, n)
    forced = False
    for j in range(w.A.shape[0]):
        if (
            not forced  # (a forced row moves x)
            and _reaches_beyond(w, j, n, FALSE, tol, largest)
            and _reaches_beyond(w, j, n, TRUE, tol, largest)
        ):
            continue
        low = 0.0
        high = 0.0
        low_inf = False
        high_inf = False
        size = 0.0
        for p in range(data.row_begin(w.A, j), data.row_end(w.A, j, n)):
            i = data.row_col(w.A, j, p)
            a = data.row_val(w.A, j, p)
            if a == 0.0:
                continue
            lo = w.lb[i]
            hi = w.ub[i]
            t_lo = a * lo if a > 0.0 else a * hi  # smallest contribution
            t_hi = a * hi if a > 0.0 else a * lo  # largest contribution
            if (a > 0.0 and lo == -INF) or (a < 0.0 and hi == INF):
                low_inf = True
            else:
                low += t_lo
                size += abs(t_lo)
            if (a > 0.0 and hi == INF) or (a < 0.0 and lo == -INF):
                high_inf = True
            else:
                high += t_hi
                size += abs(t_hi)
        lbA = w.lbA[j]
        ubA = w.ubA[j]
        if not high_inf and lbA > -INF:
            slack = high - lbA
            if slack < -tol * max(1.0, abs(lbA), size):
                certificate.clear(w)
                w.cert[n1 + j] = -1.0
                for p in range(data.row_begin(w.A, j), data.row_end(w.A, j, n)):
                    w.cert[data.row_col(w.A, j, p)] = data.row_val(w.A, j, p)
                return ROWS_INFEASIBLE
            if slack <= tol * max(1.0, abs(lbA), size):
                certificate.force_row(w, j, FALSE)
                forced = True
        if not low_inf and ubA < INF:
            slack = ubA - low
            if slack < -tol * max(1.0, abs(ubA), size):
                certificate.clear(w)
                w.cert[n1 + j] = 1.0
                for p in range(data.row_begin(w.A, j), data.row_end(w.A, j, n)):
                    w.cert[data.row_col(w.A, j, p)] = -data.row_val(w.A, j, p)
                return ROWS_INFEASIBLE
            if slack <= tol * max(1.0, abs(ubA), size):
                certificate.force_row(w, j, TRUE)
                forced = True
    if forced:
        rules.row_activity(w)
    return ROWS_OK


@jit
def row_start(w: Workspace, tol: float) -> int:
    """Row part of the start: ``y = A x``, forcing rows and the row working set.

    Implicit equalities found from the activity ranges are fixed first and
    their certificates accumulate in ``w.cert`` (which the caller cleared).
    Then every other row within ``tol·max(1, |bound|)`` of a bound becomes
    active, an equality (``lbA == ubA``) becomes ``FIXED``, the rest are
    inactive. Returns ``ROWS_OK``, ``ROWS_VIOLATED`` when ``x`` lies outside a
    row bound by more than that tolerance, ``ROWS_INCONSISTENT`` when some
    ``lbA > ubA`` or ``ROWS_INFEASIBLE`` (see :func:`_forcing_rows`).
    """
    n1 = n_vars(w)
    n = n1 - 1
    m = w.A.shape[0]
    for j in range(m):
        if w.lbA[j] > w.ubA[j]:
            return ROWS_INCONSISTENT
        wset.set_code(w, n1 + j, wset.TO_FREE)
    if _forcing_rows(w, n, tol) == ROWS_INFEASIBLE:
        return ROWS_INFEASIBLE
    if not certificate.is_zero(w) and certificate.farkas_ok(w, tol):
        return ROWS_INFEASIBLE  # forced variables contradict each other
    out = ROWS_OK
    for j in range(m):
        if w.ws[n1 + j] == FIXED:  # forced above
            continue
        lo = w.lbA[j]
        hi = w.ubA[j]
        yj = w.y[j]
        code = FREE
        below = lo > -INF and yj < lo - margin(tol, lo)
        above = hi < INF and yj > hi + margin(tol, hi)
        if below or above:
            out = ROWS_VIOLATED
        elif lo == hi:
            code = FIXED
        elif lo > -INF and yj <= lo + margin(tol, lo):
            code = LOWER
        elif hi < INF and yj >= hi - margin(tol, hi):
            code = UPPER
        wset.set_code(w, n1 + j, code)
    return out


@jit
def phase1_setup(w: Workspace, tol: float) -> None:
    """Turn the workspace into the Phase I feasibility LP ``min κ`` with violation column ``r``.

    ``r = clip(Ax, lbA, ubA) − Ax`` divided by ``s = ‖r‖∞`` becomes the κ column of
    ``A``, so ``(x, κ=s)`` is feasible; κ starts at its upper bound ``s`` and the
    objective is ``e_κ`` (in ``fk``). The normalization keeps the κ column of the size
    of the other entries of the (scaled) rows: a raw violation of 1e4 next to unit
    entries would make the Schur factor so ill-conditioned that its rank test calls
    independent rows dependent. Only a violation beyond ``tol·max(1, |bound|)`` counts, the
    rest is rounding (a row at its bound that misses it by ``1e-16`` would get a
    column whose only free entry is that speck and a factor pivot to match).
    Violated rows become active at the bound they miss.
    """
    n1 = n_vars(w)
    n = n1 - 1
    rules.row_activity(w)  # κ = 0 here, so this is A x
    for j in range(w.A.shape[0]):
        yj = w.y[j]
        lo = w.lbA[j]
        hi = w.ubA[j]
        r = 0.0
        if lo > -INF and yj < lo - margin(tol, lo):
            r = lo - yj
            wset.set_code(w, n1 + j, wset.TO_LOWER)
        elif hi < INF and yj > hi + margin(tol, hi):
            r = hi - yj
            wset.set_code(w, n1 + j, wset.TO_UPPER)
        data.set_kappa(w.A, j, r)
    size = 0.0
    for j in range(w.A.shape[0]):
        size = max(size, abs(data.kappa(w.A, j)))
    if size > 0.0:
        for j in range(w.A.shape[0]):
            data.set_kappa(w.A, j, data.kappa(w.A, j) / size)
    else:
        size = 1.0
    w.x[n] = size
    w.lb[n] = 0.0
    w.ub[n] = size
    wset.set_code(w, n, wset.TO_UPPER)
    for i in range(n1):
        w.fk[i] = 0.0
    w.fk[n] = 1.0


@jit
def phase1_feasible(w: Workspace, tol: float) -> bool:
    """Return True if the Phase I optimum ``κ*`` leaves the rows feasible within tolerance."""
    return phase1_violation(w) <= tol


@jit
def phase1_violation(w: Workspace) -> float:
    """Return the violation that the Phase I slack still stands for, relative to the bound."""
    n = n_vars(w) - 1
    kappa = w.x[n]
    worst = 0.0
    for j in range(w.A.shape[0]):
        r = data.kappa(w.A, j)
        if r == 0.0:
            continue
        bound = w.lbA[j] if r > 0.0 else w.ubA[j]  # the bound the row missed
        v = kappa * abs(r) / max(1.0, abs(bound))
        if v > worst:
            worst = v
    return worst


@jit
def phase1_restore(w: Workspace) -> None:
    """Undo :func:`phase1_setup`: κ back to ``FIXED`` at 0 with a zero column, ``fk ← f``."""
    n1 = n_vars(w)
    n = n1 - 1
    for j in range(w.A.shape[0]):
        data.set_kappa(w.A, j, 0.0)
    w.x[n] = 0.0
    w.lb[n] = 0.0
    w.ub[n] = 0.0
    wset.set_code(w, n, wset.TO_FIXED)
    for i in range(n1):
        w.fk[i] = w.f[i]
