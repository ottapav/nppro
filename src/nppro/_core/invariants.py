"""Invariants of the working set, checked at every iteration under ``NPPRO_CHECK=1``.

The engine's state is the iterate ``x`` and the working set ``ws``; the face factor and the
tracked activities ``y`` are derived from them. :func:`check` is called right after
``face.transition`` (the factor then describes ``ws``) and prints one ``CHECK`` line per
violated invariant: its kind, how many entries violate it, the largest violation (relative
to ``max(1, |bound|)``, or to ``tol``) and the entry. Nothing is changed. Off (the default),
no code is compiled in.

Kinds:

* ``var_code``: a variable's code disagrees with ``x`` (``LOWER``/``UPPER`` off its bound,
  ``FIXED`` off both, ``FREE`` outside its box).
* ``factor_vars``: free variables and the variables of the factor differ.
* ``factor_rows``: the factor and the working set disagree: a factor row that is inactive
  or marked dependent, an active row that wants the factor (``face.wants_factor``) outside
  it, ``rows``/``rpos`` out of step.
* ``y_drift``: the tracked activity ``y_j`` differs from ``A_j x`` by more than ``tol``.
* ``active_rows``: a row of the factor is more than ``2·tol`` off the bound of its code.
* ``dependent_rows``: an active row outside the factor is more than ``2·tol`` off its bound.
* ``inactive_rows``: an inactive row violates a bound by more than ``2·tol``.
"""

from __future__ import annotations

import numpy as np

from nppro._core import data
from nppro._core._jit import jit
from nppro._core.face import wants_factor
from nppro._core.settings import INF
from nppro._core.workspace import (
    DEP_NONE,
    FIXED,
    FREE,
    LOWER,
    UPPER,
    Workspace,
    n_vars,
)

KINDS = (
    "var_code",
    "factor_vars",
    "factor_rows",
    "y_drift",
    "active_rows",
    "dependent_rows",
    "inactive_rows",
)
N_KINDS = len(KINDS)
VAR_CODE, FACTOR_VARS, FACTOR_ROWS, Y_DRIFT, ACTIVE_ROWS, DEPENDENT_ROWS, INACTIVE_ROWS = range(
    N_KINDS
)


@jit
def _note(
    count: np.ndarray, worst: np.ndarray, arg: np.ndarray, kind: int, v: float, j: int
) -> None:
    count[kind] += 1
    if v > worst[kind]:
        worst[kind] = v
        arg[kind] = j


@jit
def check(w: Workspace, tol: float, it: int) -> int:
    """Check the invariants of the state; print the violated ones. Returns their number."""
    n1 = n_vars(w)
    m = w.A.shape[0]
    count = np.zeros(N_KINDS, dtype=np.int64)
    worst = np.zeros(N_KINDS)
    arg = np.full(N_KINDS, -1, dtype=np.int64)
    for i in range(n1):
        c = w.ws[i]
        x = w.x[i]
        lo = w.lb[i]
        hi = w.ub[i]
        v = 0.0
        if c == LOWER:
            v = abs(x - lo) / max(1.0, abs(lo))
        elif c == UPPER:
            v = abs(x - hi) / max(1.0, abs(hi))
        elif c == FIXED:  # an equality, or pinned at one bound (start._forcing_rows)
            v = min(abs(x - lo) / max(1.0, abs(lo)), abs(x - hi) / max(1.0, abs(hi)))
        elif c == FREE:
            if x < lo:
                v = (lo - x) / max(1.0, abs(lo))
            elif x > hi:
                v = (x - hi) / max(1.0, abs(hi))
        if v > 0.0:
            _note(count, worst, arg, VAR_CODE, v, i)
        if (c == FREE) != (w.pos[i] >= 0):
            _note(count, worst, arg, FACTOR_VARS, 1.0, i)
    for q in range(w.cnt[1]):  # K
        j = w.rows[q]
        if w.rpos[j] != q:
            _note(count, worst, arg, FACTOR_ROWS, 1.0, j)
    for j in range(m):
        c = w.ws[n1 + j]
        active = c in (LOWER, UPPER, FIXED)
        if w.rpos[j] >= 0:
            if not active or w.dep[j] != DEP_NONE:
                _note(count, worst, arg, FACTOR_ROWS, 1.0, j)
        elif wants_factor(c, w.dep[j]):
            _note(count, worst, arg, FACTOR_ROWS, 1.0, j)
        s = data.row_dot(w.A, j, w.x, n1)
        drift = abs(s - w.y[j]) / max(1.0, abs(s))
        if drift > tol:
            _note(count, worst, arg, Y_DRIFT, drift / tol, j)
        lo = w.lbA[j]
        hi = w.ubA[j]
        dlo = abs(s - lo) / max(1.0, abs(lo)) if lo > -INF else INF
        dhi = abs(s - hi) / max(1.0, abs(hi)) if hi < INF else INF
        if active:
            d = dhi if c == UPPER else dlo
            if c == FIXED:  # an equality, or pinned at one bound
                d = min(dlo, dhi)
            if d > 2.0 * tol:
                kind = ACTIVE_ROWS if w.rpos[j] >= 0 else DEPENDENT_ROWS
                _note(count, worst, arg, kind, d / tol, j)
        else:
            v = 0.0
            if s < lo:
                v = (lo - s) / max(1.0, abs(lo))
            elif s > hi:
                v = (s - hi) / max(1.0, abs(hi))
            if v > 2.0 * tol:
                _note(count, worst, arg, INACTIVE_ROWS, v / tol, j)
    total = 0
    for kind in range(N_KINDS):
        if count[kind] > 0:
            total += count[kind]
            print("CHECK", it, kind, count[kind], worst[kind], arg[kind])
    return total
