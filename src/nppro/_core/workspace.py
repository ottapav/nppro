"""Static workspace: every buffer the solver touches, allocated once (ROADMAP §5, §7.2).

The workspace is a ``NamedTuple`` of arrays, so it can be passed to compiled
functions as one argument. Sizes follow from ``(n, m, dtype)`` alone, and
:meth:`Workspace.nbytes` gives the total before anything is allocated.

Conventions
-----------
* ``n' = n + 1``: the last variable is the Phase I slack κ.
* ``p = min(m, n')`` bounds the number of independent active affine rows.
* The vectors ``d, hd, w, tmp, lam, t, u, v`` are indexed by *factor position*
  (``d[r]`` belongs to variable ``perm[r]``, ``lam[q]`` to row ``rows[q]``),
  not by variable.
* The face factor ``[U | X]`` lives in ``W``: ``U = W[:nF, :nF]`` (its weights on the diagonal)
  and ``X = W[:nF, n':n'+K]``. Which vectors serve as scratch, and of what, is in
  docs/cpp-port.md.
* The projected path (``path.py``) keeps its data between two face transitions only: in the
  row-block scratch of the factor (``zb`` holds ``N = H̃Āᵀ`` by factor position, ``sb`` the
  Gram factor of ``ĀĀᵀ``) and in the **tails** of ``fbuf`` and ``ibuf``, which no field
  covers; ``path.views`` carves them in compiled code. At most ``c = min(ROW_BLOCK, p)`` rows
  take part in a path (``path_rows``). Every field of the workspace costs each allocation
  (about 3.5 µs to carve) and each call from Python (unboxing), so the path adds none.
* Constraints share one index ``k`` (ROADMAP §6.7): ``k < n'`` is variable ``k``,
  ``k = n' + j`` is affine row ``j``. Each constraint has a value (``x_k`` or ``y_j = A_j x``),
  two bounds, a direction (``d`` of the variable or ``A_j d``) and a code in ``ws``: ``val``,
  ``lo``, ``hi``, ``dv`` hold them in that index. ``x, y, lb, ub, lbA, ubA, dy`` are views
  of their two parts (the same memory), for the code that works on one family.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from nppro._core import data
from nppro._core._jit import jit_inline
from nppro._core.data import Matrix
from nppro._core.kernels import machine_eps
from nppro._core.profile import N_PARTS
from nppro._typing import DType, FloatArray

# Working-set codes (int8, one entry per variable and per affine row).
FREE: int = 0
LOWER: int = -1
UPPER: int = 1
FIXED: int = 2  # equality: active and never released
DEPENDENT: int = 3  # public code only (Result.working_set): an active row outside the factor

# Workspace.dep: what was measured about an active row on the current face. ws holds only the
# membership and the bound side; whether the row is in the factor is rpos >= 0 (face.py).
DEP_NONE: int = 0  # in the factor, or newly active: wants the factor
DEP_FLOOR: int = 1  # judged dependent by the conditioning floor (kernels.dependent_tol2)
# Dependent, but blocked a step: insertion under kernels.evidenced_tol2. An equality starts here: it
# is active for good, so left out it would only come back by blocking a step (wset.set_code).
DEP_BLOCKED: int = 2
DEP_MEASURED: int = (
    3  # blocked, then measured dependent: ignored by the ratio test until the face grows
)
DEP_PROVEN: int = 4  # measured dependent, but the direction moves it: independent (face.prove)
DEP_UNRESOLVED: int = (
    5  # proven, but its pivot is below eps: the factor cannot hold it; ignored as DEP_MEASURED
)

# Indices into the integer counter array ``cnt``.
NF: int = 0  # number of free variables (rows/columns of R)
K: int = 1  # number of independent active affine rows (columns of X)
ITER: int = 2  # engine iterations (solves)
UPDATES: int = 3  # factor updates of the current engine run
REFACTS: int = 4  # factor rebuilds (reset) of the current engine run
SINCE_REFACT: int = 5  # updates since the last rebuild
STALL: int = 6  # consecutive zero-length steps
PHASE1_ITER: int = 7  # engine iterations spent in the Phase I run of the last solve
OUTER_ITER: int = 8  # proximal passes of the main run (1 without a proximal term)
CYC_POWER: int = 9  # cycle detection (Brent): length of the current window, 0 = no snapshot yet
CYC_LEN: int = 10  # iterations since the snapshot
CYC_HITS: int = 11  # times the state equalled the snapshot
CYC_KEY: int = 12  # discrete state of the snapshot (see cycle.state_key)
CYCLED: int = 13  # the run ended because the state repeated (cycle.observe)
INTERRUPT: int = 14  # set by the SIGINT handler of Solver.solve; read by the engine
RESTART_ITER: int = 15  # engine iterations (Phase I included) of attempts that were discarded
ATTEMPTS: int = 16  # attempts of the last run: 1, and one more per restart
TOTAL_UPDATES: int = 17  # factor updates of every engine run of the solve (engine.iterate adds)
TOTAL_REFACTS: int = 18  # factor rebuilds of every engine run of the solve (same)
# Event counters of the whole solve (every engine run; zeroed by Solver.solve), the numbers behind
# Result.stats (ROADMAP M12 item 3). They only count; the one decision that reads them is the
# limit Params.max_solves (EV_SOLVES).
EV_RELEASES: int = 19  # iterations that released constraints
EV_ZERO_STEPS: int = 20  # steps of length zero (blocked at once)
EV_DEGENERATE: int = 21  # degenerate points: virtual perturbations entered (rules.enter_virtual)
EV_VIRTUAL_STEPS: int = 22  # steps blocked by a virtual slack (real length 0)
EV_PREDICTION: int = 23  # Newton solves of the prediction of the working set (predict.py)
EV_SOLVES: int = 24  # all Newton solves: prediction, Phase I, every run, pass and restart
N_EVENTS: int = 6
# 1 if the solve stopped (iteration limit, time limit, Ctrl-C) at a point that violates a row
# beyond the tolerance: before Phase I found a feasible point, or after rounding drift
# (driver.minimize_with_restart)
STOPPED_INFEASIBLE: int = 25
N_COUNTERS: int = 26

NO_LIMIT: int = 2**62  # an integer limit that is never reached

ROW_BLOCK: int = 32  # rows inserted together into the factor (face._add_rows)


def path_rows(n: int, m: int) -> int:
    """Capacity in rows of the projected path (``path.py``): ``min(ROW_BLOCK, p)``."""
    return min(ROW_BLOCK, sizes(n, m)[1])


def path_floats(n: int, m: int) -> int:
    """Floats of the path at the tail of ``fbuf``: ``Z`` (m×c), two m-vectors, two of n', four of c.

    ``path.views`` carves them in this order.
    """
    n1, _ = sizes(n, m)
    c = path_rows(n, m)
    return m * c + 2 * m + 2 * n1 + 4 * c


def path_ints(n: int, m: int) -> int:
    """Integers of the path at the tail of ``ibuf``: two vectors of n' entries, one of c."""
    return 2 * (n + 1) + path_rows(n, m)


def sizes(n: int, m: int) -> tuple[int, int]:
    """Return ``(n', p)`` for a problem with ``n`` variables and ``m`` affine rows."""
    n1 = n + 1
    return n1, min(m, n1)


def _counts(n: int, m: int, dense_a: bool = True) -> tuple[int, int, int]:
    """Return the float, int32 and int8 entry counts of a workspace (layout of ``_carve``)."""
    n1, p = sizes(n, m)
    floats = (
        (m * n1 if dense_a else 0)
        + n1 * (n1 + p)
        + p * p
        + 7 * (n1 + m)
        + 11 * n1
        + 4 * m
        + 4 * p
        + n
    )
    floats += (2 * n1 + 2 * p + ROW_BLOCK) * ROW_BLOCK
    floats += path_floats(n, m)  # (the path's tails are not carved here)
    ints = 2 * n1 + 2 * p + m + 2 * ROW_BLOCK + path_ints(n, m)
    return floats, ints, 3 * n1 + 4 * m


class Params(NamedTuple):
    """Scalar settings of a solve, passed to the compiled routines as one argument.

    ``tol_dual`` and ``tol_rel`` give the dual thresholds ``tol_dual + tol_rel·scale``
    (the scale of the quantity tested: ``max(‖f‖∞, ‖g‖∞)`` for residuals,
    ``max(|fᵀx|, |xᵀHx|)`` for the duality gap).
    """

    tau_dep: float  # rank-test threshold of the face factor (ROADMAP §7.5)
    tol_primal: float  # "at a bound" and row-violation tolerance, relative to max(1, |bound|)
    tol_dual: float  # absolute part of the dual thresholds
    tol_rel: float  # relative part of the dual thresholds
    gamma_x: float  # proportioning parameters of the paper
    gamma_y: float
    refactor_every: int  # updates between rebuilds of the factor
    deadline: float = float("inf")  # time.perf_counter() value at which the solve stops
    interruptible: bool = False  # poll Workspace.cnt[INTERRUPT] (Solver.solve on the main thread)
    predict: bool = True  # predict the working set before a run (predict.py)
    prox_floor: float = 1.0  # the proximal loop may shrink its weight to this fraction of it
    max_solves: int = NO_LIMIT  # Newton solves of the whole solve (cnt[EV_SOLVES])


class Workspace(NamedTuple):
    """All solver buffers. Create with :meth:`allocate`, never build by hand."""

    # problem data owned by the solver (κ slot included)
    f: FloatArray
    lb: FloatArray
    ub: FloatArray
    lbA: FloatArray
    ubA: FloatArray
    A: Matrix  # (m, n'): reduced A plus the κ column, dense or Csr (data.py)
    # constraints in the unified index (n'+m); the per-family arrays are views of these
    val: FloatArray  # [x | y]
    lo: FloatArray  # [lb | lbA]
    hi: FloatArray  # [ub | ubA]
    dv: FloatArray  # [d by variable (0 if fixed) | A d] of the last ratio test
    mu: FloatArray  # multipliers [−ĝ of the fixed variables | λ of the factor rows], else 0
    vslack: FloatArray  # (n'+m) virtual slack of a tied constraint (rules.enter_virtual)
    vside: FloatArray  # (n'+m) its side: −1 lower bound, +1 upper, 0 not tied
    # iterate and step data (n' vectors, position-indexed where noted above)
    x: FloatArray
    g: FloatArray
    d: FloatArray
    hd: FloatArray
    w: FloatArray
    tmp: FloatArray
    xk: FloatArray  # proximal centre
    fk: FloatArray  # shifted objective f − ρ·xk (Phase I: e_κ)
    y: FloatArray  # (m,) A x, kept for every row (rules.step)
    dy: FloatArray  # (m,) A d
    r: FloatArray  # (m,) weights of the rows in a prediction
    cap: FloatArray  # (m,) largest multiplier of a row in a prediction (inf: a hard row)
    # face factor
    W: FloatArray  # (n', n'+p): [U | X]
    RS: FloatArray  # (p, p): Schur factor
    lam: FloatArray  # (p,) multipliers of the factor rows
    t: FloatArray  # (p,) scratch
    u: FloatArray  # (p,) scratch
    v: FloatArray  # (p,) scratch
    zb: FloatArray  # (n', ROW_BLOCK) contiguous block Y = U⁻ᵀĀᵀ of rows being inserted
    tb: FloatArray  # (p, ROW_BLOCK) contiguous block S = U_S⁻ᵀXᵀY
    sb: FloatArray  # (ROW_BLOCK, ROW_BLOCK) coefficients and pivots of the block's rows
    rb: FloatArray  # (n', ROW_BLOCK) residuals of the block's columns against X (face._add_rows)
    cb: FloatArray  # (p, ROW_BLOCK) their coefficients in X, then the correction of T
    # bookkeeping
    perm: NDArray[np.int32]  # factor position -> variable
    pos: NDArray[np.int32]  # variable -> factor position (-1 if not free)
    rows: NDArray[np.int32]  # X column -> affine row
    rpos: NDArray[np.int32]  # affine row -> X column (-1 if not in the factor)
    order: NDArray[np.int32]  # (p,) scratch: the rows of the factor before a rebuild (face.reset)
    block: NDArray[np.int32]  # (2, ROW_BLOCK) rows being inserted, order of acceptance (face)
    dep: NDArray[np.int8]  # (m,) DEP_* of the active rows (meaningless for inactive ones)
    ws: NDArray[np.int8]  # (n'+m) working set
    wk: NDArray[np.int8]  # (n'+m) working set at the proximal centre (prox.finish_fit)
    snap_x: FloatArray  # (n',) iterate at the cycle-detection snapshot
    safe: FloatArray  # (n',) last point verified feasible (rules.keep_feasible)
    snap_ws: NDArray[np.int8]  # (n'+m) working set at the snapshot
    cnt: NDArray[np.int64]  # counters, see the index constants (int64: one compiled signature)
    prof: FloatArray  # (2·N_PARTS,) float64: time and calls of the engine parts (NPPRO_PROFILE)
    plan: NDArray[np.int32]  # pattern of the sparse Newton systems (ldl.make_plan), or empty
    # outputs
    lam_x: FloatArray  # (n,)
    lam_A: FloatArray  # (m,)
    cert: FloatArray  # (n'+m): certificate in the unified index (ROADMAP §6.7)
    # the three buffers every array above (except cnt, prof and plan) is a view of
    fbuf: FloatArray
    ibuf: NDArray[np.int32]
    bbuf: NDArray[np.int8]

    @classmethod
    def allocate(cls, n: int, m: int, dtype: DType = np.float64, *, dense_a: bool = True) -> Self:
        """Allocate and zero all buffers for ``n`` variables and ``m`` affine rows.

        ``dense_a=False`` leaves out the dense block of ``A`` (``A`` is then a ``0 × n'``
        placeholder until a ``data.Csr`` replaces it).
        """
        if n < 0 or m < 0:
            msg = f"n and m must be non-negative, got n={n}, m={m}"
            raise ValueError(msg)
        nf, ni, nb = _counts(n, m, dense_a)
        w = cls._carve(
            n, m, np.zeros(nf, dtype=dtype), np.zeros(ni, dtype=np.int32),
            np.zeros(nb, dtype=np.int8), np.zeros(N_COUNTERS, dtype=np.int64),
            np.zeros(2 * N_PARTS), dense_a,
        )  # fmt: skip
        w.cap[:] = np.inf
        return w

    @classmethod
    def _carve(
        cls, n: int, m: int, fbuf: FloatArray, ibuf: NDArray[np.int32], bbuf: NDArray[np.int8],
        cnt: NDArray[np.int64], prof: FloatArray, dense_a: bool = True,
        plan: NDArray[np.int32] | None = None,
    ) -> Self:  # fmt: skip
        """Build the arrays as views of the three buffers (one layout for allocate and copy)."""
        n1, p = sizes(n, m)
        at = [0, 0, 0]  # next free offset in fbuf, ibuf, bbuf

        # plain integer arithmetic: np.prod on a shape tuple costs ~2 µs, ~40 calls per carve
        def take(kind: int, buf: NDArray[Any], shape: tuple[int, ...]) -> NDArray[Any]:
            start = at[kind]
            size = math.prod(shape)
            at[kind] = start + size
            out = buf[start : start + size]
            return out if len(shape) == 1 else out.reshape(shape)

        def z(*shape: int) -> FloatArray:
            return take(0, fbuf, shape)

        def i32(*shape: int) -> NDArray[np.int32]:
            return take(1, ibuf, shape)

        def i8(*shape: int) -> NDArray[np.int8]:
            return take(2, bbuf, shape)

        val, lo, hi, dv = z(n1 + m), z(n1 + m), z(n1 + m), z(n1 + m)
        perm, pos, rows, rpos, order = i32(n1), i32(n1), i32(p), i32(m), i32(p)
        block = i32(2, ROW_BLOCK)
        pos[:] = -1
        rpos[:] = -1
        return cls(
            f=z(n1), lb=lo[:n1], ub=hi[:n1], lbA=lo[n1:], ubA=hi[n1:], A=z(m if dense_a else 0, n1),
            val=val, lo=lo, hi=hi, dv=dv, mu=z(n1 + m), vslack=z(n1 + m), vside=z(n1 + m),
            x=val[:n1], g=z(n1), d=z(n1), hd=z(n1), w=z(n1), tmp=z(n1), xk=z(n1), fk=z(n1),
            y=val[n1:], dy=dv[n1:], r=z(m), cap=z(m),
            W=z(n1, n1 + p), RS=z(p, p), lam=z(p), t=z(p), u=z(p), v=z(p),
            zb=z(n1, ROW_BLOCK), tb=z(p, ROW_BLOCK), sb=z(ROW_BLOCK, ROW_BLOCK),
            rb=z(n1, ROW_BLOCK), cb=z(p, ROW_BLOCK),
            perm=perm, pos=pos, rows=rows, rpos=rpos, order=order, block=block,
            dep=i8(m), ws=i8(n1 + m), wk=i8(n1 + m), snap_x=z(n1), safe=z(n1), snap_ws=i8(n1 + m),
            cnt=cnt, prof=prof, plan=np.zeros(0, dtype=np.int32) if plan is None else plan,
            lam_x=z(n), lam_A=z(m), cert=z(n1 + m),
            fbuf=fbuf, ibuf=ibuf, bbuf=bbuf,
        )  # fmt: skip

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle the buffers, not the views: views loaded one by one would not share memory."""
        dense_a = isinstance(self.A, np.ndarray)
        return type(self)._restore, (
            self.x.shape[0] - 1, self.y.shape[0], self.fbuf, self.ibuf, self.bbuf, self.cnt,
            self.prof, None if dense_a else self.A, self.plan,
        )  # fmt: skip

    @classmethod
    def _restore(
        cls, n: int, m: int, fbuf: FloatArray, ibuf: NDArray[np.int32], bbuf: NDArray[np.int8],
        cnt: NDArray[np.int64], prof: FloatArray, A: Matrix | None, plan: NDArray[np.int32],
    ) -> Self:  # fmt: skip
        """Undo :meth:`__reduce__`."""
        saved = ibuf.copy()  # _carve initialises the position maps
        w = cls._carve(n, m, fbuf, ibuf, bbuf, cnt, prof, A is None, plan)
        ibuf[:] = saved
        return w if A is None else w._replace(A=A)

    @staticmethod
    def nbytes(n: int, m: int, dtype: DType = np.float64, *, dense_a: bool = True) -> int:
        """Total size in bytes of a workspace for ``(n, m, dtype)`` (ROADMAP §5.1)."""
        nf, ni, nb = _counts(n, m, dense_a)
        return np.dtype(dtype).itemsize * nf + 4 * ni + nb + 8 * N_COUNTERS + 8 * 2 * N_PARTS

    @property
    def A_dense(self) -> FloatArray:  # noqa: N802 (A as the field, the math notation)
        """``A`` as an array, as every new workspace holds it (``Csr`` comes later)."""
        assert isinstance(self.A, np.ndarray), "A is held by compressed rows"
        return self.A

    def total_bytes(self) -> int:
        """Sum of the actual buffer sizes (:meth:`nbytes`, and the plan of a sparse problem)."""
        buffers = (self.fbuf, self.ibuf, self.bbuf, self.cnt, self.prof, self.plan)
        return sum(int(a.nbytes) for a in buffers)

    def fork(self) -> Self:
        """Return a workspace of its own for the same data and iterate, with a cold factor."""
        dense_a = isinstance(self.A, np.ndarray)
        w = type(self).allocate(
            self.x.shape[0] - 1, self.y.shape[0], self.f.dtype.type, dense_a=dense_a
        )
        for dst, src in ((w.f, self.f), (w.lo, self.lo), (w.hi, self.hi), (w.x, self.x)):
            np.copyto(dst, src)
        if isinstance(self.A, np.ndarray):
            np.copyto(w.A_dense, self.A)
        else:
            w = w._replace(A=data.fork(self.A))
        return w._replace(plan=self.plan.copy())  # it holds scratch too

    def copy(self) -> Self:
        """Return an independent copy with the same views (used by tests)."""
        n1, m = self.x.shape[0], self.y.shape[0]
        return self._carve(
            n1 - 1, m, self.fbuf.copy(), self.ibuf.copy(), self.bbuf.copy(),
            self.cnt.copy(), self.prof.copy(), self.A.shape[0] == m, self.plan.copy(),
        )  # fmt: skip


# What the core needs to know of the factor arrays without reading them.
@jit_inline
def n_vars(w: Workspace) -> int:
    """``n' = n + 1``, the variables with the Phase I slack."""
    return int(w.W.shape[0])


@jit_inline
def eps_of(w: Workspace) -> float:
    """Machine epsilon of the workspace's dtype."""
    return machine_eps(w.W)
