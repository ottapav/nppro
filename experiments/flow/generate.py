"""Small random QPs with a known solution and controlled phenomena, for studying the engine's flow.

Every problem is built from its KKT conditions: a point ``x*``, the constraints tight there
and their multipliers are chosen first, then ``f = g − H x*`` with
``g = Σ s_k c_k a_k`` (``a_k`` the gradient of tight constraint ``k``, ``s_k = +1`` at a
lower bound, ``−1`` at an upper bound, ``c_k ≥ 0``). The KKT conditions hold at ``x*``, so for
a convex problem its objective is the optimum whatever the engine does, and the phenomena
are known exactly rather than inferred:

* ``weak``: tight constraints with ``c_k = 0`` (dual degeneracy: the multiplier is zero, the
  constraint may or may not stay in the working set);
* ``dependent``: tight rows that are combinations of other tight rows (primal degeneracy:
  more tight constraints than independent ones);
* ``near``: inactive constraints whose slack at ``x*`` is tiny (1e-9 .. 1e-5), below or near
  the tolerances (the Harris ratio test decides about them);
* ``cond``: condition number of ``H`` (dense, random eigenvectors: every variable coupled);
* ``rank``: rank of ``H`` (``rank < n``: semidefinite, the proximal loop runs; 0: an LP);
* ``n_tight``: how many constraints are tight (for an LP, at least ``n`` for a vertex).

Families are sets of these knobs, each isolating one phenomenon against the plain case.
Sequences (``sequence``) keep ``H`` and ``A`` and move ``x*`` and the multipliers a little per
step, as a receding-horizon controller sees its problems; the active set changes when a
multiplier crosses zero or a free coordinate reaches a bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

INF = np.inf


@dataclass
class Spec:
    n: int
    m: int
    cond: float = 1e2
    rank: int | None = None  # None: n (positive definite)
    tight_x: float = 0.3  # fraction of variables at a bound at x*
    tight_rows: float = 0.4  # fraction of rows tight at x*
    weak: float = 0.0  # fraction of tight constraints with a zero multiplier
    dependent: int = 0  # tight rows that are combinations of other tight rows
    near: int = 0  # inactive constraints with a tiny slack
    equality: float = 0.0  # fraction of tight rows that are equalities
    hess: str = "random"  # "random" (random eigenvectors), "mmatrix", "mixed" (see hessian)
    c_scale: float = 1.0  # size of the multipliers of the tight constraints


@dataclass
class QP:
    H: np.ndarray
    f: np.ndarray
    A: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    lbA: np.ndarray
    ubA: np.ndarray
    x_star: np.ndarray
    obj_star: float
    tight: np.ndarray  # (n + m,) bool: tight at x*
    weak: np.ndarray  # (n + m,) bool: tight with a zero multiplier
    info: dict = field(default_factory=dict)


def coupled(n: int, cond: float, signs: bool, rng: np.random.Generator) -> np.ndarray:
    """``H = s·I − B`` with ``|B|`` dense and random, condition number ``cond``.

    ``signs=False``: ``B ≥ 0``, an M-matrix (all couplings attract). ``signs=True``: the
    entries of ``B`` get random signs, which in general no change of the variables' signs
    turns into an M-matrix (mixed coupling). Same construction, same conditioning.
    """
    b = np.abs(rng.standard_normal((n, n)))
    b = (b + b.T) / 2
    np.fill_diagonal(b, 0.0)
    if signs:
        sg = np.triu(rng.choice([-1.0, 1.0], (n, n)), 1)
        b *= sg + sg.T
    ev = np.linalg.eigvalsh(b)
    lo, hi = ev[0], ev[-1]
    # H = s I − B has eigenvalues s − ev: choose s so that (s − lo) / (s − hi) = cond
    s = (cond * hi - lo) / (cond - 1.0)
    return s * np.eye(n) - b


def hessian(n: int, cond: float, rank: int | None, rng: np.random.Generator,
            kind: str = "random") -> np.ndarray:  # fmt: skip
    if kind != "random":
        return coupled(n, cond, kind == "mixed", rng)
    r = n if rank is None else rank
    if r == 0:
        return np.zeros((n, n))
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = np.zeros(n)
    ev[:r] = np.logspace(0, -np.log10(cond), r)
    h = (q * ev) @ q.T
    return (h + h.T) / 2


def build(spec: Spec, rng: np.random.Generator, H: np.ndarray | None = None,
          A: np.ndarray | None = None, state: dict | None = None) -> QP:  # fmt: skip
    """One problem of ``spec``; ``H``, ``A`` and ``state`` (signs, sets) are reused in sequences."""
    n, m = spec.n, spec.m
    if H is None:
        H = hessian(n, spec.cond, spec.rank, rng, spec.hess)
    if state is None:
        state = _choose_sets(spec, rng)
    if A is None:
        A = rng.standard_normal((m, n))
        for j, (i, k, w) in state["combos"].items():  # dependent rows: combinations of tight rows
            A[j] = w[0] * A[i] + w[1] * A[k]
    x = state["x"]
    lb, ub = -np.ones(n), np.ones(n)
    lb[state["free_x"]] = -INF  # some variables unbounded below or above
    ub[state["free_x_up"]] = INF
    y = A @ x
    lbA, ubA = y - state["slack_lo"], y + state["slack_hi"]
    tight = np.zeros(n + m, bool)
    sign = np.zeros(n + m)
    for i in state["tx"]:
        s = state["sx"][i]
        if s > 0:
            x[i] = lb[i] = -1.0
        else:
            x[i] = ub[i] = 1.0
        tight[i], sign[i] = True, s
    y = A @ x
    lbA, ubA = y - state["slack_lo"], y + state["slack_hi"]
    for j in state["tr"]:
        s = state["sr"][j]
        if s == 0:  # equality
            lbA[j] = ubA[j] = y[j]
        elif s > 0:
            lbA[j] = y[j]
        else:
            ubA[j] = y[j]
        tight[n + j] = True
        sign[n + j] = 1.0 if s >= 0 else -1.0
    for j in state["near_rows"]:  # inactive, tiny slack on one side
        lbA[j] = y[j] - state["near_eps"][j]
    c = state["c"]
    grads = np.vstack([np.eye(n), A])
    g = (sign * c * tight) @ grads
    f = g - H @ x
    obj = float(0.5 * x @ H @ x + f @ x)
    weak = tight & (c == 0.0)
    return QP(H, f, A, lb, ub, lbA, ubA, x.copy(), obj, tight, weak,
              {"n_tight": int(tight.sum()), "n_weak": int(weak.sum())})  # fmt: skip


def _choose_sets(spec: Spec, rng: np.random.Generator) -> dict:
    n, m = spec.n, spec.m
    x = rng.uniform(-0.8, 0.8, n)
    order = rng.permutation(n)
    ntx = round(spec.tight_x * n)
    tx = order[:ntx]
    rest = order[ntx:]
    free_x = rest[: len(rest) // 5]  # a few unbounded variables (never tight)
    free_x_up = rest[len(rest) // 5 : 2 * len(rest) // 5]
    sx = {int(i): rng.choice([-1.0, 1.0]) for i in tx}
    rows = rng.permutation(m)
    ntr = round(spec.tight_rows * m)
    tr = list(rows[:ntr])
    inactive = list(rows[ntr:])
    combos: dict[int, tuple[int, int, np.ndarray]] = {}
    for _ in range(
        min(spec.dependent, len(inactive))
    ):  # turn inactive rows into dependent tight ones
        if len(tr) < 2:
            break
        j = inactive.pop()
        i, k = rng.choice(tr, 2, replace=False)
        combos[int(j)] = (int(i), int(k), rng.uniform(0.5, 1.5, 2) * rng.choice([-1, 1], 2))
        tr.append(j)
    sr = {}
    for j in tr:
        sr[int(j)] = 0 if rng.random() < spec.equality else rng.choice([-1, 1])
    slack_lo = rng.uniform(0.1, 1.0, m) * np.where(rng.random(m) < 0.2, INF, 1.0)
    slack_hi = rng.uniform(0.1, 1.0, m) * np.where(rng.random(m) < 0.2, INF, 1.0)
    near_rows = inactive[: spec.near]
    near_eps = {int(j): 10.0 ** rng.uniform(-9, -5) for j in near_rows}
    c = np.zeros(n + m)
    c[tx] = spec.c_scale * rng.uniform(0.1, 2.0, len(tx))
    for j in tr:
        c[n + j] = spec.c_scale * rng.uniform(0.1, 2.0)
    for j in combos:  # a dependent row's multiplier is not identifiable: give it none
        c[n + j] = 0.0
    tight_idx = np.r_[tx, n + np.array(tr, int)].astype(int)
    nweak = round(spec.weak * len(tight_idx))
    c[rng.choice(tight_idx, nweak, replace=False)] = 0.0
    return {"x": x, "tx": tx, "sx": sx, "tr": tr, "sr": sr, "free_x": free_x,
            "free_x_up": free_x_up, "slack_lo": slack_lo, "slack_hi": slack_hi,
            "near_rows": near_rows, "near_eps": near_eps, "c": c, "combos": combos}  # fmt: skip


def sequence(spec: Spec, steps: int, rng: np.random.Generator, drift: float = 0.05) -> list[QP]:
    """Problems with one ``H`` and ``A`` whose solution drifts (a receding-horizon controller).

    Per step, ``x*`` of the free coordinates moves by ``drift``; a free coordinate that
    reaches ``±1`` becomes tight; the multipliers move by ``drift`` and a tight constraint
    whose multiplier crosses zero leaves the tight set (its coordinate moves inward).
    """
    st = _choose_sets(spec, rng)
    first = build(spec, rng, state=st)
    H, A = first.H, first.A
    out = [first]
    n = spec.n
    for _ in range(steps - 1):
        st = {**st, "x": st["x"].copy(), "c": st["c"].copy(), "sx": dict(st["sx"])}
        tx = set(int(i) for i in st["tx"])
        free = [i for i in range(n) if i not in tx]
        st["x"][free] += drift * rng.standard_normal(len(free))
        for i in free:
            if abs(st["x"][i]) >= 1.0 and i not in st["free_x"] and i not in st["free_x_up"]:
                tx.add(i)
                st["sx"][i] = -1.0 if st["x"][i] > 0 else 1.0
                st["c"][i] = 0.0
        st["c"] += drift * rng.standard_normal(st["c"].size) * (st["c"] != 0)
        for i in list(tx):
            if st["c"][i] < 0.0:
                tx.discard(i)
                st["c"][i] = 0.0
                st["x"][i] = 0.9 * (-st["sx"][i])  # back inside, on the same side
        st["c"] = np.maximum(st["c"], 0.0)
        st["tx"] = np.array(sorted(tx), int)
        st["x"] = np.clip(st["x"], -0.95, 0.95)
        out.append(build(spec, rng, H=H, A=A, state=st))
    return out


FAMILIES: dict[str, dict] = {
    "plain": {},
    "weak": {"weak": 0.5},
    "dependent": {"dependent": 4},
    "near": {"near": 6},
    "illcond": {"cond": 1e8},
    "semidef": {"rank": -3},  # rank n // 3
    "lp": {"rank": 0, "tight_x": 0.5, "tight_rows": 0.6},
    "many_tight": {"tight_x": 0.6, "tight_rows": 0.7},
    # box-dominated, coupled, strongly active (an MPC with saturated inputs): M-matrix
    # coupling against mixed coupling of the same conditioning
    "box_mmatrix": {"hess": "mmatrix", "cond": 1e3, "tight_x": 0.6, "m_max": 0, "c_scale": 10.0},
    "box_mixed": {"hess": "mixed", "cond": 1e3, "tight_x": 0.6, "m_max": 0, "c_scale": 10.0},
}


def spec_of(family: str, rng: np.random.Generator) -> Spec:
    n = int(rng.integers(5, 26))
    kw = dict(FAMILIES[family])
    m_max = kw.pop("m_max", int(1.5 * n))
    m = int(rng.integers(0, m_max + 1))
    if kw.get("rank") == -3:
        kw["rank"] = max(1, n // 3)
    return Spec(n=n, m=m, **kw)
