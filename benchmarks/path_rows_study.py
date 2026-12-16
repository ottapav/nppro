"""Cost model of three routes to the same optimum, from the factor operations of the engine.

Multiply-add (MAC) **counts**, not times, applied to the event sequences of real solves of random
dense QPs (`H` condition 100, start at x = 0, three seeds per family). The costs of the face factor
come from ROADMAP §4.2 (n_F = free variables, K = active rows, m = rows):

    solve n_F² + n_F K + K²         fix_var 0.7 n_F² + n_F K + K²     free_var / add_row as solve
    remove_row n_F K + K²           reset n_F³/3 + n_F² K + n_F K²    first factorization n³/3

A block of changes costs the sum of the operations when it is at most (n_F + K)/4, else one reset
of the new face (the engine's `face.transition` rule). Nothing is formed as a matrix: the routes
use the UDU factors only, plus the arrays named below.

A  one event per iteration (the engine today). Event stream: an emulation of the classic loop
   (Newton step capped at the first breakpoint, block release), scaled to the engine's own
   iteration count. Per iteration: solve, row rates m·n_F, gradient update n·n_F, one change.
D  the Euclidean projected path through variable events, a row hit ends the path. One solve per
   path. Needs a second factor of the Gram matrix `ĀĀᵀ` (identity metric; here K² per change) and
   three stored arrays: `N = H̃Āᵀ` (n_F×K), `Z = A Āᵀ` (m×K) and the factor itself. Per segment:
   2 n_F K + 2K² + m K + 5 n_F; per frozen variable: n_F K (N) + m K (Z) + K² + n_F; a row that
   ends the path adds a column to N (n_F²) and Z (m n_F). Releases also maintain N, Z, the factor.
E  the same events as A, grouped into runs between face minimizers, frozen bounds and rows added
   to the *augmented* KKT system (one Schur factor, no update of the face factor inside the
   run). Per added constraint: a column of H̄⁻¹ (n_F²/6 + n_F²/2 for a bound, n_F² for a row),
   the border of the Schur factor ((K+i)² + n_F (K+i)) and the new direction (n_F (K+i)).

    python benchmarks/path_rows_study.py [seeds]
"""

from __future__ import annotations

import sys

import numpy as np

from nppro import Options, Problem, Solver
from nppro.testing import pathref as pr

# (n, m, scale of the row ranges): scale controls how many rows end up active
FAMILIES = (
    (40, 20, 0.5),
    (150, 100, 0.15),
    (200, 2, 0.5),
    (200, 20, 0.5),
    (200, 40, 0.02),
    (200, 100, 0.02),
    (300, 5, 0.5),
    (300, 60, 0.3),
    (300, 150, 0.15),
)


def make(n: int, m: int, seed: int, scale: float, cond: float = 100.0):
    rng = np.random.default_rng(seed + 10 * n)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    H = (Q * np.logspace(0, np.log10(cond), n)) @ Q.T
    H = (H + H.T) / 2
    f = -H @ rng.standard_normal(n)
    A = rng.standard_normal((m, n)) / np.sqrt(n)
    la = -np.abs(rng.standard_normal(m)) * scale - 0.05
    ua = np.abs(rng.standard_normal(m)) * scale + 0.05
    lb = -np.abs(rng.standard_normal(n)) - 0.05
    ub = np.abs(rng.standard_normal(n)) + 0.05
    return H, f, A, lb, ub, la, ua


# ---- operation costs of the face factor (ROADMAP §4.2) ------------------------------------------
def c_solve(nf: float, k: float) -> float:
    return nf * nf + nf * k + k * k


def c_fix(nf: float, k: float) -> float:
    return 0.7 * nf * nf + nf * k + k * k


def c_rm(nf: float, k: float) -> float:
    return nf * k + k * k


def c_reset(nf: float, k: float) -> float:
    return nf**3 / 3 + nf * nf * k + nf * k * k


def transition(
    nf: int, k: int, fixes: int = 0, frees: int = 0, adds: int = 0, rms: int = 0
) -> float:
    """Cost of applying a block of changes to the face factor (the engine's rule)."""
    changes = fixes + frees + adds + rms
    if changes == 0:
        return 0.0
    if changes <= max(1, (nf + k) // 4):
        return (
            fixes * c_fix(nf, k)
            + (frees + adds) * c_solve(nf, k)  # free_var and add_row cost about a solve
            + rms * c_rm(nf, k)
        )
    return c_reset(nf - fixes + frees, k + adds - rms)


# ---- the event stream of the one-event-per-iteration route --------------------------------------
def legacy_steps(H, f, A, lb, ub, la, ua, tol: float = 1e-9, max_iter: int = 3000) -> list[pr.Step]:
    """Classic loop: Newton step capped at the first breakpoint; block release at a minimizer."""
    n, m = len(f), len(la)
    x = np.zeros(n)
    vcode = np.zeros(n, dtype=np.int64)
    rcode = np.zeros(m, dtype=np.int64)
    steps: list[pr.Step] = []
    while len(steps) < max_iter:
        g = H @ x + f
        F = np.flatnonzero(vcode == 0).astype(np.int64)
        R = np.flatnonzero(rcode != 0).astype(np.int64)
        nf, k = len(F), len(R)
        d = pr.newton_direction(H, g, A, F, R)
        if nf == 0 or np.abs(d).max() <= tol * (1.0 + np.abs(x).max()):
            scale = tol * (1.0 + np.abs(g).max())
            sgn = np.where(rcode[R] == -1, 1.0, -1.0)
            kap = np.zeros(k)
            if k and nf:
                kap = np.linalg.lstsq(A[np.ix_(R, F)].T * sgn, g[F], rcond=None)[0]
            gs = g - (A[R].T * sgn) @ kap if k else g.copy()
            mu_v = np.where(vcode == -1, gs, np.where(vcode == 1, -gs, 0.0))
            bad_v = (vcode != 0) & (mu_v < -scale)
            bad_r = R[kap < -scale] if k else np.zeros(0, dtype=np.int64)
            if not bad_v.any() and len(bad_r) == 0:
                return steps
            steps.append(
                pr.Step("release", nf, k, released_vars=int(bad_v.sum()), released_rows=len(bad_r))
            )
            vcode[bad_v] = 0
            rcode[bad_r] = 0
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            tv = np.where(d < 0, (lb - x) / d, np.where(d > 0, (ub - x) / d, np.inf))
            tv = np.where(vcode == 0, np.maximum(tv, 0.0), np.inf)
            ar = A @ d
            y = A @ x
            tr = np.where(ar < -1e-13, (la - y) / ar, np.where(ar > 1e-13, (ua - y) / ar, np.inf))
            tr = np.where(rcode == 0, np.maximum(tr, 0.0), np.inf)
        iv = int(np.argmin(tv))
        ir = int(np.argmin(tr)) if m else 0
        t = min(tv[iv], tr[ir] if m else np.inf)
        x = x + min(1.0, t) * d
        var = row = 0
        if t < 1.0:
            if m and tr[ir] <= tv[iv]:
                rcode[ir] = -1 if ar[ir] < 0 else 1
                row = 1
            else:
                vcode[iv] = -1 if d[iv] < 0 else 1
                x[iv] = lb[iv] if d[iv] < 0 else ub[iv]
                var = 1
        steps.append(pr.Step("path", nf, k, 1, var, row, moving=nf, event_moving=nf * var))
    raise RuntimeError("legacy loop did not converge")


# ---- the three cost models ----------------------------------------------------------------------
def cost_a(steps: list[pr.Step], n: int, m: int) -> dict[str, float]:
    """One event per iteration."""
    c = {"first factorization": n**3 / 3, "face changes": 0.0, "solves": 0.0, "path work": 0.0}
    for s in steps:
        if s.kind == "release":
            c["face changes"] += transition(s.n_f, s.k, frees=s.released_vars, rms=s.released_rows)
        else:
            c["solves"] += c_solve(s.n_f, s.k)
            c["path work"] += m * s.n_f + n * s.n_f  # row rates, gradient update
            c["face changes"] += transition(s.n_f, s.k, fixes=s.var_events, adds=s.row_events)
    return c


def cost_d(steps: list[pr.Step], n: int, m: int) -> dict[str, float]:
    """Euclidean path through variable events; a row ends the path."""
    c = {"first factorization": n**3 / 3, "face changes": 0.0, "solves": 0.0, "path work": 0.0}
    for s in steps:
        nf, k = s.n_f, s.k
        if s.kind == "release":
            c["face changes"] += transition(nf, k, frees=s.released_vars, rms=s.released_rows)
            # maintain N (two row/column updates per freed variable), Z and the Gram factor
            c["path work"] += s.released_vars * (2 * nf * k + m * k + k * k)
            c["path work"] += s.released_rows * (nf + m)
            continue
        c["solves"] += c_solve(nf, k)
        c["path work"] += n * nf + m * nf  # gradient update, first row rates
        c["path work"] += 2 * k * s.moving + 2 * k * k * s.segments + m * k * s.segments
        c["path work"] += 5 * s.moving
        c["path work"] += s.event_moving * (k + 1) + s.var_events * (m * k + k * k)
        c["path work"] += s.row_events * (nf * nf + m * nf + nf * k + k * k)
        c["face changes"] += transition(nf, k, fixes=s.var_events, adds=s.row_events)
    return c


def cost_e(steps: list[pr.Step], n: int, m: int) -> dict[str, float]:
    """The events of A, grouped into runs in the augmented KKT system."""
    c = {"first factorization": n**3 / 3, "face changes": 0.0, "solves": 0.0, "path work": 0.0}
    run: list[pr.Step] = []

    def flush() -> None:
        if not run:
            return
        nf, k = run[0].n_f, run[0].k
        events = [("var" if s.var_events else "row") for s in run if s.var_events or s.row_events]
        c["solves"] += c_solve(nf, k)
        c["path work"] += n * nf + m * nf  # gradient update at the end, first row rates
        for i, kind in enumerate(events):
            e = k + i  # constraints in the augmented system before this one
            c["path work"] += nf * nf * (2 / 3 if kind == "var" else 1.0)  # column of H̄⁻¹
            c["path work"] += nf * e + e * e  # border of the Schur factor
            c["path work"] += nf * e + 4 * nf + m * nf  # new direction and row rates
        b = sum(s.var_events for s in run)
        r = sum(s.row_events for s in run)
        c["face changes"] += transition(nf, k, fixes=b, adds=r)
        run.clear()

    for s in steps:
        if s.kind == "release":
            flush()
            c["face changes"] += transition(s.n_f, s.k, frees=s.released_vars, rms=s.released_rows)
            continue
        run.append(s)
        if not (s.var_events or s.row_events):  # a full step: the face minimizer
            flush()
    flush()
    return c


def main() -> None:
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    print(
        f"{'n':>4} {'m':>4} | {'K/nF':>5} {'eng':>4} {'A':>4} {'D':>3} {'var':>4} {'row':>4} | "
        f"{'A':>8} {'D':>8} {'E':>8} | {'A/D':>5} {'A/E':>5} | D: share of "
        f"{'1st fact':>8} {'changes':>7} {'solves':>6} {'path':>5}"
    )
    for n, m, scale in FAMILIES:
        acc: dict[str, float] = {}
        for seed in range(seeds):
            H, f, A, lb, ub, la, ua = make(n, m, seed, scale)
            eng = Solver(Problem(H, f, A, lb, ub, la, ua), Options()).solve()
            a_steps = legacy_steps(H, f, A, lb, ub, la, ua)
            d_res = pr.solve(H, f, A, lb, ub, la, ua, rows_end_path=True)
            obj = lambda z, H=H, f=f: 0.5 * z @ H @ z + f @ z  # noqa: E731
            assert abs(obj(d_res.x) - obj(eng.x)) < 1e-8
            scale_a = eng.iterations / max(len(a_steps), 1)  # the engine needs fewer passes
            a = cost_a(a_steps, n, m)
            d = cost_d(d_res.steps, n, m)
            e = cost_e(a_steps, n, m)
            path_steps = [s for s in d_res.steps if s.kind == "path"]
            vals = {
                "eng": eng.iterations,
                "a_its": len(a_steps),
                "d_its": d_res.outer,
                "var": d_res.var_events,
                "row": d_res.row_events,
                "kf": float(np.mean([s.k / max(s.n_f, 1) for s in path_steps])),
                "A": scale_a * sum(a.values()),
                "D": sum(d.values()),
                "E": scale_a * sum(e.values()),
                **{f"d_{key}": value for key, value in d.items()},
            }
            for key, value in vals.items():
                acc[key] = acc.get(key, 0.0) + value / seeds
        dt = acc["D"]
        print(
            f"{n:>4} {m:>4} | {acc['kf']:>5.2f} {acc['eng']:>4.0f} {acc['a_its']:>4.0f} "
            f"{acc['d_its']:>3.0f} {acc['var']:>4.0f} {acc['row']:>4.0f} | "
            f"{acc['A'] / 1e6:>7.2f}M {acc['D'] / 1e6:>7.2f}M {acc['E'] / 1e6:>7.2f}M | "
            f"{acc['A'] / dt:>5.2f} {acc['A'] / acc['E']:>5.2f} | "
            f"{acc['d_first factorization'] / dt:>17.0%} {acc['d_face changes'] / dt:>7.0%} "
            f"{acc['d_solves'] / dt:>6.0%} {acc['d_path work'] / dt:>5.0%}"
        )


if __name__ == "__main__":
    main()
