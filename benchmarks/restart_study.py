# ruff: noqa
"""Restart study (E1b): how many solves does a node need if it restarts from the parent's face?

For every child of every branching node of the tree (random MIQP and hybrid MPC families), start
from the parent's working set plus the new bound and run a *block primal-dual active-set*
iteration (dense numpy, one KKT solve per iteration): solve the face, add the violated constraints
and release the wrong-signed multipliers all at once, repeat. Reported: the share of children
that converge, that agree with a cold solve of the child, and the number of KKT solves (the
iteration count of the real method would be the same up to the cap). Also the share of nodes on
which the current engine runs Phase I. Counts only; run ``python benchmarks/restart_study.py``.
"""

import numpy as np
from nppro import Solver
from nppro.testing.miqp import *
from nppro.discrete import branch_and_bound, TreeRules

CAP = 30
res_rows = []  # (iterations, converged, matches_truth)


def kkt_solve(p, act_v, act_r, vval, rval):
    """Solve the equality-constrained face problem: variables in act_v fixed at vval, rows act_r held at rval."""
    H = np.asarray(p.H)
    f = np.asarray(p.f)
    A = np.asarray(p.A)
    n = p.n
    F = np.flatnonzero(~act_v)
    R = np.flatnonzero(act_r)
    x = np.where(act_v, vval, 0.0)
    nonF = np.flatnonzero(act_v)
    top = -(f[F] + H[np.ix_(F, nonF)] @ x[nonF])
    bot = rval[R] - A[np.ix_(R, nonF)] @ x[nonF]
    K = np.block(
        [[H[np.ix_(F, F)], A[np.ix_(R, F)].T], [A[np.ix_(R, F)], np.zeros((len(R), len(R)))]]
    )
    sol = np.linalg.lstsq(K, np.concatenate([top, bot]), rcond=None)[0]
    x[F] = sol[: len(F)]
    mu = np.zeros(p.m)
    mu[R] = sol[len(F) :]
    g = H @ x + f + A.T @ mu
    return x, g, mu


def pdas(p, act_v, side_v, act_r, side_r, vval, dep, isfix, xfix):
    """side: -1 lower, +1 upper. Returns (x, iterations, converged)."""
    n, m = p.n, p.m
    A = np.asarray(p.A)
    tolp = 1e-7
    seen = set()
    for it in range(1, CAP + 1):
        vv = np.where(side_v < 0, p.lb, p.ub)
        vv = np.where(act_v, np.where(np.isfinite(vv), vv, 0.0), 0.0)
        vv = np.where(isfix, xfix, vv)
        vv = np.where(vval[1], vval[0], vv)  # the branched variable's value
        rr = np.where(side_r < 0, p.lbA, p.ubA)
        rr = np.where(act_r, np.where(np.isfinite(rr), rr, 0.0), 0.0)
        key = (act_v.tobytes(), side_v.tobytes(), act_r.tobytes(), side_r.tobytes())
        if key in seen:
            return None, it, False
        seen.add(key)
        x, g, mu = kkt_solve(p, act_v, act_r, vv, rr)
        y = A @ x
        sc = 1 + abs(g).max()
        new_av, new_sv, new_ar, new_sr = act_v.copy(), side_v.copy(), act_r.copy(), side_r.copy()
        changed = False
        for i in range(n):
            if act_v[i]:
                if vval[1][i] or isfix[i]:
                    continue
                if (side_v[i] < 0 and g[i] < -1e-7 * sc) or (side_v[i] > 0 and g[i] > 1e-7 * sc):
                    new_av[i] = False
                    changed = True  # release: wrong multiplier sign
            else:
                if x[i] < p.lb[i] - tolp * (1 + abs(p.lb[i])):
                    new_av[i], new_sv[i] = True, -1
                    changed = True
                elif x[i] > p.ub[i] + tolp * (1 + abs(p.ub[i])):
                    new_av[i], new_sv[i] = True, 1
                    changed = True
        for j in range(m):
            if act_r[j]:
                if p.lbA[j] == p.ubA[j] or dep[j]:
                    continue
                if (side_r[j] < 0 and mu[j] > 1e-7 * sc) or (side_r[j] > 0 and mu[j] < -1e-7 * sc):
                    new_ar[j] = False
                    changed = True
            else:
                if y[j] < p.lbA[j] - tolp * (1 + abs(p.lbA[j])):
                    new_ar[j], new_sr[j] = True, -1
                    changed = True
                elif y[j] > p.ubA[j] + tolp * (1 + abs(p.ubA[j])):
                    new_ar[j], new_sr[j] = True, 1
                    changed = True
        if not changed:
            return x, it, True
        act_v, side_v, act_r, side_r = new_av, new_sv, new_ar, new_sr
    return None, CAP, False


def probe(p, res, k, depth, dn, up):
    n, m = p.n, p.m
    ws = np.array(res.working_set)
    wv, wr = ws[:n], ws[n:]
    for val in (dn, up):
        act_v = wv != 0
        side_v = np.where(wv == 1, 1, -1)
        act_r = wr != 0
        yp = np.asarray(p.A) @ np.array(res.x)
        d_lo = np.where(np.isfinite(p.lbA), np.abs(yp - p.lbA), np.inf)
        d_hi = np.where(np.isfinite(p.ubA), np.abs(yp - p.ubA), np.inf)
        side_r = np.where(wr == 1, 1, np.where(wr == 3, np.where(d_hi < d_lo, 1, -1), -1))
        act_v[k] = True
        side_v[k] = 1 if val == dn else -1
        flag = np.zeros(n, bool)
        flag[k] = True
        vval = (np.where(flag, val, 0.0), flag)
        x, it, ok = pdas(p, act_v, side_v, act_r, side_r, vval, wr == 3, wv == 2, np.array(res.x))
        # truth: cold solve of the child
        s = Solver(p)
        fx = np.flatnonzero(wv == 2)
        s.set_bounds(fx, np.array(res.x)[fx], np.array(res.x)[fx])
        lo, hi = (p.lb[k], val) if val == dn else (val, p.ub[k])
        s.set_bounds([k], lo, hi)
        r = s.solve()
        truth = np.array(r.x) if r.status.name == "OPTIMAL" else None
        match = x is not None and truth is not None and np.allclose(x, truth, atol=1e-5, rtol=1e-5)
        if truth is None:
            kind = "child infeasible"
        else:
            kind = "ok"
        res_rows.append((it, ok, match, kind))


for name, fam in {
    "random": [random_miqp(14, 5, 8, s) for s in range(8)],
    "mpc": [hybrid_mpc(9, s) for s in range(8)],
}.items():
    res_rows.clear()
    ph1 = solved = 0
    for p, i in fam:
        r = branch_and_bound(p, i, TreeRules(child_bound=True, pool=64), probe=probe)
        ph1 += int(((r.log.array("phase1") > 0) & (r.log.array("outcome") != 4)).sum())
        solved += r.solved
    print(
        f"{name}: the engine ran Phase I on {ph1}/{solved} solved nodes ({100 * ph1 / solved:.0f}%)"
    )
    feas = [r for r in res_rows if r[3] == "ok"]
    inf = [r for r in res_rows if r[3] != "ok"]
    its = np.array([r[0] for r in feas])
    conv = np.array([r[1] for r in feas])
    match = np.array([r[2] for r in feas])
    print(f"{name}: children {len(res_rows)} (feasible {len(feas)}, infeasible {len(inf)})")
    print(
        f"   feasible children: block-PDAS converged {conv.mean() * 100:.0f}%, correct vs cold solve {match.mean() * 100:.0f}% (of all), mean solves {its[conv].mean():.2f}, <=1: {(its[conv] <= 1).mean() * 100:.0f}% <=2: {(its[conv] <= 2).mean() * 100:.0f}% <=3: {(its[conv] <= 3).mean() * 100:.0f}% <=5: {(its[conv] <= 5).mean() * 100:.0f}%, cycling/cap {100 - conv.mean() * 100:.0f}%"
    )
    if inf:
        ic = np.array([r[1] for r in inf])
        print(
            f"   infeasible children: PDAS reports converged (wrongly) {ic.mean() * 100:.0f}%, mean solves {np.mean([r[0] for r in inf]):.1f}"
        )
