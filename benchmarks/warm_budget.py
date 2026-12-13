# ruff: noqa: N816, B007, C408
"""Does a warm start with an iteration budget and a cold fallback bound the worst case?

ROADMAP M12 item 2 / MASTER_PLAN E0 (hot-or-cold guard). Closed loop on the oscillating-masses
MPC (``oscillating_masses.Condensed``): at every step a warm solve (the factor and solution of
the last step) and a cold solve (fresh solver) of the same problem are made, and the policy
"warm with a budget ``a · median(last 10 cold counts)``, then cold" is evaluated offline on the
two iteration counts (Phase I included). Result of the run recorded in MASTER_PLAN §E0 status:
warm never needed more than cold at its worst (``Wmax <= Cmax`` in 8 of 9 configurations, one
more iteration in the ninth), and the fallback only added work (``G*max`` above ``Wmax``), so no
safeguard is implemented.

Run: ``python benchmarks/warm_budget.py`` (a minute).
"""

import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import nppro
import oscillating_masses as om


def cost(r):
    return int(r.iterations + r.phase1_iterations)


out = []
for n_hor in (5, 10, 20):
    for q in (0.1, 1.0, 10.0):
        cq = om.Condensed(n_hor, q)
        ad, bd = om.plant()
        rng = np.random.default_rng(3)
        x = rng.uniform(-2, 2, 12) * np.r_[np.ones(6), np.zeros(6)]
        f, lbA, ubA = cq.data(x)
        warm = nppro.Solver(nppro.Problem(cq.H, f, cq.A, cq.lb, cq.ub, lbA, ubA))
        W, C, bad = [], [], 0
        for step in range(80):
            f, lbA, ubA = cq.data(x)
            warm.update(f=f, lbA=lbA, ubA=ubA)
            rw = warm.solve()
            cold = nppro.Solver(nppro.Problem(cq.H, f, cq.A, cq.lb, cq.ub, lbA, ubA))
            rc = cold.solve()
            if rw.status is not nppro.Status.OPTIMAL or rc.status is not nppro.Status.OPTIMAL:
                bad += 1
            W.append(cost(rw))
            C.append(cost(rc))
            w = np.r_[rng.uniform(-om.W_MAX, om.W_MAX, 6), np.zeros(6)]
            x = ad @ x + bd @ rw.x[:3] + w
        W, C = np.array(W), np.array(C)
        row = dict(
            n=cq.H.shape[0],
            m=cq.A.shape[0],
            N=n_hor,
            q=q,
            bad=bad,
            Wmean=W.mean(),
            Cmean=C.mean(),
            Wmax=W.max(),
            Cmax=C.max(),
            worse=int((W > C).sum()),
        )
        for a in (1.0, 1.5, 2.0):
            res = []
            for k in range(len(W)):
                ref = (
                    np.median(C[max(0, k - 10) : k]) if k else C[0]
                )  # running median of past cold counts
                B = a * ref
                res.append(W[k] if W[k] <= B else B + C[k])
            res = np.array(res)
            row[f"G{a}"] = (res.mean(), res.max())
        out.append(row)
        print(row, flush=True)
