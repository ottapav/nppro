# ruff: noqa: E501
"""E1 node-solve study (MASTER_PLAN §7.1): S0 against BnB-DAQP, S2 and S4, by counts.

``python benchmarks/node_study.py [s0] [s2] [s4] [face]`` (all by default). The metrics are
machine independent: solved nodes, engine iterations (Phase I included), factor updates and
rebuilds per solved node, split by how the node was started. ``face`` is the one timing
micro-benchmark: the cost of ``fix_var`` against the column position, the input of the
integers-last decision. S0 needs the ``daqp`` package (``pip install daqp``) and skips otherwise.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

import numpy as np

from nppro import Problem
from nppro.discrete import TreeRules, branch_and_bound
from nppro.discrete import tree as tr
from nppro.testing.miqp import hybrid_mpc, portfolio, random_miqp

Family = list[tuple[Problem, np.ndarray]]
FAMILIES: dict[str, Callable[[], Family]] = {
    "random(14b+5c, 8 rows)": lambda: [random_miqp(14, 5, 8, s) for s in range(8)],
    "hybrid MPC (N=9)": lambda: [hybrid_mpc(9, s) for s in range(8)],
    "portfolio (12 assets, H psd)": lambda: [portfolio(12, 4, s) for s in range(6)],
}


def _daqp(problem: Problem, integer: np.ndarray) -> tuple[int, int, float] | None:
    try:
        import daqp
    except ImportError:
        return None
    n = problem.n
    sense = np.zeros(n + problem.m, dtype=np.intc)
    sense[integer] = 16
    sense[n:][problem.lbA == problem.ubA] = 5
    H = np.zeros((n, n)) if problem.H is None else np.array(problem.H)
    x, _, flag, info = daqp.solve(
        H, np.array(problem.f), np.array(problem.A),
        np.concatenate([problem.ub, problem.ubA]), np.concatenate([problem.lb, problem.lbA]),
        sense, presolve=0,
    )  # fmt: skip
    return (
        int(info["nodes"]),
        int(info["iterations"]),
        float(problem.objective(x)) if flag in (1, 4) else np.inf,
    )


def _totals(results: list[tr.TreeResult], name: str) -> int:
    return sum(r.total(name) for r in results)


def _line(label: str, results: list[tr.TreeResult]) -> str:
    solved = sum(r.solved for r in results)
    cut = sum(r.nodes - r.solved for r in results)
    out = (
        f"{label:26s} solved {solved:5d} cut {cut:4d} | per solved node: "
        f"iter {_totals(results, 'iterations') / solved:5.2f}  phase1 {_totals(results, 'phase1') / solved:4.2f}"
        f"  upd {_totals(results, 'updates') / solved:5.2f}  rebuild {_totals(results, 'rebuilds') / solved:4.2f}"
    )
    return out


def _run(family: Family, rules: TreeRules) -> list[tr.TreeResult]:
    results = [branch_and_bound(p, i, rules) for p, i in family]
    assert all(r.status == "optimal" for r in results), [r.status for r in results]
    return results


def s0() -> None:
    print("\n== S0: the same tree as BnB-DAQP (depth first, first fractional, nearest first)")
    rules = TreeRules(child_bound=True, pool=64)
    for name, make in FAMILIES.items():
        family = make()
        ours = _run(family, rules)
        daqp = [_daqp(p, i) for p, i in family]
        print(f"-- {name}")
        print(" ", _line("nppro primal (cb+pool)", ours))
        if all(d is not None for d in daqp):
            nodes = sum(d[0] for d in daqp if d)
            iters = sum(d[1] for d in daqp if d)
            same = all(
                abs(d[2] - r.objective) <= 1e-6 * (1 + abs(r.objective))
                for d, r in zip(daqp, ours, strict=True)
                if d
            )
            print(
                f"  {'BnB-DAQP (presolve off)':26s} nodes  {nodes:5d}          | per node: iter {iters / nodes:5.2f}   objectives equal: {same}"
            )
            solved = sum(r.solved for r in ours)
            print(
                f"  ratio nppro/DAQP: nodes {solved / nodes:4.2f}  iterations per node {(_totals(ours, 'iterations') / solved) / (iters / nodes):4.2f}"
            )


def s2() -> None:
    print("\n== S2: semidefinite H (portfolio): global proximal weight vs binary regularization")
    family = FAMILIES["portfolio (12 assets, H psd)"]()
    for eps in (0.0, 0.01, 0.1, 1.0):
        label = "proximal (default)" if eps == 0.0 else f"regularize eps={eps:g}"
        print(" ", _line(label, _run(family, TreeRules(child_bound=True, pool=64, regularize=eps))))


def s4() -> None:
    print("\n== S4: hot start. Start kinds, pool size, column order, reduced-cost fixing")
    for name, make in FAMILIES.items():
        family = make()
        print(f"-- {name}")
        variants = {
            "restore only (pool 0)": TreeRules(child_bound=True),
            "pool 2": TreeRules(child_bound=True, pool=2),
            "pool 4": TreeRules(child_bound=True, pool=4),
            "pool unlimited": TreeRules(child_bound=True, pool=64),
            "unlimited + integers last": TreeRules(child_bound=True, pool=64, integers_last=True),
            "unlimited + rc fixing": TreeRules(child_bound=True, pool=64, reduced_cost_fixing=True),
        }
        if "portfolio" in name:
            variants = {
                k: TreeRules(**{**v.__dict__, "regularize": 0.01}) for k, v in variants.items()
            }
        for label, rules in variants.items():
            res = _run(family, rules)
            print(" ", _line(label, res))
        res = _run(family, variants["unlimited + rc fixing"])
        base = _run(family, variants["pool unlimited"])
        print(
            f"  reduced-cost fixing: solved {sum(r.solved for r in base)} -> {sum(r.solved for r in res)}"
        )
        res = _run(family, variants["pool unlimited"])
        for k, kind in ((tr.START_HOT, "hot (first child)"), (tr.START_CHECKPOINT, "checkpoint")):
            per = [r.per_solve("iterations", k) for r in res]
            cnt = sum(r.start_counts()[tr.START_NAMES[k]] for r in res)
            ph = np.nanmean([r.per_solve("phase1", k) for r in res])
            print(
                f"  {kind:18s} nodes {cnt:5d}  iterations per node {np.nanmean(per):5.2f}  phase1 {ph:4.2f}"
            )
        depth = np.concatenate(
            [r.log.array("depth")[r.log.array("outcome") != tr.OUT_PRUNED_CHILD] for r in res]
        )
        free = np.concatenate(
            [r.log.array("free")[r.log.array("outcome") != tr.OUT_PRUNED_CHILD] for r in res]
        )
        n = family[0][0].n
        bins = [(0, 2), (3, 5), (6, 8), (9, 99)]
        print(
            f"  free variables of the node face by depth (n = {n}):",
            "  ".join(
                f"d{lo}-{hi if hi < 99 else '+'}: {free[(depth >= lo) & (depth <= hi)].mean():.1f}"
                for lo, hi in bins
                if ((depth >= lo) & (depth <= hi)).any()
            ),
        )
    from nppro import Solver

    for n_, m_ in ((20, 10), (45, 28)):
        p, _ = random_miqp(n_ - 6, 6, m_, 0)
        s = Solver(p)
        s.reserve_checkpoints(1)
        nbytes = sum(a.nbytes for a in s._state_arrays())
        print(
            f"  checkpoint size, n={n_}, m={m_}: {nbytes / 1024:.1f} KiB (copy of the whole state)"
        )


def face() -> None:
    from nppro.testing.golden_face import _Face

    print("\n== S4: cost of fix_var against the column position (median microseconds)")
    rng = np.random.default_rng(0)
    for n in (20, 40, 80):
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        H = (q * np.exp(rng.uniform(0, np.log(30), n))) @ q.T
        f = _Face(0.5 * (H + H.T), np.zeros((0, n + 1)))
        f.apply({"op": "reset"})
        w = f.w
        saved = [a.copy() for a in (w.fbuf, w.ibuf, w.bbuf, w.cnt)]
        order = [int(v) for v in w.perm[:n]]  # variable at each factor position
        row = []
        for pos in (0, n // 4, n // 2, 3 * n // 4, n - 1):
            times = []
            for _ in range(41):
                t0 = time.perf_counter()
                f.apply({"op": "fix", "i": order[pos]})
                times.append(time.perf_counter() - t0)
                for dst, src in zip((w.fbuf, w.ibuf, w.bbuf, w.cnt), saved, strict=True):
                    np.copyto(dst, src)
            row.append(f"pos {pos:3d}: {np.median(times[1:]) * 1e6:7.1f}")
        print(f"  n = {n:3d}  " + "   ".join(row))


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["s0", "s2", "s4", "face"]
    for step in (s0, s2, s4, face):
        if step.__name__ in wanted:
            step()
