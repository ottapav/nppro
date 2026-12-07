"""Where do the microseconds of a small solve go? Layer by layer (ROADMAP M7).

Every layer is timed on a *fresh* solver, so that each call is a cold solve like the ones of a
benchmark (a reused solver warm-starts from the previous working set and would measure nothing):

* ``compiled``   : ``_core.solve`` alone, called from Python (includes the crossing into compiled
  code with the workspace of 40-odd arrays)
* ``Solver.solve``: what qpsolvers_benchmark reports as solve time for nppro; the difference to
  ``compiled`` is the Python wrapper (``Result`` construction)
* ``no-op``      : a compiled function with the same arguments that does nothing: the crossing
* ``start+PhI``  : the start (box and row start, Phase I LP if the origin violates a row) of
  ``_solve_once``, run alone through a copy of its first lines
* ``construct``  : ``Solver(...)`` (copies, factor allocation; the benchmark's build time)

Usage::

    python benchmarks/profile_api.py GNAR0 DOCSLS LIPMWALK0 WHLIPBAL0   # /tmp/s/NAME.npz
    python benchmarks/profile_api.py --cprofile GNAR0
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
from time import perf_counter

import numba
import numpy as np

import nppro
from nppro import Options, Problem, Solver
from nppro._core import certificate, engine, face, start
from nppro._core import solve as core

N = 300


def load(name: str) -> Problem:
    d = np.load(f"/tmp/s/{name}.npz")
    P, q, G, h, A, b, lb, ub = (d[k] for k in ["P", "q", "G", "h", "A", "b", "lb", "ub"])
    rows = np.vstack([G, A]) if G.size + A.size else None
    lbA = np.concatenate([np.full(h.size, -np.inf), b]) if rows is not None else None
    ubA = np.concatenate([h, b]) if rows is not None else None
    return Problem(P, q, rows, lb if lb.size else None, ub if ub.size else None, lbA, ubA)


def call(s: Solver) -> int:
    o = s._opts
    return core.solve(
        s._H, s._H0, s._w, s._rho, s._rho_retry, s._tau, s._tol_p, s._tol_d,
        o.gamma_x, o.gamma_y, s._max_iter, o.refactor_every,
    )  # fmt: skip


@numba.njit
def _start_only(H0, w, tau, tp, td, gx, gy, max_iter, refactor_every):
    """The start of ``solve._solve_once``: box start, row start, Phase I (a copy of its lines)."""
    n = w.W.shape[0] - 1
    certificate.clear(w)
    for i in range(w.fk.shape[0]):
        w.fk[i] = w.f[i]
    start.box_start(w, n, tp)
    if start.row_start(w, tp) == start.ROWS_VIOLATED:
        start.phase1_setup(w, tp)
        face.invalidate(w)
        engine.run(H0, w, 0.0, tau, tp, td, gx, gy, max_iter, refactor_every)
        start.phase1_restore(w)
        face.invalidate(w)
    return 0


@numba.njit
def _noop(H0, w, tau, tp, td, gx, gy, max_iter, refactor_every):
    return 0


def med_us(fn, items) -> float:
    ts = []
    for it in items:
        t0 = perf_counter()
        fn(it)
        ts.append(perf_counter() - t0)
    return float(np.median(ts)) * 1e6


def layers(name: str, problem: Problem) -> None:
    opts = Options()
    Solver(problem, opts).solve()  # compile

    def short(s: Solver, fn) -> int:
        return fn(s._H0, s._w, s._tau, s._tol_p, s._tol_d, opts.gamma_x, opts.gamma_y,
                  s._max_iter, opts.refactor_every)  # fmt: skip

    for fn in (_start_only, _noop):
        short(Solver(problem, opts), fn)
    builds = []
    for _ in range(N):
        t0 = perf_counter()
        Solver(problem, opts)
        builds.append(perf_counter() - t0)
    compiled = med_us(call, [Solver(problem, opts) for _ in range(N)])
    api = med_us(lambda s: s.solve(), [Solver(problem, opts) for _ in range(N)])
    noop = med_us(lambda s: short(s, _noop), [Solver(problem, opts) for _ in range(N)])
    st = med_us(lambda s: short(s, _start_only), [Solver(problem, opts) for _ in range(N)])
    r = Solver(problem, opts).solve()
    build = float(np.median(builds)) * 1e6
    print(
        f"{name:<11} n={problem.n:<4} m={problem.m:<4} iters={r.iterations:<3} "
        f"phase I={r.phase1_iterations:<2} Solver.solve {api:7.1f} = wrapper {api - compiled:5.1f}"
        f" + compiled {compiled:6.1f} (no-op crossing {noop:4.1f}, start+PhI {st - noop:5.1f})"
        f"  construct {build:6.1f}   [us]"
    )


def cprofile(problem: Problem) -> None:
    opts = Options()
    solvers = [Solver(problem, opts) for _ in range(2000)]
    prof = cProfile.Profile()
    prof.enable()
    for s in solvers:
        s.solve()
    prof.disable()
    st = pstats.Stats(prof)
    st.sort_stats("tottime").print_stats(8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--cprofile", action="store_true")
    args = ap.parse_args()
    print(f"nppro {nppro.__version__}")
    for name in args.names:
        p = load(name)
        if args.cprofile:
            print(f"== cProfile of Solver.solve on {name} (2000 cold solves)")
            cprofile(p)
        else:
            layers(name, p)


if __name__ == "__main__":
    main()
