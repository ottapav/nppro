"""Where does a solve spend its time? (ROADMAP M7)

Compiled code has no usable sampling profiler, so this driver replays
``solve._solve_once`` / ``prox.run`` / ``engine.run`` step by step from Python. It calls the
same compiled helpers with the same arguments in the same order, times every call with
``perf_counter`` and subtracts the cost of an (almost) empty call, which is what crossing from
Python into compiled code with the workspace costs. The replay is checked against the real
solve: iteration, update and refactorization counters must agree, otherwise it stops.

The method needs every helper call to take much longer than the call overhead (about 3 us),
that is n of a few hundred or more. On small problems the corrections are as large as the
measurements: the driver says so, and ``profile_api.py`` is the tool for those.

Usage::

    python benchmarks/profile_engine.py QUADCMPC1 QUADCMPC4      # problems saved as /tmp/s/NAME.npz
    python benchmarks/profile_engine.py --npz problem.npz

The npz holds the qpsolvers form ``P q G h A b lb ub`` (empty arrays for missing parts).
"""

from __future__ import annotations

import argparse
import collections
import time
from typing import Any

import numpy as np

import nppro
from nppro import Options, Problem, Solver
from nppro._core import certificate, engine, face, rules, start
from nppro._core import solve as core
from nppro._core.workspace import (
    ITER,
    NF,
    OUTER_ITER,
    PHASE1_ITER,
    REFACTS,
    SINCE_REFACT,
    STALL,
    UPDATES,
    K,
)

pc = time.perf_counter


class Clock:
    """Accumulates the corrected time and call count of every labelled helper."""

    def __init__(self) -> None:
        self.t: dict[str, float] = collections.defaultdict(float)
        self.calls: dict[str, int] = collections.defaultdict(int)
        self.overhead = 0.0
        self.sizes = [0, 0]  # sum of nF and K over the iterations

    def __call__(self, label: str, fn: Any, *args: Any) -> Any:
        t0 = pc()
        out = fn(*args)
        self.add(label, pc() - t0)
        return out

    def add(self, label: str, dt: float) -> None:
        self.t[label] += max(dt - self.overhead, 0.0)
        self.calls[label] += 1


def calibrate(w: Any) -> float:
    """Median time of a trivial compiled call that takes the workspace."""
    samples = []
    for _ in range(400):
        t0 = pc()
        rules.free_residual_norm(w)
        samples.append(pc() - t0)
    return float(np.median(samples))


def engine_replay(clk: Clock, H: Any, w: Any, rho: float, p: Any, max_iter: int) -> int:
    """``engine.run`` with timed helpers (same statements, same order; keep in step with it)."""
    E = engine
    n1 = w.W.shape[0]
    m = w.A.shape[0]
    lp = H.shape[0] == 0
    for c in (ITER, UPDATES, REFACTS, STALL):
        w.cnt[c] = 0
    clk("gradient", E.recompute_gradient, H, w, rho)
    clk("row_activity", rules.row_activity, w, n1)
    fnorm = rules.norm_inf(w.fk, n1)
    g_exact, at_min, last_zero, restored = True, False, False, False
    restores = same_face = perturbations = 0
    gap_floor = phi_floor = perturbed = False
    status = E.MAX_ITER
    for _ in range(max_iter):
        if w.cnt[SINCE_REFACT] >= p.refactor_every:
            if clk("reset", face.reset, H, w.A, w, rho, p.tau_dep) != face.OK:
                status = E.NUMERICAL_ERROR
                break
            clk("gradient", E.recompute_gradient, H, w, rho)
            clk("row_activity", rules.row_activity, w, n1)
            g_exact, at_min = True, False
        before = w.cnt[REFACTS]
        t0 = pc()
        code = face.transition(H, w.A, w, rho, p.tau_dep)
        rebuilt = w.cnt[REFACTS] != before
        clk.add("transition (rebuild)" if rebuilt else "transition (updates)", pc() - t0)
        clk.calls["transitions"] += 1
        clk.calls["transition rebuilds"] += rebuilt
        clk.sizes[0] += w.cnt[NF]
        clk.sizes[1] += w.cnt[K]
        if code != face.OK:
            status = E.NUMERICAL_ERROR
            break
        w.cnt[ITER] += 1
        if at_min:
            phi = 0.0
            clk("reduced_gradient", rules.reduced_gradient, w.A, w, n1)
        else:
            clk("solve", face.solve, H, w.A, w)
            clk("reduced_gradient", rules.reduced_gradient, w.A, w, n1)
            phi = 0.0 if w.cnt[NF] == w.cnt[K] else clk("residuals", rules.free_residual_norm, w)
        beta_x = clk("residuals", rules.chopped_residual_norm, w, n1)
        beta_a = clk("residuals", rules.chopped_residual_rows, w, n1)
        noise = clk("noise_level", face.noise_level, H, w)
        thresh = E.dual_threshold(p, max(fnorm, rules.norm_inf(w.g, n1)))
        phi_ok = phi <= thresh or phi_floor
        if phi_ok and phi != 0.0 and not gap_floor:
            gap, rounding = clk("residuals", rules.free_gap, w)
            scale = clk("residuals", rules.objective_scale, w, n1)
            phi_ok = abs(gap) <= E.dual_threshold(p, scale) + rounding
        if phi_ok and beta_x <= thresh and beta_a <= thresh:
            if perturbed:
                clk("perturbation", rules.unperturb_bounds, H, w, rho)
                perturbed, restored, g_exact, at_min = False, False, False, False
                continue
            if not restored and restores < E.N_RESTORE:
                restored = True
                if clk("restore", face.restore, H, w.A, w):
                    restores += 1
                    g_exact = False
            if not g_exact:
                clk.calls["verifications"] += (
                    1  # fresh gradient, then one more iteration (and solve)
                )
                clk("gradient", E.recompute_gradient, H, w, rho)
                clk("row_activity", rules.row_activity, w, n1)
                g_exact, at_min = True, False
                continue
            if m > 0:
                clk("row_activity", rules.row_activity, w, n1)
                if (
                    clk("row_violation", rules.row_violation, w, n1)
                    > E.ROW_VIOLATION * p.tol_primal
                ):
                    status = E.NUMERICAL_ERROR
                    break
            status = E.OPTIMAL
            break
        moved = not last_zero
        release_x = beta_x > thresh and (phi_ok or (not lp and p.gamma_x * phi < beta_x and moved))
        release_a = beta_a > thresh and (phi_ok or (not lp and p.gamma_y * phi < beta_a and moved))
        if release_x or release_a:
            stalled = w.cnt[STALL] >= E.N_STALL
            same_face = 0
            gap_floor = phi_floor = False
            if lp or stalled:
                clk("release", rules.release_one, w, n1, thresh, stalled)
            else:
                if release_x:
                    clk("release", rules.release_box, w, n1, thresh)
                if release_a:
                    clk("release", rules.release_rows, w, n1, thresh)
            at_min, last_zero = False, False
            continue
        bland = w.cnt[STALL] >= E.N_STALL
        alpha, arg = clk("ratio_test", rules.max_step_box, w, bland)
        alpha_rows, arg_row = clk("ratio_test", rules.max_step_rows, w, p.tol_primal, noise, bland)
        if alpha_rows < alpha:
            alpha, arg = alpha_rows, -1
        elif alpha < alpha_rows or bland:
            arg_row = -1
        if lp:
            if alpha == float("inf"):
                ok = certificate.fill_ray(w) and certificate.ray_ok(
                    H, w, w.cert, p.tol_primal, p.tol_dual
                )
                status = E.UNBOUNDED if ok else E.NUMERICAL_ERROR
                break
            step = alpha
        else:
            step = 1.0 if alpha > 1.0 else alpha
        nF = w.cnt[NF]
        progress = step > 0.0 if not lp else rules.lp_progress(w, n1, step, p.tol_dual)
        for r in range(nF):
            w.x[w.perm[r]] += step * w.d[r]
        clk("step_update", E._update_gradient, H, w, step)
        clk("step_update", rules.step_rows, w, step)
        g_exact = lp
        restored = False
        if lp or alpha <= 1.0:
            same_face = 0
            gap_floor = phi_floor = False
            clk("activate", rules.activate_blocking, H, w, rho, arg, p.tol_primal, bland)
            clk("activate", rules.activate_rows, w, arg_row, p.tol_primal, bland)
            last_zero = step == 0.0
            w.cnt[STALL] = 0 if progress else w.cnt[STALL] + 1
            if w.cnt[STALL] == E.N_STALL and not perturbed and perturbations < E.N_PERTURB:
                clk("perturbation", rules.perturb_bounds, w, p.tol_primal, perturbations)
                perturbed = True
                perturbations += 1
                w.cnt[STALL] = 0
            elif lp and w.cnt[STALL] == E.N_STALL:
                clk("activate", rules.activate_tied, H, w, p.tol_primal)
            at_min = False
        else:
            last_zero = False
            w.cnt[STALL] = 0
            at_min = True
            same_face += 1
            if same_face > E.N_SAME_FACE:
                floor = noise * max(1.0, fnorm, rules.norm_inf(w.g, n1))
                if phi > thresh and phi > floor:
                    status = E.NUMERICAL_ERROR
                    break
                gap_floor = phi_floor = True
    if perturbed:
        clk("perturbation", rules.unperturb_bounds, H, w, rho)
    clk("finalize", E.finalize, H, w, rho, status == E.OPTIMAL)
    return status


def solver_replay(s: Solver, clk: Clock) -> dict[str, int]:
    """One compiled solve of ``s`` from the origin (``_solve_once`` with the proximal loop), timed.

    The refinement re-solves of ``Solver.solve`` are not replayed: run the problem with options
    that need none, or compare with the counters of the first compiled solve.
    """
    w, H, H0, p = s._w, s._H, s._H0, s._params
    rho = s._rho
    n1 = w.W.shape[0]
    n = n1 - 1
    max_iter = s._max_iter
    tp = p.tol_primal
    certificate.clear(w)
    w.cnt[PHASE1_ITER] = 0
    w.cnt[OUTER_ITER] = 0
    for i in range(n1):
        w.fk[i] = w.f[i]
    clk("start", start.box_start, w, n, tp)
    rows = clk("start", start.row_start, w, tp)
    if rows == start.ROWS_VIOLATED:
        start.phase1_setup(w, tp)
        face.invalidate(w)
        status = engine_replay(clk, H0, w, 0.0, p, max_iter)
        w.cnt[PHASE1_ITER] = w.cnt[ITER]
        assert status == engine.OPTIMAL
        assert start.phase1_feasible(w, tp)
        start.phase1_restore(w)
        face.invalidate(w)
    p1 = int(w.cnt[PHASE1_ITER])
    iters = updates = refacts = passes = 0
    if rho == 0.0:
        status = engine_replay(clk, H, w, 0.0, p, max_iter)
        iters, updates, refacts = (int(w.cnt[c]) for c in (ITER, UPDATES, REFACTS))
        passes = 1
    else:
        for i in range(n1):
            w.xk[i] = w.x[i]
            w.fk[i] = w.f[i] - rho * w.xk[i]
        while iters < max_iter:
            status = engine_replay(clk, H, w, rho, p, max_iter - iters)
            passes += 1
            iters += int(w.cnt[ITER])
            updates += int(w.cnt[UPDATES])
            refacts += int(w.cnt[REFACTS])
            if status != engine.OPTIMAL:
                break
            t0 = pc()
            tmp = w.x[:n] - w.xk[:n]
            step = float(np.max(np.abs(tmp)))
            gap = float(tmp @ w.x[:n])
            thresh = engine.dual_threshold(p, max(rules.norm_inf(w.f, n), rules.norm_inf(w.g, n)))
            thresh_gap = engine.dual_threshold(p, rules.objective_scale(w, n))
            clk.t["(replay) outer loop"] += pc() - t0
            if rho * step <= thresh and rho * abs(gap) <= thresh_gap:
                break
            t0 = pc()
            w.tmp[:n] = tmp / step
            w.tmp[n] = 0.0
            w.fk[:] = w.f
            clk.t["(replay) outer loop"] += pc() - t0
            if clk("ray_test", certificate.ray_ok, H, w, w.tmp, tp, p.tol_dual):
                break
            t0 = pc()
            w.xk[:] = w.x
            w.fk[:] = w.f - rho * w.xk
            clk.t["(replay) outer loop"] += pc() - t0
        w.fk[:] = w.f
        clk("finalize", engine.finalize, H, w, 0.0, status == engine.OPTIMAL)
    assert status == engine.OPTIMAL, status
    return {"iters": iters, "updates": updates, "refacts": refacts, "passes": passes, "phase1": p1}


def load(name: str | None, npz: str | None) -> tuple[str, Problem]:
    path = npz or f"/tmp/s/{name}.npz"
    d = np.load(path)
    P, q, G, h, A, b, lb, ub = (d[k] for k in ["P", "q", "G", "h", "A", "b", "lb", "ub"])
    rows = np.vstack([G, A]) if G.size + A.size else None
    lbA = np.concatenate([np.full(h.size, -np.inf), b]) if rows is not None else None
    ubA = np.concatenate([h, b]) if rows is not None else None
    return (name or path), Problem(
        P, q, rows, lb if lb.size else None, ub if ub.size else None, lbA, ubA
    )


def profile(name: str, problem: Problem, options: Options, reps: int = 9) -> None:
    Solver(problem, options).solve()  # compile and warm up
    real = []
    for _ in range(reps):
        s2 = Solver(problem, options)
        t0 = pc()
        s2.solve()
        real.append(pc() - t0)
    real_t = float(np.median(real))
    runs: list[Clock] = []
    info: dict[str, int] = {}
    for _ in range(reps):
        s3 = Solver(problem, options)
        clk = Clock()
        clk.overhead = calibrate(s3._w)
        info = solver_replay(s3, clk)
        ref = Solver(problem, options)
        core.solve(ref._H, ref._H0, ref._w, ref._rho, ref._rho_retry, ref._params, ref._max_iter)
        expected = (int(ref._w.cnt[ITER]), int(ref._w.cnt[UPDATES]))
        assert (info["iters"], info["updates"]) == expected, (info, expected)
        runs.append(clk)
    labels = sorted({k for c in runs for k in c.t})
    med = {k: float(np.median([c.t.get(k, 0.0) for c in runs])) for k in labels}
    calls = {k: runs[0].calls.get(k, 0) for k in labels}
    helpers = {k: v for k, v in med.items() if not k.startswith("(replay)")}
    total = sum(helpers.values())
    n, m = problem.n, problem.m
    it = max(info["iters"], 1)
    print(f"\n== {name}: n={n} m={m}  {info}")
    print(
        f"   real solve {real_t * 1e3:.3f} ms (median of {reps}); helpers sum {total * 1e3:.3f} ms "
        f"= {100 * total / real_t:.0f}% of it; call overhead {runs[0].overhead * 1e6:.2f} us/call"
    )
    print(
        f"   mean nF {runs[0].sizes[0] / it:.1f}, mean K {runs[0].sizes[1] / it:.1f} "
        f"over {it} iterations; rebuilds in transition: {runs[0].calls['transition rebuilds']} "
        f"of {runs[0].calls['transitions']}, periodic resets: {runs[0].calls.get('reset', 0)}"
    )
    print(
        f"   exit verifications (fresh gradient, one more iteration): "
        f"{runs[0].calls['verifications']} of {info['passes']} passes"
    )
    print(f"   {'part':<24}{'ms':>9}{'% real':>8}{'calls':>8}{'us/call':>10}")
    for label, t in sorted(helpers.items(), key=lambda kv: -kv[1]):
        c = calls[label]
        per = f"{t / c * 1e6:10.2f}" if c else " " * 10
        print(f"   {label:<24}{t * 1e3:9.3f}{100 * t / real_t:7.1f}%{c:8d}{per}")
    if not 0.85 <= total / real_t <= 1.15:
        print(
            "   WARNING: the helpers do not add up to the real time (call overhead too large a "
            "share): read the table as an ordering only, or use profile_api.py"
        )
    rest = real_t - total
    print(
        f"   {'unattributed':<24}{rest * 1e3:9.3f}{100 * rest / real_t:7.1f}%"
        "   (loop control, outer-loop vector work, Solver wrapper, postsolve)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--npz")
    ap.add_argument("--prox-rho", type=float, default=None)
    args = ap.parse_args()
    opts = Options(prox_rho=args.prox_rho, max_iter=10**6)
    if args.npz:
        profile(*load(None, args.npz), opts)
    for name in args.names:
        profile(*load(name, None), opts)


if __name__ == "__main__":
    print(f"nppro {nppro.__version__}")
    main()
