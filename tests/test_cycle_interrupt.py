"""Cycle detection (exact, Brent) and Ctrl-C (status INTERRUPTED)."""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

from inside import engine_run
from nppro import Options, Solver, Status
from nppro._core import cycle
from nppro._core.workspace import CYCLED, INTERRUPT, STALL, Workspace
from nppro.testing import random_qp


def _workspace() -> Workspace:
    w = Workspace.allocate(4, 3)
    cycle.reset(w)
    return w


def _run(states: list[tuple[list[float], list[int]]], key: int = 0) -> int | None:
    """Feed states to the detector; return the 1-based iteration that reported a cycle."""
    w = _workspace()
    for k, (x, ws) in enumerate(states, start=1):
        w.x[: len(x)] = x
        w.ws[: len(ws)] = ws
        if cycle.observe(w, key):
            return k
    return None


def test_a_progressing_run_is_never_a_cycle() -> None:
    states = [([float(k), 0.0], [k % 3]) for k in range(500)]
    assert _run(states) is None


@pytest.mark.parametrize("period", [1, 2, 3, 7, 40, 686])
@pytest.mark.parametrize("lead", [0, 5, 100])
def test_a_repeating_state_sequence_is_found_in_bounded_time(period: int, lead: int) -> None:
    head = [([-float(k)], [k % 5]) for k in range(1, lead + 1)]
    loop = [([float(k)], [k % 4, k % 3]) for k in range(period)]
    detected = _run(head + loop * (20 + 6000 // period))
    assert detected is not None
    assert detected <= 4 * max(lead, 2 * period) + 8 * period + 8  # Brent's bound, with slack


def test_equal_iterates_with_another_working_set_are_not_a_cycle() -> None:
    states = [([1.0], [k % 2]) for k in range(1000)]  # period 2 in the working set: a cycle
    assert _run(states) is not None
    states = [([1.0], [k % 2]) for k in range(1000)]
    w = _workspace()
    found = False
    for k, (x, ws) in enumerate(states):  # the discrete state differs each time: no cycle
        w.x[:1] = x
        w.ws[:1] = ws
        found |= cycle.observe(w, k)
    assert not found


def test_one_return_to_the_snapshot_is_not_enough() -> None:
    # the state visited twice only (a refactorization may take another path the third time)
    states = [([float(k)], [0]) for k in range(1, 40)]
    states = states[:10] + states[:1] + states[10:] + states[:1]
    assert _run(states) is None


def test_state_key_separates_the_engine_states() -> None:
    keys = {cycle.state_key(s, v) for s in (0, 1, 19, 20, 500) for v in (False, True)}
    assert len(keys) == 5 * 2  # stall counts 64 and above are one state
    assert cycle.state_key(500, False) == cycle.state_key(64, False)


def test_cycling_status_and_message() -> None:
    # a run that the detector stops reports a numerical error that says why
    problem, _ = random_qp(8, 4, seed=1)
    s = Solver(problem)
    engine_run(s).w.cnt[CYCLED] = 1
    r = s._result(2, 0.0)  # engine.NUMERICAL_ERROR
    assert r.status is Status.NUMERICAL_ERROR
    assert "cycling" in r.message


def _long_problem() -> Solver:
    problem, _ = random_qp(450, 300, seed=2, active_fraction=0.5)
    return Solver(problem, Options(tol_dual=1e-12, tol_rel=0.0))


@pytest.mark.skipif(
    os.environ.get("NUMBA_DISABLE_JIT") == "1", reason="needs compiled speed to be long enough"
)
@pytest.mark.skipif(not hasattr(signal, "raise_signal"), reason="no signals")
@pytest.mark.skipif(
    sys.platform == "win32", reason="os.kill(SIGINT) terminates the process on Windows"
)
def test_ctrl_c_stops_the_solve_with_status_interrupted() -> None:
    if signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        # e.g. a background job (nohup, `&`) inherits SIGINT ignored: the solver leaves a
        # handler it did not install alone (test_a_handler_of_the_application_is_left_alone)
        pytest.skip("SIGINT is not handled by Python's default handler in this process")
    Solver(random_qp(6, 3, seed=0)[0]).solve()  # compile before timing anything
    first = _long_problem().solve()
    assert first.status in (Status.OPTIMAL, Status.SUBOPTIMAL)
    duration = first.solve_time
    if duration < 0.05:
        pytest.skip("problem too fast to interrupt reliably")
    solver = _long_problem()
    previous = signal.getsignal(signal.SIGINT)
    timer = threading.Timer(duration / 4, lambda: os.kill(os.getpid(), signal.SIGINT))
    t0 = time.perf_counter()
    try:
        timer.start()
        r = solver.solve()
        elapsed = time.perf_counter() - t0
        timer.cancel()
        timer.join()
    except KeyboardInterrupt:  # the solve ended first and the signal came late
        pytest.skip("the solve finished before the signal")
    assert r.status is Status.INTERRUPTED
    assert elapsed < duration
    assert signal.getsignal(signal.SIGINT) is previous  # the handler is restored
    assert np.all(np.isfinite(r.x))
    assert solver.solve().status in (Status.OPTIMAL, Status.SUBOPTIMAL)  # reusable


def test_a_handler_of_the_application_is_left_alone() -> None:
    seen: list[int] = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: seen.append(signum))
    try:
        problem, _ = random_qp(10, 5, seed=1)
        Solver(problem).solve()
        assert signal.getsignal(signal.SIGINT) is not signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)


def test_the_flag_is_cleared_for_the_next_solve() -> None:
    problem, _ = random_qp(10, 5, seed=1)
    s = Solver(problem)
    engine_run(s).w.cnt[INTERRUPT] = 1
    assert s.solve().status is Status.OPTIMAL
    assert engine_run(s).w.cnt[STALL] >= 0


def _with_scripted_driver(
    monkeypatch: pytest.MonkeyPatch, codes: list[str | None]
) -> tuple[Solver, list[int]]:
    """Return a solver whose main run misses its tolerance, and the calls of the driver.

    ``codes[k]`` is the code that call ``k`` of the driver returns (``None``: it runs).
    """
    from nppro._core import driver, engine, refinement

    # the driver can only be replaced for the Python version of its caller
    compiled = refinement.minimize_refined
    monkeypatch.setattr(refinement, "minimize_refined", getattr(compiled, "py_func", compiled))
    real = driver.minimize_with_restart
    calls: list[int] = []

    def scripted(*args: Any) -> int:
        code = codes[len(calls)]
        calls.append(0)
        return int(real(*args)) if code is None else int(getattr(engine, code))

    monkeypatch.setattr(driver, "minimize_with_restart", scripted)
    problem = random_qp(10, 5, seed=5, cond=1e6)[0]
    return Solver(problem, Options(predict=False, tol_dual=1e-15, tol_rel=0.0)), calls


@pytest.mark.parametrize("stop", ["INTERRUPTED", "TIME_LIMIT"])
def test_a_stop_during_the_refinement_is_not_hidden_by_the_undo_solve(
    monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """A refinement that ends by Ctrl-C or the time limit ends the solve with that status."""
    solver, calls = _with_scripted_driver(monkeypatch, [None, stop])
    r = solver.solve()
    assert len(calls) == 2  # no undo solve after the stop
    assert r.status is Status[stop]
    assert np.all(np.isfinite(r.x))


def test_a_refinement_that_breaks_down_is_undone(monkeypatch: pytest.MonkeyPatch) -> None:
    solver, calls = _with_scripted_driver(monkeypatch, [None, "NUMERICAL_ERROR", None])
    r = solver.solve()
    assert len(calls) == 3  # the run, its refinement, the undo solve; then no other attempt
    assert r.status is Status.SUBOPTIMAL
    assert "stationarity" in r.message or "gap" in r.message
    assert r.iterations > 0


def test_a_row_that_joins_the_factor_changes_the_state() -> None:
    w = Workspace.allocate(2, 3)
    w.ws[3:] = 2  # equalities
    w.rpos[:] = -1
    before = cycle.membership(w)
    w.dep[1] = 3
    assert cycle.membership(w) != before
    w.rpos[1] = 0
    joined = cycle.membership(w)
    assert joined != before
    w.ws[3 + 2] = 0
    w.dep[2] = 1  # meaningless for an inactive row
    inactive = cycle.membership(w)
    w.dep[2] = 4
    assert cycle.membership(w) == inactive != joined
