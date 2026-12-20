"""Compile-once checks: every compiled function has one specialization per dtype and storage
of the metric, and :func:`nppro.compile` reaches every path that a solve can take.

numba compiles a separate copy of a function for every distinct tuple of argument types.
A Python ``int`` or ``bool`` constant passed as an argument is typed as a literal (each
value its own type), a read-only array differs from a writeable one, and an omitted
default argument differs from a passed one: each slip silently doubles the compile time
of the function and of everything it calls. A function that takes the metric has one copy
for a dense ``H`` and one for a least-squares ``metric.Factor``, and one that takes ``A`` one
for a dense ``A`` and one for a ``data.Csr``: two storages each, by design.
The run needs an empty cache (a function
loaded from the cache does not list the signatures of its callees), so it happens in a
subprocess with its own ``NUMBA_CACHE_DIR``; it takes about two minutes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

import nppro

# Functions allowed a second specialization, with the reason.
ALLOWED = {
    # face.X·lam runs on the strided block W[:nF, n1:n1+K] (layout "A"); the products with
    # H and A run on whole C-contiguous matrices. Two layouts, two machine codes.
    "kernels.gemv": 2,
}

SCRIPT = textwrap.dedent(
    """
    import importlib, json, pkgutil, sys
    import numba, numpy as np
    import nppro, nppro._core as core
    from nppro import Options, Problem, Solver, presolve
    from nppro.testing import random_infeasible, random_lp, random_psd_qp, random_qp

    def census():
        out = {}
        for mi in pkgutil.iter_modules(core.__path__):
            mod = importlib.import_module("nppro._core." + mi.name)
            for name, f in vars(mod).items():
                own = f.__module__ == mod.__name__ if hasattr(f, '__module__') else False
                if isinstance(f, numba.core.registry.CPUDispatcher) and own:
                    out[mi.name + "." + name] = [[str(a) for a in s] for s in f.signatures]
        return out

    nppro.compile((np.float64, np.float32), sparse=True)
    after_compile = census()
    for dt in (np.float64, np.float32):
        for seed in range(3):
            for p, _ in (
                random_qp(12, 8, seed=seed, dtype=dt, equality_fraction=0.3),
                random_psd_qp(12, 8, rank=4, seed=seed, dtype=dt),
                random_lp(12, 8, seed=seed, dtype=dt),
            ):
                Solver(p).solve()
                Solver(presolve(p)).solve()
                s = Solver(p, Options(scaling=False, time_limit=10.0))
                s.solve()
                s.update(f=p.f * 0.5).solve()
            Solver(random_infeasible(10, 6, seed=seed, qp=seed > 0, dtype=dt)[0]).solve()
            rng = np.random.default_rng(seed)
            for mc in (16, 5):  # least squares, direct and proximal
                C, d = rng.standard_normal((mc, 12)), rng.standard_normal(mc)
                A = rng.standard_normal((4, 12))
                p = Problem(None, np.zeros(12), A=A, ubA=0.5, lb=-1.0, ub=1.0, C=C, d=d, dtype=dt)
                Solver(p).solve()
                s = Solver(p, Options(scaling=False))
                s.solve()
                s.update(ub=0.5).solve()
                Solver(p, Options(sparse=True)).solve()
            for p, _ in (  # A by compressed rows
                random_qp(12, 8, seed=seed, dtype=dt, equality_fraction=0.3),
                random_lp(12, 8, seed=seed, dtype=dt),
            ):
                Solver(p, Options(sparse=True)).solve()
                s = Solver(presolve(p), Options(sparse=True, scaling=False))
                s.solve()
                s.update(f=p.f * 0.5).solve()
            Solver(random_infeasible(10, 6, seed=seed, dtype=dt)[0], Options(sparse=True)).solve()
    after_solves = census()
    json.dump({"compile": after_compile, "solves": after_solves}, sys.stdout)
    """
)


@pytest.fixture(scope="module")
def census(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, list[list[str]]]]:
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path_factory.mktemp("numba_cache")))
    if env.get("NUMBA_DISABLE_JIT") == "1":
        pytest.skip("JIT disabled")
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr[-4000:]
    census: dict[str, dict[str, list[list[str]]]] = json.loads(out.stdout)
    return census


def _kind(signature: list[str]) -> tuple[bool, bool, bool]:
    """(float32, least-squares metric, compressed-row A) of one specialization."""
    return (
        any("float32" in a for a in signature),
        any("Factor" in a for a in signature),
        any("Csr" in a for a in signature),
    )


def test_one_specialization_per_dtype(census: dict[str, dict[str, list[list[str]]]]) -> None:
    excess = {}
    for name, sigs in census["solves"].items():
        kinds = [_kind(s) for s in sigs]
        limit = ALLOWED.get(name, 1)
        if any(kinds.count(k) > limit for k in set(kinds)):
            excess[name] = sigs
    assert not excess, json.dumps(excess, indent=1)


def test_compile_reaches_every_path(census: dict[str, dict[str, list[list[str]]]]) -> None:
    missed = {
        name: [s for s in sigs if s not in census["compile"].get(name, [])]
        for name, sigs in census["solves"].items()
    }
    assert not {k: v for k, v in missed.items() if v}, missed


def test_compile_returns_seconds() -> None:
    assert nppro.compile(()) == pytest.approx(0.0, abs=1.0)
