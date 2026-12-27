"""Compile-once checks: every compiled function has one specialization per dtype and storage
of the metric, and :func:`nppro.compile` reaches every path that a solve can take.

numba compiles a separate copy of a function for every distinct tuple of argument types.
A Python ``int`` or ``bool`` constant passed as an argument is typed as a literal (each
value its own type), a read-only array differs from a writeable one, and an omitted
default argument differs from a passed one: each slip silently doubles the compile time
of the function and of everything it calls. A function has one copy per storage of the
matrices it takes, by design: ``H`` dense, a least-squares ``metric.Factor`` or a
``data.Csr``, and ``A`` dense or a ``data.Csr``. The run needs an empty cache (a function
loaded from the cache does not list the signatures of its callees), so it happens in a
subprocess per dtype with its own ``NUMBA_CACHE_DIR``; it takes several minutes.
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
    # H and A run on whole C-contiguous matrices. Two layouts, two machine codes. The rows of a
    # soft fit are the read-only C of the problem, which numba types apart from a writeable array.
    "kernels.gemv": 3,
    "kernels.gemv_t_add": 2,
}

SCRIPT = textwrap.dedent(
    """
    import importlib, json, pkgutil, sys
    import numba, numpy as np
    import nppro, nppro._core as core
    from nppro import Options, Problem, Solver, presolve
    from nppro.testing import random_infeasible, random_lp, random_psd_qp, random_qp, sparse_copy

    def census():
        out = {}
        for mi in pkgutil.iter_modules(core.__path__):
            mod = importlib.import_module("nppro._core." + mi.name)
            for name, f in vars(mod).items():
                own = f.__module__ == mod.__name__ if hasattr(f, '__module__') else False
                if isinstance(f, numba.core.registry.CPUDispatcher) and own:
                    out[mi.name + "." + name] = [[str(a) for a in s] for s in f.signatures]
        return out

    dtypes = (getattr(np, sys.argv[1]),)
    nppro.compile(dtypes, sparse=True)
    after_compile = census()
    for dt in dtypes:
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
                Solver(sparse_copy(p)).solve()
                s.add_rows(C[:3], d[:3]).solve()
                if mc > 12:  # a fit without full rank keeps its rows
                    s.remove_rows(C[:1], d[:1]).solve()
                for box in ({}, {"A": A, "ubA": 0.5, "lb": -1.0}):  # soft rows
                    p = Problem(None, np.zeros(12), C=C, lbC=d, ubC=d + 1.0, dtype=dt, **box)
                    s = Solver(p)
                    s.solve()
                    s.update(lbC=d - 0.5).solve()
                    Solver(sparse_copy(p)).solve()
            for p, _ in (  # H and A sparse: stored by compressed rows
                random_qp(12, 8, seed=seed, dtype=dt, equality_fraction=0.3),
                random_psd_qp(12, 8, rank=4, seed=seed, dtype=dt),
                random_lp(12, 8, seed=seed, dtype=dt),
            ):
                q = sparse_copy(p)
                Solver(q).solve()
                s = Solver(presolve(q), Options(scaling=False))  # dense A, sparse H
                s.solve()
                s.update(f=p.f * 0.5).solve()
            Solver(sparse_copy(random_infeasible(10, 6, seed=seed, dtype=dt)[0])).solve()
            p = random_qp(12, 8, seed=seed, dtype=dt)[0]  # one matrix sparse, the other dense
            q = sparse_copy(p)
            for H, A in ((q.H, p.A), (p.H, q.A)):
                Solver(Problem(H, p.f, A, p.lb, p.ub, p.lbA, p.ubA, dtype=dt)).solve()
    after_solves = census()
    json.dump({"compile": after_compile, "solves": after_solves}, sys.stdout)
    """
)


@pytest.fixture(scope="module")
def census(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, list[list[str]]]]:
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path_factory.mktemp("numba_cache")))
    if env.get("NUMBA_DISABLE_JIT") == "1":
        pytest.skip("JIT disabled")
    census: dict[str, dict[str, list[list[str]]]] = {"compile": {}, "solves": {}}
    for dtype in ("float64", "float32"):  # a process each: both in one need 8 GB
        out = subprocess.run(
            [sys.executable, "-c", SCRIPT, dtype],
            env=env, capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert out.returncode == 0, out.stderr[-4000:]
        for part, functions in json.loads(out.stdout).items():
            for name, signatures in functions.items():
                seen = census[part].setdefault(name, [])
                seen += [s for s in signatures if s not in seen]
    return census


def _kind(signature: list[str]) -> tuple[bool, tuple[tuple[bool, bool], ...]]:
    """(float32, the storages each argument holds) of one specialization.

    An argument holds a least-squares ``metric.Factor`` or a ``data.Csr`` (``H``, or ``A`` in
    the workspace), or neither: dense. ``H`` and ``A`` are stored independently.
    """
    return (
        any("float32" in a for a in signature),
        tuple(("Factor" in a, "Csr" in a) for a in signature),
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
