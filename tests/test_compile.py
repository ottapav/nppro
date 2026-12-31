"""Compile-once checks: every compiled function has one specialization per dtype and storage
of the metric, and ``all_paths.py`` reaches every path that a solve can take.

numba compiles a separate copy of a function for every distinct tuple of argument types.
A Python ``int`` or ``bool`` constant passed as an argument is typed as a literal (each
value its own type), a read-only array differs from a writeable one, and an omitted
default argument differs from a passed one: each slip silently doubles the compile time
of the function and of everything it calls. A function has one copy per storage of the
matrices it takes, by design: ``H`` dense, a least-squares ``metric.Factor`` or a
``data.Csr``, and ``A`` dense or a ``data.Csr``. The run needs an empty cache (a function
loaded from the cache does not list the signatures of its callees), so it happens in a
subprocess per dtype with its own ``NUMBA_CACHE_DIR``; it takes several minutes. The solves check
their results too: the only place where every compiled variant runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import nppro
from inside import PARTS

numba_only = pytest.mark.skipif(not PARTS, reason="needs NPPRO_BACKEND=numba")

# Functions allowed a second specialization, with the reason.
ALLOWED = {
    # face.X·lam runs on the strided block W[:nF, n1:n1+K] (layout "A"); the products with
    # H and A run on whole C-contiguous matrices. Two layouts, two machine codes. The rows of a
    # soft fit are the read-only C of the problem, which numba types apart from a writeable array.
    "kernels.gemv": 3,
    "kernels.gemv_t_add": 2,
    # one walk for held rows and one for springs: numba leaves out the kind that is not there
    "line.follow": 2,
}

SCRIPT = textwrap.dedent(
    """
    import importlib, json, pkgutil, sys
    import all_paths
    import numba, numpy as np
    import nppro, nppro.core as core
    from nppro import Options, Problem, Solver, Status, presolve
    from nppro.testing import random_infeasible, random_lp, random_psd_qp, random_qp, sparse_copy

    def census():
        out = {}
        for mi in pkgutil.iter_modules(core.__path__):
            mod = importlib.import_module("nppro.core." + mi.name)
            for name, f in vars(mod).items():
                own = f.__module__ == mod.__name__ if hasattr(f, '__module__') else False
                if isinstance(f, numba.core.registry.CPUDispatcher) and own:
                    out[mi.name + "." + name] = [[str(a) for a in s] for s in f.signatures]
        return out

    def agree(sparse, dense):  # the machine code of every storage gives the same solution
        assert sparse.status is dense.status is Status.OPTIMAL, (sparse.status, dense.status)
        assert abs(sparse.objective - dense.objective) <= tol * (1.0 + abs(dense.objective))

    dtypes = (getattr(np, sys.argv[1]),)
    tol = 1e-9 if sys.argv[1] == "float64" else 1e-3
    all_paths.solve_all_paths(dtypes, sparse=True)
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
                agree(Solver(sparse_copy(p)).solve(), Solver(p).solve())
                s = Solver(p, Options(scaling=False))
                s.solve()
                s.update(ub=0.5).solve()
                s.add_rows(C[:3], d[:3]).solve()
                if mc > 12:  # a fit without full rank keeps its rows
                    s.remove_rows(C[:1], d[:1]).solve()
                for box in ({}, {"A": A, "ubA": 0.5, "lb": -1.0}):  # soft rows
                    p = Problem(None, np.zeros(12), C=C, lbC=d, ubC=d + 1.0, dtype=dt, **box)
                    s = Solver(p)
                    agree(Solver(sparse_copy(p)).solve(), s.solve())
                    s.update(lbC=d - 0.5).solve()
            for p, _ in (  # H and A sparse: stored by compressed rows
                random_qp(12, 8, seed=seed, dtype=dt, equality_fraction=0.3),
                random_psd_qp(12, 8, rank=4, seed=seed, dtype=dt),
                random_lp(12, 8, seed=seed, dtype=dt),
            ):
                q = sparse_copy(p)
                agree(Solver(q).solve(), Solver(p).solve())
                agree(Solver(presolve(q)).solve(), Solver(p).solve())  # dense A, sparse H
                s = Solver(presolve(q), Options(scaling=False))
                s.solve()
                s.update(f=p.f * 0.5).solve()
            Solver(sparse_copy(random_infeasible(10, 6, seed=seed, dtype=dt)[0])).solve()
            p = random_qp(12, 8, seed=seed, dtype=dt)[0]  # one matrix sparse, the other dense
            q = sparse_copy(p)
            for H, A in ((q.H, p.A), (p.H, q.A)):
                mixed = Problem(H, p.f, A, p.lb, p.ub, p.lbA, p.ubA, dtype=dt)
                agree(Solver(mixed).solve(), Solver(p).solve())
    after_solves = census()
    json.dump({"compile": after_compile, "solves": after_solves}, sys.stdout)
    """
)


@pytest.fixture(scope="module")
def census(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, list[list[str]]]]:
    census: dict[str, dict[str, list[list[str]]]] = {"compile": {}, "solves": {}}
    runs = [  # a process each, side by side: both types in one need 8 GB
        subprocess.Popen(
            [sys.executable, "-c", SCRIPT, dtype],
            env={
                **os.environ, "NUMBA_CACHE_DIR": str(tmp_path_factory.mktemp(dtype)),
                "PYTHONPATH": str(Path(__file__).parent),
            },
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for dtype in ("float64", "float32")
    ]  # fmt: skip
    for run in runs:
        out, err = run.communicate()
        assert run.returncode == 0, err[-4000:]
        for part, functions in json.loads(out).items():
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


@numba_only
def test_one_specialization_per_dtype(census: dict[str, dict[str, list[list[str]]]]) -> None:
    excess = {}
    for name, sigs in census["solves"].items():
        kinds = [_kind(s) for s in sigs]
        limit = ALLOWED.get(name, 1)
        if any(kinds.count(k) > limit for k in set(kinds)):
            excess[name] = sigs
    assert not excess, json.dumps(excess, indent=1)


@numba_only
def test_compile_reaches_every_path(census: dict[str, dict[str, list[list[str]]]]) -> None:
    missed = {
        name: [s for s in sigs if s not in census["compile"].get(name, [])]
        for name, sigs in census["solves"].items()
    }
    assert not {k: v for k, v in missed.items() if v}, missed


def test_compile_is_deprecated() -> None:
    with pytest.warns(DeprecationWarning, match=r"does nothing since nppro 2\.0\.0"):
        assert nppro.compile() == 0.0
