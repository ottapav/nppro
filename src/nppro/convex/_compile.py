"""Compile the solver ahead of the first solve (:func:`nppro.compile`)."""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import numpy as np

from nppro.convex.api import Solver
from nppro.convex.options import Options
from nppro.convex.presolve import presolve
from nppro.convex.problem import Problem, sparse_copy
from nppro.core.arrays import DType

__all__ = ["compile"]


def compile(dtypes: Iterable[DType] = (np.float64,), *, sparse: bool = False) -> float:
    """Compile every solver path for the given dtypes and return the seconds it took.

    The computational core is compiled by numba on first use and the machine code is cached
    on disk next to the installed package, so only the first solve after an install or an
    upgrade pays for it (about a minute per dtype; afterwards loading takes well under a
    second). Calling this once, for example in a Docker build step or after ``pip
    install``, moves that cost out of the first solve. With the C++ core (``NPPRO_BACKEND=cpp``)
    there is nothing to compile, and no need for this call. It solves a handful of tiny problems
    that together reach every compiled path: QP and LP, the proximal outer loop of a
    semidefinite QP, least squares with the factor kept (direct and proximal), with rows added
    and removed and with soft rows, derivatives, changes of ``H``, infeasibility and
    unboundedness certificates, warm-started re-solves, unscaled problems, presolve and
    penalized rows.

    Parameters
    ----------
    dtypes : iterable of numpy.float64, numpy.float32
        Floating-point types to compile for. A path compiled for one type is not
        reused by the other.
    sparse : bool
        Also compile the paths of sparse matrices (``H``, ``A`` given sparse: the solver
        stores them by compressed rows, also next to a dense one), which are compiled
        separately and double the time.
    """
    t0 = time.perf_counter()
    for dt in dtypes:
        H = np.diag([2.0, 1.0, 1.0])
        H_semi = np.diag([1.0, 0.0, 0.0])
        f = np.array([-1.0, -1.0, 1.0])
        A = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
        lb, ub = np.zeros(3), np.ones(3)
        C = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5], [0.5, 0.0, 1.0], [1.0, 1.0, 1.0]])
        d = np.array([1.0, -1.0, 0.5, 2.0])
        problems = [
            Problem(H, f, A=A, lbA=[0.5, -np.inf], ubA=[1.0, 1.0], lb=lb, ub=ub, dtype=dt),
            Problem(None, f, A=A, lbA=[1.0, 0.0], ubA=[1.0, 2.0], lb=lb, ub=ub, dtype=dt),
            Problem(H_semi, f, A=A, lbA=[0.5, 0.0], lb=lb, ub=ub, dtype=dt),
            Problem(H, f, A=A[[0, 0]], lbA=[2.0, -np.inf], ubA=[np.inf, 1.0], dtype=dt),
            Problem(None, f, lb=[0.0, 0.0, -np.inf], ub=[1.0, 1.0, np.inf], dtype=dt),
            # least squares: C of full column rank (direct), and of rank 1 (proximal)
            Problem(None, f, A=A, ubA=[1.0, 1.0], lb=lb, ub=ub, C=C, d=d, dtype=dt),
            Problem(None, f, A=A, lbA=[0.5, 0.0], lb=lb, ub=ub, C=C[:1], d=d[:1], dtype=dt),
        ]
        for sp in (False, True) if sparse else (False,):
            batch = problems
            if sp:  # both sparse, and a sparse H next to a dense A
                batch = [sparse_copy(q) for q in problems]
                batch += [
                    Problem(s.H, q.f, q.A, q.lb, q.ub, q.lbA, q.ubA, dtype=dt)
                    for q, s in zip(problems, batch, strict=True)
                    if q.H is not None and q.C is None
                ]
            for p in batch:
                Solver(p).solve()
                Solver(p, Options(scaling=False)).solve()
                Solver(presolve(p)).solve()
                if p.m:  # bounds crossed at a price: the loop of core.penalty
                    Solver(_priced(p, dt)).solve()
            s = Solver(sparse_copy(problems[0]) if sp else problems[0])
            s.solve()
            s.update(lb=[0.25, 0.0, 0.0]).solve()
            s.gradient(f)
            if not sp:
                s.update_hessian(np.stack([f, f]), [1.0, -0.5]).solve()
            # least squares with a new target (C is tall: its QR factor is kept)
            ls = Solver(problems[-2]).update(d=2.0 * d)
            ls.solve()
            ls.gradient(f)
            ls.add_rows(C[:2], d[:2]).remove_rows(C[:1], d[:1]).solve()
        # soft rows, without and with hard constraints
        constraints: tuple[dict[str, Any], ...] = ({}, {"A": A, "ubA": [1.0, 1.0], "lb": lb})
        for hard in constraints:
            soft = Problem(None, f, C=np.vstack([C, C]), lbC=0.5, ubC=2.0, dtype=dt, **hard)
            Solver(soft).solve()
            if sparse and hard:  # (a sparse A; C is held dense)
                Solver(sparse_copy(soft)).solve()
    return time.perf_counter() - t0


def _priced(p: Problem, dt: Any) -> Problem:
    """Return ``p`` with its rows penalized (``wA``)."""
    H = None if p.C is not None else p.H
    return Problem(H, p.f, p.A, p.lb, p.ub, p.lbA, p.ubA, C=p.C, d=p.d, wA=0.5, dtype=dt)
