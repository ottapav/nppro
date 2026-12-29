"""Tiny problems that together make every call of the core that a solver can make."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from nppro import Options, Problem, Solver, presolve
from nppro.convex.problem import sparse_copy
from nppro.core.arrays import DType


def solve_all_paths(dtypes: Iterable[DType] = (np.float64,), *, sparse: bool = False) -> None:
    """Solve them for each type, with ``sparse`` also as sparse matrices.

    QP and LP, the proximal loop of a semidefinite QP, least squares with the factor kept (direct
    and proximal), with rows added and removed and with soft rows, derivatives, changes of ``H``,
    certificates, warm starts, unscaled problems, presolve and penalized rows.
    """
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


def _priced(p: Problem, dt: Any) -> Problem:
    """Return ``p`` with its rows penalized (``wA``)."""
    H = None if p.C is not None else p.H
    return Problem(H, p.f, p.A, p.lb, p.ub, p.lbA, p.ubA, C=p.C, d=p.d, wA=0.5, dtype=dt)
