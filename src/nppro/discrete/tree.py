"""Reference branch and bound over the node operations of :class:`nppro.Solver` (E1).

The tree is depth-first and lexicographic, the nearest integer first, as BnB-DAQP's (Arnström,
Bemporad, Axehill 2022), so that node counts can be compared. It exists to *measure* what a
node costs under different ways of starting it, not to be fast:

* ``hot``      – the first child continues from the parent's solution and factor;
* ``checkpoint`` – the second child returns to the parent's state, factor included, from a
  preallocated slot (``TreeRules.pool`` slots, filled while one is free);
* ``restore``  – the second child starts from the parent's iterate and the factor the solver
  holds after the first child's subtree (updates when the face is near, a rebuild when not).

Every node appends one row to :class:`NodeLog`: depth, start kind, outcome and the counts of
the solve (iterations, Phase I iterations, factor updates, rebuilds). The counts are machine
independent; they are what the studies of E1 compare.

Only variables with finite bounds are branched on, and the integers are the variables in
``integer`` (any finite integer box, binaries included). ``H`` must be positive definite on
the integers for the child bound (``TreeRules.child_bound``); the semidefinite case is study S2.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nppro import NodeState, Options, Problem, Result, Solver, Status
from nppro.problem import to_dense

__all__ = ["NodeLog", "TreeResult", "TreeRules", "branch_and_bound"]

# start kinds and outcomes of a node (the codes stored in the log)
START_ROOT, START_HOT, START_CHECKPOINT, START_RESTORE = 0, 1, 2, 3
START_NAMES = ("root", "hot", "checkpoint", "restore")
(OUT_BRANCH, OUT_INTEGER, OUT_INFEASIBLE, OUT_PRUNED, OUT_PRUNED_CHILD, OUT_UNRESOLVED) = range(6)
OUTCOME_NAMES = ("branch", "integer", "infeasible", "pruned", "pruned_child_bound", "unresolved")


@dataclass(frozen=True)
class TreeRules:
    """Search rules; the defaults are those of BnB-DAQP."""

    branching: Literal["first", "most_fractional"] = "first"
    pool: int = 0  # checkpoint slots for second children (0: restore only)
    child_bound: bool = False  # bound f* + ½ δ² / (H⁻¹)_ii on a child (needs H ≻ 0)
    reduced_cost_fixing: bool = False  # fix an integer at its bound when λ proves it
    integers_last: bool = False  # order the integer columns last in the factor
    regularize: float = 0.0  # ε of the binary regularization (S2): ½ε(x² - x) on binaries
    int_tol: float = 1e-6
    gap_tol: float = 1e-9  # a node is pruned when its bound is within this of the incumbent
    node_limit: int = 100_000


@dataclass
class NodeLog:
    """One entry per processed node, in processing order."""

    depth: list[int] = field(default_factory=list)
    start: list[int] = field(default_factory=list)
    outcome: list[int] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)  # engine iterations, Phase I included
    phase1: list[int] = field(default_factory=list)  # Phase I iterations alone
    updates: list[int] = field(default_factory=list)  # rank-one factor updates
    rebuilds: list[int] = field(default_factory=list)  # factor rebuilds
    free: list[int] = field(
        default_factory=list
    )  # free variables at the solution (size of the face)

    def append(self, depth: int, start: int, outcome: int, res: object | None) -> None:
        """Record a node; ``res`` is the :class:`~nppro.Result` of its solve (None: not solved)."""
        self.depth.append(depth)
        self.start.append(start)
        self.outcome.append(outcome)
        for column, name in (
            (self.iterations, "iterations"),
            (self.phase1, "phase1_iterations"),
            (self.updates, "updates"),
            (self.rebuilds, "refactorizations"),
        ):
            column.append(int(getattr(res, name)) if res is not None else 0)
        if res is not None:  # ``iterations`` counts the Phase I iterations of the solve too
            self.iterations[-1] += self.phase1[-1]
        ws = getattr(res, "working_set", None)
        n = len(getattr(res, "x", ()))
        self.free.append(int((ws[:n] == 0).sum()) if ws is not None else 0)

    def array(self, name: str) -> NDArray[np.int64]:
        """Return the column ``name`` as an array."""
        return np.asarray(getattr(self, name), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.depth)


@dataclass
class TreeResult:
    """Outcome of :func:`branch_and_bound`."""

    status: Literal["optimal", "infeasible", "node_limit", "unresolved"]
    x: NDArray[np.float64] | None
    objective: float
    log: NodeLog
    rules: TreeRules

    @property
    def nodes(self) -> int:
        """Number of nodes taken from the stack, those cut by a bound without a solve included."""
        return len(self.log)

    @property
    def solved(self) -> int:
        """Number of nodes whose relaxation was solved (BnB-DAQP's node count)."""
        return int((self.log.array("outcome") != OUT_PRUNED_CHILD).sum())

    def total(self, name: str) -> int:
        """Sum of the log column ``name`` over the nodes."""
        return int(self.log.array(name).sum())

    def start_counts(self) -> dict[str, int]:
        """Return the number of solved nodes by start kind: root, hot, checkpoint, restore."""
        starts = self.log.array("start")[self.log.array("outcome") != OUT_PRUNED_CHILD]
        return {name: int((starts == k).sum()) for k, name in enumerate(START_NAMES)}

    def per_solve(self, name: str, start: int | None = None) -> float:
        """Return the mean of the log column ``name`` over the solved nodes (of one start kind)."""
        keep = self.log.array("outcome") != OUT_PRUNED_CHILD
        if start is not None:
            keep &= self.log.array("start") == start
        return float(self.log.array(name)[keep].mean()) if keep.any() else float("nan")


@dataclass
class _Node:
    lo: NDArray[np.float64]  # bounds of the integer variables at this node
    hi: NDArray[np.float64]
    depth: int
    start: int
    bound: float  # a lower bound of the node's objective known before it is solved
    slot: int = -1  # checkpoint slot holding the parent's state (start == checkpoint)
    state: NodeState | None = None  # the parent's iterate (start == restore)


def _permuted(problem: Problem, integer: NDArray[np.intp]) -> tuple[Problem, NDArray[np.intp]]:
    """Return the problem with the integer columns last, and the permutation used."""
    n = problem.n
    mask = np.zeros(n, dtype=bool)
    mask[integer] = True
    perm = np.concatenate([np.flatnonzero(~mask), np.flatnonzero(mask)]).astype(np.intp)
    H = None if problem.H is None else to_dense(problem.H, "H")[np.ix_(perm, perm)]
    A = None if problem.m == 0 else to_dense(problem.A, "A")[:, perm]
    permuted = Problem(
        H, problem.f[perm], A, problem.lb[perm], problem.ub[perm], problem.lbA, problem.ubA,
        dtype=problem.dtype,
    )  # fmt: skip
    return permuted, perm


def _regularized(problem: Problem, integer: NDArray[np.intp], eps: float) -> Problem:
    """Add ``½ ε x_i (x_i - 1)`` for every binary (BnB-DAQP's regularization).

    The term is zero at 0 and 1, so the integer solutions and their objective are unchanged,
    while ``H`` gains ``ε`` on the diagonal and becomes definite. On the relaxation it only
    lowers the objective (``x² ≤ x`` on ``[0, 1]``), so the bounds stay valid.
    """
    binary = integer[(problem.lb[integer] == 0.0) & (problem.ub[integer] == 1.0)]
    H = np.zeros((problem.n, problem.n)) if problem.H is None else to_dense(problem.H, "H").copy()
    f = np.array(problem.f)
    H[binary, binary] += eps
    f[binary] -= 0.5 * eps
    A = None if problem.m == 0 else problem.A
    return Problem(H, f, A, problem.lb, problem.ub, problem.lbA, problem.ubA, dtype=problem.dtype)


def _child_bounds(H: NDArray[np.float64] | None, enabled: bool) -> NDArray[np.float64] | None:
    """``1 / (H⁻¹)_ii``: with it ``f* + ½ δ² / (H⁻¹)_ii`` bounds the child that moves x_i by δ."""
    if not enabled or H is None:
        return None
    try:
        diag = np.diag(np.linalg.inv(H))
    except np.linalg.LinAlgError:
        return None
    return 1.0 / diag if np.all(diag > 0.0) else None


def _prepare(
    problem: Problem, integer: ArrayLike, rules: TreeRules
) -> tuple[Problem, NDArray[np.intp], NDArray[np.intp], NDArray[np.float64] | None]:
    """Check the integer variables and build the problem the tree solves.

    Returns ``(problem, ints, perm, curvature)``: the problem after the optional
    regularization and the optional move of the integer variables last, their indices in it,
    the permutation back to the caller's order, and the curvature for child bounds (or
    ``None``).
    """
    ints = np.unique(np.asarray(integer, dtype=np.intp))
    if ints.size == 0 or not (
        np.all(np.isfinite(problem.lb[ints])) and np.all(np.isfinite(problem.ub[ints]))
    ):
        raise ValueError("integer variables need finite bounds")
    if rules.regularize > 0.0:
        problem = _regularized(problem, ints, rules.regularize)
    perm = np.arange(problem.n, dtype=np.intp)
    if rules.integers_last:
        problem, perm = _permuted(problem, ints)
        ints = np.arange(problem.n - ints.size, problem.n, dtype=np.intp)  # last, in order
    curvature = _child_bounds(
        None if problem.H is None else to_dense(problem.H, "H").astype(np.float64),
        rules.child_bound,
    )
    return problem, ints, perm, curvature


def _resume(solver: Solver, node: _Node, free_slots: list[int]) -> None:
    """Put the solver in the state the node starts from (its parent's, saved when it branched)."""
    if node.start == START_CHECKPOINT:
        solver.rollback(node.slot)  # the parent's state; its bounds come with it
        free_slots.append(node.slot)
    elif node.start == START_RESTORE and node.state is not None:
        solver.restore(node.state)


def _branch_variable(frac: NDArray[np.float64], rules: TreeRules) -> int:
    """Choose the fractional variable to branch on (``-1`` if none): first or most fractional."""
    candidates = np.flatnonzero(frac > rules.int_tol)
    if candidates.size == 0:
        return -1
    return int(
        candidates[0] if rules.branching == "first" else candidates[np.argmax(frac[candidates])]
    )


def _children(
    node: _Node, lo: NDArray[np.float64], hi: NDArray[np.float64], k: int, v: float,
    objective: float, curvature: NDArray[np.float64] | None, ints: NDArray[np.intp],
) -> tuple[_Node, _Node]:  # fmt: skip
    """Build the two children of branching on integer variable ``k`` at ``v``: ``(near, far)``.

    The near child is the one whose bound ``v`` is closer to. Each child's bound is the
    parent's objective, plus ``½δ²·H_kk`` with ``δ`` the distance to its bound when child
    bounds are on (``curvature``).
    """
    down_hi, up_lo = np.floor(v), np.ceil(v)
    near_down = (v - down_hi) < (up_lo - v)
    children = []
    for is_down in (near_down, not near_down):  # the near child first
        c_lo, c_hi = lo.copy(), hi.copy()
        delta = v - down_hi if is_down else up_lo - v
        if is_down:
            c_hi[k] = down_hi
        else:
            c_lo[k] = up_lo
        bound = objective
        if curvature is not None:
            bound += 0.5 * delta * delta * curvature[ints[k]]
        children.append(_Node(c_lo, c_hi, node.depth + 1, START_HOT, bound))
    return children[0], children[1]


def _park(solver: Solver, node: _Node, free_slots: list[int]) -> None:
    """Save the solver's state for a child popped later: a checkpoint slot, else a snapshot."""
    if free_slots:
        node.start, node.slot = START_CHECKPOINT, free_slots.pop()
        solver.checkpoint(node.slot)
    else:
        node.start, node.state = START_RESTORE, solver.snapshot()


def _result(
    best_x: NDArray[np.float64] | None, perm: NDArray[np.intp], open_nodes: bool,
    unresolved: bool, original: Problem, log: NodeLog, rules: TreeRules,
) -> TreeResult:  # fmt: skip
    """Assemble the result: the incumbent in the caller's order, its objective, the status."""
    x_out = None
    if best_x is not None:
        x_out = np.empty_like(best_x)
        x_out[perm] = best_x
    status: Literal["optimal", "infeasible", "node_limit", "unresolved"]
    if open_nodes:
        status = "node_limit"
    elif unresolved:
        status = "unresolved"
    else:
        status = "optimal" if best_x is not None else "infeasible"
    objective = float(original.objective(x_out)) if x_out is not None else np.inf
    return TreeResult(status, x_out, objective, log, rules)


def branch_and_bound(
    problem: Problem,
    integer: ArrayLike,
    rules: TreeRules | None = None,
    options: Options | None = None,
    probe: Callable[[Problem, Result, int, int, float, float], None] | None = None,
) -> TreeResult:
    """Solve ``problem`` with the variables ``integer`` restricted to integers.

    The integer variables need finite bounds. Depth-first, nearest integer first; the
    incumbent is the best integer-feasible relaxation solution found. ``probe``, if given, is
    called at every branching node as ``probe(problem, result, variable, depth, floor, ceil)``
    (variable index in the problem as the solver sees it) for studies of the node start.
    """
    rules = rules or TreeRules()
    original = problem
    problem, ints, perm, curvature = _prepare(problem, integer, rules)
    solver = Solver(problem, options)
    solver.reserve_checkpoints(rules.pool)
    free_slots = list(range(rules.pool - 1, -1, -1))
    log = NodeLog()
    best_x: NDArray[np.float64] | None = None
    cutoff = np.inf
    unresolved = False

    def prunable(bound: float) -> bool:
        return (
            bound >= cutoff - rules.gap_tol * (1.0 + abs(cutoff)) if np.isfinite(cutoff) else False
        )

    root = _Node(
        problem.lb[ints].astype(np.float64), problem.ub[ints].astype(np.float64), 0, START_ROOT,
        -np.inf,
    )  # fmt: skip
    stack = [root]
    while stack and len(log) < rules.node_limit:
        node = stack.pop()
        _resume(solver, node, free_slots)
        if prunable(node.bound):
            log.append(node.depth, node.start, OUT_PRUNED_CHILD, None)
            continue
        solver.set_bounds(ints, node.lo, node.hi)
        res = solver.solve()
        if res.status is Status.INFEASIBLE:
            log.append(node.depth, node.start, OUT_INFEASIBLE, res)
            continue
        if res.status is not Status.OPTIMAL:
            unresolved = True
            log.append(node.depth, node.start, OUT_UNRESOLVED, res)
            continue
        if prunable(res.objective):
            log.append(node.depth, node.start, OUT_PRUNED, res)
            continue
        x = np.array(res.x, dtype=np.float64)
        xi = x[ints]
        k = _branch_variable(np.abs(xi - np.round(xi)), rules)
        if k < 0:  # integer feasible: the new incumbent
            log.append(node.depth, node.start, OUT_INTEGER, res)
            cutoff, best_x = res.objective, x.copy()
            best_x[ints] = np.round(xi)
            continue
        log.append(node.depth, node.start, OUT_BRANCH, res)
        lo, hi = node.lo.copy(), node.hi.copy()
        if rules.reduced_cost_fixing and np.isfinite(cutoff):
            _fix_by_reduced_cost(res, ints, xi, lo, hi, cutoff, k)
        v = float(xi[k])
        if probe is not None:
            probe(problem, res, int(ints[k]), node.depth, float(np.floor(v)), float(np.ceil(v)))
        near, far = _children(node, lo, hi, k, v, res.objective, curvature, ints)
        _park(solver, far, free_slots)
        stack.extend([far, near])  # the near child is popped first
    return _result(best_x, perm, bool(stack), unresolved, original, log, rules)


def _fix_by_reduced_cost(
    res: object,
    ints: NDArray[np.intp],
    xi: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    cutoff: float,
    branch: int,
) -> None:
    """Fix integers at a bound when the multiplier proves that one step away is not better.

    The value of the relaxation is convex in a bound, with the multiplier as subgradient:
    moving the active bound of ``x_i`` by one costs at least ``|λ_i|``. If the node objective
    plus that reaches the incumbent, ``x_i`` keeps its bound value in the whole subtree.
    """
    lam = np.abs(np.asarray(res.lam_x)[ints])  # type: ignore[attr-defined]
    obj = float(res.objective)  # type: ignore[attr-defined]
    for k in np.flatnonzero(lam > 0.0):
        if k == branch:
            continue
        if obj + lam[k] >= cutoff - 1e-9 * (1.0 + abs(cutoff)):
            if abs(xi[k] - lo[k]) <= 1e-9:
                hi[k] = lo[k]
            elif abs(xi[k] - hi[k]) <= 1e-9:
                lo[k] = hi[k]
