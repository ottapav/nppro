"""Sparse Newton system of the prediction: a quasi-definite ``LDLᵀ`` with a fixed ordering.

The Newton step of a prediction pass (:mod:`nppro.core.predict`) solves ``(H_F + ρI + Σ σ_j a_j
a_jᵀ) d = −g`` over the free variables ``F`` and the rows ``j`` outside their range. With ``ν_j =
σ_j a_jᵀd`` it is the system

    [ H_F + ρI    Aᵀ  ] [ d ]   [ −g ]
    [    A      −1/σ  ] [ ν ] = [  0 ]

which keeps the zeros of ``H`` and ``A``. It is quasi-definite (Vanderbei 1995): ``LDLᵀ`` exists for
every symmetric ordering, with a positive pivot for a variable and a negative one for a row.

* **Once per problem** (:func:`make_plan`): the ordering, by approximate minimum degree (Amestoy,
  Davis and Duff 1996) on the pattern with every variable free and every row active, the elimination
  tree and the size of ``L``. A face only leaves nodes out, so its ``L`` fits into that pattern: the
  memory is known before the first solve.
* **Every Newton solve** (:func:`newton`): ``L`` row by row (up-looking, Davis 2005), without the
  fixed variables and the rows that do not count. The pivots are not chosen for size, so a small
  ``ρ`` next to a large ``σ`` costs digits. Iterative refinement gets them back: it goes on while
  it halves the backward error (Arioli, Demmel and Duff 1989). A pivot of the wrong sign means
  that no digit is left, and the pass has failed.

The plan is one int32 array (:func:`_views`), empty if the dense matrix is cheaper. It also holds
the place of every nonzero of ``H`` and ``A`` in their storage, so that a solve reads nothing else:
dense arrays with many zeros are as fast as sparse ones. The numbers of ``L`` lie in the buffer
``W`` of the face factor, which a prediction uses as scratch anyway.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from nppro.core import data, metric
from nppro.core.arrays import FloatArray, Int32Array, Int64Array
from nppro.core.data import Matrix
from nppro.core.jit import jit, jit_entry, jit_inline
from nppro.core.kernels import machine_eps
from nppro.core.metric import Metric
from nppro.core.settings import (
    INF,
    LDL_ENTRY_COST,
    LDL_MAX_REFINE,
    LDL_REFINE_GAIN,
    ROUNDING,
)

HEADER: int = 4  # N = n + m, the entries of L below the diagonal, those of the system, n
NODE_ARRAYS: int = 9  # integers per node in a plan
NODE_VECTORS: int = 7  # floats per node next to L in the buffer W
NONE: int = -1


# --------------------------------------------------------------------------- the pattern
@jit_entry
def _count(M: Matrix, A: Matrix, nh: int, n: int, m: int, size: Int64Array) -> int:
    """Neighbours of every node (variables, then rows) in the graph of the system; their sum."""
    total = np.int64(0)
    for v in range(n + m):
        size[v] = 0
    for i in range(nh):
        for p in range(data.row_begin(M, i), data.row_end(M, i, nh)):
            if data.row_col(M, i, p) != i and data.row_val(M, i, p) != 0.0:
                size[i] += 1
    for j in range(m):
        for p in range(data.row_begin(A, j), data.row_end(A, j, n)):
            if data.row_val(A, j, p) != 0.0:
                size[n + j] += 1
                size[data.row_col(A, j, p)] += 1
    for v in range(n + m):
        total += size[v]
    return total  # type: ignore[return-value]


@jit_entry
def _fill(
    M: Matrix, A: Matrix, nh: int, n: int, m: int, start: Int64Array, size: Int64Array,
    adj: Int32Array,
) -> None:  # fmt: skip
    """Put the neighbours of node ``v`` into ``adj[start[v] : start[v] + size[v]]``."""
    at = np.int64(0)
    for v in range(n + m):
        start[v] = at
        at += size[v]
        size[v] = 0
    for i in range(nh):
        for p in range(data.row_begin(M, i), data.row_end(M, i, nh)):
            c = data.row_col(M, i, p)
            if c != i and data.row_val(M, i, p) != 0.0:
                adj[start[i] + size[i]] = c
                size[i] += 1
    for j in range(m):
        v = n + j
        for p in range(data.row_begin(A, j), data.row_end(A, j, n)):
            if data.row_val(A, j, p) != 0.0:
                c = data.row_col(A, j, p)
                adj[start[v] + size[v]] = c
                size[v] += 1
                adj[start[c] + size[c]] = v
                size[c] += 1


# --------------------------------------------------------------------------- the ordering
@jit
def _compress(
    N: int, start: Int64Array, size: Int64Array, adj: Int32Array, tmp: Int64Array,
    used: int | np.integer,
) -> int:  # fmt: skip
    """Move the lists that are in use to the front of ``adj``; return the end of the last one."""
    for v in range(N):  # mark the head of every list with its owner, and keep the entry
        if size[v] > 0:
            tmp[v] = adj[start[v]]
            adj[start[v]] = -v - 2
    end = np.int64(0)
    p = np.int64(0)
    while p < used:
        v = -adj[p] - 2
        if v < 0:
            p += 1
            continue
        start_v = end
        adj[end] = tmp[v]
        for q in range(1, size[v]):
            adj[end + q] = adj[p + q]
        end += size[v]
        p += size[v]
        start[v] = start_v
    return end  # type: ignore[return-value]


@jit_entry
def _minimum_degree(
    N: int, start: Int64Array, size: Int64Array, adj: Int32Array, used: int, order: Int32Array,
    work: Int64Array,
) -> None:  # fmt: skip
    """Approximate minimum degree ordering of the graph ``adj`` (destroyed): ``order[k]`` is k-th.

    Quotient graph: an eliminated node becomes an element, whose list is its neighbours then. The
    list of a node that is left holds its elements (``elements[v]`` of them), then the nodes it
    still touches directly. The degree is bounded by the sizes of the elements outside the newest.
    ``adj`` needs room for ``used + N`` entries.
    """
    elements, degree, head, after, before = (
        work[0:N], work[N : 2 * N], work[2 * N : 3 * N], work[3 * N : 4 * N], work[4 * N : 5 * N]
    )  # fmt: skip
    mark, outside, tmp = work[5 * N : 6 * N], work[6 * N : 7 * N], work[7 * N : 8 * N]
    # a node is eliminated once elements[v] = NONE; an element is absorbed once size[e] = 0
    for v in range(N):
        elements[v] = 0
        head[v] = NONE
        mark[v] = NONE
        outside[v] = 0
    for back in range(N):
        v = N - 1 - back  # so that equal degrees come out in ascending order
        d = size[v]
        degree[v] = d
        before[v] = NONE
        after[v] = head[d]
        if head[d] != NONE:
            before[head[d]] = v
        head[d] = v
    end = np.int64(used)
    done = np.int64(0)
    least = np.int64(0)
    stamp = np.int64(1)  # outside[e] − stamp = nodes of e outside the new element, if ≥ 0
    while done < N:
        while head[least] == NONE:
            least += 1
        pivot = head[least]
        head[least] = after[pivot]
        if after[pivot] != NONE:
            before[after[pivot]] = NONE
        if end + N - done > adj.shape[0]:
            end = np.int64(_compress(N, start, size, adj, tmp, end))
        # the new element: the nodes of the elements of the pivot, and its own neighbours
        first = end
        mark[pivot] = pivot
        for a in range(size[pivot]):
            near = np.int64(adj[start[pivot] + a])
            if a >= elements[pivot]:
                if mark[near] != pivot:
                    mark[near] = pivot
                    adj[end] = near
                    end += 1
                continue
            for q in range(start[near], start[near] + size[near]):
                i = np.int64(adj[q])
                if mark[i] != pivot:
                    mark[i] = pivot
                    adj[end] = i
                    end += 1
            size[near] = 0
        order[done] = pivot
        done += 1
        elements[pivot] = NONE
        count = end - first
        for q in range(first, end):
            i = np.int64(adj[q])
            for a in range(start[i], start[i] + elements[i]):
                e = np.int64(adj[a])
                if size[e] == 0:
                    continue
                if outside[e] < stamp:
                    outside[e] = stamp + size[e]
                outside[e] -= 1
        kept = first
        for q in range(first, end):
            i = np.int64(adj[q])
            if before[i] != NONE:
                after[before[i]] = after[i]
            else:
                head[degree[i]] = after[i]
            if after[i] != NONE:
                before[after[i]] = before[i]
            s = start[i]
            to = s
            d = np.int64(0)
            for a in range(s, s + elements[i]):
                e = np.int64(adj[a])
                if size[e] == 0:
                    continue
                if outside[e] == stamp:  # e lies inside the new element
                    size[e] = 0
                    continue
                d += outside[e] - stamp
                adj[to] = e
                to += 1
            direct = to
            for a in range(s + elements[i], s + size[i]):
                near = np.int64(adj[a])
                if mark[near] != pivot:
                    adj[to] = near
                    to += 1
            d += to - direct
            if d == 0:  # it touches nothing else: next in the order, with no new entry in L
                order[done] = i
                done += 1
                elements[i] = NONE
                size[i] = 0
                continue
            if to > direct:
                adj[to] = adj[direct]
            adj[direct] = pivot  # at least one entry of the list is gone: there is room
            elements[i] = direct + 1 - s
            size[i] = to + 1 - s
            degree[i] = min(degree[i], d) + count - 1
            adj[kept] = i
            kept += 1
        end = kept
        start[pivot] = first
        size[pivot] = kept - first
        for q in range(first, end):
            i = np.int64(adj[q])
            d = min(degree[i], N - done - 1)
            degree[i] = d
            before[i] = NONE
            after[i] = head[d]
            if head[d] != NONE:
                before[head[d]] = i
            head[d] = i
            least = min(least, d)
        stamp += N + 1


# --------------------------------------------------------------------------- the size of L
class Plan(NamedTuple):
    """The arrays of a plan, views of one int32 array.

    ``t`` counts the nodes in the order of elimination.
    """

    node: Int32Array  # the variable that is eliminated at t, or n + j for row j
    parent: Int32Array  # of the elimination tree
    begin: Int32Array  # column t of L has room in Li, Lx from begin[t] on
    filled: Int32Array  # and holds this many entries now
    first: Int32Array  # row t of the system: first[t] to split[t] from A, on to first[t + 1] from H
    split: Int32Array
    flag: Int32Array  # scratch
    stack: Int32Array  # scratch
    on: Int32Array  # whether the node takes part in this solve
    Li: Int32Array  # row indices of L
    Ki: Int32Array  # the entries of the system up to the diagonal: their column
    at: Int32Array  # and their place in data.values


@jit_inline
def _views(plan: Int32Array) -> Plan:
    """Take a plan apart, to pass it on as an argument.

    The function that calls this must not write to the views itself: next to an accessor of
    ``data`` or ``metric``, numba 0.68 takes such writes for dead code and deletes them.
    """
    N, entries, nnz = np.int64(plan[0]), np.int64(plan[1]), np.int64(plan[2])
    b = np.int64(HEADER)
    e = b + NODE_ARRAYS * N + 1
    return Plan(
        plan[b : b + N], plan[b + N : b + 2 * N], plan[b + 2 * N : b + 3 * N],
        plan[b + 3 * N : b + 4 * N], plan[b + 4 * N : b + 5 * N + 1],
        plan[b + 5 * N + 1 : b + 6 * N + 1], plan[b + 6 * N + 1 : b + 7 * N + 1],
        plan[b + 7 * N + 1 : b + 8 * N + 1], plan[b + 8 * N + 1 : b + 9 * N + 1],
        plan[e : e + entries], plan[e + entries : e + entries + nnz],
        plan[e + entries + nnz : e + entries + 2 * nnz],
    )  # fmt: skip


@jit_entry
def _tree(
    start: Int64Array, size: Int64Array, adj: Int32Array, order: Int32Array, rank: Int32Array,
    parent: Int32Array, flag: Int32Array, column: Int32Array, most: float,
) -> float:  # fmt: skip
    """Find ``rank`` (the inverse of ``order``), the elimination tree and the columns of ``L``.

    Returns the work, ``Σ column²`` with the entries of every column, or ``inf`` as soon as the
    entries exceed ``most``.
    """
    N = order.shape[0]
    for t in range(N):
        rank[order[t]] = t
    entries = np.int64(0)
    for t in range(N):
        parent[t] = NONE
        column[t] = 0
        flag[t] = t
        v = order[t]
        for a in range(start[v], start[v] + size[v]):
            i = np.int64(rank[adj[a]])
            while i < t and flag[i] != t:
                if parent[i] == NONE:
                    parent[i] = t
                column[i] += 1
                entries += 1
                flag[i] = t
                i = np.int64(parent[i])
        if entries > most:
            return INF
    work = 0.0
    for t in range(N):
        work += np.float64(column[t]) * np.float64(column[t])
    return work


@jit_entry
def _place(M: Matrix, A: Matrix, nh: int, n: int, m: int, rank: Int32Array, P: Plan) -> None:
    """Find the entries of the system up to the diagonal, by rows in the order ``rank``."""
    N = n + m
    for t in range(N + 1):
        P.first[t] = 0
    for t in range(N):
        P.split[t] = 0
    for j in range(m):  # count: split[t] entries of A, first[t + 1] of H
        for p in range(data.row_begin(A, j), data.row_end(A, j, n)):
            if data.row_val(A, j, p) != 0.0:
                P.split[max(rank[n + j], rank[data.row_col(A, j, p)])] += 1
    for i in range(nh):
        for p in range(data.row_begin(M, i), data.row_end(M, i, nh)):
            if rank[data.row_col(M, i, p)] <= rank[i] and data.row_val(M, i, p) != 0.0:
                P.first[rank[i] + 1] += 1
    for t in range(N):  # filled and flag: the next free place of either kind
        P.filled[t] = P.first[t]
        P.split[t] += P.first[t]
        P.flag[t] = P.split[t]
        P.first[t + 1] += P.split[t]
    for j in range(m):
        for p in range(data.row_begin(A, j), data.row_end(A, j, n)):
            if data.row_val(A, j, p) != 0.0:
                r, c = rank[n + j], rank[data.row_col(A, j, p)]
                t = max(r, c)
                P.Ki[P.filled[t]] = min(r, c)
                P.at[P.filled[t]] = data.place(A, j, p)
                P.filled[t] += 1
    for i in range(nh):
        for p in range(data.row_begin(M, i), data.row_end(M, i, nh)):
            c = rank[data.row_col(M, i, p)]
            t = rank[i]
            if c <= t and data.row_val(M, i, p) != 0.0:
                P.Ki[P.flag[t]] = c
                P.at[P.flag[t]] = data.place(M, i, p)
                P.flag[t] += 1


def make_plan(H: Metric, A: Matrix, n: int, room: int) -> Int32Array:
    """Return the plan for the scaled ``H`` and ``A`` (``n`` variables), empty if dense is cheaper.

    ``room``: the size of the buffer ``W``, where ``L`` and the vectors have to fit.

    Both ways are counted in multiplications: ``Σ c²`` over the columns of ``L``, times
    ``LDL_ENTRY_COST`` for the indirect addressing, against ``n²·min(m, n)/2 + n³/6`` for forming
    and factoring the dense matrix. ``Σ c² ≥ (Σ c)²/N`` with at least the entries of the
    system: dense data are recognized before anything is ordered.
    """
    none: Int32Array = np.zeros(0, dtype=np.int32)
    m = A.shape[0]
    N = n + m
    if isinstance(H, metric.Factor) or m == 0:  # without rows nothing is predicted
        return none
    M, nh = metric.entries(H), metric.rows(H)
    largest = 2**31 - 1  # of the integers in a plan
    if max(data.values(A).size, data.values(M).size) > largest:
        return none
    dense = n * n * (min(m, n) / 2.0 + n / 6.0) / LDL_ENTRY_COST
    size = np.zeros(N, dtype=np.int64)
    total = int(_count(M, A, nh, n, m, size))
    most = min(room - NODE_VECTORS * N, largest - HEADER - NODE_ARRAYS * N - total - 2 * n - 1)
    if total / 2 > most or (total / 2) ** 2 / N >= dense:
        return none
    start = np.zeros(N, dtype=np.int64)
    adj = np.zeros(total + total // 4 + N, dtype=np.int32)
    order = np.zeros(N, dtype=np.int32)
    _fill(M, A, nh, n, m, start, size, adj)
    _minimum_degree(N, start.copy(), size.copy(), adj.copy(), total, order,
                    np.zeros(8 * N, dtype=np.int64))  # fmt: skip
    rank, parent, flag, column = (np.zeros(N, dtype=np.int32) for _ in range(4))
    if not _tree(start, size, adj, order, rank, parent, flag, column, float(most)) < dense:
        return none
    entries = int(column.sum(dtype=np.int64))
    nnz = total // 2 + nh  # room for a full diagonal of H
    plan: Int32Array = np.zeros(HEADER + NODE_ARRAYS * N + 1 + entries + 2 * nnz, dtype=np.int32)
    plan[0], plan[1], plan[2], plan[3] = N, entries, nnz, n
    P = _views(plan)
    P.node[:], P.parent[:] = order, parent
    P.begin[1:] = np.cumsum(column, dtype=np.int64)[:-1]
    _place(M, A, nh, n, m, rank, P)
    return plan


# --------------------------------------------------------------------------- the numbers
@jit
def _factor(
    P: Plan, n: int | np.integer, Av: FloatArray, Hv: FloatArray, diag: FloatArray, Lx: FloatArray,
    D: FloatArray, y: FloatArray,
) -> bool:  # fmt: skip
    """``LDLᵀ`` of the nodes with ``on ≠ 0``; ``False`` at a pivot of the wrong sign.

    ``diag`` is the diagonal without that of ``H``.
    """
    Ki, at, on = P.Ki, P.at, P.on
    N = P.node.shape[0]
    for t in range(N):
        P.filled[t] = 0
        P.flag[t] = t
        y[t] = 0.0
        if on[t] == 0:
            continue
        pivot = diag[t]
        top = N  # the pattern of row t of L, in stack[top:], ordered from the leaves up
        for p in range(P.first[t], P.split[t]):
            i = Ki[p]
            if on[i] != 0:
                y[i] = Av[at[p]]
                top = _reach(P, i, t, top)
        for p in range(P.split[t], P.first[t + 1]):
            i = Ki[p]
            if i == t:
                pivot += Hv[at[p]]
            elif on[i] != 0:
                y[i] = Hv[at[p]]
                top = _reach(P, i, t, top)
        for s in range(top, N):
            i = P.stack[s]
            v = y[i]
            if v == 0.0:  # a node that is left out, or an entry that a smaller face does not fill
                continue
            y[i] = 0.0
            a = np.int64(P.begin[i])
            z = a + P.filled[i]
            for p in range(a, z):
                y[P.Li[p]] -= Lx[p] * v
            e = v / D[i]
            pivot -= e * v
            P.Li[z] = t
            Lx[z] = e
            P.filled[i] += 1
        if not (pivot > 0.0 if P.node[t] < n else pivot < 0.0):
            return False
        D[t] = pivot
    return True


@jit_inline
def _reach(P: Plan, i: int, t: int, top: int) -> int:
    """Put the path from ``i`` up the tree, as far as it is new for row ``t``, on the stack."""
    count = np.int64(0)
    u = np.int64(i)
    while P.flag[u] != t:  # t is flagged, and an ancestor of every entry of its row
        P.stack[count] = u
        count += 1
        P.flag[u] = t
        u = np.int64(P.parent[u])
    while count > 0:
        top -= 1
        count -= 1
        P.stack[top] = P.stack[count]
    return top


@jit
def _solve(P: Plan, Lx: FloatArray, D: FloatArray, e: FloatArray) -> None:
    """``e ← (LDLᵀ)⁻¹ e``."""
    N = P.node.shape[0]
    for t in range(N):
        v = e[t]
        if v != 0.0:
            for p in range(P.begin[t], P.begin[t] + P.filled[t]):
                e[P.Li[p]] -= Lx[p] * v
    for back in range(N):
        t = N - 1 - back
        if P.on[t] == 0:
            continue
        s = e[t] / D[t]
        for p in range(P.begin[t], P.begin[t] + P.filled[t]):
            s -= Lx[p] * e[P.Li[p]]
        e[t] = s


@jit
def _residual(
    P: Plan, Av: FloatArray, Hv: FloatArray, diag: FloatArray, b: FloatArray, x: FloatArray,
    r: FloatArray, size: FloatArray,
) -> float:  # fmt: skip
    """``r = b − K x``; return the backward error, ``max |r_t| / (|b| + |K||x|)_t``."""
    N = P.node.shape[0]
    for t in range(N):
        if P.on[t] != 0:
            v = diag[t] * x[t]
            r[t] = b[t] - v
            size[t] = abs(b[t]) + abs(v)
    for t in range(N):
        if P.on[t] == 0:
            continue
        for p in range(P.first[t], P.first[t + 1]):
            i = P.Ki[p]
            if P.on[i] == 0:
                continue
            v = Av[P.at[p]] if p < P.split[t] else Hv[P.at[p]]
            r[t] -= v * x[i]
            size[t] += abs(v * x[i])
            if i != t:
                r[i] -= v * x[t]
                size[i] += abs(v * x[t])
    error = 0.0
    for t in range(N):
        if P.on[t] != 0 and size[t] > 0.0:
            error = max(error, abs(r[t]) / size[t])
    return error


@jit
def newton(
    H: Metric, A: Matrix, W: FloatArray, plan: Int32Array, rho: float, sig: FloatArray,
    active: FloatArray, g: FloatArray, d: FloatArray,
) -> bool:  # fmt: skip
    """Solve ``(H_F + ρI + Σ σ_j a_j a_jᵀ) d = −g`` for the free variables and the active rows.

    ``d`` holds the flags of the free variables on entry (0 or not; ``κ`` is not free) and the step
    on return, zero where they are fixed. ``active ≠ 0`` marks the rows, all with ``σ_j > 0``.
    ``False``: the factor broke down, ``d`` is undefined.
    """
    return _step(
        _views(plan), np.int64(plan[3]), data.values(A), data.values(metric.entries(H)), W, rho,
        sig, active, g, d,
    )  # fmt: skip


@jit
def _step(
    P: Plan, n: int | np.integer, Av: FloatArray, Hv: FloatArray, W: FloatArray, rho: float,
    sig: FloatArray, active: FloatArray, g: FloatArray, d: FloatArray,
) -> bool:  # fmt: skip
    """:func:`newton` on the entries ``Av`` and ``Hv``: the same code for every storage."""
    N, size = P.node.shape[0], P.Li.shape[0]
    buffer = W.reshape(W.shape[0] * W.shape[1])
    Lx, rest = buffer[:size], buffer[size:]
    D, y, diag, b = rest[:N], rest[N : 2 * N], rest[2 * N : 3 * N], rest[3 * N : 4 * N]
    x, r, e = rest[4 * N : 5 * N], rest[5 * N : 6 * N], rest[6 * N : 7 * N]
    for t in range(N):
        i = np.int64(P.node[t])
        b[t], x[t], r[t] = 0.0, 0.0, 0.0
        if i < n:
            P.on[t] = 1 if d[i] != 0.0 else 0
            diag[t] = rho
            if d[i] != 0.0:
                b[t] = -g[i]
                r[t] = -g[i]
        else:
            P.on[t] = 1 if active[i - n] != 0.0 else 0
            diag[t] = -1.0 / sig[i - n] if active[i - n] != 0.0 else 0.0
    if not _factor(P, n, Av, Hv, diag, Lx, D, y):
        return False
    last = INF
    floor = ROUNDING * machine_eps(W)
    for _ in range(LDL_MAX_REFINE):
        for t in range(N):
            e[t] = r[t]
        _solve(P, Lx, D, e)
        for t in range(N):
            x[t] += e[t]
        error = _residual(P, Av, Hv, diag, b, x, r, y)
        if not error < INF:
            return False
        if error <= floor or not error <= last / LDL_REFINE_GAIN:
            break
        last = error
    if not error <= last:  # the last correction made it worse: take it back
        for t in range(N):
            x[t] -= e[t]
    for t in range(N):
        i = np.int64(P.node[t])
        if i < n:
            d[i] = x[t]
    return True
