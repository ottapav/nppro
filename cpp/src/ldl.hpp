// The sparse Newton system of the prediction, a quasi-definite LDL': the port of nppro/core/ldl.py.
//
// Once per problem, make_plan: the pattern (count, fill), its ordering by approximate minimum
// degree (minimum_degree), the elimination tree (tree) and the place of every entry (place). For
// every solve: newton.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "arrays.hpp"
#include "data.hpp"
#include "kernels.hpp"
#include "metric.hpp"
#include "settings.hpp"

namespace nppro::ldl {

constexpr Index HEADER = 4;  // N = n + m, the entries of L below the diagonal, of the system, n
constexpr Index NODE_ARRAYS = 9;   // integers per node in a plan
constexpr Index NODE_VECTORS = 7;  // floats per node next to L in the buffer W
constexpr std::int32_t NONE = -1;

// ------------------------------------------------------------------------------- the pattern

// Call f(row, column, position) for the entries of M other than zero, below ncols.
template <class M, class F>
void for_entries(const M& A, Index rows, Index ncols, F f) {
  for (Index j = 0; j < rows; ++j) {
    const Index end = data::row_end(A, j, ncols);
    for (Index p = data::row_begin(A, j); p < end; ++p) {
      if (data::row_val(A, j, p) != 0) f(j, data::row_col(A, j, p), p);
    }
  }
}

// The neighbours of every node (variables, then rows) in the graph of the system; their sum.
template <class M, class A_>
Index count(const M& H, const A_& A, Index nh, Index n, Index m, std::int64_t* size) {
  for (Index v = 0; v < n + m; ++v) size[v] = 0;
  for_entries(H, nh, nh, [&](Index i, Index c, Index) {
    if (c != i) ++size[i];
  });
  for_entries(A, m, n, [&](Index j, Index c, Index) {
    ++size[n + j];
    ++size[c];
  });
  Index total = 0;
  for (Index v = 0; v < n + m; ++v) total += size[v];
  return total;
}

// The neighbours of node v into adj[start[v] : start[v] + size[v]].
template <class M, class A_>
void fill(const M& H, const A_& A, Index nh, Index n, Index m, std::int64_t* start,
          std::int64_t* size, std::int32_t* adj) {
  Index at = 0;
  for (Index v = 0; v < n + m; ++v) {
    start[v] = at;
    at += size[v];
    size[v] = 0;
  }
  const auto put = [&](Index v, Index neighbour) {
    adj[start[v] + size[v]++] = static_cast<std::int32_t>(neighbour);
  };
  for_entries(H, nh, nh, [&](Index i, Index c, Index) {
    if (c != i) put(i, c);
  });
  for_entries(A, m, n, [&](Index j, Index c, Index) {
    put(n + j, c);
    put(c, n + j);
  });
}

// ------------------------------------------------------------------------------ the ordering

// Move the lists that are in use to the front of adj; return the end of the last one.
inline Index compress(Index N, std::int64_t* start, const std::int64_t* size, std::int32_t* adj,
                      std::int64_t* tmp, Index used) {
  for (Index v = 0; v < N; ++v) {  // mark the head of every list with its owner
    if (size[v] <= 0) continue;
    tmp[v] = adj[start[v]];
    adj[start[v]] = static_cast<std::int32_t>(-v - 2);
  }
  Index end = 0;
  Index p = 0;
  while (p < used) {
    const Index v = -Index{adj[p]} - 2;
    if (v < 0) {
      ++p;
      continue;
    }
    start[v] = end;
    adj[end] = static_cast<std::int32_t>(tmp[v]);
    for (Index q = 1; q < size[v]; ++q) adj[end + q] = adj[p + q];
    end += size[v];
    p += size[v];
  }
  return end;
}

// The nodes by degree: doubly linked lists.
struct DegreeLists {
  std::int64_t *degree, *head, *after, *before;

  void insert(Index v, Index d) const {
    degree[v] = d;
    before[v] = NONE;
    after[v] = head[d];
    if (head[d] != NONE) before[head[d]] = v;
    head[d] = v;
  }
  void remove(Index v) const {
    if (before[v] != NONE) {
      after[before[v]] = after[v];
    } else {
      head[degree[v]] = after[v];
    }
    if (after[v] != NONE) before[after[v]] = before[v];
  }
};

// Approximate minimum degree ordering of the graph adj (destroyed). adj has room for capacity
// entries, at least used + N; work for 8 N. The reference explains the quotient graph.
inline void minimum_degree(Index N, std::int64_t* start, std::int64_t* size,
                           Vector<std::int32_t> adj, Index used, std::int32_t* order,
                           std::int64_t* work) {
  std::int64_t* elements = work;
  const DegreeLists lists{work + N, work + 2 * N, work + 3 * N, work + 4 * N};
  std::int64_t *mark = work + 5 * N, *outside = work + 6 * N, *tmp = work + 7 * N;
  for (Index v = 0; v < N; ++v) {
    elements[v] = 0;
    lists.head[v] = NONE;
    mark[v] = NONE;
    outside[v] = 0;
  }
  for (Index v = N - 1; v >= 0; --v) lists.insert(v, size[v]);  // equal degrees: ascending
  Index end = used;
  Index done = 0;
  Index least = 0;
  std::int64_t stamp = 1;  // outside[e] - stamp: nodes of e outside the new element, if >= 0
  while (done < N) {
    while (lists.head[least] == NONE) ++least;
    const Index pivot = lists.head[least];
    lists.remove(pivot);
    if (end + N - done > adj.size) end = compress(N, start, size, adj.data, tmp, end);

    // the new element: the nodes of the elements of the pivot, and its own neighbours
    const Index first = end;
    mark[pivot] = pivot;
    const auto join = [&](Index i) {
      if (mark[i] == pivot) return;
      mark[i] = pivot;
      adj[end++] = static_cast<std::int32_t>(i);
    };
    for (Index a = 0; a < size[pivot]; ++a) {
      const Index near = adj[start[pivot] + a];
      if (a >= elements[pivot]) {
        join(near);
        continue;
      }
      for (Index q = start[near]; q < start[near] + size[near]; ++q) join(adj[q]);
      size[near] = 0;
    }
    order[done++] = static_cast<std::int32_t>(pivot);
    elements[pivot] = NONE;
    const Index members = end - first;
    for (Index q = first; q < end; ++q) {
      const Index i = adj[q];
      for (Index a = start[i]; a < start[i] + elements[i]; ++a) {
        const Index e = adj[a];
        if (size[e] == 0) continue;
        if (outside[e] < stamp) outside[e] = stamp + size[e];
        --outside[e];
      }
    }

    Index kept = first;
    for (Index q = first; q < end; ++q) {
      const Index i = adj[q];
      lists.remove(i);
      const Index s = start[i];
      Index to = s;
      Index d = 0;
      for (Index a = s; a < s + elements[i]; ++a) {
        const Index e = adj[a];
        if (size[e] == 0) continue;
        if (outside[e] == stamp) {  // e lies inside the new element
          size[e] = 0;
          continue;
        }
        d += outside[e] - stamp;
        adj[to++] = static_cast<std::int32_t>(e);
      }
      const Index direct = to;
      for (Index a = s + elements[i]; a < s + size[i]; ++a) {
        const Index near = adj[a];
        if (mark[near] != pivot) adj[to++] = static_cast<std::int32_t>(near);
      }
      d += to - direct;
      if (d == 0) {  // it touches nothing else: next in the order, with no new entry in L
        order[done++] = static_cast<std::int32_t>(i);
        elements[i] = NONE;
        size[i] = 0;
        continue;
      }
      if (to > direct) adj[to] = adj[direct];
      adj[direct] =
          static_cast<std::int32_t>(pivot);  // an entry of the list is gone: there is room
      elements[i] = direct + 1 - s;
      size[i] = to + 1 - s;
      lists.degree[i] = std::min<std::int64_t>(lists.degree[i], d) + members - 1;
      adj[kept++] = static_cast<std::int32_t>(i);
    }
    end = kept;
    start[pivot] = first;
    size[pivot] = kept - first;
    for (Index q = first; q < end; ++q) {
      const Index i = adj[q];
      const Index d = std::min<Index>(lists.degree[i], N - done - 1);
      lists.insert(i, d);
      least = std::min(least, d);
    }
    stamp += N + 1;
  }
}

// ----------------------------------------------------------------------------- the size of L

// The arrays of a plan. t counts the nodes in the order of elimination.
struct Plan {
  Index N, entries;
  std::int32_t* node;    // the variable that is eliminated at t, or n + j for row j
  std::int32_t* parent;  // of the elimination tree
  std::int32_t* begin;   // column t of L has room in Li, Lx from begin[t] on
  std::int32_t* filled;  // and holds this many entries now
  std::int32_t* first;  // row t of the system: first[t] to split[t] from A, on to first[t+1] from H
  std::int32_t* split;
  std::int32_t *flag, *stack;  // scratch
  std::int32_t* on;            // whether the node takes part in this solve
  std::int32_t* Li;            // row indices of L
  std::int32_t* Ki;            // the entries of the system up to the diagonal: their column
  std::int32_t* at;            // and their place in data::values
};

inline Plan views(std::int32_t* plan) {
  const Index N = plan[0], entries = plan[1], nnz = plan[2];
  std::int32_t* b = plan + HEADER;
  std::int32_t* e = b + NODE_ARRAYS * N + 1;
  return {N,
          entries,
          b,
          b + N,
          b + 2 * N,
          b + 3 * N,
          b + 4 * N,
          b + 5 * N + 1,
          b + 6 * N + 1,
          b + 7 * N + 1,
          b + 8 * N + 1,
          e,
          e + entries,
          e + entries + nnz};
}

// rank, the inverse of order, the elimination tree and the entries of the columns of L. Returns the
// sum of their squares, or infinity as soon as the entries exceed most.
inline double tree(const std::int64_t* start, const std::int64_t* size, const std::int32_t* adj,
                   Vector<const std::int32_t> order, std::int32_t* rank, std::int32_t* parent,
                   std::int32_t* flag, std::int32_t* column, double most) {
  const Index N = order.size;
  for (Index t = 0; t < N; ++t) rank[order[t]] = static_cast<std::int32_t>(t);
  Index entries = 0;
  for (std::int32_t t = 0; t < N; ++t) {
    parent[t] = NONE;
    column[t] = 0;
    flag[t] = t;
    const Index v = order[t];
    for (Index a = start[v]; a < start[v] + size[v]; ++a) {
      std::int32_t i = rank[adj[a]];
      while (i < t && flag[i] != t) {
        if (parent[i] == NONE) parent[i] = t;
        ++column[i];
        ++entries;
        flag[i] = t;
        i = parent[i];
      }
    }
    if (static_cast<double>(entries) > most) return settings::INF;
  }
  double work = 0.0;
  for (Index t = 0; t < N; ++t) work += wide(column[t]) * wide(column[t]);
  return work;
}

// Find the entries of the system up to the diagonal, by rows in the order rank.
template <class M, class A_>
void place(const M& H, const A_& A, Index nh, Index n, Index m, const std::int32_t* rank,
           const Plan& P) {
  const Index N = n + m;
  for (Index t = 0; t <= N; ++t) P.first[t] = 0;
  for (Index t = 0; t < N; ++t) P.split[t] = 0;
  for_entries(A, m, n, [&](Index j, Index c, Index) { ++P.split[std::max(rank[n + j], rank[c])]; });
  for_entries(H, nh, nh, [&](Index i, Index c, Index) {
    if (rank[c] <= rank[i]) ++P.first[rank[i] + 1];
  });
  for (Index t = 0; t < N; ++t) {  // filled and flag: the next free place of either kind
    P.filled[t] = P.first[t];
    P.split[t] += P.first[t];
    P.flag[t] = P.split[t];
    P.first[t + 1] += P.split[t];
  }
  const auto put = [&](std::int32_t& next, std::int32_t column, Index at) {
    P.Ki[next] = column;
    P.at[next] = static_cast<std::int32_t>(at);
    ++next;
  };
  for_entries(A, m, n, [&](Index j, Index c, Index p) {
    const auto [low, high] = std::minmax(rank[n + j], rank[c]);
    put(P.filled[high], low, data::place(A, j, p));
  });
  for_entries(H, nh, nh, [&](Index i, Index c, Index p) {
    if (rank[c] <= rank[i]) put(P.flag[rank[i]], rank[c], data::place(H, i, p));
  });
}

// ---------------------------------------------------------------------------- the whole plan

// The cost of the dense matrix in units of an entry of L: beyond it no plan is made.
inline double dense_cost(Index n, Index m) {
  const double rows = static_cast<double>(std::min(m, n)) / 2.0;
  return static_cast<double>(n * n) * (rows + static_cast<double>(n) / 6.0) /
         settings::LDL_ENTRY_COST;
}

// Upper bounds, known from the sizes: what the arrays of make_plan need.
struct PlanSize {
  Index adj;   // entries of an adjacency list with room for the ordering
  Index plan;  // integers of the plan
};

// nh, 0 or n: the rows of H. nnz_h and nnz_a: the entries stored.
inline PlanSize plan_size(Index nh, Index n, Index m, Index nnz_h, Index nnz_a) {
  // (total / 2)^2 / N < dense_cost for a plan; the same bounds the entries of L
  const Index N = n + m;
  const auto most = static_cast<Index>(std::sqrt(static_cast<double>(N) * dense_cost(n, m))) + 1;
  const Index total = std::min(2 * most, nnz_h + 2 * nnz_a);
  return {total + total / 4 + N, HEADER + NODE_ARRAYS * N + 1 + most + 2 * (total / 2 + nh)};
}

// Scratch of make_plan.
struct PlanArrays {
  std::int64_t *start, *size, *start_copy, *size_copy;  // (N,)
  std::int64_t* work;                                   // (8 N,)
  std::int32_t *adj, *adj_copy;                         // (PlanSize::adj,)
  std::int32_t *order, *rank, *parent, *flag, *column;  // (N,)
};

// Write the plan for the scaled H and A into plan and return its size: 0 if the dense matrix is
// cheaper. A has rows: without them nothing is predicted. room: the size of the buffer W, where L
// and the vectors have to fit.
template <class M, class A_>
Index make_plan(const M& H, const A_& A, Index n, Index room, const PlanArrays& s,
                std::int32_t* plan) {
  constexpr Index LARGEST = std::numeric_limits<std::int32_t>::max();  // of the integers in a plan
  const Index m = A.rows, nh = metric::rows(H), N = n + m;
  if (std::max(data::size(A), data::size(H)) > LARGEST) return 0;
  const double dense = dense_cost(n, m);
  const Index total = count(H, A, nh, n, m, s.size);
  const Index most =
      std::min(room - NODE_VECTORS * N, LARGEST - HEADER - NODE_ARRAYS * N - total - 2 * n - 1);
  const double half = static_cast<double>(total) / 2.0;
  if (half > static_cast<double>(most) || half * half / static_cast<double>(N) >= dense) return 0;
  fill(H, A, nh, n, m, s.start, s.size, s.adj);
  std::copy(s.start, s.start + N, s.start_copy);
  std::copy(s.size, s.size + N, s.size_copy);
  std::copy(s.adj, s.adj + total, s.adj_copy);
  minimum_degree(N, s.start_copy, s.size_copy, {s.adj_copy, total + total / 4 + N}, total, s.order,
                 s.work);
  const double cost = tree(s.start, s.size, s.adj, {s.order, N}, s.rank, s.parent, s.flag, s.column,
                           static_cast<double>(most));
  if (!(cost < dense)) return 0;
  Index entries = 0;
  for (Index t = 0; t < N; ++t) entries += s.column[t];
  const Index nnz = total / 2 + nh;  // room for a full diagonal of H
  plan[0] = static_cast<std::int32_t>(N);
  plan[1] = static_cast<std::int32_t>(entries);
  plan[2] = static_cast<std::int32_t>(nnz);
  plan[3] = static_cast<std::int32_t>(n);
  const Plan P = views(plan);
  std::int32_t next = 0;
  for (Index t = 0; t < N; ++t) {
    P.node[t] = s.order[t];
    P.parent[t] = s.parent[t];
    P.begin[t] = next;
    next += s.column[t];
  }
  place(H, A, nh, n, m, s.rank, P);
  return HEADER + NODE_ARRAYS * N + 1 + entries + 2 * nnz;
}

// ------------------------------------------------------------------------------- the numbers

// Put the path from i up the tree, as far as it is new for row t, on the stack.
inline Index reach(const Plan& P, std::int32_t i, std::int32_t t, Index top) {
  Index length = 0;
  for (std::int32_t u = i; P.flag[u] != t; u = P.parent[u]) {
    P.stack[length++] = u;
    P.flag[u] = t;
  }
  while (length > 0) P.stack[--top] = P.stack[--length];
  return top;
}

// LDL' of the nodes with on != 0; false at a pivot of the wrong sign. diag: without that of H.
template <class T>
bool factor(const Plan& P, Index n, const T* Av, const T* Hv, const T* diag, T* Lx, T* D, T* y) {
  for (std::int32_t t = 0; t < P.N; ++t) {
    P.filled[t] = 0;
    P.flag[t] = t;
    y[t] = T(0);
    if (P.on[t] == 0) continue;
    T pivot = diag[t];
    Index top = P.N;  // the pattern of row t of L, in stack[top:], from the leaves up
    for (Index p = P.first[t]; p < P.first[t + 1]; ++p) {
      const std::int32_t i = P.Ki[p];
      const T value = p < P.split[t] ? Av[P.at[p]] : Hv[P.at[p]];
      if (i == t) {
        pivot += value;
      } else if (P.on[i] != 0) {
        y[i] = value;
        top = reach(P, i, t, top);
      }
    }
    for (Index s = top; s < P.N; ++s) {
      const Index i = P.stack[s];
      const T v = y[i];
      if (v == T(0)) continue;  // a node that is left out, or an entry that this face does not fill
      y[i] = T(0);
      const Index a = P.begin[i];
      const Index z = a + P.filled[i];
      for (Index p = a; p < z; ++p) y[P.Li[p]] -= Lx[p] * v;
      const T e = v / D[i];
      pivot -= e * v;
      P.Li[z] = t;
      Lx[z] = e;
      ++P.filled[i];
    }
    if (!(P.node[t] < n ? pivot > T(0) : pivot < T(0))) return false;
    D[t] = pivot;
  }
  return true;
}

// e = (LDL')^-1 e
template <class T>
void solve(const Plan& P, const T* Lx, const T* D, T* e) {
  for (Index t = 0; t < P.N; ++t) {
    const T v = e[t];
    if (v == T(0)) continue;
    for (Index p = P.begin[t]; p < P.begin[t] + P.filled[t]; ++p) e[P.Li[p]] -= Lx[p] * v;
  }
  for (Index t = P.N - 1; t >= 0; --t) {
    if (P.on[t] == 0) continue;
    T s = e[t] / D[t];
    for (Index p = P.begin[t]; p < P.begin[t] + P.filled[t]; ++p) s -= Lx[p] * e[P.Li[p]];
    e[t] = s;
  }
}

// r = b - K x; returns the backward error, max |r_t| / (|b| + |K||x|)_t.
template <class T>
double residual(const Plan& P, const T* Av, const T* Hv, const T* diag, const T* b, const T* x,
                T* r, T* size) {
  for (Index t = 0; t < P.N; ++t) {
    if (P.on[t] == 0) continue;
    const T v = diag[t] * x[t];
    r[t] = b[t] - v;
    size[t] = std::abs(b[t]) + std::abs(v);
  }
  for (Index t = 0; t < P.N; ++t) {
    if (P.on[t] == 0) continue;
    for (Index p = P.first[t]; p < P.first[t + 1]; ++p) {
      const Index i = P.Ki[p];
      if (P.on[i] == 0) continue;
      const T v = p < P.split[t] ? Av[P.at[p]] : Hv[P.at[p]];
      r[t] -= v * x[i];
      size[t] += std::abs(v * x[i]);
      if (i == t) continue;
      r[i] -= v * x[t];
      size[i] += std::abs(v * x[t]);
    }
  }
  T error = T(0);
  for (Index t = 0; t < P.N; ++t) {
    if (P.on[t] != 0 && size[t] > T(0)) error = std::max(error, std::abs(r[t]) / size[t]);
  }
  return wide(error);
}

// Solve (H_F + rho I + sum sig_j a_j a_j') d = -g for the free variables and the active rows. d
// holds the flags of the free variables on entry, the step on return. False: the factor broke down.
template <class T>
bool step(const Plan& P, Index n, const T* Av, const T* Hv, Matrix<T> W, double rho, const T* sig,
          const T* active, const T* g, T* d) {
  const Index N = P.N;
  T* Lx = W.data;
  T* rest = Lx + P.entries;
  T *D = rest, *y = rest + N, *diag = rest + 2 * N, *b = rest + 3 * N;
  T *x = rest + 4 * N, *r = rest + 5 * N, *e = rest + 6 * N;
  for (Index t = 0; t < N; ++t) {
    const Index i = P.node[t];
    b[t] = x[t] = r[t] = T(0);
    if (i < n) {
      P.on[t] = d[i] != T(0) ? 1 : 0;
      diag[t] = static_cast<T>(rho);
      if (d[i] != T(0)) b[t] = r[t] = -g[i];
    } else {
      const bool on = active[i - n] != T(0);
      P.on[t] = on ? 1 : 0;
      diag[t] = on ? static_cast<T>(-1.0 / wide(sig[i - n])) : T(0);
    }
  }
  if (!factor(P, n, Av, Hv, diag, Lx, D, y)) return false;
  double last = settings::INF;
  double error = settings::INF;
  const double floor = settings::ROUNDING * kernels::machine_eps<T>();
  for (Index k = 0; k < settings::LDL_MAX_REFINE; ++k) {
    for (Index t = 0; t < N; ++t) e[t] = r[t];
    solve(P, Lx, D, e);
    for (Index t = 0; t < N; ++t) x[t] += e[t];
    error = residual(P, Av, Hv, diag, b, x, r, y);
    if (!(error < settings::INF)) return false;
    if (error <= floor || !(error <= last / settings::LDL_REFINE_GAIN)) break;
    last = error;
  }
  if (!(error <= last)) {  // the last correction made it worse: take it back
    for (Index t = 0; t < N; ++t) x[t] -= e[t];
  }
  for (Index t = 0; t < N; ++t) {
    if (P.node[t] < n) d[P.node[t]] = x[t];
  }
  return true;
}

template <class H_, class A_, class T>
bool newton(const H_& H, const A_& A, Matrix<T> W, std::int32_t* plan, double rho, const T* sig,
            const T* active, const T* g, T* d) {
  const Index n = plan[3];
  return step(views(plan), n, static_cast<const T*>(data::values(A)),
              static_cast<const T*>(data::values(metric::entries(H))), W, rho, sig, active, g, d);
}

}  // namespace nppro::ldl
