// Projected path search, many constraints per Newton direction: the port of nppro/core/path.py.
//
// The reference explains the method and its two states, lazy and explicit. Its functions take the
// arrays one by one, for the sake of numba; here they are the members of Search.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "data.hpp"
#include "kernels.hpp"
#include "metric.hpp"
#include "rules.hpp"
#include "settings.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::path {

using settings::INF;
using workspace::K;
using workspace::LOWER;
using workspace::NF;
using workspace::UPPER;

// State of a position: still moving, or the bound it froze at.
constexpr std::int32_t MOVING = 0;
constexpr std::int32_t AT_LOWER = -1;
constexpr std::int32_t AT_UPPER = 1;

// Rows the projection of a path may hold on a face with nF free variables.
constexpr Index row_cap(Index nF, Index capacity) {
  return std::min(std::max(nF / settings::PATH_ROW_SHARE, Index{1}), capacity);
}

// Rows a path may hold in this workspace.
template <class A_>
Index row_capacity(const Workspace<A_>& w) {
  return workspace::path_rows(w.n1 - 1, w.m);
}

// Whether the path may run on the current face: few rows, and every active one in the factor.
template <class A_>
bool applies(const Workspace<A_>& w, Index capacity) {
  if (w.cnt[K] > row_cap(w.cnt[NF], capacity)) return false;
  for (Index j = 0; j < w.m; ++j) {
    if (w.ws[w.n1 + j] != workspace::FREE && w.rpos[j] < 0) return false;
  }
  return true;
}

// The arrays of the path at the tails of the buffers of the workspace.
template <class T>
struct Views {
  Matrix<T> Z;   // (m, c): A Abar' on the inactive rows
  T* thr;        // (m,) noise threshold of the rate of an inactive row; < 0: active or projected
  T* col;        // (m,) a column of A
  T* pa;         // (n1,) a row of A by position, or a vector by variable
  T* pb;         // (n1,) a product with H
  Matrix<T> pv;  // (4, c): the correction, a column of Abar, two vectors of a downdate
  std::int32_t *st, *log;  // (n1,) the state of each position; the variables frozen, in order
  std::int32_t* prow;      // (c,) the rows of the projection
};

template <class A_>
Views<typename A_::Entry> views(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  const Index c = row_capacity(w);
  const Buffers<T>& b = w.buffers;
  workspace::Cursor<T> at(b.f.data + b.f.size - workspace::path_floats(n, w.m));
  workspace::Cursor<std::int32_t> index(b.i.data + b.i.size - workspace::path_ints(n, w.m));
  Views<T> out{};
  out.Z = at.take(w.m, c);
  out.thr = at.take(w.m);
  out.col = at.take(w.m);
  out.pa = at.take(w.n1);
  out.pb = at.take(w.n1);
  out.pv = at.take(4, c);
  out.st = index.take(w.n1);
  out.log = index.take(w.n1);
  out.prow = index.take(c);
  return out;
}

struct Result {
  bool progress;    // the objective fell by more than the tolerance
  Index activated;  // constraints
  double length;    // 1: an unblocked Newton step
};

// One path. All but the first line of its state follows from that line.
template <class H_, class A_>
struct Search {
  using T = typename A_::Entry;

  const H_& H;
  const Workspace<A_>& w;
  double rho, tol_primal, tau;
  Index capacity;  // rows the projection may hold

  Views<T> v = views(w);
  T* gs = w.w;         // lazy: the parameter at which each position stops; explicit: the gradient
  Matrix<T> G = w.sb;  // the dyadic factor of the Gram matrix Abar Abar'
  Matrix<T> N = w.zb;  // H Abar'
  double eps = rules::eps_of(w);
  Index nh = metric::rows(H);
  Index nF = w.cnt[NF];
  double slope = 0.0, curv = 0.0, decrease = 0.0;
  double a_cur = 0.0;   // the path parameter reached in the lazy state
  double length = 0.0;  // of the path
  Index moving = 0, frozen = 0, events = 0;
  Index kk = 0;  // rows of the projection
  Index nz = 0;  // of them, those with their columns of N and Z

  Result run(double tol_dual) {
    const double obj = rules::objective(w);
    for (Index i = 0; i < w.n1; ++i) w.dv[i] = T(0);
    double dd0 = 0.0;
    for (Index r = 0; r < nF; ++r) {
      const Index i = w.perm[r];
      const T di = w.d[r];
      v.st[r] = MOVING;
      if (nh == 0) w.hd[r] = T(0);  // an LP: H d = 0, the objective is linear on every segment
      slope += wide(w.g[i] * di);
      curv += wide(di * w.hd[r]);
      dd0 += wide(di * di);
      gs[r] = static_cast<T>(di != T(0) ? rules::breakpoint_of(w.x[i], w.lb[i], w.ub[i], di, 0.0)
                                        : INF);
    }
    const double own = settings::ROUNDING * eps;
    for (Index j = 0; j < w.m; ++j) {
      w.dy[j] = T(0);
      v.thr[j] = T(-1);
      if (w.ws[w.n1 + j] != workspace::FREE) continue;
      const auto row = data::row_dot_gather_abs(w.A, j, w.perm, w.d, nF);
      w.dy[j] = static_cast<T>(row.s);
      v.thr[j] = static_cast<T>(own * row.size);
    }
    moving = nF;
    const Index event = follow_lazy();
    const bool lazy = event < 0;
    if (!lazy) follow_explicit(event, dd0);
    const Index activated = finish(lazy);
    return {rules::made_progress(decrease, obj, tol_dual), activated, length};
  }

  // ------------------------------------------------------------------------- explicit state

  // From the lazy to the explicit state at the path parameter a_cur: the displacement dv, and on
  // the moving positions H d and the gradient gs.
  void materialize() {
    for (Index r = 0; r < nF; ++r) w.dv[w.perm[r]] = displacement(r);
    if (frozen == 0) {
      for (Index r = 0; r < nF; ++r) {
        gs[r] = static_cast<T>(wide(w.g[w.perm[r]]) + a_cur * wide(w.hd[r]));
      }
      return;
    }
    for (Index i = 0; i < w.n1; ++i) {
      v.pa[i] = T(0);
      v.pb[i] = T(0);
    }
    for (Index r = 0; r < nF; ++r) {
      if (v.st[r] == MOVING) {
        v.pa[w.perm[r]] = w.d[r];
      } else {
        w.d[r] = T(0);
      }
    }
    metric::mul_add(H, v.pa, v.pb);  // H d over the moving variables
    for (Index r = 0; r < nF; ++r) {
      if (v.st[r] == MOVING) {
        w.hd[r] = static_cast<T>(wide(v.pb[w.perm[r]]) + rho * wide(w.d[r]));
      }
    }
    for (Index i = 0; i < w.n1; ++i) v.pb[i] = T(0);
    metric::mul_add(H, w.dv, v.pb);  // H dx
    for (Index r = 0; r < nF; ++r) {
      if (v.st[r] != MOVING) continue;
      const Index i = w.perm[r];
      gs[r] = static_cast<T>(wide(w.g[i] + v.pb[i]) + rho * wide(w.dv[i]));
    }
  }

  // The displacement of position r in the lazy state; hd holds the parameter of a frozen one.
  T displacement(Index r) const {
    const double a = v.st[r] == MOVING ? a_cur : wide(w.hd[r]);
    return static_cast<T>(a * wide(w.d[r]));
  }

  // Row j of A on the moving positions into pa.
  void gather_moving(Index j) {
    data::row_gather(w.A, j, w.perm, nF, v.pa);
    for (Index r = 0; r < nF; ++r) {
      if (v.st[r] != MOVING) v.pa[r] = T(0);
    }
  }

  // Make row j column q of the Gram factor; false, and no change, if it is dependent.
  bool border(Index j, Index q) {
    T* z = v.pv[1];
    gather_moving(j);
    double gamma = 0.0;
    for (Index r = 0; r < nF; ++r) gamma += wide(v.pa[r] * v.pa[r]);
    if (gamma == 0.0) return false;
    for (Index a = 0; a < q; ++a) {
      z[a] = static_cast<T>(data::row_dot_gather(w.A, v.prow[a], w.perm, v.pa, nF));
    }
    kernels::trsv_unit_t(read_only(G), q, z);
    double delta = gamma;
    for (Index a = 0; a < q; ++a) delta -= wide(z[a] * z[a] / G[a][a]);
    if (!(delta > kernels::dependent_tol2(read_only(G), q, tau, eps) * gamma)) return false;
    for (Index a = 0; a < q; ++a) G[a][q] = z[a] / G[a][a];
    G[q][q] = static_cast<T>(delta);
    v.prow[q] = static_cast<std::int32_t>(j);
    return true;
  }

  // Column q of N = H Abar' on the moving positions and of Z = A Abar' on the inactive rows.
  void columns(Index q) {
    gather_moving(v.prow[q]);
    metric::prepare_gather(H, w.perm, v.pa, nF);
    for (Index r = 0; r < nF; ++r) {
      if (v.st[r] != MOVING) continue;
      const Index i = w.perm[r];
      double s = rho * wide(v.pa[r]);
      if (i < nh) s = metric::row_gather_dot(H, i, w.perm, v.pa, nF, s);
      N[r][q] = static_cast<T>(s);
    }
    for (Index j = 0; j < w.m; ++j) {
      if (v.thr[j] < T(0)) continue;
      v.Z[j][q] = static_cast<T>(data::row_dot_gather(w.A, j, w.perm, v.pa, nF));
    }
  }

  // Position r, marked frozen, leaves the moving ones; false if the rows become dependent.
  bool freeze(Index r) {
    const Index i = w.perm[r];
    const T di = w.d[r];
    T* abar = v.pv[1];
    data::column(w.A, i, v.col);
    if (kk > 0) {
      for (Index q = 0; q < kk; ++q) abar[q] = v.col[v.prow[q]];
      const double tau2 = kernels::dependent_tol2(read_only(G), kk, tau, eps);
      if (kernels::dyadic_remove_row(G, kk, abar, kk, 1.0, v.pv[2], v.pv[3], tau2) == 0.0) {
        return false;
      }
    }
    for (Index t = 0; t < nF; ++t) {
      if (v.st[t] != MOVING) continue;
      const double hti = i < nh ? wide(metric::entry(H, i, w.perm[t])) : 0.0;
      w.hd[t] = static_cast<T>(wide(w.hd[t]) - wide(di) * hti);
      T* row = N[t];
      for (Index q = 0; q < nz; ++q) {
        row[q] = static_cast<T>(wide(row[q]) - hti * wide(abar[q]));
      }
    }
    for (Index j = 0; j < w.m; ++j) {
      const T aji = v.col[j];
      if (v.thr[j] < T(0) || aji == T(0)) continue;
      w.dy[j] -= di * aji;
      T* row = v.Z[j];
      for (Index q = 0; q < nz; ++q) row[q] -= aji * abar[q];
    }
    w.d[r] = T(0);
    return true;
  }

  // Restore Abar d = 0 from the exact residual.
  void project() {
    T* dmu = v.pv[0];
    for (Index q = 0; q < kk; ++q) {
      dmu[q] = static_cast<T>(-data::row_dot_gather(w.A, v.prow[q], w.perm, w.d, nF));
    }
    kernels::ldl_solve(read_only(G), kk, dmu);
    for (Index q = 0; q < kk; ++q) {
      data::row_gather(w.A, v.prow[q], w.perm, nF, v.pa);
      const T mq = dmu[q];
      for (Index r = 0; r < nF; ++r) {
        if (v.st[r] == MOVING) w.d[r] += v.pa[r] * mq;
      }
    }
  }

  // H d and the rates of the rows follow the correction.
  void follow() {
    const T* dmu = v.pv[0];
    const auto add_product = [&](T& value, const T* row) {
      double s = 0.0;
      for (Index q = 0; q < kk; ++q) s += wide(row[q] * dmu[q]);
      value = static_cast<T>(wide(value) + s);
    };
    for (Index r = 0; r < nF; ++r) {
      if (v.st[r] == MOVING) add_product(w.hd[r], N[r]);
    }
    for (Index j = 0; j < w.m; ++j) {
      if (!(v.thr[j] < T(0))) add_product(w.dy[j], v.Z[j]);
    }
  }

  // Move along the current segment by t.
  void advance(double t) {
    if (t == 0.0) return;
    for (Index r = 0; r < nF; ++r) {
      if (v.st[r] != MOVING) continue;
      T& dx = w.dv[w.perm[r]];
      dx = static_cast<T>(wide(dx) + t * wide(w.d[r]));
      gs[r] = static_cast<T>(wide(gs[r]) + t * wide(w.hd[r]));
    }
  }

  // -------------------------------------------------------------------------------- the rows

  // Whether inactive row j moves, beyond the rounding of its rate.
  bool row_moves(Index j) const { return !(v.thr[j] < T(0)) && std::abs(w.dy[j]) > v.thr[j]; }

  // An event of the path: a position, n1 + a row, or -1, at the step t from the current point.
  struct Event {
    double t;
    Index at;
  };

  // The nearest bound of a moving inactive row, if it comes before e.
  Event row_breakpoint(Event e) const {
    for (Index j = 0; j < w.m; ++j) {
      if (!row_moves(j)) continue;
      const double a = rules::breakpoint_of(w.y[j], w.lbA[j], w.ubA[j], w.dy[j], 0.0);
      if (a < e.t) e = {a, w.n1 + j};
    }
    return e;
  }

  void advance_rows(double t) {
    if (t == 0.0) return;
    for (Index j = 0; j < w.m; ++j) {
      if (row_moves(j)) w.y[j] = static_cast<T>(wide(w.y[j]) + t * wide(w.dy[j]));
    }
  }

  // The first inactive row from start on that moves toward a bound within the tolerance, or -1.
  Index next_tied(Index start) const {
    for (Index j = start; j < w.m; ++j) {
      if (row_moves(j) && wset::toward(w.y[j], w.lbA[j], w.ubA[j], w.dy[j], tol_primal) != 0) {
        return j;
      }
    }
    return -1;
  }

  // Row j reached the bound it moves toward.
  void activate_row(Index j) {
    const bool up = w.dy[j] > T(0);
    w.y[j] = up ? w.ubA[j] : w.lbA[j];
    wset::set_code(w, w.n1 + j, up ? UPPER : LOWER);
    v.thr[j] = T(-1);
    w.dy[j] = T(0);
  }

  // The nearest bound of a moving variable from x + dx.
  Event var_breakpoint() const {
    Event e{INF, -1};
    for (Index r = 0; r < nF; ++r) {
      const T di = w.d[r];
      if (di == T(0)) continue;
      const Index i = w.perm[r];
      const T xi = w.x[i] + w.dv[i];
      const double a = rules::breakpoint_of(xi, w.lb[i], w.ub[i], di, 0.0);
      if (a < e.t) e = {a, r};
    }
    return e;
  }

  // Step to the minimizer of the segment (first: the Newton step, 1) or to the event e; the
  // objective follows. The event is -1 if the minimizer comes first.
  Event segment(Event e, bool first) {
    double a_star = INF;
    if (first) {
      a_star = 1.0;
    } else if (curv > 0.0) {
      a_star = -slope / curv;
    }
    if (e.at < 0 || a_star <= e.t) e = {a_star < INF ? a_star : 0.0, -1};
    decrease -= e.t * slope + 0.5 * e.t * e.t * curv;
    return e;
  }

  // ------------------------------------------------------------------------------ the search

  // Follow the path while its projection holds no row. Returns the event that needs it, or -1 if
  // the path ended.
  Index follow_lazy() {
    bool first = nh > 0;  // the Newton step; a segment of an LP has no minimizer
    while (true) {
      Event e{INF, -1};
      for (Index r = 0; r < nF; ++r) {
        if (wide(gs[r]) < e.t) e = {wide(gs[r]), r};
      }
      if (e.at >= 0) e.t -= a_cur;
      e = segment(row_breakpoint(e), first);
      a_cur += e.t;
      length = a_cur;
      advance_rows(e.t);
      if (e.at < 0) return -1;
      first = false;
      ++events;
      if (w.cnt[K] > 0 || e.at >= w.n1) return e.at;
      const Index r = e.at;
      const Index i = w.perm[r];
      const T di = w.d[r];
      v.st[r] = di > T(0) ? AT_UPPER : AT_LOWER;
      --moving;
      slope += e.t * curv;  // the slope at the breakpoint, then without d_i
      double su = 0.0;      // sum of d_k H[k, i] and of d_k (a_cur - a_k) H[k, i], k frozen
      double sg = 0.0;
      for (Index t = 0; t < (nh > 0 ? frozen : 0); ++t) {
        const Index k = v.log[t];
        const Index rk = w.pos[k];
        const auto hik = metric::entry(H, i, k);
        const double h = wide(hik * decltype(hik)(w.d[rk]));
        su += h;
        sg += h * (a_cur - wide(w.hd[rk]));
      }
      const double dw = wide(di);
      const double u0 = wide(w.hd[r]);
      slope -= dw * (wide(w.g[i]) + a_cur * u0 - sg);
      if (nh > 0) curv += dw * (dw * (wide(metric::entry(H, i, i)) + rho) - 2.0 * (u0 - su));
      w.hd[r] = static_cast<T>(a_cur);  // its parameter, for the displacement
      v.log[frozen++] = static_cast<std::int32_t>(i);
      gs[r] = static_cast<T>(INF);
      if (w.m > 0) {  // the rates of the rows lose d_i
        data::column(w.A, i, v.col);
        for (Index j = 0; j < w.m; ++j) {
          if (!(v.thr[j] < T(0))) w.dy[j] -= di * v.col[j];
        }
      }
      if (slope >= 0.0 || moving == 0) return -1;
    }
  }

  // The variable or the rows of the event leave the motion. False: the path ends at it.
  bool take(Index event, bool ok) {
    if (event < w.n1) {
      v.st[event] = w.d[event] > T(0) ? AT_UPPER : AT_LOWER;
      --moving;
      return ok && freeze(event);
    }
    // the row and every row tied with it: all active; each joins the projection while it can
    const Index cap = row_cap(nF, capacity);
    for (Index j = event - w.n1; j >= 0; j = next_tied(0)) {
      activate_row(j);
      ok = ok && kk < cap && border(j, kk);
      if (ok) ++kk;
    }
    return ok;
  }

  // Follow the path with the projection, from the pending event on.
  void follow_explicit(Index event, double dd0) {
    const Index k0 = w.cnt[K];
    const double least = kernels::half_digits(eps);  // of |d0|, the shortest direction to follow
    materialize();
    for (Index q = 0; q < k0; ++q) v.prow[q] = w.rows[q];
    while (kk < k0 && border(v.prow[kk], kk)) ++kk;  // the rows of the face, before this event
    while (true) {
      if (!take(event, kk >= k0)) return;
      if (moving <= kk) return;  // Abar is square: d is 0, and project would leave its rounding
      if (kk > 0) project();
      slope = 0.0;
      double dd = 0.0;
      for (Index r = 0; r < nF; ++r) {
        const T di = w.d[r];
        if (di == T(0)) continue;  // (a frozen position, whose gs may still hold a breakpoint)
        slope += wide(gs[r] * di);
        dd += wide(di * di);
      }
      if (slope >= 0.0 || dd <= least * least * dd0) return;
      if (kk > 0) {
        for (; nz < kk; ++nz) columns(nz);
        follow();
      }
      curv = 0.0;
      for (Index r = 0; r < nF; ++r) curv += wide(w.d[r] * w.hd[r]);
      const Event e = segment(row_breakpoint(var_breakpoint()), false);
      length += e.t;
      advance_rows(e.t);
      advance(e.t);
      if (e.at < 0) return;
      event = e.at;
      ++events;
    }
  }

  // Ties at the end, the snap of the frozen variables, then x and g. Returns the number activated.
  Index finish(bool lazy) {
    if (lazy) {
      for (Index r = 0; r < nF; ++r) w.dv[w.perm[r]] = displacement(r);
    }
    Index activated = events;
    for (Index r = 0; r < nF; ++r) {
      const T di = w.d[r];
      if (v.st[r] != MOVING || di == T(0)) continue;
      const Index i = w.perm[r];
      const T xi = w.x[i] + w.dv[i];
      const std::int8_t code = wset::toward(xi, w.lb[i], w.ub[i], di, tol_primal);
      if (code == workspace::FREE) continue;
      v.st[r] = code == UPPER ? AT_UPPER : AT_LOWER;
      ++activated;
    }
    for (Index j = next_tied(0); j >= 0; j = next_tied(j + 1)) {
      activate_row(j);
      ++activated;
    }
    for (Index r = 0; r < nF; ++r) {
      const Index i = w.perm[r];
      if (v.st[r] == MOVING) {
        w.x[i] += w.dv[i];
        continue;
      }
      const T bound = v.st[r] == AT_UPPER ? w.ub[i] : w.lb[i];  // frozen: to the bound exactly
      w.dv[i] = bound - w.x[i];
      w.x[i] = bound;
      wset::set_code(w, i, v.st[r] == AT_UPPER ? UPPER : LOWER);
    }
    metric::mul_add(H, w.dv, w.g);
    for (Index i = 0; i < nh; ++i) {
      w.g[i] = static_cast<T>(wide(w.g[i]) + rho * wide(w.dv[i]));
    }
    return activated;
  }
};

// Move x along the projected path of the Newton direction w.d and activate what it meets.
template <class H_, class A_>
Result search(const H_& H, const Workspace<A_>& w, double rho, double tol_primal, double tol_dual,
              double tau, Index capacity) {
  Search<H_, A_> path{H, w, rho, tol_primal, tau, capacity};
  return path.run(tol_dual);
}

}  // namespace nppro::path
