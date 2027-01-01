// The exact search along the projected path of a direction, for rows of both kinds.
//
// Along P(x + a d), P the projection on the box, the objective is piecewise quadratic. A variable
// that meets its bound stops. What a row does is told by Rows: a held row (path.hpp) ends the walk,
// because the direction has to change; a spring (predict.hpp) is passed and changes the curvature.
// While only variables stop, neither x nor the gradient has to follow: the slope and the curvature
// lose the terms of the variable, in O(stopped variables + rows). Both kinds of rows are in line.py
// in the reference; here each is with its phase.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "metric.hpp"
#include "rules.hpp"
#include "settings.hpp"
#include "workspace.hpp"

namespace nppro::line {

using settings::INF;

// State of a position: still moving, or the bound it stopped at.
constexpr std::int32_t MOVING = 0;
constexpr std::int32_t AT_LOWER = -1;
constexpr std::int32_t AT_UPPER = 1;

// An event of the path: a position, n1 + a row, or -1, at the step t from the current point.
struct Event {
  double t;
  Index at;
};

// Events in the order of their parameter at[k], the smaller k first of two at the same: a heap of
// those up to the parameter `end`. Only the first one can change.
template <class T>
struct Queue {
  const T* at;
  std::int32_t* heap;
  double end = -INF;
  Index size = 0;

  bool before(Index k, Index other) const {
    return at[k] < at[other] || (at[k] == at[other] && k < other);
  }
  void sink(Index p) {
    const std::int32_t k = heap[p];
    for (Index c = 2 * p + 1; c < size; c = 2 * p + 1) {
      if (c + 1 < size && before(heap[c + 1], heap[c])) ++c;
      if (!before(heap[c], k)) break;
      heap[p] = heap[c];
      p = c;
    }
    heap[p] = k;
  }
  bool counts(Index k) const { return wide(at[k]) <= end && wide(at[k]) < INF; }
  void fill(Index count, double until) {
    end = until;
    size = 0;
    for (Index k = 0; k < count; ++k) {
      if (counts(k)) heap[size++] = static_cast<std::int32_t>(k);
    }
    for (Index p = size / 2 - 1; p >= 0; --p) sink(p);
  }
  Index first() const { return size > 0 ? heap[0] : -1; }
  void renew() {  // the parameter of the first event changed
    if (!counts(heap[0])) heap[0] = heap[--size];
    if (size > 0) sink(0);
  }
};

template <class H_, class A_>
struct Line {
  using T = typename A_::Entry;

  const H_& H;
  const Workspace<A_>& w;
  double rho;
  const T* g;               // (n1,) the gradient at x, without that of springs
  const std::int32_t* var;  // the variable of each position
  Index nF;                 // positions
  T *d, *hd;                // by position; hd becomes the parameter at which the position stopped
  T* stop;                  // the parameter at which each position meets its bound
  std::int32_t *st, *log;   // the state of each position; the positions stopped, in order

  double slope = 0.0, curv = 0.0, decrease = 0.0;
  double a_cur = 0.0;  // the path parameter reached
  Index moving = 0, stopped = 0, events = 0;
  bool endless = false;  // the last segment has neither a minimizer nor an end

  // Position r starts to move; its terms of the slope and the curvature.
  void start(Index r) {
    const Index i = var[r];
    const T di = d[r];
    st[r] = MOVING;
    slope += wide(g[i] * di);
    curv += wide(di * hd[r]);
    stop[r] =
        static_cast<T>(di != T(0) ? rules::breakpoint_of(w.x[i], w.lb[i], w.ub[i], di, 0.0) : INF);
  }

  // Step to the minimizer of the segment (newton: at 1) or to the event e; the objective follows.
  // The event is -1 if the minimizer comes first.
  Event segment(Event e, bool newton) {
    double a_star = INF;
    if (newton) {
      a_star = 1.0;
    } else if (curv > 0.0) {
      a_star = -slope / curv;
    }
    endless = a_star == INF && (e.at < 0 || e.t == INF);
    if (e.at < 0 || a_star <= e.t) e = {a_star < INF ? a_star : 0.0, -1};
    decrease -= e.t * slope + 0.5 * e.t * e.t * curv;
    return e;
  }

  // Position r stops: the slope and the curvature at a_cur lose the terms of its variable.
  void stop_at(Index r) {
    const Index i = var[r];
    const Index nh = metric::rows(H);
    const T di = d[r];
    st[r] = di > T(0) ? AT_UPPER : AT_LOWER;
    --moving;
    double su = 0.0;  // sum of d_k H[k, i] and of d_k (a_cur - a_k) H[k, i], k stopped
    double sg = 0.0;
    for (Index t = 0; t < (nh > 0 ? stopped : 0); ++t) {
      const Index rk = log[t];
      const auto hik = metric::entry(H, i, var[rk]);
      const double h = wide(hik * decltype(hik)(d[rk]));
      su += h;
      sg += h * (a_cur - wide(hd[rk]));
    }
    const double dw = wide(di);
    const double u0 = wide(hd[r]);
    slope -= dw * (wide(g[i]) + a_cur * u0 - sg);
    const double hii = nh > 0 ? wide(metric::entry(H, i, i)) : 0.0;
    curv += dw * (dw * (hii + rho) - 2.0 * (u0 - su));
    hd[r] = static_cast<T>(a_cur);
    log[stopped++] = static_cast<std::int32_t>(r);
    stop[r] = static_cast<T>(INF);
  }

  // Follow the path. Returns the event at which the rows end the walk, or -1 at its minimizer.
  template <class Rows>
  Index follow(Rows& rows, bool newton) {
    while (true) {
      Event e{INF, -1};
      for (Index r = 0; r < nF; ++r) {
        if (wide(stop[r]) < e.t) e = {wide(stop[r]), r};
      }
      if (e.at >= 0) e.t -= a_cur;
      e = segment(rows.nearest(e), newton);
      a_cur += e.t;
      rows.advance(e.t);
      if (e.at < 0) return -1;
      newton = false;
      ++events;
      if (rows.ends_at(e.at)) return e.at;
      slope += e.t * curv;  // at the breakpoint
      if (e.at >= w.n1) {
        rows.cross(e.at - w.n1);
        continue;
      }
      stop_at(e.at);
      rows.lose(var[e.at], d[e.at]);
      if (slope >= 0.0 || moving == 0) return -1;
    }
  }

  // The displacement of position r.
  T displacement(Index r) const {
    const double a = st[r] == MOVING ? a_cur : wide(hd[r]);
    return static_cast<T>(a * wide(d[r]));
  }
};

}  // namespace nppro::line
