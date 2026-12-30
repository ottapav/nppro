// The data map and the postsolve of a presolved problem: the port of nppro/core/presolve_map.py,
// which explains them.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "measure.hpp"
#include "pairs.hpp"
#include "scaling.hpp"
#include "settings.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::presolve_map {

using settings::INF;

// What presolve did to a row of A.
enum Kind : std::int8_t { EMPTY = 0, KEPT = 1, SINGLE = 2 };

enum Outcome : int {
  OK = 0,
  INVERTED = 1,    // lb > ub or lbA > ubA: no certificate, the data are inconsistent
  BAD_EMPTY = 2,   // an empty row whose bounds exclude zero (index: the row)
  BAD_COLUMN = 3,  // rows with one entry and the box leave nothing for x_k (index: the column)
  BAD_GROUP = 4    // parallel rows with disjoint bounds (index: the reduced row)
};

template <class T>
struct PresolveMap {
  const std::int8_t* kind;     // (m,)
  const std::int32_t* target;  // (m,) reduced row (KEPT) or column (SINGLE)
  const T* scale;              // (m,) KEPT: A_j = scale R_r; SINGLE: the coefficient
};

// The original row that supplies each reduced bound; -1: the box.
struct MapState {
  std::int32_t *lo_x, *hi_x;  // (n,)
  std::int32_t *lo_r, *hi_r;  // (reduced rows,)
};

template <class T>
struct Bounds {
  Vector<T> lb, ub, lbA, ubA;
};

struct Mapped {
  Outcome outcome;
  Index index;
};

// Bounds that cross by no more than tol max(1, |bound|) become equal, at the middle. False: by
// more.
template <class T>
bool close(T& lo, T& hi, double tol) {
  if (!(lo > hi)) return true;
  const double size = std::max({1.0, wide(std::abs(lo)), wide(std::abs(hi))});
  if (wide(lo - hi) > tol * size) return false;
  lo = hi = static_cast<T>(0.5 * wide(lo + hi));
  return true;
}

// The bounds of the original problem -> those of the reduced one.
template <class T>
Mapped apply(const PresolveMap<T>& pm, const MapState& ms, const Bounds<const T>& in,
             const Bounds<T>& out, double tol) {
  const Index n = in.lb.size, m = in.lbA.size, mr = out.lbA.size;
  for (Index k = 0; k < n; ++k) {
    if (in.lb[k] > in.ub[k]) return {INVERTED, k};
    out.lb[k] = in.lb[k];
    out.ub[k] = in.ub[k];
    ms.lo_x[k] = -1;
    ms.hi_x[k] = -1;
  }
  for (Index r = 0; r < mr; ++r) {
    out.lbA[r] = static_cast<T>(-INF);
    out.ubA[r] = static_cast<T>(INF);
    ms.lo_r[r] = -1;
    ms.hi_r[r] = -1;
  }
  for (Index j = 0; j < m; ++j) {
    const T lbA = in.lbA[j], ubA = in.ubA[j];
    if (lbA > ubA) return {INVERTED, j};
    if (pm.kind[j] == EMPTY) {
      if (wide(lbA) > tol * std::max(1.0, wide(std::abs(lbA))) ||
          wide(ubA) < -tol * std::max(1.0, wide(std::abs(ubA)))) {
        return {BAD_EMPTY, j};
      }
      continue;
    }
    const T s = pm.scale[j];
    const T lo = (s > T(0) ? lbA : ubA) / s;
    const T hi = (s > T(0) ? ubA : lbA) / s;
    const Index t = pm.target[j];
    const auto tighten = [&](T& low, T& high, std::int32_t& low_from, std::int32_t& high_from) {
      if (lo > low) {
        low = lo;
        low_from = static_cast<std::int32_t>(j);
      }
      if (hi < high) {
        high = hi;
        high_from = static_cast<std::int32_t>(j);
      }
    };
    if (pm.kind[j] == SINGLE) {
      tighten(out.lb[t], out.ub[t], ms.lo_x[t], ms.hi_x[t]);
    } else {
      tighten(out.lbA[t], out.ubA[t], ms.lo_r[t], ms.hi_r[t]);
    }
  }
  for (Index k = 0; k < n; ++k) {
    if (!close(out.lb[k], out.ub[k], tol)) return {BAD_COLUMN, k};
  }
  for (Index r = 0; r < mr; ++r) {
    if (!close(out.lbA[r], out.ubA[r], tol)) return {BAD_GROUP, r};
  }
  return {OK, 0};
}

// The Farkas vector (n + m) of an infeasible map. False, and zero, if it needs none.
template <class T>
bool farkas(const PresolveMap<T>& pm, const MapState& ms, const T* lbA, Outcome outcome,
            Index index, Index n, Vector<T> cert) {
  for (Index i = 0; i < cert.size; ++i) cert[i] = T(0);
  const auto add = [&](Index i, double v) { cert[i] = static_cast<T>(wide(cert[i]) + v); };
  if (outcome == BAD_EMPTY) {
    cert[n + index] = lbA[index] > T(0) ? T(-1) : T(1);
    return true;
  }
  if (outcome == BAD_COLUMN) {
    const Index lo = ms.lo_x[index], hi = ms.hi_x[index];
    if (lo < 0) {
      add(index, -1.0);
    } else {
      add(n + lo, -1.0 / wide(pm.scale[lo]));
    }
    if (hi < 0) {
      add(index, 1.0);
    } else {
      add(n + hi, 1.0 / wide(pm.scale[hi]));
    }
    return true;
  }
  if (outcome == BAD_GROUP) {
    const Index lo = ms.lo_r[index], hi = ms.hi_r[index];
    add(n + lo, -1.0 / wide(pm.scale[lo]));
    add(n + hi, 1.0 / wide(pm.scale[hi]));
    return true;
  }
  return false;
}

// Multipliers, or a certificate of their kind: a value on a reduced bound goes to the row that
// supplies the bound.
template <class T>
void postsolve_dual(const PresolveMap<T>& pm, const MapState& ms, const T* vx, const T* vy,
                    Vector<T> out_x, Vector<T> out_y) {
  const Index n = out_x.size, m = out_y.size;
  for (Index j = 0; j < m; ++j) out_y[j] = T(0);
  for (Index k = 0; k < n; ++k) {
    const T v = vx[k];
    out_x[k] = v;
    if (v == T(0)) continue;
    const Index s = v > T(0) ? ms.hi_x[k] : ms.lo_x[k];
    if (s >= 0) {
      out_x[k] = T(0);
      out_y[s] += v / pm.scale[s];
    }
  }
  for (Index j = 0; j < m; ++j) {
    if (pm.kind[j] != KEPT) continue;
    const Index r = pm.target[j];
    const T v = vy[r];
    if ((v > T(0) && ms.hi_r[r] == j) || (v < T(0) && ms.lo_r[r] == j)) {
      out_y[j] = v / pm.scale[j];
    }
  }
}

// What w.x violates the bounds of the original problem by. A row may be a large multiple of the one
// that stands for it: what is small there need not be small here.
template <class A_, class T>
measure::Violation postsolve_primal(const PresolveMap<T>& pm, const Workspace<A_>& w,
                                    const Scaling<T>& scale, const Bounds<const T>& in) {
  measure::Violation out;
  const auto x = [&](Index k) { return wide(w.x[k]) * wide(scale.D[k]); };
  const Index n = in.lb.size;
  for (Index k = 0; k < n; ++k) {
    out.add(wide(in.lb[k]) - x(k), wide(in.lb[k]));
    out.add(x(k) - wide(in.ub[k]), wide(in.ub[k]));
  }
  for (Index j = 0; j < in.lbA.size; ++j) {
    const Index t = pm.target[j];
    double y = 0.0, e = 0.0;
    if (pm.kind[j] == SINGLE) {
      y = wide(pm.scale[j]) * x(t);
    } else if (pm.kind[j] == KEPT) {
      const auto sum = pairs::row_dot(w.A, t, static_cast<const T*>(w.x), n, w.sb[0], w.sb[1]);
      const double unit = wide(pm.scale[j]) / wide(scale.E[t]);
      y = unit * wide(sum.hi);
      e = unit * wide(sum.lo);
    }
    out.add((wide(in.lbA[j]) - y) - e, wide(in.lbA[j]));
    out.add((y - wide(in.ubA[j])) + e, wide(in.ubA[j]));
  }
  return out;
}

// A ray (d, A_red d) -> (d, A d)
template <class T>
void postsolve_ray(const PresolveMap<T>& pm, const T* d, const T* vy, Vector<T> out_x,
                   Vector<T> out_y) {
  for (Index k = 0; k < out_x.size; ++k) out_x[k] = d[k];
  for (Index j = 0; j < out_y.size; ++j) {
    const Index t = pm.target[j];
    if (pm.kind[j] == KEPT) {
      out_y[j] = pm.scale[j] * vy[t];
    } else if (pm.kind[j] == SINGLE) {
      out_y[j] = pm.scale[j] * d[t];
    } else {
      out_y[j] = T(0);
    }
  }
}

// The working set of the original problem, by constraint. in: its bounds. n1 = n + 1.
template <class T>
void postsolve_ws(const PresolveMap<T>& pm, const MapState& ms, const Bounds<const T>& in,
                  const std::int8_t* ws_red, const std::int8_t* dep_red, Index n1,
                  std::int8_t* out) {
  using namespace wset;  // the codes
  const Index n = in.lb.size, m = in.lbA.size;
  for (Index k = 0; k < n; ++k) {  // the box of a variable whose bound came from a row is free
    const std::int8_t c = ws_red[k];
    const bool of_box = c == LOWER   ? ms.lo_x[k] < 0
                        : c == UPPER ? ms.hi_x[k] < 0
                                     : c == FIXED && in.lb[k] == in.ub[k];
    out[k] = of_box ? c : FREE;
  }
  for (Index j = 0; j < m; ++j) {
    out[n + j] = FREE;
    const std::int8_t kind = pm.kind[j];
    if (kind == EMPTY) continue;
    const bool flip = pm.scale[j] < T(0);
    const std::int8_t lower = flip ? UPPER : LOWER, upper = flip ? LOWER : UPPER;
    const Index t = pm.target[j];
    const bool single = kind == SINGLE;
    const std::int8_t c = ws_red[single ? t : n1 + t];
    const bool gives_lo = (single ? ms.lo_x[t] : ms.lo_r[t]) == j;
    const bool gives_hi = (single ? ms.hi_x[t] : ms.hi_r[t]) == j;
    if (!gives_lo && !gives_hi) continue;
    if (kind == KEPT && public_code(c, dep_red[t]) == DEPENDENT) {
      out[n + j] = DEPENDENT;
    } else if (c == LOWER && gives_lo) {
      out[n + j] = lower;
    } else if (c == UPPER && gives_hi) {
      out[n + j] = upper;
    } else if (c == FIXED) {
      out[n + j] = in.lbA[j] == in.ubA[j] ? FIXED : gives_lo ? lower : upper;
    }
  }
}

}  // namespace nppro::presolve_map
