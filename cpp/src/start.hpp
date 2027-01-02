// Feasible start (clip, classify, forcing rows) and the setup of Phase I: the port of
// nppro/core/start.py.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "certificate.hpp"
#include "data.hpp"
#include "rules.hpp"
#include "settings.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::start {

using settings::INF;
using workspace::FIXED;
using workspace::FREE;
using workspace::LOWER;
using workspace::UPPER;
using wset::margin;

// The slot of kappa: 0, fixed.
template <class A_>
void pin_kappa(const Workspace<A_>& w) {
  const Index n = w.n1 - 1;
  w.x[n] = w.lb[n] = w.ub[n] = 0;
  wset::set_code(w, n, FIXED);
}

// Clip x into the box and derive the working set from the clipped point; false if some lb > ub.
template <class A_>
bool box_start(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  for (Index i = 0; i < w.n1 - 1; ++i) {
    const T lo = w.lb[i];
    const T hi = w.ub[i];
    if (lo > hi) return false;
    T xi = w.x[i];
    if (!(wide(std::abs(xi)) < INF)) xi = T(0);  // left by a solve that broke down
    if (xi < lo) {
      xi = lo;
    } else if (xi > hi) {
      xi = hi;
    }
    std::int8_t code = FREE;
    if (lo == hi) {
      code = FIXED;
    } else if (wide(lo) > -INF && wide(xi) <= wide(lo) + margin(tol, lo)) {
      code = LOWER;
      xi = lo;
    } else if (wide(hi) < INF && wide(xi) >= wide(hi) - margin(tol, hi)) {
      code = UPPER;
      xi = hi;
    }
    w.x[i] = xi;
    wset::set_code(w, i, code);
  }
  pin_kappa(w);
  return true;
}

enum Rows : int {
  ROWS_OK = 0,
  ROWS_VIOLATED = 1,      // x is outside some row bound: a Phase I is needed
  ROWS_INCONSISTENT = 2,  // some lbA > ubA: the problem is infeasible
  ROWS_INFEASIBLE = 3,    // a row's activity range misses its bounds (certificate in w.cert)
};

// One end of the activity range of a row.
struct End {
  double value = 0.0;
  bool infinite = false;
};

// Whether the activity range of row j surely ends beyond the bound it has to reach (U > lbA, or
// L < ubA if upper). w.y = A x; size bounds the sum of the magnitudes of the terms. Mostly the
// activity or a few terms decide: every variable only adds to the distance of the end.
template <class A_>
bool reaches_beyond(const Workspace<A_>& w, Index j, bool upper, double tol, double size) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  const double bound = wide(upper ? w.ubA[j] : w.lbA[j]);
  if (std::abs(bound) == INF) return true;
  const double enough =
      2.0 * (tol + wide(n) * rules::eps_of(w)) * std::max({1.0, std::abs(bound), size});
  double slack = upper ? bound - wide(w.y[j]) : wide(w.y[j]) - bound;
  if (slack > enough) return true;
  const Index end = data::row_end(w.A, j, n);
  for (Index p = data::row_begin(w.A, j); p < end; ++p) {
    const T a = data::row_val(w.A, j, p);
    if (a == T(0)) continue;
    const Index i = data::row_col(w.A, j, p);
    const T to = (a > T(0)) == upper ? w.lb[i] : w.ub[i];
    slack += std::abs(wide(a) * (wide(to) - wide(w.x[i])));
    if (slack > enough) return true;
  }
  return false;
}

// A bound on the sum of the magnitudes of the terms of any row, at x and at finite bounds.
template <class A_>
double largest_activity(const Workspace<A_>& w) {
  const Index n = w.n1 - 1;
  double out = 0.0;
  for (const auto* v : {w.lb, w.ub, w.x}) {
    for (Index i = 0; i < n; ++i) {
      const double a = wide(std::abs(v[i]));
      if (a > out && a < INF) out = a;
    }
  }
  return 2.0 * wide(n) * data::max_abs(w.A) * out;
}

// Rows whose activity range misses their bounds, or touches them: these are fixed. Then y = A x.
// A row whose range surely ends beyond its bounds is neither: few rows need their whole range.
template <class A_>
Rows forcing_rows(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  rules::row_activity(w);
  const double size = largest_activity(w);
  bool forced = false;  // a forced row moves x
  for (Index j = 0; j < w.m; ++j) {
    if (!forced && reaches_beyond(w, j, false, tol, size) &&
        reaches_beyond(w, j, true, tol, size)) {
      continue;
    }
    End low;
    End high;
    double sum = 0.0;  // of the magnitudes of the terms
    const Index begin = data::row_begin(w.A, j);
    const Index end = data::row_end(w.A, j, n);
    const auto extend = [&sum](End& range, T a, T bound) {  // by the term a * bound
      if (std::abs(wide(bound)) == INF) {
        range.infinite = true;
        return;
      }
      range.value += wide(a * bound);
      sum += wide(std::abs(a * bound));
    };
    for (Index p = begin; p < end; ++p) {
      const Index i = data::row_col(w.A, j, p);
      const T a = data::row_val(w.A, j, p);
      if (a == T(0)) continue;
      extend(low, a, a > T(0) ? w.lb[i] : w.ub[i]);
      extend(high, a, a > T(0) ? w.ub[i] : w.lb[i]);
    }
    // the end of the range against the bound it has to reach; false: it misses it
    const auto reaches = [&](double slack, T bound, bool upper) {
      const double unit = tol * std::max({1.0, wide(std::abs(bound)), sum});
      if (slack < -unit) {
        certificate::clear(w);
        w.cert[w.n1 + j] = upper ? T(1) : T(-1);
        for (Index p = begin; p < end; ++p) {
          const T a = data::row_val(w.A, j, p);
          w.cert[data::row_col(w.A, j, p)] = upper ? -a : a;
        }
        return false;
      }
      if (slack <= unit) {
        certificate::force_row(w, j, upper);
        forced = true;
      }
      return true;
    };
    const T lbA = w.lbA[j];
    const T ubA = w.ubA[j];
    if (!high.infinite && wide(lbA) > -INF && !reaches(high.value - wide(lbA), lbA, false)) {
      return ROWS_INFEASIBLE;
    }
    if (!low.infinite && wide(ubA) < INF && !reaches(wide(ubA) - low.value, ubA, true)) {
      return ROWS_INFEASIBLE;
    }
  }
  if (forced) rules::row_activity(w);
  return ROWS_OK;
}

// Where the activity y lies: LOWER or UPPER beyond that bound by more than the tolerance, or FREE.
template <class T>
std::int8_t beyond(T y, T lo, T hi, double tol) {
  if (wide(lo) > -INF && wide(y) < wide(lo) - margin(tol, lo)) return LOWER;
  if (wide(hi) < INF && wide(y) > wide(hi) + margin(tol, hi)) return UPPER;
  return FREE;
}

// The rows of the start: y = A x, forcing rows and the working set of the rows.
template <class A_>
Rows row_start(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  for (Index j = 0; j < w.m; ++j) {
    if (w.lbA[j] > w.ubA[j]) return ROWS_INCONSISTENT;
    wset::set_code(w, w.n1 + j, FREE);
  }
  if (forcing_rows(w, tol) == ROWS_INFEASIBLE) return ROWS_INFEASIBLE;
  if (!certificate::is_zero(w) && certificate::farkas_ok(w, tol)) {
    return ROWS_INFEASIBLE;  // forced variables contradict each other
  }
  Rows out = ROWS_OK;
  for (Index j = 0; j < w.m; ++j) {
    if (w.ws[w.n1 + j] == FIXED) continue;  // forced above
    const T lo = w.lbA[j];
    const T hi = w.ubA[j];
    const T yj = w.y[j];
    std::int8_t code = FREE;
    if (beyond(yj, lo, hi, tol) != FREE) {
      out = ROWS_VIOLATED;
    } else if (lo == hi) {
      code = FIXED;
    } else if (wide(lo) > -INF && wide(yj) <= wide(lo) + margin(tol, lo)) {
      code = LOWER;
    } else if (wide(hi) < INF && wide(yj) >= wide(hi) - margin(tol, hi)) {
      code = UPPER;
    }
    wset::set_code(w, w.n1 + j, code);
  }
  return out;
}

// Turn the workspace into the feasibility LP min kappa with the violations as its column of A.
template <class A_>
void phase1_setup(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  rules::row_activity(w);  // kappa = 0 here, so this is A x
  double size = 0.0;
  for (Index j = 0; j < w.m; ++j) {
    const std::int8_t code = beyond(w.y[j], w.lbA[j], w.ubA[j], tol);
    T r = T(0);
    if (code != FREE) {
      r = (code == LOWER ? w.lbA[j] : w.ubA[j]) - w.y[j];
      wset::set_code(w, w.n1 + j, code);
    }
    data::set_kappa(w.A, j, wide(r));
    size = std::max(size, wide(std::abs(r)));
  }
  if (size > 0.0) {
    for (Index j = 0; j < w.m; ++j) data::set_kappa(w.A, j, wide(data::kappa(w.A, j)) / size);
  } else {
    size = 1.0;
  }
  w.x[n] = static_cast<T>(size);
  w.lb[n] = T(0);
  w.ub[n] = static_cast<T>(size);
  wset::set_code(w, n, UPPER);
  for (Index i = 0; i < n; ++i) w.fk[i] = T(0);
  w.fk[n] = T(1);
}

// The violation that the Phase I slack still stands for, relative to the bound.
template <class A_>
double phase1_violation(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const T kappa = w.x[w.n1 - 1];
  double worst = 0.0;
  for (Index j = 0; j < w.m; ++j) {
    const T r = data::kappa(w.A, j);
    if (r == T(0)) continue;
    const T bound = r > T(0) ? w.lbA[j] : w.ubA[j];  // the bound the row missed
    const double v = wide(kappa * std::abs(r)) / std::max(1.0, wide(std::abs(bound)));
    worst = std::max(worst, v);
  }
  return worst;
}

// Whether the optimum of Phase I leaves the rows feasible within the tolerance.
template <class A_>
bool phase1_feasible(const Workspace<A_>& w, double tol) {
  return phase1_violation(w) <= tol;
}

// Undo phase1_setup.
template <class A_>
void phase1_restore(const Workspace<A_>& w) {
  for (Index j = 0; j < w.m; ++j) data::set_kappa(w.A, j, 0.0);
  pin_kappa(w);
  for (Index i = 0; i < w.n1; ++i) w.fk[i] = w.f[i];
}

}  // namespace nppro::start
