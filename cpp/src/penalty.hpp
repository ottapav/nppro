// Exact (L1) penalties, a bound that may be crossed at a price: the port of nppro/core/penalty.py,
// which explains the sides and why the loop over them ends.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "data.hpp"
#include "driver.hpp"
#include "engine.hpp"
#include "measure.hpp"
#include "predict.hpp"
#include "prox.hpp"
#include "refinement.hpp"
#include "rules.hpp"
#include "scaling.hpp"
#include "settings.hpp"
#include "start.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::penalty {

using settings::INF;
using workspace::FIXED;
using workspace::FREE;
using workspace::LOWER;
using workspace::UPPER;

// The weights, the sides, and the data of the problem while the sides are applied. soft holds the
// penalized constraints of the workspace; side, lo and hi go with it.
template <class T>
struct Penalties {
  const T* weights;  // (n1+m,) scaled; inf for a hard constraint
  Vector<const std::int64_t> soft;
  std::int8_t* side;  // -1 below, 0 inside, 1 above
  T *lo, *hi;         // the range of the problem
  T* f;               // (n1,) its linear term
  T* force;           // (n1+m,) side times weight: what the linear term holds of the multipliers
};

// Keep the data of the problem in w; leave() puts it back.
template <class A_, class T>
void enter(const Workspace<A_>& w, const Penalties<T>& P) {
  for (Index q = 0; q < P.soft.size; ++q) {
    P.lo[q] = w.lo[P.soft[q]];
    P.hi[q] = w.hi[P.soft[q]];
  }
  std::copy(w.f, w.f + w.n1, P.f);
}

// Drop the penalized constraints (to find a point that satisfies the hard ones).
template <class A_, class T>
void relax(const Workspace<A_>& w, const Penalties<T>& P) {
  for (Index q = 0; q < P.soft.size; ++q) {
    w.lo[P.soft[q]] = static_cast<T>(-INF);
    w.hi[P.soft[q]] = static_cast<T>(INF);
    P.side[q] = 0;
    P.force[P.soft[q]] = T(0);
  }
  std::copy(P.f, P.f + w.n1, w.f);
}

// Write the ranges and the linear term of the sides into the workspace.
template <class A_, class T>
void apply(const Workspace<A_>& w, const Penalties<T>& P) {
  const Index n1 = w.n1;
  std::fill(P.force, P.force + n1 + w.m, T(0));
  for (Index q = 0; q < P.soft.size; ++q) {
    const Index k = P.soft[q];
    const std::int8_t s = P.side[q];
    w.lo[k] = s > 0 ? P.hi[q] : (s < 0 ? static_cast<T>(-INF) : P.lo[q]);
    w.hi[k] = s > 0 ? static_cast<T>(INF) : (s < 0 ? P.lo[q] : P.hi[q]);
    P.force[k] = static_cast<T>(s) * P.weights[k];
  }
  for (Index i = 0; i < n1; ++i) w.f[i] = P.f[i] + P.force[i];
  data::mul_t_add(w.A, static_cast<const T*>(P.force + n1), n1, w.f);
}

// Take the sides on which w.x lies (at a bound: inside) and apply them.
template <class A_, class T>
void choose(const Workspace<A_>& w, const Penalties<T>& P, double tol) {
  rules::row_activity(w);
  for (Index q = 0; q < P.soft.size; ++q) {
    const std::int8_t code = start::beyond(w.val[P.soft[q]], P.lo[q], P.hi[q], tol);
    P.side[q] = code == UPPER ? 1 : (code == LOWER ? -1 : 0);
  }
  apply(w, P);
}

// Cost of the penalties minus their linear term, for the current sides.
template <class T>
double constant(const Penalties<T>& P) {
  double out = 0.0;
  for (Index q = 0; q < P.soft.size; ++q) {
    const std::int8_t s = P.side[q];
    if (s == 0) continue;
    const T bound = s > 0 ? P.hi[q] : P.lo[q];
    out -= wide(static_cast<T>(s) * P.weights[P.soft[q]]) * wide(bound);
  }
  return out;
}

// Put the data back; the working set and the multipliers become those of the problem.
template <class A_, class T>
void leave(const Workspace<A_>& w, const Penalties<T>& P, const Scaling<T>& scale,
           const measure::Output<T>& out) {
  const Index n1 = w.n1;
  const Index n = n1 - 1;
  const double c = scale.c;
  std::copy(P.f, P.f + n1, w.f);
  for (Index q = 0; q < P.soft.size; ++q) {
    const Index k = P.soft[q];
    const std::int8_t s = P.side[q];
    w.lo[k] = P.lo[q];
    w.hi[k] = P.hi[q];
    std::int8_t code = w.ws[k];
    if (s > 0 && code == LOWER) {
      code = UPPER;
    } else if (s < 0 && code == UPPER) {
      code = LOWER;
    }
    if (code != FREE && P.lo[q] == P.hi[q]) code = FIXED;
    if (code != FREE) wset::relabel(w, k, code);
    const T force = P.force[k];
    if (k < n) {
      w.lam_x[k] += force;
      out.lam_x[k] = static_cast<T>(wide(out.lam_x[k]) + wide(force) / (c * wide(scale.D[k])));
      out.ws[k] = code;
    } else if (k > n) {
      const Index j = k - n1;
      w.lam_A[j] += force;
      out.lam_A[j] = static_cast<T>(wide(out.lam_A[j]) + wide(force * scale.E[j]) / c);
      if (out.ws[n + j] != workspace::DEPENDENT) out.ws[n + j] = code;
    }
  }
}

// The side that the multiplier total of the q-th constraint asks for.
template <class T>
std::int8_t new_side(const Penalties<T>& P, Index q, T total, T limit) {
  const std::int8_t s = P.side[q];
  if (s == 0) return total > limit ? 1 : -1;
  if (P.lo[q] == P.hi[q]) {  // its inside is one point: cross it at once if so far out
    if (s < 0 && total > limit) return 1;
    if (s > 0 && total < -limit) return -1;
  }
  return 0;
}

// Change the sides whose multiplier left [-w, w] by more than tol; their number. single: only the
// one that is farthest out (the first of equal ones).
template <class A_, class T>
Index cross(const Workspace<A_>& w, const Penalties<T>& P, double tol, bool single) {
  const double floor = settings::ROUNDING * rules::eps_of(w);
  const auto multiplier = [&](Index k) {
    return (k < w.n1 ? w.lam_x[k] : w.lam_A[k - w.n1]) + P.force[k];
  };
  Index count = 0;
  double most = 0.0;
  Index worst = -1;
  for (Index q = 0; q < P.soft.size; ++q) {
    const Index k = P.soft[q];
    if (w.ws[k] == FREE) continue;
    const T limit = P.weights[k];
    const T total = multiplier(k);
    // the interval of the multipliers of this side
    const double top = P.side[q] < 0 ? 0.0 : wide(limit);
    const double bottom = P.side[q] > 0 ? 0.0 : -wide(limit);
    const double far = std::max(std::max(wide(total) - top, bottom - wide(total)), 0.0);
    if (far > most) {
      most = far;
      worst = q;
    }
    if (far > std::max(tol, floor * wide(limit))) {
      ++count;
      if (!single) P.side[q] = new_side(P, q, total, limit);
    }
  }
  if (count == 0 || !single) return count;
  const Index k = P.soft[worst];
  P.side[worst] = new_side(P, worst, multiplier(k), P.weights[k]);
  return 1;
}

// Move x into the box and evaluate y = A x.
template <class A_>
void clip(const Workspace<A_>& w) {
  for (Index i = 0; i < w.n1 - 1; ++i) w.x[i] = std::min(std::max(w.x[i], w.lb[i]), w.ub[i]);
  rules::row_activity(w);
}

struct Prediction {
  bool tried, found;
};

// Largest violation by y of a row that is not penalized.
template <class A_, class T>
double hard_violation(const Workspace<A_>& w, const Penalties<T>& P) {
  double miss = 0.0;
  for (Index j = 0; j < w.m; ++j) {
    if (wide(P.weights[w.n1 + j]) != INF) continue;
    miss = std::max(miss, wide(w.lbA[j] - w.y[j]));
    miss = std::max(miss, wide(w.y[j] - w.ubA[j]));
  }
  return miss;
}

// Move w.x to the predicted solution, penalties included. Only for penalized rows. A warm start is
// predicted only if it violates a hard row. From a start that satisfies the hard rows, only a point
// that does too and costs less is taken.
template <class H_, class A_, class T>
Prediction predict(const H_& H, const Workspace<A_>& w, const Penalties<T>& P, double rho,
                   const Params& p, Index max_iter) {
  constexpr Prediction NONE{false, false};
  if (!p.predict) return NONE;
  for (Index q = 0; q < P.soft.size; ++q) {
    if (P.soft[q] < w.n1) return NONE;
  }
  clip(w);
  const bool kept = hard_violation(w, P) <= p.tol_primal;
  if (kept && nppro::predict::has_multipliers(w)) return NONE;
  std::copy(w.x, w.x + w.n1, w.best);
  std::copy(P.weights + w.n1, P.weights + w.n1 + w.m, w.cap);
  bool found = nppro::predict::working_set(H, w, rho, p, max_iter);
  if (kept) {
    clip(w);
    if (hard_violation(w, P) > p.tol_primal || !rules::lowers(H, w, w.best)) {
      found = false;
      std::copy(w.best, w.best + w.n1, w.x);
    }
  }
  std::fill(w.cap, w.cap + w.m, static_cast<T>(INF));
  return {true, found};
}

// The report of the last run, its counters added up over all runs, and what its objective lacks in
// the units of the problem: the constant of the penalties.
struct Solution {
  refinement::Report report;
  double shift;
};

// Solve with the penalties P from w.x (the arguments of refinement::minimize_refined).
template <class H_, class A_, class T>
Solution minimize(const H_& H, const Workspace<A_>& w, const Penalties<T>& P,
                  const prox::Weights& weights, Params p, Index max_iter, const Scaling<T>& scaling,
                  const measure::Output<T>& out, const refinement::Tolerances& wanted) {
  const Index n = w.n1 - 1;
  refinement::Report report = refinement::no_report();
  refinement::Counts counts{};
  const auto run = [&] {
    report = refinement::minimize_refined(H, w, weights, p, max_iter, scaling, out, wanted);
    refinement::add(counts, report.counts);
    return report.code;
  };
  const auto solved = [](engine::Status code) {
    return code == engine::OPTIMAL || code == engine::SUBOPTIMAL;
  };
  enter(w, P);
  const auto [tried, found] = predict(H, w, P, weights.first, p, max_iter);
  if (tried) p.predict = false;
  relax(w, P);
  clip(w);
  engine::Status code = engine::OPTIMAL;
  bool feasible = true;
  if (rules::row_violation(w, w.y) > p.tol_primal) {  // Phase I: without the penalized ones
    code = run();
    if (code == engine::UNBOUNDED) {  // far out no digit is left: a point near the origin instead
      std::fill(w.x, w.x + w.n1, T(0));
      std::fill(w.f, w.f + w.n1, T(0));
      clip(w);
      code = run();
    }
    feasible = solved(code);
  }
  if (feasible) {
    choose(w, P, p.tol_primal);
    if (found) driver::settle(H, w, weights.first, p, true);
    const double noise = settings::ROUNDING * rules::eps_of(w);
    double best = INF;
    bool single = false;
    Index moved = 1;
    for (Index pass = 0; pass < max_iter; ++pass) {
      code = run();
      if (!solved(code)) {
        moved = 0;
        break;
      }
      // the cost at this point, with the sides it was solved with (cross changes them)
      const double cost = report.measures.objective * scaling.c + constant(P);
      const double scale = std::max(rules::linear_norm(H, w.f, n), rules::norm_inf(w.g, n));
      moved = cross(w, P, engine::dual_threshold(p, scale), single);
      if (moved == 0) break;
      // no progress since the last run: a degenerate point
      single = best < INF && !(cost < best - noise * std::abs(best));
      best = std::min(best, cost);
      apply(w, P);
    }
    if (moved > 0) code = engine::MAX_ITER;
  }
  const double shift = constant(P) / scaling.c;
  leave(w, P, scaling, out);
  report.code = code;
  report.counts = counts;
  return {report, shift};
}

}  // namespace nppro::penalty
