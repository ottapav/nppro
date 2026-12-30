// The proximal loop for a semidefinite Hessian: the port of nppro/core/prox.py, which explains it.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "certificate.hpp"
#include "data.hpp"
#include "engine.hpp"
#include "face.hpp"
#include "kernels.hpp"
#include "metric.hpp"
#include "rules.hpp"
#include "settings.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::prox {

using engine::Status;
using settings::INF;
using workspace::ITER;
using workspace::K;
using workspace::NF;
using workspace::OUTER_ITER;

// Proximal weights of the attempts of a solve.
struct Weights {
  double first;  // 0: H is solved directly
  double retry;  // after a numerical error
  double last;   // after the retry failed too (0: no such attempt)
};

// How a new H is to be solved: what the options say, whatever H is.
struct Policy {
  Weights relative;  // in units of max|H|
  double margin;     // H is solved directly if H - margin max|H| I factors
  bool given;        // the user set the weight
  Index limit;       // iterations of an engine run without a proximal weight
  Index proximal_limit;
};

struct Choice {
  Weights weights;
  double unit;  // max|H|, or the unit given if H = 0
  bool convex;
};

// The weights for H. perm and W (n, n x n) are scratch.
template <class H_>
Choice choose_weights(const H_& H, const Policy& policy, double unit, bool definite,
                      std::int32_t* perm, Matrix<typename H_::Entry> W) {
  const Weights& relative = policy.relative;
  const double largest = metric::max_abs(H);
  if (largest > 0.0) unit = largest;
  const double first = relative.first * unit;
  const double retry = std::max(first, relative.retry * unit);
  int kind = 0;
  if (!definite) {
    const double strict =
        policy.given ? settings::DIRECT_MARGIN_GIVEN * retry : policy.margin * unit;
    kind = metric::definiteness(H, perm, -strict, retry, W);
  }
  if (kind != 0) return {{first, retry, relative.last * unit}, unit, kind == 1};
  if (metric::refines_by_step(H)) return {{0.0, retry, 0.0}, unit, true};
  if (policy.given) return {{0.0, 0.0, 0.0}, unit, true};
  return {{0.0, first, retry}, unit, true};
}

// The proximal term around x with the weight rho.
template <class A_>
void centre(const Workspace<A_>& w, double rho) {
  using T = typename A_::Entry;
  for (Index i = 0; i < w.n1; ++i) {
    w.xk[i] = w.x[i];
    w.fk[i] = static_cast<T>(wide(w.f[i]) - rho * wide(w.xk[i]));
  }
}

// The same with a new weight: H + rho I changed, so the factor is built anew.
template <class A_>
void reweight(const Workspace<A_>& w, double rho) {
  face::invalidate(w);
  centre(w, rho);
}

// Whether the objective falls without bound along w.tmp = x - x_k, whose largest entry is step.
template <class H_, class A_>
bool ray(const H_& H, const Workspace<A_>& w, double step, const Params& p) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  for (Index i = 0; i < n; ++i) w.tmp[i] = static_cast<T>(wide(w.tmp[i]) / step);
  w.tmp[n] = T(0);
  for (Index i = 0; i < w.n1; ++i) w.fk[i] = w.f[i];
  if (!certificate::ray_ok(H, w, w.tmp, p.tol_primal, p.tol_dual)) return false;
  certificate::set_ray(w, w.tmp);
  return true;
}

// Return to the centre xk of the last pass and its working set wk.
template <class A_>
void step_back(const Workspace<A_>& w) {
  for (Index i = 0; i < w.n1; ++i) w.x[i] = w.xk[i];
  for (Index k = 0; k < w.n1 + w.m; ++k) wset::set_code(w, k, w.wk[k]);
}

// The status of an engine run with a weight that can be raised again. One too small for a nearly
// dependent face shows in the rows, which drift off their bounds: NUMERICAL_ERROR.
template <class A_>
Status with_rows(const Workspace<A_>& w, const Params& p, Status status) {
  const bool drifted = status == engine::OPTIMAL && !rules::feasible(w, p.tol_primal);
  return drifted ? engine::NUMERICAL_ERROR : status;
}

// Solve a least-squares problem to the accuracy of its factor, from a point near its solution.
template <class H_, class A_>
Status finish_fit(const H_& H, const Workspace<A_>& w, double hnorm, const Params& p,
                  Index max_iter) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const double eps = rules::eps_of(w);
  const double least = eps * std::sqrt(hnorm);
  std::copy(w.ws, w.ws + n1 + w.m, w.wk);
  for (const double rho : {0.0, settings::PROX_FINISH * eps * hnorm}) {
    reweight(w, rho);
    Status status = engine::MAX_ITER;
    Index iters = 0;
    double last = INF;
    for (Index pass = 0; pass < settings::ENGINE_MAX_REFINE; ++pass) {
      status = engine::iterate(H, w, rho, p, max_iter - iters, true, false, true);
      status = with_rows(w, p, status);
      iters += w.cnt[ITER];
      w.cnt[ITER] = iters;
      w.cnt[OUTER_ITER] = pass + 1;
      if (status != engine::OPTIMAL) break;
      for (Index i = 0; i < n1; ++i) w.tmp[i] = w.x[i] - w.xk[i];
      const double step = metric::fit_norm(H, static_cast<const T*>(w.tmp));
      if (rho == 0.0) return status;
      const double moved = rules::norm_inf(w.tmp, n1);
      if (moved > 0.0 && ray(H, w, moved, p)) {
        step_back(w);  // not from far out on the ray: the next solve starts at x
        return engine::UNBOUNDED;
      }
      if (step <= least * rules::norm_inf(w.x, n1) || step > 0.5 * last) return status;
      last = step;
      std::copy(w.ws, w.ws + n1 + w.m, w.wk);
      centre(w, rho);
    }
    const bool limit = status == engine::MAX_ITER && w.cnt[workspace::EV_SOLVES] >= p.max_solves;
    if (limit || status == engine::OPTIMAL || status == engine::TIME_LIMIT ||
        status == engine::INTERRUPTED) {
      return status;
    }
    w.cnt[workspace::RESTART_ITER] += iters;
    step_back(w);
  }
  return engine::NUMERICAL_ERROR;
}

struct Reach {
  double step;       // the largest one for which x + step c is feasible
  double curvature;  // c'Hc
};

// How far a pass that kept its face can go on along c. y = A x is exact.
template <class H_, class A_>
Reach blocking_step(const H_& H, const Workspace<A_>& w, const typename A_::Entry* c, double eps) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  Reach out{INF, 0.0};
  metric::prepare_dot(H, c);
  for (Index i = 0; i < metric::rows(H); ++i) {
    out.curvature += wide(c[i]) * metric::row_dot(H, i, c, 0.0);
  }
  for (Index i = 0; i < n; ++i) {
    if (w.ws[i] != workspace::FREE) continue;
    if (c[i] > T(0) && wide(w.ub[i]) < INF) {
      out.step = std::min(out.step, wide((w.ub[i] - w.x[i]) / c[i]));
    } else if (c[i] < T(0) && wide(w.lb[i]) > -INF) {
      out.step = std::min(out.step, wide((w.lb[i] - w.x[i]) / c[i]));
    }
  }
  for (Index j = 0; j < w.m; ++j) {
    if (w.rpos[j] >= 0) continue;
    const auto [s, size] = data::row_dot_abs0(w.A, j, c, n);
    const double floor = kernels::rounding_gamma(n, eps) * size;
    if (s > floor && wide(w.ubA[j]) < INF) {
      out.step = std::min(out.step, wide(w.ubA[j] - w.y[j]) / s);
    } else if (s < -floor && wide(w.lbA[j]) > -INF) {
      out.step = std::min(out.step, wide(w.lbA[j] - w.y[j]) / s);
    }
  }
  out.step = std::max(out.step, 0.0);
  return out;
}

// Minimize 1/2 x'Hx + f'x from the feasible x and ws; all passes share the budget max_iter.
template <class H_, class A_>
Status minimize_proximal(const H_& H, const Workspace<A_>& w, double rho, const Params& p,
                         Index max_iter) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index n = n1 - 1;
  if (rho == 0.0) {
    w.cnt[OUTER_ITER] = 1;
    return engine::iterate(H, w, 0.0, p, max_iter, true, true, true);
  }
  Index iters = 0;
  Index passes = 0;
  Status status = engine::MAX_ITER;
  centre(w, rho);
  const double hnorm = rules::matrix_row_norm(H, 0.0);
  const double eps = rules::eps_of(w);
  const double rho_first = rho;
  double rho_floor = rho * p.prox_floor;
  double last = INF;  // rho |x - x_k| of the last pass at this weight
  bool fresh = true;
  bool fit = metric::refines_by_step(H);  // least squares, not finished yet
  bool finish = false;
  bool finished = false;
  while (iters < max_iter) {
    if (finish) {
      status = finish_fit(H, w, hnorm, p, max_iter);
      finished = status != engine::NUMERICAL_ERROR;
      if (finished) {
        iters += w.cnt[ITER];
        passes += w.cnt[OUTER_ITER];
        break;
      }
      fit = finish = false;
      reweight(w, rho);
      fresh = true;
      last = INF;
    }
    status = engine::iterate(H, w, rho, p, max_iter - iters, fresh, false, false);
    passes += 1;
    iters += w.cnt[ITER];
    if (rho < rho_first) status = with_rows(w, p, status);
    if (status == engine::NUMERICAL_ERROR && rho < rho_first) {  // shrunk too far
      rho = std::min(settings::PROX_RAISE * rho, rho_first);
      rho_floor = rho;
      reweight(w, rho);
      fresh = true;
      last = INF;
      status = engine::MAX_ITER;
      continue;
    }
    if (status != engine::OPTIMAL) break;
    double step = 0.0;
    double gap = 0.0;  // the duality gap of the original problem is about rho |(x - x_k)'x|
    double xsum = 0.0;
    double size = 0.0;
    for (Index i = 0; i < n; ++i) {
      w.tmp[i] = w.x[i] - w.xk[i];
      step = std::max(step, wide(std::abs(w.tmp[i])));
      gap += wide(w.tmp[i] * w.x[i]);
      xsum += wide(std::abs(w.x[i]));
      size += wide(std::abs(w.x[i] * w.g[i]));
    }
    // rho (x - x_k) is the dual residual of the original problem; it has a rounding floor
    const double floor =
        kernels::rounding_gamma(n + 1 + metric::extra_terms(H), eps) *
        (hnorm * rules::norm_inf(w.x, n) + rules::norm_inf(w.f, n) + metric::offset_norm(H));
    const double floor_gap = kernels::rounding_gamma(n, eps) * size + xsum * floor;
    const double thresh =
        engine::dual_threshold(p, std::max(rules::linear_norm(H, w.f, n), rules::norm_inf(w.g, n)));
    const double thresh_gap = engine::dual_threshold(p, rules::objective_scale(H, w, n));
    if (rho * step <= std::max(thresh, floor) && rho * std::abs(gap) <= thresh_gap + floor_gap) {
      if (!fit || w.cnt[NF] == w.cnt[K]) break;
      finish = true;
      status = engine::MAX_ITER;
      continue;
    }
    if (ray(H, w, step, p)) {
      status = engine::UNBOUNDED;
      break;
    }
    status = engine::MAX_ITER;  // a pass that is not the last leaves the budget as the verdict
    // the passes would repeat the step along a direction of zero curvature until it is blocked:
    // move there at once, one step short, and not beyond the minimum of the objective along it
    Reach along{0.0, 0.0};  // a pass that changed its face does not repeat
    if (w.cnt[workspace::UPDATES] == 0 && w.cnt[workspace::REFACTS] == 0) {
      along = blocking_step(H, w, static_cast<const T*>(w.tmp), eps);
    }
    double slope = 0.0;  // (H x + f)'c; w.g holds H x + f + rho step c
    for (Index i = 0; i < n; ++i) {
      slope += (wide(w.g[i]) - rho * step * wide(w.tmp[i])) * wide(w.tmp[i]);
    }
    double reach = 0.0;
    if (slope < 0.0) {
      reach = along.curvature <= 0.0 ? along.step : std::min(along.step, -slope / along.curvature);
    }
    // never farther than the passes left in the budget could go, one step each
    const double jump = std::min(reach, static_cast<double>(max_iter - iters) * step) - step;
    if (jump > step && along.step < INF) {  // unblocked: a ray, not a jump
      for (Index i = 0; i < n; ++i) {
        w.x[i] = static_cast<T>(wide(w.x[i]) + jump * wide(w.tmp[i]));
      }
      centre(w, rho);
      fresh = true;
      continue;
    }
    const bool slow = rho * step > settings::PROX_SLOW * last;
    last = rho * step;
    if (slow && fit) {
      finish = true;
      continue;
    }
    if (slow && rho > rho_floor) {
      rho = std::max(settings::PROX_SHRINK * rho, rho_floor);
      reweight(w, rho);
      fresh = true;
      last = INF;
      continue;
    }
    // the next centre: g follows the change of fk, y = A x stays
    for (Index i = 0; i < n1; ++i) {
      w.g[i] = static_cast<T>(wide(w.g[i]) + -rho * wide(w.x[i] - w.xk[i]));
    }
    centre(w, rho);
    fresh = false;
  }
  for (Index i = 0; i < n1; ++i) w.fk[i] = w.f[i];
  if (status != engine::UNBOUNDED) {  // the multipliers of the original problem
    engine::finalize(H, w, 0.0, status == engine::OPTIMAL);
  }
  // the factor holds another H + rho I than the next solve starts with
  if (finished || rho != rho_first) face::invalidate(w);
  w.cnt[ITER] = iters;
  w.cnt[OUTER_ITER] = passes;
  return status;
}

}  // namespace nppro::prox
