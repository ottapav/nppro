// Soft least squares, rows lo <= C x <= hi that cost 1/2 dist^2 (beyond a limit: linearly) when
// they are violated: the port of nppro/core/soft.py, which explains the method.
//
// The rows are held in double and in the units of the problem, whatever the engine works in.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "driver.hpp"
#include "engine.hpp"
#include "face.hpp"
#include "kernels.hpp"
#include "measure.hpp"
#include "metric.hpp"
#include "prox.hpp"
#include "refinement.hpp"
#include "rows.hpp"
#include "rules.hpp"
#include "scaling.hpp"
#include "settings.hpp"
#include "workspace.hpp"

namespace nppro::soft {

using rows::Rows;
using settings::INF;

// What a row does: nothing inside its range; outside it is fitted, or pushes at its limit.
constexpr std::int8_t INSIDE = 0, FITTED = 1, PUSHED = 2;

// The rows, what each does now and the factor.
struct SoftRows {
  Matrix<const double> C;  // (mc, n)
  double *lo, *hi;         // (mc,)
  double* cap;             // (mc,) the largest force of a row (inf: no limit)
  rows::RowFactor R;       // of the rows that are fitted, with their targets
  std::int8_t* active;     // (mc,) FITTED, PUSHED or INSIDE
  double* target;          // (mc,) of a fitted row the bound it violates, of a pushed one its force
  std::int64_t* fresh;  // (1,) 1: the factor was built from its rows, 0: rows came and went since
  // scratch
  std::int8_t* on;  // (mc,) what the rows are to be next, and their targets
  double* aim;
  std::int64_t* pick;     // (mc,) row numbers
  double* f;              // (n,) the linear term of the problem
  double* tilted;         // (n,) and with the forces of the pushed rows
  double *x, *y;          // (n,) the current point, and (mc,) y = C x
  double *x_new, *y_new;  // the solution for the active rows
  double *p, *v;          // (n,) a direction, and (mc,) v = C p
  double* r;              // (mc,)
  double* grad;           // (n,)
  double* breaks;         // (4 mc,)
  rows::Tree tree;

  Index mc() const { return C.rows; }
  Index n() const { return C.cols; }
};

// The nearest point of [lo, hi].
inline double clip(double y, double lo, double hi) { return std::min(std::max(y, lo), hi); }

// --------------------------------------------------------------------------- the line search

// The rows as seen along y + t v; a0: the slope of f'x.
struct Line {
  const double *y, *v, *lo, *hi, *cap;
  Index mc;
  double a0;

  // The derivative of the objective at t.
  double slope(double t) const {
    double s = a0;
    for (Index i = 0; i < mc; ++i) {
      const double z = y[i] + t * v[i];
      if (z < lo[i]) {
        s += v[i] * std::max(z - lo[i], -cap[i]);
      } else if (z > hi[i]) {
        s += v[i] * std::min(z - hi[i], cap[i]);
      }
    }
    return s;
  }
};

inline double median(double a, double b, double c) {
  return std::max(std::min(a, b), std::min(std::max(a, b), c));
}

// The exact minimizer in [0, tmax] along the line, inf if the objective falls forever.
inline double line_search(const Line& line, double tmax, double* breaks) {
  if (line.slope(0.0) >= 0.0) return 0.0;
  if (tmax < INF && line.slope(tmax) <= 0.0) return tmax;
  Index count = 0;
  for (Index i = 0; i < line.mc; ++i) {
    if (line.v[i] == 0.0) continue;
    const double lo = line.lo[i];
    const double hi = line.hi[i];
    for (const double bound : {lo - line.cap[i], lo, hi, hi + line.cap[i]}) {
      const double t = (bound - line.y[i]) / line.v[i];
      if (0.0 < t && t < tmax) breaks[count++] = t;
    }
  }
  double left = 0.0;  // slope < 0 at left, >= 0 at right (unknown if inf)
  double right = tmax;
  while (count > 0) {
    const double t = median(breaks[0], breaks[count / 2], breaks[count - 1]);
    const bool falling = line.slope(t) < 0.0;
    (falling ? left : right) = t;
    Index kept = 0;
    for (Index i = 0; i < count; ++i) {
      const double b = breaks[i];
      if (falling ? b > t : b < t) breaks[kept++] = b;
    }
    count = kept;
  }
  const double sa = line.slope(left);
  if (right < INF) return left - sa * ((right - left) / (line.slope(right) - sa));
  // beyond all breakpoints a row outside pushes with its limit or, without one, adds curvature
  double end = line.a0;
  double size = std::abs(line.a0);
  double curvature = 0.0;
  for (Index i = 0; i < line.mc; ++i) {
    const double v = line.v[i];
    if (!((v > 0.0 && line.hi[i] < INF) || (v < 0.0 && line.lo[i] > -INF))) continue;
    if (line.cap[i] == INF) {
      curvature += v * v;
    } else {
      end += std::abs(v) * line.cap[i];
      size += std::abs(v) * line.cap[i];
    }
  }
  if (curvature > 0.0) return left - sa / curvature;
  return end < -kernels::half_digits(kernels::machine_eps<double>()) * size ? INF : left;
}

// The exact step along S.p from S.x; inf if the objective falls forever.
inline double search(const SoftRows& S, double tmax) {
  const Index n = S.n();
  kernels::gemv(S.C, S.p, n, S.v);
  if (tmax == INF) {  // a ray: what is zero up to rounding does not end it
    const double noise = kernels::half_digits(kernels::machine_eps<double>());
    for (Index q = 0; q < S.mc(); ++q) {
      double size = 0.0;
      for (Index i = 0; i < n; ++i) size += std::abs(S.C[q][i] * S.p[i]);
      if (std::abs(S.v[q]) <= noise * size) S.v[q] = 0.0;
    }
  }
  double a0 = 0.0;
  for (Index i = 0; i < n; ++i) a0 += S.f[i] * S.p[i];
  return line_search({S.y, S.v, S.lo, S.hi, S.cap, S.mc(), a0}, tmax, S.breaks);
}

// --------------------------------------------------------------------------- which rows to fit

// Choose the rows to fit at y = C x (outside, or lo = hi) and the ones to push.
inline void outside(const SoftRows& S, const double* y) {
  for (Index q = 0; q < S.mc(); ++q) {
    const double bound = clip(y[q], S.lo[q], S.hi[q]);
    S.on[q] = INSIDE;
    S.aim[q] = 0.0;
    if (std::abs(y[q] - bound) > S.cap[q]) {
      S.on[q] = PUSHED;
      S.aim[q] = y[q] > bound ? S.cap[q] : -S.cap[q];
    } else if (S.cap[q] > 0.0 && (y[q] != bound || S.lo[q] == S.hi[q])) {
      S.on[q] = FITTED;
      S.aim[q] = bound;
    }
  }
}

// Choose to fit every row with a finite bound, the one nearest to y: a cold start.
inline void nearest(const SoftRows& S, const double* y) {
  for (Index q = 0; q < S.mc(); ++q) {
    const double lo = S.lo[q];
    const double hi = S.hi[q];
    const double bound = std::abs(y[q] - lo) <= std::abs(y[q] - hi) ? lo : hi;
    const bool fits = std::abs(bound) < INF && S.cap[q] > 0.0;
    S.on[q] = fits ? FITTED : INSIDE;
    S.aim[q] = fits ? bound : 0.0;
  }
}

// Whether row q is to change.
inline bool changes(const SoftRows& S, Index q) {
  return S.on[q] != S.active[q] || S.aim[q] != S.target[q];
}

// Whether the rows are what they are chosen to be.
inline bool are_active(const SoftRows& S) {
  for (Index q = 0; q < S.mc(); ++q) {
    if (changes(S, q)) return false;
  }
  return true;
}

// Make the rows what they are chosen to be: the fitted ones go into R, by row updates if they are
// fewer, else anew; the forces of the pushed ones join the linear term, tilted.
inline void activate(const SoftRows& S, bool rebuild) {
  const Index mc = S.mc();
  const Index n = S.n();
  Index fitted = 0;
  Index enter = 0;
  Index leave = 0;
  for (Index q = 0; q < mc; ++q) {
    if (S.on[q] == FITTED) ++fitted;
    if (!changes(S, q)) continue;
    if (S.on[q] == FITTED) ++enter;
    if (S.active[q] == FITTED) ++leave;
  }
  bool ok = false;
  if (!rebuild && enter + leave < fitted) {
    Index e = 0;  // (both lists fit: there are fewer changes than rows)
    Index k = enter;
    for (Index q = 0; q < mc; ++q) {
      if (!changes(S, q)) continue;
      if (S.on[q] == FITTED) S.pick[e++] = q;
      if (S.active[q] == FITTED) S.pick[k++] = q;
    }
    rows::add(S.R, S.C, S.aim, Rows{S.pick, enter}, S.tree);  // first: far from singular
    ok = rows::remove(S.R, S.C, S.target, Rows{S.pick + enter, leave});
    if (enter + leave > 0) S.fresh[0] = 0;
  }
  std::copy(S.on, S.on + mc, S.active);
  std::copy(S.aim, S.aim + mc, S.target);
  if (!ok) {
    Index k = 0;
    for (Index q = 0; q < mc; ++q) {
      if (S.on[q] == FITTED) S.pick[k++] = q;
    }
    rows::clear(S.R);
    rows::add(S.R, S.C, S.aim, Rows{S.pick, fitted}, S.tree);
    S.fresh[0] = 1;
  }
  std::copy(S.f, S.f + n, S.tilted);
  for (Index q = 0; q < mc; ++q) {
    if (S.active[q] != PUSHED) continue;
    for (Index i = 0; i < n; ++i) S.tilted[i] += S.target[q] * S.C[q][i];
  }
}

// Build the factor of the active rows anew: updates have let it drift.
inline void repair(const SoftRows& S) {
  std::copy(S.active, S.active + S.mc(), S.on);
  std::copy(S.target, S.target + S.mc(), S.aim);
  activate(S, true);
}

// --------------------------------------------------------------------------- steps

// x = x_new, y = y_new
inline void take_new(const SoftRows& S) {
  std::copy(S.x_new, S.x_new + S.n(), S.x);
  std::copy(S.y_new, S.y_new + S.mc(), S.y);
}

// x = x + t p, y = C x
inline void advance(const SoftRows& S, double t) {
  for (Index i = 0; i < S.n(); ++i) S.x[i] += t * S.p[i];
  kernels::gemv(S.C, S.x, S.n(), S.y);
}

// Move from x toward x_new to the minimizer on the segment; the part taken.
inline double toward_new(const SoftRows& S) {
  for (Index i = 0; i < S.n(); ++i) S.p[i] = S.x_new[i] - S.x[i];
  const double t = search(S, 1.0);
  if (t == 1.0) {
    take_new(S);
  } else if (t > 0.0) {
    advance(S, t);
  }
  return t;
}

// The minimizer for the active rows, without constraints, into x_new and y_new. false if the
// columns of the row factor are dependent.
inline bool solve_active(const SoftRows& S) {
  const Matrix<const double> W = read_only(S.R.W);
  const double* scale = S.R.scale;
  const double s = S.R.s;
  const Index n = S.n();
  double *z = S.p, *size = S.grad;  // size: the squared norms of the columns
  for (Index i = 0; i < n; ++i) size[i] = W[i][i];
  for (Index q = 0; q < n; ++q) {
    for (Index i = q + 1; i < n; ++i) size[i] += W[q][q] * W[q][i] * W[q][i];
  }
  const double rank = settings::FACTOR_RANK * kernels::machine_eps<double>();
  for (Index i = 0; i < n; ++i) {
    if (W[i][i] <= rank * rank * size[i]) return false;
    z[i] = S.tilted[i] * scale[i] * s * s;
  }
  kernels::trsv_unit_t(W, n, z);
  for (Index i = 0; i < n; ++i) z[i] = W[i][n] - z[i] / W[i][i];
  kernels::trsv_unit(W, n, z);
  for (Index i = 0; i < n; ++i) S.x_new[i] = z[i] * scale[i];
  kernels::gemv(S.C, S.x_new, n, S.y_new);
  return true;
}

// Whether a limit is reached or the user interrupted; if not, count one Newton solve.
template <class A_>
bool stopped(const Workspace<A_>& w, const Params& p) {
  if (w.cnt[workspace::EV_SOLVES] >= p.max_solves) return true;
  if (engine::asked_to_stop(w, p) != engine::CONTINUE) return true;
  w.cnt[workspace::EV_SOLVES] += 1;
  return false;
}

// Minimize without hard constraints from S.x, fitting the active rows first. The caller checks the
// point: the fit of some rows may be singular, or the solve stopped.
template <class A_>
void newton(const Workspace<A_>& w, const SoftRows& S, const Params& p, Index max_iter, bool warm) {
  for (Index number = 0; number < max_iter; ++number) {
    if (stopped(w, p) || !solve_active(S)) return;
    outside(S, S.y_new);
    if (are_active(S)) {
      take_new(S);
      return;
    }
    if (number == 0 && !warm) {  // taken whole: the first fit is not of the rows outside at x
      take_new(S);
    } else if (toward_new(S) == 0.0) {
      take_new(S);
      return;
    }
    outside(S, S.y);
    activate(S, false);
  }
}

// --------------------------------------------------------------------------- the solve

// r: the derivative of the cost of each row at x_new.
inline void forces(const SoftRows& S) {
  for (Index q = 0; q < S.mc(); ++q) {
    const double y = S.y_new[q];
    S.r[q] = clip(y - clip(y, S.lo[q], S.hi[q]), -S.cap[q], S.cap[q]);
  }
}

// How far the gradient of the engine is from that of the soft rows at x_new. If more than room,
// only what exceeds the rounding error of computing the latter counts.
template <class A_>
double gradient_error(const Workspace<A_>& w, const SoftRows& S,
                      const Scaling<typename A_::Entry>& scaling, double room) {
  const Index n = S.n();
  forces(S);
  std::fill(S.grad, S.grad + n, 0.0);
  kernels::gemv_t_add(S.C, S.r, n, S.grad);
  double worst = 0.0;
  for (Index i = 0; i < n; ++i) {
    const double engine_term = wide(w.g[i]) / (scaling.c * wide(scaling.D[i])) - S.f[i];
    S.grad[i] = std::abs(S.grad[i] - engine_term);
    worst = std::max(worst, S.grad[i]);
  }
  if (worst <= room) return worst;
  const double eps = kernels::machine_eps<double>();  // of C
  const double eps_x = rules::eps_of(w);              // of x
  std::fill(S.p, S.p + n, 0.0);
  for (Index q = 0; q < S.mc(); ++q) {
    if (std::abs(S.r[q]) == S.cap[q]) continue;  // exact
    double size = 0.0;
    for (Index i = 0; i < n; ++i) size += std::abs(S.C[q][i] * S.x_new[i]);
    size = eps_x * size + eps * std::abs(S.y_new[q] - S.r[q]);
    for (Index i = 0; i < n; ++i) S.p[i] += std::abs(S.C[q][i]) * size;
  }
  worst = 0.0;
  for (Index i = 0; i < n; ++i) {
    worst = std::max(worst, S.grad[i] - settings::ROUNDING * S.p[i]);
  }
  return worst;
}

// The cost of the rows and f'x at x_new.
inline double objective(const SoftRows& S) {
  forces(S);
  double out = 0.0;
  for (Index q = 0; q < S.mc(); ++q) {
    out += 0.5 * S.r[q] * S.r[q];
    if (std::abs(S.r[q]) == S.cap[q]) {  // beyond the limit the cost goes on linearly
      const double y = S.y_new[q];
      out += S.cap[q] * (std::abs(y - clip(y, S.lo[q], S.hi[q])) - S.cap[q]);
    }
  }
  for (Index i = 0; i < S.n(); ++i) out += S.f[i] * S.x_new[i];
  return out;
}

// Take w.x and w.f over and activate the first rows; whether there are hard constraints. warm: w.x
// is a solution or a given start, and the rows outside at it are fitted.
template <class A_>
bool start(const Workspace<A_>& w, const SoftRows& S, const Scaling<typename A_::Entry>& scaling,
           bool warm) {
  bool hard = w.m > 0;
  for (Index i = 0; i < S.n(); ++i) {
    const double lo = wide(w.lb[i]);
    const double hi = wide(w.ub[i]);
    const double d = wide(scaling.D[i]);
    S.f[i] = wide(w.f[i]) / (scaling.c * d);  // exact: powers of two
    const double x = wide(w.x[i]);
    S.x[i] = clip(std::abs(x) < INF ? x : 0.0, lo, hi) * d;  // as start::box_start
    if (lo > -INF || hi < INF) hard = true;
  }
  kernels::gemv(S.C, S.x, S.n(), S.y);
  if (warm) {
    outside(S, S.y);
  } else {
    nearest(S, S.y);
  }
  activate(S, false);
  return hard;
}

// Make f, in the units of the problem, the linear term of the engine.
template <class A_>
void set_linear_term(const Workspace<A_>& w, const double* f, Index n,
                     const Scaling<typename A_::Entry>& scaling) {
  using T = typename A_::Entry;
  for (Index i = 0; i < n; ++i) {
    w.f[i] = static_cast<T>(f[i] * scaling.c * wide(scaling.D[i]));
  }
}

// S.x as the point of the engine.
template <class A_>
void set_point(const Workspace<A_>& w, const SoftRows& S,
               const Scaling<typename A_::Entry>& scaling) {
  using T = typename A_::Entry;
  for (Index i = 0; i < S.n(); ++i) w.x[i] = static_cast<T>(S.x[i] / wide(scaling.D[i]));
}

// Make S.x, a feasible point, the result of a solve that was stopped, and measure it there. The
// rows outside at S.x are fitted, so the residuals are those of the soft problem.
template <class A_, class T>
void end_at_base(const Factor<T>& H, const Workspace<A_>& w, const SoftRows& S, const Params& p,
                 const Scaling<T>& scaling, const measure::Output<T>& out,
                 refinement::Report& report) {
  std::copy(S.x, S.x + S.n(), S.x_new);
  std::copy(S.y, S.y + S.mc(), S.y_new);
  outside(S, S.y);
  activate(S, false);
  set_linear_term(w, S.tilted, S.n(), scaling);
  metric::load_triangle(H, read_only(S.R.W));
  face::invalidate(w);
  set_point(w, S, scaling);
  std::copy(w.f, w.f + w.n1, w.fk);
  driver::settle(H, w, 0.0, p, false);
  engine::finalize(H, w, 0.0, false);
  report.has_cert = measure::write_outputs(w, scaling, false, out);
  report.measures = measure::residuals(H, w, scaling);
  w.cnt[workspace::STOPPED_INFEASIBLE] = 0;
}

// The report of the soft problem, and the proximal weights for the fit that H holds at the end.
struct Solution {
  refinement::Report report;
  prox::Weights weights;
};

// Solve with the soft rows S from w.x (the arguments of refinement::minimize_refined). H is a
// triangular metric of the solver's own: every step loads the rows fitted into it.
template <class A_, class T>
Solution minimize(const Factor<T>& H, const Workspace<A_>& w, const SoftRows& S,
                  const prox::Policy& policy, const Params& p, const Scaling<T>& scaling,
                  const measure::Output<T>& out, const refinement::Tolerances& wanted, bool warm) {
  const Index n = S.n();
  // x is feasible: the base of the next line search, so the objective never rises
  const bool hard = start(w, S, scaling, warm);
  if (!hard) newton(w, S, p, policy.proximal_limit, warm);
  set_point(w, S, scaling);
  bool based = !hard || (warm && rules::feasible(w, p.tol_primal));
  refinement::Counts counts{};
  double unit = 1.0;
  engine::Status code = engine::MAX_ITER;
  refinement::Report report = refinement::no_report();
  report.code = code;
  prox::Weights weights{0.0, 0.0, 0.0};
  double dual = INF;
  for (Index pass = 0; pass < policy.proximal_limit; ++pass) {
    set_linear_term(w, S.tilted, n, scaling);
    metric::load_triangle(H, read_only(S.R.W));
    face::invalidate(w);
    const prox::Choice choice = prox::choose_weights(H, policy, unit, false, w.perm, w.W);
    weights = choice.weights;
    unit = choice.unit;
    const Index limit = weights.first > 0.0 ? policy.proximal_limit : policy.limit;
    report = refinement::minimize_refined(H, w, weights, p, limit, scaling, out, wanted);
    refinement::add(counts, report.counts);
    code = report.code;
    dual = report.measures.dual;
    for (Index i = 0; i < n; ++i) S.x_new[i] = wide(out.x[i]);
    kernels::gemv(S.C, S.x_new, n, S.y_new);
    if (code == engine::UNBOUNDED) {  // with the rows fitted now: go there, then along the ray
      double moved = 1.0;
      if (based) {
        moved = toward_new(S);
      } else {
        take_new(S);
      }
      for (Index i = 0; i < n; ++i) S.p[i] = wide(out.cert[i]);
      const double t = search(S, INF);
      if (t == INF) break;
      advance(S, t);
      outside(S, S.y);
      if (moved == 0.0 && t == 0.0 && are_active(S)) {  // nothing changes: no ray
        if (S.fresh[0] != 0) {
          code = engine::NUMERICAL_ERROR;
          break;
        }
        repair(S);  // updates may have let the factor drift
        code = engine::MAX_ITER;
        continue;
      }
    } else if (code == engine::OPTIMAL || code == engine::SUBOPTIMAL) {
      const double enough = wanted.dual + wanted.rel * report.measures.dual_scale;
      dual += gradient_error(w, S, scaling, enough - dual);
      if (dual <= enough) break;
      outside(S, S.y_new);
      const bool settled = are_active(S);
      if (!settled && !based) {
        take_new(S);
      } else if (settled || toward_new(S) == 0.0) {  // only the factor may have drifted
        if (S.fresh[0] != 0) {
          code = engine::SUBOPTIMAL;
          break;
        }
        repair(S);
        code = engine::MAX_ITER;
        continue;
      }
    } else if (code == engine::MAX_ITER && w.cnt[workspace::EV_SOLVES] < p.max_solves) {
      // the engine came to no end with these rows, often few: go on from where it got to
      if (report.measures.violation > p.tol_primal) break;
      if (based) {
        toward_new(S);
      } else {
        take_new(S);
      }
      outside(S, S.y);
      if (are_active(S)) break;
    } else {
      break;
    }
    based = true;
    code = engine::MAX_ITER;   // if no step is left
    set_point(w, S, scaling);  // feasible: on the segment between feasible points
    outside(S, S.y);
    activate(S, false);
  }
  if (based && (engine::stopped(code) || code == engine::NUMERICAL_ERROR)) {
    // x_new solves the fit of some rows: go toward it only as far as the objective falls
    if (report.measures.violation <= p.tol_primal) toward_new(S);
    end_at_base(H, w, S, p, scaling, out, report);
    dual = report.measures.dual;
    report.code = code;  // of the certificate, which is new
  }
  set_linear_term(w, S.f, n, scaling);
  report.measures.dual = dual;
  report.measures.objective = objective(S);
  report.has_cert = report.has_cert && code == report.code;
  report.code = code;
  report.counts = counts;
  return {report, weights};
}

}  // namespace nppro::soft
