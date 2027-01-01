// Pure decision rules of the active-set loop: the port of nppro/core/rules.py.
//
// The residuals, the ratio tests, the activation of blocking constraints and the release of wrongly
// signed ones, and the virtual perturbation at degenerate points. The reference gives the reasons.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "data.hpp"
#include "face.hpp"
#include "kernels.hpp"
#include "metric.hpp"
#include "settings.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::rules {

using settings::INF;
using workspace::DEP_BLOCKED;
using workspace::DEP_MEASURED;
using workspace::DEP_NONE;
using workspace::FIXED;
using workspace::FREE;
using workspace::K;
using workspace::LOWER;
using workspace::NF;
using workspace::UPPER;

template <class A_>
constexpr double eps_of(const Workspace<A_>&) {
  return wide(std::numeric_limits<typename A_::Entry>::epsilon());
}

template <class T>
double norm_inf(const T* v, Index n) {
  T out = T(0);
  for (Index i = 0; i < n; ++i) out = std::max(out, std::abs(v[i]));
  return wide(out);
}

// ---------------------------------------------------------------------------- the residuals

// The multiplier of every constraint into w.mu, from the reduced gradient w.tmp.
template <class A_>
void multipliers(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  for (Index k = 0; k < n1 + w.m; ++k) w.mu[k] = T(0);
  for (Index i = 0; i < n1; ++i) {
    if (w.ws[i] != FREE) w.mu[i] = -w.tmp[i];
  }
  for (Index q = 0; q < w.cnt[K]; ++q) w.mu[n1 + w.rows[q]] = w.lam[q];
}

template <class A_>
double free_residual_norm(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  T out = T(0);
  for (Index r = 0; r < w.cnt[NF]; ++r) out = std::max(out, std::abs(w.tmp[w.perm[r]]));
  return wide(out);
}

// The part of the duality gap that the free residual makes, and its rounding floor.
struct Gap {
  double gap, floor;
};

template <class A_>
Gap free_gap(const Workspace<A_>& w, double phi_floor) {
  double out = 0.0;
  double size = 0.0;
  double xsum = 0.0;
  for (Index r = 0; r < w.cnt[NF]; ++r) {
    const Index i = w.perm[r];
    out += wide(w.x[i] * w.tmp[i]);
    size += wide(std::abs(w.x[i] * w.tmp[i]));
    xsum += wide(std::abs(w.x[i]));
  }
  return {out, kernels::rounding_gamma(w.cnt[NF], eps_of(w)) * size + xsum * phi_floor};
}

template <class H_>
double matrix_row_norm(const H_& H, double rho) {
  double out = 0.0;
  for (Index i = 0; i < metric::rows(H); ++i) out = std::max(out, metric::row_norm1(H, i, rho));
  return out;
}

// Bound on the rounding error of the reduced gradient, by norms.
template <class A_>
double residual_floor(const Workspace<A_>& w, double hnorm, double anorm, Index extra,
                      double offset) {
  double lam1 = 0.0;
  for (Index q = 0; q < w.cnt[K]; ++q) lam1 += wide(std::abs(w.lam[q]));
  const double size = hnorm * norm_inf(w.x, w.n1) + norm_inf(w.fk, w.n1) + anorm * lam1 + offset;
  return kernels::rounding_gamma(w.n1 + w.cnt[K] + 1 + extra, eps_of(w)) * size;
}

// The same bound of the free residual by components.
template <class H_, class A_>
double residual_floor_free(const H_& H, const Workspace<A_>& w, double rho) {
  double out = 0.0;
  metric::prepare_abs(H, w.x);
  for (Index r = 0; r < w.cnt[NF]; ++r) {
    const Index i = w.perm[r];
    double s = wide(std::abs(w.fk[i])) + rho * wide(std::abs(w.x[i]));
    if (i < metric::rows(H)) s = metric::row_abs_dot(H, i, w.x, s);
    s += data::column_abs_dot(w.A, i, w.rows, w.lam, w.cnt[K]);
    out = std::max(out, s);
  }
  return kernels::rounding_gamma(w.n1 + w.cnt[K] + 1 + metric::extra_terms(H), eps_of(w)) * out;
}

// f - C'Gd in double precision: the linear term of the problem as a QP.
template <class H_>
class LinearTerm {
 public:
  using T = typename H_::Entry;
  LinearTerm(const H_& H, const T* f) : f_(f), target_(metric::fit_target(H)) {}
  double operator[](Index i) const {
    return wide(f_[i]) - (i < target_.size ? wide(target_[i]) : 0.0);
  }

 private:
  const T* f_;
  Vector<const T> target_;
};

template <class H_>
double linear_norm(const H_& H, const typename H_::Entry* f, Index n) {
  const LinearTerm<H_> linear(H, f);
  double out = 0.0;
  for (Index i = 0; i < n; ++i) out = std::max(out, std::abs(linear[i]));
  return out;
}

// f'x and x'Hx of the problem as a QP, from w.g = H x + f.
struct Terms {
  double linear, quadratic;
};

template <class H_, class A_>
Terms objective_terms(const H_& H, const Workspace<A_>& w, const typename A_::Entry* f, Index n) {
  const LinearTerm<H_> linear(H, f);
  Terms out{0.0, 0.0};
  for (Index i = 0; i < n; ++i) {
    const double fi = linear[i];
    out.linear += fi * wide(w.x[i]);
    out.quadratic += (wide(w.g[i]) - fi) * wide(w.x[i]);
  }
  return out;
}

template <class H_, class A_>
double objective_scale(const H_& H, const Workspace<A_>& w, Index n) {
  const Terms t = objective_terms(H, w, w.fk, n);
  return std::max(std::abs(t.linear), std::abs(t.quadratic));
}

// -------------------------------------------------------------------------------- releases

// By how much the multiplier of an active constraint has the wrong sign.
template <class T>
double wrong_sign(std::int8_t code, T mu) {
  if (code == LOWER) return wide(mu);
  if (code == UPPER) return wide(-mu);
  return 0.0;
}

// The largest wrong-sign multiplier over the constraints k0 <= k < k1.
template <class A_>
double chopped_residual(const Workspace<A_>& w, Index k0, Index k1) {
  double out = 0.0;
  for (Index k = k0; k < k1; ++k) out = std::max(out, wrong_sign(w.ws[k], w.mu[k]));
  return out;
}

// Release those whose multiplier is wrong by more than tol; their number.
template <class A_>
Index release(const Workspace<A_>& w, Index k0, Index k1, double tol) {
  Index count = 0;
  for (Index k = k0; k < k1; ++k) {
    if (!(wrong_sign(w.ws[k], w.mu[k]) > tol)) continue;
    wset::set_code(w, k, FREE);
    ++count;
  }
  return count;
}

// Release the constraint with the largest wrong-sign multiplier above tol; 1 if there is one.
template <class A_>
Index release_one(const Workspace<A_>& w, double tol) {
  double best = tol;
  Index pick = -1;
  for (Index k = 0; k < w.n1 + w.m; ++k) {
    const double v = wrong_sign(w.ws[k], w.mu[k]);
    if (v > best) {
      best = v;
      pick = k;
    }
  }
  if (pick < 0) return 0;
  wset::set_code(w, pick, FREE);
  return 1;
}

// The state of the engine that release_constraints decides on.
struct Residuals {
  double thresh;          // of a dual quantity
  double phi;             // the free residual
  bool phi_ok;            // the face is minimized
  double beta_x, beta_a;  // the largest wrong-sign multipliers of the variables and of the rows
};

// Whether an active row's motion is the error of the direction: it never blocks.
constexpr bool ignored(std::int8_t dep) { return dep == DEP_MEASURED; }

// The side at which constraint k is tied at the current point (-1, +1; 0: not tied). kappa and
// equalities are never tied.
template <class A_>
int tied_side(const Workspace<A_>& w, Index k, double tol) {
  const Index n1 = w.n1;
  if (k == n1 - 1 || w.lo[k] == w.hi[k]) return 0;
  std::int8_t code = w.ws[k];
  if (code == FREE) {
    code = wset::at_bound(w.val[k], w.lo[k], w.hi[k], tol);
  } else if (k < n1 || w.rpos[k - n1] >= 0 || ignored(w.dep[k - n1])) {
    return 0;  // it has a multiplier, or its rate is the error of the direction
  }
  return code == LOWER ? -1 : (code == UPPER ? 1 : 0);
}

template <class A_>
bool any_tied(const Workspace<A_>& w, double tol) {
  for (Index k = 0; k < w.n1 + w.m; ++k) {
    if (tied_side(w, k, tol) != 0) return true;
  }
  return false;
}

// Release constraints if the rule says so: proportioning by family, or at a degenerate point (some
// constraint is tied there) one at a time at a face minimizer. degenerate: known to be one. early:
// a release before the face is minimized is allowed. Returns their number.
template <class A_>
Index release_constraints(const Workspace<A_>& w, const Params& p, const Residuals& at,
                          bool degenerate, bool early) {
  const bool proportion = early && !degenerate;
  const bool x =
      at.beta_x > at.thresh && (at.phi_ok || (proportion && settings::GAMMA * at.phi < at.beta_x));
  const bool a =
      at.beta_a > at.thresh && (at.phi_ok || (proportion && settings::GAMMA * at.phi < at.beta_a));
  if (!x && !a) return 0;
  if (degenerate || any_tied(w, p.tol_primal)) {
    return at.phi_ok ? release_one(w, at.thresh) : 0;
  }
  Index count = 0;
  if (x) count += release(w, 0, w.n1, at.thresh);
  if (a) count += release(w, w.n1, w.n1 + w.m, at.thresh);
  return count;
}

// ----------------------------------------------------------------------- values and activities

// Set the value of constraint k: x_k (g and y follow) or y_j.
template <class H_, class A_>
void move_to(const H_& H, const Workspace<A_>& w, double rho, Index k, typename A_::Entry value) {
  using T = typename A_::Entry;
  const T delta = value - w.val[k];
  if (delta == T(0)) return;
  w.val[k] = value;
  if (k >= w.n1) return;
  if (k < metric::rows(H)) {
    metric::column_axpy(H, k, delta, w.g);
    w.g[k] = static_cast<T>(wide(w.g[k]) + wide(delta) * rho);
  }
  const Index end = data::col_end(w.A, k);
  for (Index p = data::col_begin(w.A, k); p < end; ++p) {
    const Index j = data::col_row(w.A, k, p);
    if (w.rpos[j] < 0) w.y[j] += delta * data::col_val(w.A, k, p);
  }
}

// y = A x
template <class A_>
void row_activity(const Workspace<A_>& w) {
  data::mul(w.A, static_cast<const typename A_::Entry*>(w.x), w.n1, w.y);
}

// Largest violation of the rows by y = A x beyond rounding, relative to the bound. A row with a
// price (w.cap, while a penalized problem is predicted) may be violated.
template <class A_>
double row_violation(const Workspace<A_>& w, const typename A_::Entry* y) {
  using T = typename A_::Entry;
  const double eps = eps_of(w);
  double out = 0.0;
  for (Index j = 0; j < w.m; ++j) {
    const T lo = w.lbA[j];
    const T hi = w.ubA[j];
    double v = 0.0;
    double scale = 1.0;
    if (y[j] < lo) {
      v = wide(lo - y[j]);
      scale = std::max(scale, wide(std::abs(lo)));
    } else if (y[j] > hi) {
      v = wide(y[j] - hi);
      scale = std::max(scale, wide(std::abs(hi)));
    }
    if (!(v > 0.0) || wide(w.cap[j]) < INF) continue;
    const double size = data::row_dot_abs0(w.A, j, w.x, w.n1).size;
    out = std::max(out, std::max(0.0, v - settings::ROUNDING * eps * size) / scale);
  }
  return out;
}

// Whether x satisfies every row to within tol; y is computed anew.
template <class A_>
bool feasible(const Workspace<A_>& w, double tol) {
  row_activity(w);
  return row_violation(w, w.y) <= tol;
}

// Whether every active row is on its bound to within tol, beyond rounding; y = A x.
template <class A_>
bool rows_hold(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  const double eps = eps_of(w);
  for (Index j = 0; j < w.m; ++j) {
    const std::int8_t code = w.ws[w.n1 + j];
    if (code == FREE) continue;
    const T bound = code == UPPER ? w.ubA[j] : w.lbA[j];
    const double size = data::row_dot_abs0(w.A, j, w.x, w.n1).size;
    const double room = wset::margin(tol, bound) + settings::ROUNDING * eps * size;
    if (!(wide(std::abs(w.y[j] - bound)) <= room)) return false;
  }
  return true;
}

// Whether x satisfies all constraints to within tol, whatever rounding hides.
template <class A_>
bool surely_feasible(const Workspace<A_>& w, const typename A_::Entry* x, double tol) {
  const Index n = w.n1 - 1;
  for (Index i = 0; i < n; ++i) {
    if (!(w.lb[i] <= x[i] && x[i] <= w.ub[i])) return false;
  }
  const double eps = eps_of(w);
  for (Index j = 0; j < w.m; ++j) {
    const auto [y, size] = data::row_dot_abs0(w.A, j, x, n);
    const double error = settings::ROUNDING * eps * size;
    const double lo = wide(w.lbA[j]), hi = wide(w.ubA[j]);
    if (std::abs(lo) < INF && !(lo - y + error <= tol * std::max(1.0, std::abs(lo)))) return false;
    if (std::abs(hi) < INF && !(y - hi + error <= tol * std::max(1.0, std::abs(hi)))) return false;
  }
  return true;
}

// Keep x in w.safe if it satisfies the rows (one product with A, in dy).
template <class A_>
void keep_feasible(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  if (w.x[w.n1 - 1] != T(0)) return;  // Phase I: kappa still carries the violation
  data::mul(w.A, static_cast<const T*>(w.x), w.n1, w.dy);
  if (!(row_violation(w, w.dy) <= tol)) return;
  for (Index i = 0; i < w.n1; ++i) w.safe[i] = w.x[i];
}

// Shorten the step from x0 to x until no row misses its bounds by more than room (relative, as in
// row_violation; it holds at x0). Needs y = A x and keeps it.
template <class A_>
void shorten(const Workspace<A_>& w, const typename A_::Entry* x0, double room) {
  using T = typename A_::Entry;
  data::mul(w.A, x0, w.n1, w.dy);
  double t = 1.0;
  for (Index j = 0; j < w.m; ++j) {
    const T move = w.y[j] - w.dy[j];
    const bool up = move > T(0);
    const T bound = up ? w.ubA[j] : w.lbA[j];
    const T over = up ? w.y[j] - bound : bound - w.y[j];
    if (!(over > T(0)) || move == T(0)) continue;  // a row that does not move ends no step
    const double slack = room * std::max(1.0, std::abs(wide(bound)));
    if (wide(over) > slack) {
      const T left = up ? bound - w.dy[j] : w.dy[j] - bound;
      t = std::min(t, std::max(0.0, (wide(left) + slack) / std::abs(wide(move))));
    }
  }
  for (Index i = 0; i < w.n1; ++i) {
    w.x[i] = static_cast<T>(wide(x0[i]) + t * wide(w.x[i] - x0[i]));
  }
  row_activity(w);
}

// Make x feasible if it left the rows: back on the segment to the feasible w.safe.
template <class A_>
bool pull_back(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  const auto finite = [](T v) { return std::abs(wide(v)) < INF; };
  if (!std::all_of(w.x, w.x + w.n1, finite)) {  // left by a solve that broke down
    std::copy(w.safe, w.safe + w.n1, w.x);
    row_activity(w);
    return true;
  }
  row_activity(w);
  if (row_violation(w, w.y) <= tol) return false;
  shorten(w, static_cast<const T*>(w.safe), 0.0);
  return true;
}

// Whether the objective 1/2 x'Hx + f'x, penalties included, is lower at x than at x0: the gradient
// halfway times the step. Scratch: g, tmp, dy.
template <class H_, class A_>
bool lowers(const H_& H, const Workspace<A_>& w, const typename A_::Entry* x0) {
  using T = typename A_::Entry;
  for (Index i = 0; i < w.n1; ++i) w.tmp[i] = static_cast<T>(0.5 * wide(w.x[i] + x0[i]));
  metric::gradient_term(H, static_cast<const T*>(w.tmp), w.g);
  double change = 0.0;
  for (Index i = 0; i < w.n1 - 1; ++i) {
    double gi = wide(w.f[i]);
    if (i < metric::rows(H)) gi += wide(w.g[i]);
    change += gi * (wide(w.x[i]) - wide(x0[i]));
  }
  data::mul(w.A, static_cast<const T*>(w.x), w.n1, w.y);
  data::mul(w.A, x0, w.n1, w.dy);
  const auto miss = [&](Index j, T y) {
    return std::max({wide(w.lbA[j] - y), wide(y - w.ubA[j]), 0.0});
  };
  for (Index j = 0; j < w.m; ++j) {
    if (wide(w.cap[j]) < INF) change += wide(w.cap[j]) * (miss(j, w.y[j]) - miss(j, w.dy[j]));
  }
  return change < 0.0;
}

// The direction of every constraint into dv: 0 for the face, and below the rounding of A_j d.
template <class A_>
void directions(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const Index nF = w.cnt[NF];
  const double own = settings::ROUNDING * eps_of(w);
  for (Index i = 0; i < w.n1; ++i) w.dv[i] = T(0);
  for (Index r = 0; r < nF; ++r) w.dv[w.perm[r]] = w.d[r];
  for (Index j = 0; j < w.m; ++j) {
    w.dy[j] = T(0);
    if (w.rpos[j] >= 0) continue;
    const auto row = data::row_dot_gather_abs(w.A, j, w.perm, w.d, nF);
    w.dy[j] = std::abs(row.s) <= own * row.size ? T(0) : static_cast<T>(row.s);
  }
}

// ----------------------------------------------------------------------------- the ratio test

// Step at which a constraint moving at rate s reaches a bound relaxed by relax max(1, |bound|).
template <class T>
double breakpoint_of(T value, T lo, T hi, T s, double relax) {
  double a = 0.0;
  if (s < T(0)) {
    if (wide(lo) == -INF) return INF;
    a = (wide(lo) - wset::margin(relax, lo) - wide(value)) / wide(s);
  } else {
    if (wide(hi) == INF) return INF;
    a = (wide(hi) + wset::margin(relax, hi) - wide(value)) / wide(s);
  }
  return a > 0.0 ? a : 0.0;
}

// Whether a tied constraint (side != 0) moves at a noise rate; never with floor < 0.
template <class T>
bool quiet(T side, T s, double floor) {
  return floor >= 0.0 && side != T(0) && wide(std::abs(s)) <= floor;
}

// What was measured about constraint k, if it is a row.
template <class A_>
std::int8_t dep_of(const Workspace<A_>& w, Index k) {
  return k >= w.n1 ? w.dep[k - w.n1] : DEP_NONE;
}

// Whether the moving constraint k can limit the step.
template <class A_>
bool limits(const Workspace<A_>& w, Index k, double floor) {
  const bool blocks = w.ws[k] == FREE || !ignored(dep_of(w, k));
  return blocks && !quiet(w.vside[k], w.dv[k], floor);
}

struct Breakpoint {
  double step;
  Index k;  // the constraint, -1 if there is none
};

// Harris ratio test over the moving constraints, dv from directions(). floor: rate_floor().
template <class A_>
Breakpoint ratio_test(const Workspace<A_>& w, double tol, double floor) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index nk = n1 + w.m;
  double alpha_max = INF;
  for (Index k = 0; k < nk; ++k) {
    const T s = w.dv[k];
    if (s == T(0)) continue;
    const std::int8_t c = w.ws[k];
    if ((c == LOWER && s > T(0)) || (c == UPPER && s < T(0))) {
      wset::set_code(w, k, FREE);  // a dependent row leaves its bound into the feasible side
    }
    if (!limits(w, k, floor)) continue;
    const double relax = k >= n1 ? tol : 0.0;
    alpha_max = std::min(alpha_max, breakpoint_of(w.val[k], w.lo[k], w.hi[k], s, relax));
  }
  Breakpoint out{INF, -1};
  if (alpha_max == INF) return out;
  T best = T(0);
  for (Index k = 0; k < nk; ++k) {
    const T s = w.dv[k];
    if (s == T(0) || !limits(w, k, floor)) continue;
    const double a = breakpoint_of(w.val[k], w.lo[k], w.hi[k], s, 0.0);
    if (a <= alpha_max && std::abs(s) > best) {
      best = std::abs(s);
      out = {a, k};
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------- the step

// 1/2 x'(H + rho I)x + fk'x, from the gradient
template <class A_>
double objective(const Workspace<A_>& w) {
  double obj = 0.0;
  for (Index i = 0; i < w.n1; ++i) obj += 0.5 * wide(w.fk[i] + w.g[i]) * wide(w.x[i]);
  return obj;
}

// The stall test of every step.
inline bool made_progress(double decrease, double obj, double tol) {
  return decrease > wset::margin(tol, obj);
}

// Advance the constraints and g along the direction; whether the objective fell.
template <class H_, class A_>
bool step(const H_& H, const Workspace<A_>& w, double length, double tol) {
  using T = typename A_::Entry;
  const Index nF = w.cnt[NF];
  const Index nh = metric::rows(H);
  const double obj = objective(w);
  double gd = 0.0;
  double dhd = 0.0;
  for (Index r = 0; r < nF; ++r) {
    gd += wide(w.g[w.perm[r]] * w.d[r]);
    if (nh > 0) dhd += wide(w.d[r] * w.hd[r]);
  }
  const bool progress = made_progress(-(length * gd + 0.5 * length * length * dhd), obj, tol);
  const auto advance = [length](T& value, double rate) {
    value = static_cast<T>(wide(value) + length * rate);
  };
  for (Index k = 0; k < w.n1 + w.m; ++k) advance(w.val[k], wide(w.dv[k]));
  if (nh == 0) return progress;
  for (Index r = 0; r < nF; ++r) advance(w.g[w.perm[r]], wide(w.hd[r]));
  metric::prepare_gather(H, w.perm, w.d, nF);
  for (Index i = 0; i < nh; ++i) {
    if (w.pos[i] < 0) advance(w.g[i], metric::row_gather_dot(H, i, w.perm, w.d, nF, 0.0));
  }
  return progress;
}

// Constraint k joins the working set at the bound code, its value snapped to it.
template <class H_, class A_>
void snap_active(const H_& H, const Workspace<A_>& w, double rho, Index k, std::int8_t code) {
  move_to(H, w, rho, k, code == LOWER ? w.lo[k] : w.hi[k]);
  wset::set_code(w, k, code);
}

// Activate the constraints that reached a bound in a blocked step, arg in any case; their number.
template <class H_, class A_>
Index activate(const H_& H, const Workspace<A_>& w, double rho, Index arg, double tol,
               double floor) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  Index count = 0;
  for (Index k = 0; k < n1 + w.m; ++k) {
    const T s = w.dv[k];
    if (s == T(0)) continue;
    const T lo = w.lo[k];
    const T hi = w.hi[k];
    const std::int8_t c = w.ws[k];
    if (c != FREE) {  // a dependent active row: only as the blocking constraint
      if (k == arg && !ignored(w.dep[k - n1])) {
        w.val[k] = c == UPPER || (c == FIXED && s > T(0)) ? hi : lo;
        w.dep[k - n1] = DEP_BLOCKED;
        ++count;
      }
      continue;
    }
    std::int8_t code = FREE;
    if (k == arg) {  // at the bound it moves toward, wherever it is
      if (s < T(0) && wide(lo) > -INF) {
        code = LOWER;
      } else if (s > T(0) && wide(hi) < INF) {
        code = UPPER;
      }
    } else if (!quiet(w.vside[k], s, floor)) {  // a tie
      code = wset::toward(w.val[k], lo, hi, s, tol);
    }
    if (code == FREE) continue;
    snap_active(H, w, rho, k, code);
    ++count;
  }
  return count;
}

// ------------------------------------------------------------------- the virtual perturbation

// Distinct, deterministic virtual slack of constraint k in [1, 2).
inline double virtual_slack(Index k) { return 1.0 + kernels::scattered(k); }

// The side at which constraint k is tied (tied_side). It then leaves the working set.
template <class A_>
int tie(const Workspace<A_>& w, Index k, double tol) {
  const int side = tied_side(w, k, tol);
  if (side != 0 && w.ws[k] != FREE) wset::set_code(w, k, FREE);
  return side;
}

// Give every constraint tied at the current point a virtual slack; their number.
template <class A_>
Index enter_virtual(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  Index count = 0;
  for (Index k = 0; k < w.n1 + w.m; ++k) {
    const int side = tie(w, k, tol);
    w.vside[k] = static_cast<T>(side);
    if (side == 0) continue;
    w.vslack[k] = static_cast<T>(virtual_slack(k));
    ++count;
  }
  return count;
}

// Tie the constraints that came to sit at a bound inside the virtual problem, one level down.
template <class A_>
void join_virtual(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  const Index nk = w.n1 + w.m;
  double smallest = 1.0;
  for (Index k = 0; k < nk; ++k) {
    if (w.vside[k] != T(0) && w.ws[k] == FREE && w.vslack[k] > T(0)) {
      smallest = std::min(smallest, wide(w.vslack[k]));
    }
  }
  for (Index k = 0; k < nk; ++k) {
    if (w.vside[k] != T(0)) continue;
    const int side = tie(w, k, tol);
    if (side == 0) continue;
    w.vside[k] = static_cast<T>(side);
    w.vslack[k] = static_cast<T>(settings::VIRTUAL_LEVEL * smallest * virtual_slack(k));
  }
}

template <class A_>
void leave_virtual(const Workspace<A_>& w) {
  for (Index k = 0; k < w.n1 + w.m; ++k) w.vside[k] = 0;
}

// Under the virtual perturbation, the rate of a tied constraint that is noise; else -1.
template <class A_>
double rate_floor(const Workspace<A_>& w, bool is_virtual) {
  if (!is_virtual) return -1.0;
  return settings::ROUNDING * eps_of(w) * norm_inf(w.dv, w.n1 + w.m);
}

// The tied constraint that the direction reaches first in virtual slack; an equality row outside
// the factor that moves comes before any, at 0.
template <class A_>
Breakpoint virtual_ratio(const Workspace<A_>& w, double floor) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  Breakpoint out{INF, -1};
  T fastest = T(0);
  for (Index j = 0; j < w.m; ++j) {
    const T rate = std::abs(w.dv[n1 + j]);
    if (w.ws[n1 + j] == FIXED && w.rpos[j] < 0 && rate > fastest && !ignored(w.dep[j])) {
      fastest = rate;
      out = {0.0, n1 + j};
    }
  }
  if (out.k >= 0) return out;
  for (Index k = 0; k < n1 + w.m; ++k) {
    const T side = w.vside[k];
    if (side == T(0) || w.ws[k] != FREE) continue;
    const T r = side * w.dv[k];
    if (!(wide(r) > floor)) continue;
    const double a = wide(w.vslack[k] / r);
    if (a < out.step) out = {a, k};
  }
  return out;
}

// Advance the virtual slacks by tau along dv and activate arg at its bound.
template <class H_, class A_>
void virtual_step(const H_& H, const Workspace<A_>& w, double rho, Index arg, double tau) {
  using T = typename A_::Entry;
  for (Index k = 0; k < w.n1 + w.m; ++k) {
    const T side = w.vside[k];
    if (side == T(0) || w.ws[k] != FREE || k == arg) continue;
    const double s = wide(w.vslack[k]) - tau * wide(side) * wide(w.dv[k]);
    w.vslack[k] = s > 0.0 ? static_cast<T>(s) : T(0);
  }
  if (w.ws[arg] == FIXED) {  // an equality row: tau = 0, nothing moves
    w.dep[arg - w.n1] = DEP_BLOCKED;
    return;
  }
  const T side = w.vside[arg];
  w.vside[arg] = T(0);
  w.vslack[arg] = T(0);
  snap_active(H, w, rho, arg, side < T(0) ? LOWER : UPPER);
  // it blocked a step: if dependent, it is tried once more
  if (arg >= w.n1) w.dep[arg - w.n1] = DEP_BLOCKED;
}

}  // namespace nppro::rules
