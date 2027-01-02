// The active-set loop, one routine for QP, LP and the LP of Phase I: the port of
// nppro/core/engine.py, which explains it.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "certificate.hpp"
#include "cycle.hpp"
#include "data.hpp"
#include "face.hpp"
#include "journal.hpp"
#include "metric.hpp"
#include "path.hpp"
#include "rules.hpp"
#include "settings.hpp"
#include "workspace.hpp"

namespace nppro::engine {

using settings::INF;
using workspace::ITER;
using workspace::K;
using workspace::NF;
using workspace::STALL;

enum Status : int {
  CONTINUE = -1,  // step() only: no exit
  OPTIMAL = 0,
  MAX_ITER = 1,
  NUMERICAL_ERROR = 2,
  INFEASIBLE = 3,
  UNBOUNDED = 4,
  TIME_LIMIT = 5,
  INTERRUPTED = 6,
  SUBOPTIMAL = 7,  // refinement only: optimal, but the residuals miss the tolerances
};

// Whether a limit or the user ended the run.
constexpr bool stopped(Status s) { return s == MAX_ITER || s == TIME_LIMIT || s == INTERRUPTED; }

// g = (H + rho I) x + fk
template <class H_, class A_>
void recompute_gradient(const H_& H, const Workspace<A_>& w, double rho) {
  using T = typename A_::Entry;
  const Index nh = metric::rows(H);
  metric::gradient_term(H, w.x, w.g);
  for (Index i = 0; i < nh; ++i) {
    w.g[i] = static_cast<T>(wide(w.g[i]) + rho * wide(w.x[i]) + wide(w.fk[i]));
  }
  for (Index i = nh; i < w.n1; ++i) w.g[i] = w.fk[i];
}

// Exact gradient and exact y = A x from x.
template <class H_, class A_>
void refresh(const H_& H, const Workspace<A_>& w, double rho) {
  recompute_gradient(H, w, rho);
  rules::row_activity(w);
}

// The multipliers of the result, from the exact gradient w.g.
template <class A_>
void output_multipliers(const Workspace<A_>& w, bool optimal) {
  using T = typename A_::Entry;
  for (Index j = 0; j < w.m; ++j) w.lam_A[j] = T(0);
  if (optimal) {
    for (Index q = 0; q < w.cnt[K]; ++q) w.lam_A[w.rows[q]] = w.lam[q];
  }
  const Index n = w.n1 - 1;
  for (Index i = 0; i < n; ++i) w.lam_x[i] = w.g[i];
  data::mul_t_add(w.A, static_cast<const T*>(w.lam_A), n, w.lam_x);
  for (Index i = 0; i < n; ++i) w.lam_x[i] = w.ws[i] == workspace::FREE ? T(0) : -w.lam_x[i];
}

template <class H_, class A_>
void finalize(const H_& H, const Workspace<A_>& w, double rho, bool optimal) {
  recompute_gradient(H, w, rho);
  output_multipliers(w, optimal);
}

// The threshold of a dual quantity of size scale.
inline double dual_threshold(const Params& p, double scale) {
  return p.tol_dual + p.tol_rel * scale;
}

struct Step {
  Status status;  // CONTINUE, or the exit
  bool progress;  // the objective fell
  bool blocked;   // constraints were activated
  double length;  // -1: a refinement that a constraint would block; nothing moved
};

// One step from the Newton direction of the face: the projected path, or a ratio-test step.
template <class H_, class A_>
Step step(const H_& H, const Workspace<A_>& w, double rho, const Params& p, bool is_virtual,
          bool refining) {
  const bool lp = metric::rows(H) == 0;
  const Index capacity = path::row_capacity(w);
  if (!is_virtual && !refining && (w.m == 0 || path::applies(w, capacity))) {
    const auto out = path::search(H, w, rho, p.tol_primal, p.tol_dual, capacity);
    // an LP path that met nothing did not move: the ratio test decides about the ray
    if (!lp || out.activated > 0) return {CONTINUE, out.progress, out.activated > 0, out.length};
  }
  rules::directions(w);
  const double floor = rules::rate_floor(w, is_virtual);
  const auto [alpha, arg] = rules::ratio_test(w, p.tol_primal, floor);
  if (refining && alpha <= 1.0) return {CONTINUE, false, false, -1.0};
  if (lp && alpha == INF) {  // no breakpoint along a descent direction
    const bool ok =
        certificate::fill_ray(w) && certificate::ray_ok(H, w, w.cert, p.tol_primal, p.tol_dual);
    return {ok ? UNBOUNDED : NUMERICAL_ERROR, false, false, 0.0};
  }
  const bool blocked = lp || alpha <= 1.0;
  const double length = blocked ? alpha : 1.0;
  const bool progress = rules::step(H, w, length, p.tol_dual);
  if (blocked) rules::activate(H, w, rho, arg, p.tol_primal, floor);
  return {CONTINUE, progress, blocked, length};
}

// Whether the time is over or the user interrupted. The clock also lets the caller handle a signal.
template <class A_>
Status asked_to_stop(const Workspace<A_>& w, const Params& p) {
  if (!(p.deadline < INF || p.interruptible)) return CONTINUE;
  const double now = p.clock(p.context);
  if (w.cnt[workspace::INTERRUPT] != 0) return INTERRUPTED;
  return now > p.deadline ? TIME_LIMIT : CONTINUE;
}

// Refine the multipliers of a minimized face, whose free residual (w.tmp) is their error, while a
// correction halves it and it is above thresh. Whether they changed.
template <class H_, class A_>
bool refine_multipliers(const H_& H, const Workspace<A_>& w, double thresh) {
  if (w.cnt[K] == 0) return false;
  bool changed = false;
  double error = rules::free_residual_norm(w);
  while (error > thresh) {
    face::correct_multipliers(H, w);
    face::reduced_gradient(w);
    const double now = rules::free_residual_norm(w);
    if (!(now <= error / settings::REFINE_GAIN)) {
      std::copy(w.u, w.u + w.cnt[K], w.lam);
      face::reduced_gradient(w);
      break;
    }
    error = now;
    changed = true;
  }
  if (changed) rules::multipliers(w);
  return changed;
}

enum class Correction { UNMOVED, MOVED, OUTSIDE, BLOCKED };

// Move x onto the bounds of its active rows. The point there is a candidate: x stays where it is if
// the candidate violates a row by more than room (OUTSIDE; the correction is in w.d). A factor that
// does not fit its rows is made from the data again.
template <class H_, class A_>
Correction correct(const H_& H, const Workspace<A_>& w, double rho, double room) {
  const face::Onto found = face::correction(H, w);
  if (found == face::ON_ROWS) return Correction::UNMOVED;
  if (found == face::MISFIT) journal::rescue(w, journal::REBUILD);
  if (found == face::MISFIT &&
      (face::reset(H, w, rho) != face::OK || face::correction(H, w) != face::STEP)) {
    std::fill(w.d, w.d + w.cnt[NF], typename A_::Entry(0));  // no step is better than a wrong one
  }
  auto* x0 = w.dv;
  std::copy(w.x, w.x + w.n1, x0);
  face::shift(w, 1.0);
  rules::row_activity(w);
  if (rules::row_violation(w, w.y) <= room) return Correction::MOVED;
  std::copy(x0, x0 + w.n1, w.x);
  rules::row_activity(w);
  return Correction::OUTSIDE;
}

// The same at the minimizer of a face. A correction that leads out of the feasible set is a step
// like any other: it ends at the first constraint in the way, which joins the working set if the
// objective fell (BLOCKED).
template <class H_, class A_>
Correction restore(const H_& H, const Workspace<A_>& w, double rho, double tol) {
  const double room = std::max(tol, rules::row_violation(w, w.y));
  const Correction how = correct(H, w, rho, room);
  if (how != Correction::OUTSIDE) return how;
  double slope = 0.0;
  for (Index r = 0; r < w.cnt[NF]; ++r) slope += wide(w.g[w.perm[r]]) * wide(w.d[r]);
  rules::directions(w);
  const double floor = rules::rate_floor(w, false);
  const auto [alpha, arg] = rules::ratio_test(w, room, floor);
  const double length = std::min(alpha, 1.0);
  std::copy(w.x, w.x + w.n1, w.tmp);
  face::shift(w, length);
  rules::row_activity(w);
  if (rules::row_violation(w, w.y) > room) {  // a dependent row, which the ratio test ignores
    rules::shorten(w, static_cast<const typename A_::Entry*>(w.tmp), room);
    return Correction::MOVED;
  }
  if (!(length < 1.0 && slope * length < 0.0)) return Correction::MOVED;
  rules::activate(H, w, rho, arg, tol, floor);
  return Correction::BLOCKED;
}

// Minimize 1/2 x'Hx + fk'x (fk'x if H has no rows) from the feasible x and ws.
//
// fresh = false: w.g and w.y are exact. final = false: no finalize() after an optimal run.
// refine: least squares may refine the optimum by Newton steps.
template <class H_, class A_>
Status iterate(const H_& H, const Workspace<A_>& w, double rho, const Params& p, Index max_iter,
               bool fresh, bool final, bool refine) {
  const Index n1 = w.n1;
  const Index m = w.m;
  const bool lp = metric::rows(H) == 0;
  for (const Index c : {ITER, workspace::UPDATES, workspace::REFACTS, STALL}) w.cnt[c] = 0;
  cycle::reset(w);
  if (fresh) refresh(H, w, rho);
  const double fnorm = rules::linear_norm(H, w.fk, n1);
  const double hnorm = rules::matrix_row_norm(H, rho);  // for the rounding floor of the residuals
  const double anorm = data::max_abs(w.A);
  const double eps = rules::eps_of(w);
  bool g_exact = true;
  bool at_min = false;      // x is the minimizer on the current face: no solve needed
  bool last_zero = false;   // the previous step was blocked at length zero
  bool freed = false;       // several constraints were released; no progress since
  bool restored = false;    // the active rows were put back onto their bounds since the last step
  bool is_virtual = false;  // the tied constraints block by virtual slacks
  Index restores = 0;
  Index same_face = 0;       // full Newton steps without a change of the working set
  Index early = 0;           // releases since the last minimized face: at most n' + m in a row
  double floor_phi = INF;    // phi of the last refinement below the rounding floor
  double last_refine = INF;  // the last refining Newton step on this face
  Status status = MAX_ITER;
  for (Index pass = 0; pass < max_iter; ++pass) {
    if (w.cnt[workspace::EV_SOLVES] >= p.max_solves) break;
    const bool started = w.cnt[ITER] > 0;
    const bool look = w.cnt[ITER] % settings::ENGINE_TIME_CHECK == 0;
    if (look && (started || p.deadline < INF)) {
      const Status stop = asked_to_stop(w, p);
      if (stop != CONTINUE) {
        status = stop;
        break;
      }
    }
    if (look && started && m > 0) rules::keep_feasible(w, p.tol_primal);
    if (w.cnt[ITER] >= settings::CYCLE_START &&
        cycle::observe(w,
                       cycle::state_key(w.cnt[STALL], is_virtual) + 1024 * cycle::membership(w))) {
      status = NUMERICAL_ERROR;
      break;
    }
    if (face::transition(H, w, rho) != face::OK) {
      status = NUMERICAL_ERROR;
      break;
    }
    w.cnt[ITER] += 1;
    w.cnt[workspace::EV_SOLVES] += 1;

    if (at_min) {  // the direction and the multipliers of the last solve still hold
      face::reduced_gradient(w);
    } else if (!face::newton_direction(H, w)) {
      // the solve found that the factor does not fit its rows any more: from the data again
      journal::rescue(w, journal::REBUILD);
      if (face::reset(H, w, rho) != face::OK) {
        status = NUMERICAL_ERROR;
        break;
      }
      if (!face::newton_direction(H, w)) {
        status = NUMERICAL_ERROR;
        break;
      }
    }
    rules::multipliers(w);
    // without a free direction, and at the minimizer of the face, the residual is rounding noise
    const double phi = at_min || w.cnt[NF] == w.cnt[K] ? 0.0 : rules::free_residual_norm(w);
    const double beta_x = rules::chopped_residual(w, 0, n1);
    const double beta_a = rules::chopped_residual(w, n1, n1 + m);
    const double thresh = dual_threshold(p, std::max(fnorm, rules::norm_inf(w.g, n1)));
    double floor =
        rules::residual_floor(w, hnorm, anorm, metric::extra_terms(H), metric::offset_norm(H));
    if (thresh < phi && phi <= floor) {  // the bound by norms may hide a slope
      floor = std::min(floor, rules::residual_floor_free(H, w, rho));
    }
    bool phi_ok = phi <= std::max(thresh, floor);
    bool refining = false;
    if (phi_ok && phi > thresh) {  // below the floor: refine while that halves phi
      phi_ok = phi >= 0.5 * floor_phi;
      floor_phi = phi;
      refining = !phi_ok;
    }
    if (phi_ok && phi != 0.0) {
      const auto [gap, rounding] = rules::free_gap(w, floor);
      phi_ok = std::abs(gap) <= dual_threshold(p, rules::objective_scale(H, w, n1)) + rounding;
    }

    if (phi_ok && beta_x <= thresh && beta_a <= thresh) {
      if (is_virtual) {  // a face minimizer of the local problem: the point is optimal
        rules::leave_virtual(w);
        is_virtual = false;
        w.cnt[STALL] = 0;
      }
      if (!restored && restores < settings::ENGINE_N_RESTORE) {
        const Correction how = restore(H, w, rho, p.tol_primal);
        restored = how != Correction::BLOCKED;  // on the new face there may be more to correct
        if (how == Correction::MOVED) ++restores;
        if (how != Correction::UNMOVED) {
          journal::rescue(w, journal::RESTORE, static_cast<Index>(how));
          g_exact = false;
        }
      }
      if (!g_exact) {  // verify with a fresh gradient before the exit
        refresh(H, w, rho);
        g_exact = true;
        at_min = false;
        continue;
      }
      if (refine && metric::refines_by_step(H) && w.cnt[NF] > w.cnt[K]) {
        // least squares: the Newton step corrects what phi cannot see; while it at least halves
        for (Index i = 0; i < n1; ++i) w.tmp[i] = 0;
        for (Index r = 0; r < w.cnt[NF]; ++r) w.tmp[w.perm[r]] = w.d[r];
        const double size = metric::fit_norm(H, w.tmp);
        const double least = eps * std::sqrt(hnorm) * rules::norm_inf(w.x, n1);
        if (least < size && size <= last_refine / settings::REFINE_GAIN) {
          last_refine = size;
          // a step that changes the fit by more than rounding may activate constraints
          const bool correction = size <= settings::ROUNDING * least;
          const Step s = step(H, w, rho, p, false, correction);
          if (s.length >= 0.0) {
            g_exact = false;
            restored = false;
            at_min = !s.blocked;
            if (s.blocked) last_refine = INF;  // another face
            continue;
          }
        }
      }
      if (refine_multipliers(H, w, thresh)) {  // a small one may have had the wrong sign
        const double beta = rules::chopped_residual(w, 0, n1 + m);
        if (beta > thresh) {
          at_min = true;
          continue;
        }
      }
      status = OPTIMAL;  // for the face: whether the rows held is measured at the end of the solve
      break;
    }
    const Index released = rules::release_constraints(w, p, {thresh, phi, phi_ok, beta_x, beta_a},
                                                      is_virtual, !last_zero && early < n1 + m);
    if (phi_ok) {
      early = 0;
    } else if (released > 0) {
      early += 1;
    }
    if (released > 0) {
      w.cnt[workspace::EV_RELEASES] += 1;
      freed = released > 1 && !freed;  // twice without progress: a stall counts
      last_refine = INF;
      same_face = 0;
      at_min = false;
      last_zero = false;
      continue;
    }

    if (is_virtual && !refining) {
      // a tied constraint that the direction moves toward its bound blocks at real length 0
      rules::join_virtual(w, p.tol_primal);
      rules::directions(w);
      const auto [tau, k] = rules::virtual_ratio(w, rules::rate_floor(w, true));
      if (k >= 0) {
        rules::virtual_step(H, w, rho, k, tau);
        w.cnt[workspace::EV_ZERO_STEPS] += 1;
        w.cnt[workspace::EV_VIRTUAL_STEPS] += 1;
        w.cnt[STALL] += 1;
        same_face = 0;
        last_zero = true;
        at_min = false;
        g_exact = lp;
        restored = false;
        continue;
      }
    }
    const Step s = step(H, w, rho, p, is_virtual, refining);
    if (s.length < 0.0) {  // a refinement that would activate a constraint: accept the residual
      at_min = true;
      continue;
    }
    if (is_virtual && s.length > 0.0 && !refining) {  // a real step: the point is left
      rules::leave_virtual(w);
      is_virtual = false;
      w.cnt[STALL] = 0;
    }
    if (s.status != CONTINUE) {
      status = s.status;
      break;
    }
    g_exact = lp;
    restored = false;
    freed = freed && s.blocked && !s.progress;  // those released in vain are back: no stall
    w.cnt[STALL] = s.progress || freed ? 0 : w.cnt[STALL] + 1;
    at_min = !s.blocked;
    last_zero = s.blocked && s.length == 0.0;
    if (last_zero) w.cnt[workspace::EV_ZERO_STEPS] += 1;
    same_face = s.blocked ? 0 : same_face + 1;
    if (same_face > settings::ENGINE_N_SAME_FACE) {
      status = NUMERICAL_ERROR;  // the face solve fails to reach the floor of the residuals
      break;
    }
    if (w.cnt[STALL] >= settings::ENGINE_N_VIRTUAL && !is_virtual) {  // a degenerate point
      rules::enter_virtual(w, p.tol_primal);
      is_virtual = true;
      w.cnt[workspace::EV_DEGENERATE] += 1;
    }
  }
  if (is_virtual) rules::leave_virtual(w);
  if (status != OPTIMAL) {
    finalize(H, w, rho, false);
  } else if (final) {
    output_multipliers(w, true);  // the exit was decided on an exact gradient
  }
  w.cnt[workspace::TOTAL_UPDATES] += w.cnt[workspace::UPDATES];
  w.cnt[workspace::TOTAL_REFACTS] += w.cnt[workspace::REFACTS];
  return status;
}

}  // namespace nppro::engine
