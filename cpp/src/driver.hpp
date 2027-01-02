// One solve: feasible start, Phase I if needed, then the proximal loop: the port of
// nppro/core/driver.py.
#pragma once

#include <algorithm>

#include "arrays.hpp"
#include "certificate.hpp"
#include "engine.hpp"
#include "face.hpp"
#include "journal.hpp"
#include "predict.hpp"
#include "prox.hpp"
#include "rules.hpp"
#include "settings.hpp"
#include "start.hpp"
#include "workspace.hpp"

namespace nppro::driver {

using engine::Status;
using settings::INF;

// Derive the working set from x; with move, put x exactly on its active rows if it stays feasible.
template <class H_, class A_>
start::Rows settle(const H_& H, const Workspace<A_>& w, double rho, const Params& p, bool move) {
  start::Rows rows = start::ROWS_OK;
  for (Index k = 0; k < settings::SETTLE_MOVES; ++k) {
    certificate::clear(w);
    start::box_start(w, p.tol_primal);
    rows = start::row_start(w, p.tol_primal);
    if (!move || rows != start::ROWS_OK || face::transition(H, w, rho) != face::OK ||
        engine::correct(H, w, rho, p.tol_primal) != engine::Correction::MOVED) {
      break;
    }
  }
  return rows;
}

// The status of a problem whose certificate of infeasibility is in w.cert.
template <class A_>
Status infeasible(const Workspace<A_>& w, double tol) {
  return certificate::farkas_ok(w, tol) ? engine::INFEASIBLE : engine::NUMERICAL_ERROR;
}

// Phase I: OPTIMAL if it made x feasible, else the status of the solve.
template <class A_>
Status phase1(const Workspace<A_>& w, const Params& p, Index max_iter) {
  start::phase1_setup(w, p.tol_primal);
  face::invalidate(w);
  const Matrix<typename A_::Entry> identity{};  // the metric without rows
  Status status = engine::iterate(identity, w, 0.0, p, max_iter, true, true, false);
  const double left = start::phase1_violation(w);  // before phase1_restore takes the slack away
  w.cnt[workspace::PHASE1_ITER] = w.cnt[workspace::ITER];
  w.cnt[workspace::ITER] = 0;  // those of the main run, which may not follow
  if (status == engine::OPTIMAL && !start::phase1_feasible(w, p.tol_primal)) {
    // the certificate of the forcing rows is overwritten: keep it in scratch
    std::copy(w.cert, w.cert + w.n1, w.safe);
    std::copy(w.cert + w.n1, w.cert + w.n1 + w.m, w.dy);
    certificate::repair(w);  // signs on what the forcing rows fixed (still in w.cert)
    certificate::fill_multipliers(w, p.tol_primal);
    if (certificate::farkas_ok(w, p.tol_primal)) {
      status = engine::INFEASIBLE;
    } else {  // no proof: go on from the point of the least violation, which the end measures
      std::copy(w.safe, w.safe + w.n1, w.cert);
      std::copy(w.dy, w.dy + w.m, w.cert + w.n1);
    }
  }
  journal::stage(w, journal::PHASE1, status, 0, left);
  start::phase1_restore(w);
  face::invalidate(w);  // it holds the identity metric
  return status;
}

// One pass of minimize_with_restart(). The working set is predicted on the first one.
template <class H_, class A_>
Status attempt(const H_& H, const Workspace<A_>& w, double rho, const Params& p, Index max_iter,
               bool first) {
  const double tol = p.tol_primal;
  certificate::clear(w);
  for (const Index c : {workspace::ITER, workspace::PHASE1_ITER, workspace::OUTER_ITER}) {
    w.cnt[c] = 0;
  }
  for (Index i = 0; i < w.n1; ++i) w.fk[i] = w.f[i];
  if (!start::box_start(w, tol)) return engine::INFEASIBLE;
  start::Rows rows = start::row_start(w, tol);
  journal::stage(w, journal::START, rows, 0, rules::row_violation(w, w.y));
  if (rows == start::ROWS_INCONSISTENT) return engine::INFEASIBLE;
  if (rows == start::ROWS_INFEASIBLE) return infeasible(w, tol);
  bool kept = false;  // best holds a feasible start: what the prediction proposes has to beat it
  if (first && p.predict && w.m > 0 &&
      (rows == start::ROWS_VIOLATED || !predict::has_multipliers(w))) {
    kept = rows == start::ROWS_OK;
    std::copy(w.x, w.x + w.n1, w.best);
    const bool found = predict::working_set(H, w, rho, p, max_iter);
    certificate::clear(w);
    rules::row_activity(w);
    if (found && face::transition(H, w, rho) == face::OK) {  // x onto the predicted rows
      const bool feasible = rules::row_violation(w, w.y) <= tol;
      engine::correct(H, w, rho, feasible ? tol : INF);
    }
    if (found && rules::row_violation(w, w.y) == 0.0) {
      rows = start::ROWS_OK;  // on the bounds of the predicted working set
    } else {
      rows = settle(H, w, rho, p, found);
    }
    journal::stage(w, journal::PREDICT, found ? 1 : 0, 0, rules::row_violation(w, w.y));
  }
  if (rows == start::ROWS_VIOLATED) {
    const Status status = phase1(w, p, max_iter);
    if (status != engine::OPTIMAL && !kept) return status;
    // a feasible start is worth more than the point of the least violation
    if (status == engine::OPTIMAL && (!kept || rules::feasible(w, tol))) rows = start::ROWS_OK;
  }
  if (kept && (rows != start::ROWS_OK || !rules::lowers(H, w, w.best))) {
    journal::rescue(w, journal::DROP_PREDICTION);
    std::copy(w.best, w.best + w.n1, w.x);
    settle(H, w, rho, p, false);
  }
  for (Index i = 0; i < w.n1; ++i) w.safe[i] = w.x[i];
  const Status status = prox::minimize_proximal(H, w, rho, p, max_iter);
  journal::stage(w, journal::RUN, status, w.cnt[workspace::OUTER_ITER],
                 rules::row_violation(w, w.y));
  const bool ended = engine::stopped(status) || status == engine::NUMERICAL_ERROR;
  if (ended && rules::pull_back(w, tol)) {
    journal::rescue(w, journal::PULL_BACK);
    engine::finalize(H, w, 0.0, false);
  }
  if (status == engine::OPTIMAL && !certificate::is_zero(w)) certificate::repair(w);
  return status;
}

// Whether a feasible point is known beyond doubt: x, the last one kept, or the origin.
template <class A_>
bool known_feasible(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  if (rules::surely_feasible(w, w.x, tol) || rules::surely_feasible(w, w.safe, tol)) return true;
  for (Index i = 0; i < w.n1; ++i) w.best[i] = std::min(std::max(T(0), w.lb[i]), w.ub[i]);
  return rules::surely_feasible(w, w.best, tol);
}

// The verdict on an UNBOUNDED solve that knows no feasible point, without which a ray proves
// nothing. Phase I looks for one from the origin; the ray, which does not depend on it, is kept.
template <class H_, class A_>
Status feasible_ray(const H_& H, const Workspace<A_>& w, double rho, const Params& p,
                    Index max_iter) {
  const Index iters = w.cnt[workspace::ITER];
  const Index before = w.cnt[workspace::PHASE1_ITER];
  std::copy(w.cert, w.cert + w.n1, w.best);
  for (Index i = 0; i < w.n1; ++i) {
    w.x[i] = std::min(std::max(typename A_::Entry(0), w.lb[i]), w.ub[i]);
  }
  Status status = engine::OPTIMAL;
  journal::rescue(w, journal::RAY_CHECK);
  if (settle(H, w, rho, p, true) == start::ROWS_VIOLATED) {
    status = phase1(w, p, max_iter);
    w.cnt[workspace::PHASE1_ITER] += before;
    w.cnt[workspace::ITER] = iters;
  }
  if (status != engine::OPTIMAL) return status;
  if (!rules::feasible(w, p.tol_primal))
    return engine::NUMERICAL_ERROR;  // the point of least violation
  certificate::set_ray(w, w.best);
  return engine::UNBOUNDED;
}

// Count the work of an attempt that ended in a numerical error and forget its factor.
template <class A_>
void discard(const Workspace<A_>& w) {
  w.cnt[workspace::RESTART_ITER] += w.cnt[workspace::PHASE1_ITER] + w.cnt[workspace::ITER];
  w.cnt[workspace::ATTEMPTS] += 1;
  face::invalidate(w);
}

// Solve the problem held in w from the point x. A numerical error gets a restart from the last
// iterate with the next weight, and at last, if the solve began with a prediction, from the origin.
template <class H_, class A_>
Status minimize_with_restart(const H_& H, const Workspace<A_>& w, const prox::Weights& weights,
                             const Params& p, Index max_iter) {
  w.cnt[workspace::RESTART_ITER] = 0;
  w.cnt[workspace::ATTEMPTS] = 1;
  Status status = attempt(H, w, weights.first, p, max_iter, true);
  const auto restart = [&](double rho) {
    journal::rescue(w, journal::RESTART, w.cnt[workspace::ATTEMPTS] - 1, rho);
    status = attempt(H, w, rho, p, max_iter, false);
  };
  if (status == engine::NUMERICAL_ERROR) {
    discard(w);
    restart(weights.retry);
  }
  if (status == engine::NUMERICAL_ERROR && weights.last > 0.0) {
    discard(w);
    restart(weights.last);
  }
  if (status == engine::NUMERICAL_ERROR && w.cnt[workspace::EV_PREDICTION] != 0) {
    discard(w);
    const bool kept = rules::feasible(w, p.tol_primal);
    std::copy(w.x, w.x + w.n1, w.best);
    std::fill(w.x, w.x + w.n1, 0);
    restart(weights.first);
    if (kept && status != engine::OPTIMAL && status != engine::UNBOUNDED &&
        !(rules::feasible(w, p.tol_primal) &&
          rules::lowers(H, w, w.best))) {  // the better of the two
      std::copy(w.best, w.best + w.n1, w.x);
      journal::rescue(w, journal::KEEP_BETTER);
      settle(H, w, weights.first, p, false);
      engine::finalize(H, w, 0.0, false);
    }
  }
  if (status == engine::UNBOUNDED && !known_feasible(w, p.tol_primal)) {
    status = feasible_ray(H, w, weights.first, p, max_iter);
  }
  if (w.cnt[workspace::ATTEMPTS] > 1) face::invalidate(w);  // it holds the weight of a restart
  const bool outside = engine::stopped(status) && !rules::feasible(w, p.tol_primal);
  w.cnt[workspace::STOPPED_INFEASIBLE] = outside ? 1 : 0;
  return status;
}

}  // namespace nppro::driver
