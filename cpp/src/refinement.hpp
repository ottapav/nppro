// A solve to the tolerances in the units of the problem, run, measure, refine: the port of
// nppro/core/refinement.py. minimize_refined() is the call that solves a problem completely.
#pragma once

#include <algorithm>

#include "arrays.hpp"
#include "driver.hpp"
#include "engine.hpp"
#include "face.hpp"
#include "measure.hpp"
#include "prox.hpp"
#include "rules.hpp"
#include "scaling.hpp"
#include "settings.hpp"
#include "workspace.hpp"

namespace nppro::refinement {

using engine::Status;
using settings::INF;

// The counters of the engine runs of a solve, added up: of the last attempt of each run.
struct Counts {
  Index iterations = 0;
  Index passes = 0;
  Index phase1 = 0;     // iterations of Phase I
  Index discarded = 0;  // iterations of the attempts before the last one
  Index restarts = 0;
};

// What a solve returns besides the arrays of measure::Output.
struct Report {
  Status code;
  measure::Measures measures;
  bool has_cert;  // the certificate is not zero
  Counts counts;
};

// The tolerances of the caller, in the units of the problem.
struct Tolerances {
  double primal;  // of the violation of a bound, relative to max(1, |bound|)
  double dual;    // of the stationarity and the gap, absolute
  double rel;     // of the same, relative to their scales
};

// Add the counters of the last call of driver::minimize_with_restart().
template <class A_>
void add_counts(Counts& counts, const Workspace<A_>& w) {
  counts.iterations += w.cnt[workspace::ITER];
  counts.passes += w.cnt[workspace::OUTER_ITER];
  counts.phase1 += w.cnt[workspace::PHASE1_ITER];
  counts.discarded += w.cnt[workspace::RESTART_ITER];
  counts.restarts += w.cnt[workspace::ATTEMPTS] - 1;
}

// The counters of two solves together.
inline void add(Counts& total, const Counts& of) {
  total.iterations += of.iterations;
  total.passes += of.passes;
  total.phase1 += of.phase1;
  total.discarded += of.discarded;
  total.restarts += of.restarts;
}

// The report before there is a result.
inline Report no_report() {
  return {engine::OPTIMAL, {INF, INF, INF, INF, 0.0, 0.0, INF}, false, {}};
}

// How far the residuals miss the tolerances (<= 1: met).
struct Misses {
  double primal, dual, gap;
};

inline Misses misses(const measure::Measures& q, const Tolerances& t) {
  return {q.violation / t.primal, q.dual / (t.dual + t.rel * q.dual_scale),
          q.gap / (t.dual + t.rel * q.gap_scale)};
}

// Solve the problem held in w from the point w.x and write the result into out.
//
// H is the scaled metric (no rows for an LP). p holds the tolerances of the scaled problem. An
// optimal point that misses those of the caller is refined with tighter ones, while that helps, and
// if it still misses its rows, with the next larger proximal weight: that holds a nearly dependent
// face. If that ends worse, the solve returns to the better point, which out still holds. max_iter
// limits each engine run, p.max_solves the whole.
template <class H_, class A_>
Report minimize_refined(const H_& H, const Workspace<A_>& w, const prox::Weights& weights,
                        const Params& p, Index max_iter, const Scaling<typename A_::Entry>& scaling,
                        const measure::Output<typename A_::Entry>& out, const Tolerances& wanted) {
  Report report{};
  Params now = p;                // the tolerances of this run
  prox::Weights use = weights;   // the proximal weights of this run
  prox::Weights held = weights;  // and of the point in out
  double last = INF;             // the miss before the last refinement, inf: there was none
  double best = INF;             // the miss of the point in out, inf: there is none
  bool undone = false;           // the last refinement
  bool returned = false;
  while (true) {
    engine::Status code = driver::minimize_with_restart(H, w, use, now, max_iter);
    add_counts(report.counts, w);
    const bool limit = code == engine::TIME_LIMIT || code == engine::INTERRUPTED ||
                       (code == engine::MAX_ITER && w.cnt[workspace::EV_SOLVES] >= p.max_solves);
    const measure::Measures quality = measure::residuals(H, w, scaling);
    const auto [primal, dual, gap] = misses(quality, wanted);
    const double miss = std::max({primal, dual, gap});
    if (code == engine::OPTIMAL && !(primal < INF && dual < INF && gap < INF)) {
      code = engine::NUMERICAL_ERROR;  // NaN or an overflow: no digit of the point is left
      face::invalidate(w);
    }
    if (code == engine::OPTIMAL || best == INF || limit) {
      if (code != engine::OPTIMAL ||  // also the user's stop: nothing may hide it
          miss < best || (use.first == held.first && !returned)) {
        report.has_cert = measure::write_outputs(w, scaling, code == engine::UNBOUNDED, out);
        report.code = code == engine::OPTIMAL && miss > 1.0 ? engine::SUBOPTIMAL : code;
        report.measures = quality;
        held = use;
        best = miss;
      }
      if (code != engine::OPTIMAL || miss <= 1.0 || returned) break;
      if (miss <= last / settings::REFINE_GAIN && !undone) {
        const double missed = std::max(dual, gap);
        if (missed > 1.0) {  // the scaled thresholds that would meet the unscaled ones
          const double factor = 1.0 / (settings::REFINE_MARGIN * missed);
          now.tol_dual *= factor;
          now.tol_rel *= factor;
        }
        last = miss;
        continue;
      }
      if (primal > 1.0 && use.retry > use.first && !rules::feasible(w, p.tol_primal)) {
        use = {use.retry, std::max(use.retry, use.last), 0.0};
        now = p;
        last = INF;
        undone = false;
        face::invalidate(w);
        continue;
      }
      if (miss == best) break;  // the rounding floor
    } else if (returned) {
      break;
    } else if (use.first == held.first && !undone) {
      undone = true;  // solve with the original tolerances, then judge that result
      now = p;
      continue;
    }
    returned = true;
    now = p;
    use = held;
    face::invalidate(w);
    for (Index i = 0; i < w.n1 - 1; ++i) w.x[i] = out.x[i] / scaling.D[i];
  }
  if (use.first != weights.first) face::invalidate(w);  // it holds a weight of this solve only
  return report;
}

}  // namespace nppro::refinement
