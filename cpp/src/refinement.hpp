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
  double tol, rel;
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
inline Report no_report() { return {engine::OPTIMAL, {INF, INF, INF, 0.0, 0.0, INF}, false, {}}; }

// How far the dual residual and the gap miss tol + rel scale (<= 1: met).
struct Misses {
  double dual, gap;
};

inline Misses misses(const measure::Measures& q, const Tolerances& t) {
  return {q.dual / (t.tol + t.rel * q.dual_scale), q.gap / (t.tol + t.rel * q.gap_scale)};
}

// Solve the problem held in w from the point w.x and write the result into out.
//
// H is the scaled metric (no rows for an LP). p holds the tolerances of the scaled problem. An
// optimal point that misses those of the caller is refined with tighter ones, while that helps.
// max_iter limits each engine run, p.max_solves the whole.
template <class H_, class A_>
Report minimize_refined(const H_& H, const Workspace<A_>& w, const prox::Weights& weights,
                        const Params& p, Index max_iter, const Scaling<typename A_::Entry>& scaling,
                        const measure::Output<typename A_::Entry>& out, const Tolerances& wanted) {
  Report report{};
  Params now = p;     // the tolerances of this run
  double last = INF;  // the miss before the last refinement
  Index refinements = 0;
  bool undone = false;
  while (true) {
    report.code = driver::minimize_with_restart(H, w, weights, now, max_iter);
    add_counts(report.counts, w);
    const bool limit =
        report.code == engine::TIME_LIMIT || report.code == engine::INTERRUPTED ||
        (report.code == engine::MAX_ITER && w.cnt[workspace::EV_SOLVES] >= p.max_solves);
    if (refinements > 0 && report.code != engine::OPTIMAL && !undone && !limit) {
      undone = true;  // solve with the original tolerances, then judge that result
      now = p;
      continue;
    }
    report.has_cert = measure::write_outputs(w, scaling, report.code == engine::UNBOUNDED, out);
    report.measures = measure::residuals(H, w, scaling);
    if (report.code != engine::OPTIMAL) return report;
    const auto [dual, gap] = misses(report.measures, wanted);
    if (!(dual < INF && gap < INF)) {  // NaN or an overflow: no digit of the point is left
      report.code = engine::NUMERICAL_ERROR;
      face::invalidate(w);
      return report;
    }
    const double miss = std::max(dual, gap);
    if (miss <= 1.0) return report;
    if (undone || refinements == settings::REFINE_TRIES || miss > last / settings::REFINE_GAIN) {
      report.code = engine::SUBOPTIMAL;  // the last one did not help: the rounding floor
      return report;
    }
    // the scaled thresholds that would meet the unscaled ones, with a margin
    const double factor =
        std::min(1.0 / settings::REFINE_CUT, 1.0 / (settings::REFINE_MARGIN * miss));
    now.tol_dual *= factor;
    now.tol_rel *= factor;
    last = miss;
    ++refinements;
  }
}

}  // namespace nppro::refinement
