// Residuals of the original problem at the end of a solve, and its outputs: the port of
// nppro/core/measure.py.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "certificate.hpp"
#include "metric.hpp"
#include "pairs.hpp"
#include "rules.hpp"
#include "scaling.hpp"
#include "settings.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::measure {

using settings::INF;

// The buffers a solve writes, in the units of the problem. cert and ws: the variables, then the
// rows. An empty ws is not written.
template <class T>
struct Output {
  T *x, *lam_x, *lam_A, *cert;
  Vector<std::int8_t> ws;
};

// The quality of a point in the units of the problem.
struct Measures {
  double primal;      // largest violation of a bound
  double violation;   // likewise, but relative to max(1, |bound|)
  double dual;        // max |H x + f + lam_x + A'lam_A|
  double gap;         // |x'Hx + f'x + sum of bound times multiplier|
  double dual_scale;  // max(|f|, |H x + f|): the relative tolerance multiplies it
  double gap_scale;   // max(|f'x|, |x'Hx|): likewise
  double objective;   // 1/2 x'Hx + f'x, or 1/2 |C x - d|^2 + f'x
};

// The bound that the multiplier lam belongs to, 0 if it is infinite.
template <class T>
T bound_of(T lam, T lo, T hi) {
  if (lam > T(0) && wide(hi) < INF) return hi;
  if (lam < T(0) && wide(lo) > -INF) return lo;
  return T(0);
}

// The largest violation of a bound, and relative to max(1, |bound|).
struct Violation {
  double absolute = 0.0, relative = 0.0;

  // A value that is by v beyond the bound (not: v <= 0).
  void add(double v, double bound) {
    if (!(v > 0.0)) return;
    absolute = std::max(absolute, v);
    relative = std::max(relative, v / std::max(1.0, std::abs(bound)));
  }
};

// The residuals, their scales and the objective of the unscaled problem. w.g = H x + f is exact.
template <class H_, class A_>
Measures residuals(const H_& H, const Workspace<A_>& w, const Scaling<typename A_::Entry>& scale) {
  using T = typename A_::Entry;
  const T *D = scale.D, *E = scale.E;
  const double c = scale.c;
  const Index n = w.n1 - 1;
  T *r = w.tmp, *low = w.hd;  // the dual residual r + low
  T *a = w.sb[0], *b = w.sb[1];
  for (Index i = 0; i < n; ++i) {
    r[i] = w.f[i];
    low[i] = T(0);
  }
  pairs::add(static_cast<const T*>(w.lam_x), n, r, low);
  metric::add_term(H, w.x, r, low, a, b);
  pairs::mul_t_add(w.A, static_cast<const T*>(w.lam_A), n, r, low);
  Measures out{};
  Violation violation;
  double gap = 0.0;
  double fnorm = 0.0;
  double gnorm = 0.0;
  const rules::LinearTerm<H_> linear(H, w.f);
  for (Index i = 0; i < n; ++i) {
    const double unit = c * wide(D[i]);  // of a dual quantity
    const double size = wide(D[i]);
    violation.add(wide(w.lb[i] - w.x[i]) * size, wide(w.lb[i]) * size);
    violation.add(wide(w.x[i] - w.ub[i]) * size, wide(w.ub[i]) * size);
    const T s = r[i] + low[i];
    out.dual = std::max(out.dual, wide(std::abs(s)) / unit);
    gap += wide(w.x[i] * s);
    const T mu = w.lam_x[i];
    if (mu != T(0)) gap -= wide(mu * (w.x[i] - bound_of(mu, w.lb[i], w.ub[i])));
    fnorm = std::max(fnorm, std::abs(linear[i]) / unit);
    gnorm = std::max(gnorm, wide(std::abs(w.g[i])) / unit);
  }
  data::mul(w.A, static_cast<const T*>(w.x), n, w.dy);
  const double rounding =
      2.0 * wide(n + 2) * rules::eps_of(w) * wide(n) * data::max_abs(w.A) * rules::norm_inf(w.x, n);
  for (Index j = 0; j < w.m; ++j) {
    const double about = wide(w.dy[j]);
    if (wide(w.lbA[j]) + rounding < about && about < wide(w.ubA[j]) - rounding &&
        w.lam_A[j] == T(0)) {
      continue;  // inside whatever rounding hides: it adds nothing
    }
    const auto [y, e] = pairs::row_dot(w.A, j, static_cast<const T*>(w.x), n, a, b);
    const double size = wide(E[j]);
    violation.add(wide((w.lbA[j] - y) - e) / size, wide(w.lbA[j]) / size);
    violation.add(wide((y - w.ubA[j]) + e) / size, wide(w.ubA[j]) / size);
    const T mu = w.lam_A[j];
    if (mu != T(0)) gap -= wide(mu * ((y - bound_of(mu, w.lbA[j], w.ubA[j])) + e));
  }
  const auto [lin, quad] = rules::objective_terms(H, w, w.f, n);
  if (metric::refines_by_step(H)) {
    out.objective = metric::fit_cost(H, w.x);
    for (Index i = 0; i < n; ++i) out.objective += wide(w.f[i]) * wide(w.x[i]);
  } else {
    out.objective = 0.5 * quad + lin;
  }
  out.objective /= c;
  out.primal = violation.absolute;
  out.violation = violation.relative;
  out.gap = std::abs(gap) / c;
  out.dual_scale = std::max(fnorm, gnorm);
  out.gap_scale = std::max(std::abs(lin), std::abs(quad)) / c;
  return out;
}

// Unscale the point, the multipliers and the certificate, and copy the working set. ray: the
// certificate is a ray, else multipliers. Returns whether it is not zero.
template <class A_>
bool write_outputs(const Workspace<A_>& w, const Scaling<typename A_::Entry>& scale, bool ray,
                   const Output<typename A_::Entry>& out) {
  const Index n = w.n1 - 1;
  using T = typename A_::Entry;
  scaling::unscale<T>(scale, n, w.m, w.x, w.lam_x, w.lam_A, out.x, out.lam_x, out.lam_A);
  scaling::unscale_certificate<T>(scale, n, w.m, ray, w.cert, out.cert);
  if (out.ws.size > 0) {
    for (Index i = 0; i < n; ++i) out.ws[i] = w.ws[i];
    for (Index j = 0; j < w.m; ++j) {
      out.ws[n + j] = wset::public_code(w.ws[w.n1 + j], w.dep[j]);
    }
  }
  return !certificate::is_zero(w);
}

}  // namespace nppro::measure
