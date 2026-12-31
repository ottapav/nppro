// Certificates of infeasibility, implicit equalities and unboundedness: the port of
// nppro/core/certificate.py. A certificate is w.cert, by constraint: multipliers, or a ray.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "data.hpp"
#include "metric.hpp"
#include "settings.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::certificate {

using settings::INF;

template <class A_>
void clear(const Workspace<A_>& w) {
  for (Index k = 0; k < w.n1 + w.m; ++k) w.cert[k] = 0;
}

template <class A_>
bool is_zero(const Workspace<A_>& w) {
  for (Index k = 0; k < w.n1 + w.m; ++k) {
    if (w.cert[k] != 0) return false;
  }
  return true;
}

// Whether the weight c sits on an infinite bound (hi if positive, lo if not).
template <class T>
bool unbounded(T c, T lo, T hi) {
  return (c > T(0) && wide(hi) == INF) || (c < T(0) && wide(lo) == -INF);
}

// Of a certificate c = (z, y): |z + A'y|, the size of its terms, sigma(c), the size of its terms.
struct Evaluation {
  double res, rscale, sigma, tsum;
};

template <class A_>
Evaluation evaluate(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  Evaluation out{0.0, 0.0, 0.0, 0.0};
  for (Index i = 0; i < n1 - 1; ++i) {
    T s = w.cert[i];
    T sa = std::abs(s);
    const Index end = data::col_end(w.A, i);
    for (Index p = data::col_begin(w.A, i); p < end; ++p) {
      const T yj = w.cert[n1 + data::col_row(w.A, i, p)];
      if (yj == T(0)) continue;
      const T t = data::col_val(w.A, i, p) * yj;
      s += t;
      sa += std::abs(t);
    }
    // what is left of the stationarity is worth its bound too, or it could make up a proof
    if (s != T(0) && !unbounded(-s, w.lo[i], w.hi[i])) {
      out.sigma += wide((s < T(0) ? w.hi[i] : w.lo[i]) * -s);
    }
    out.res = std::max(out.res, wide(std::abs(s)));
    out.rscale = std::max(out.rscale, wide(sa));
  }
  for (Index k = 0; k < n1 + w.m; ++k) {  // (the slot of kappa is 0)
    const T c = w.cert[k];
    if (c == T(0)) continue;
    if (unbounded(c, w.lo[k], w.hi[k])) {
      out.sigma = INF;
      continue;
    }
    const T term = (c > T(0) ? w.hi[k] : w.lo[k]) * c;
    out.sigma += wide(term);
    out.tsum += wide(std::abs(term));
  }
  return out;
}

// Whether w.cert proves infeasibility: stationary and sigma < 0.
template <class A_>
bool farkas_ok(const Workspace<A_>& w, double tol) {
  const Evaluation e = evaluate(w);
  return e.res <= tol * std::max(1.0, e.rscale) && e.sigma < -tol * std::max(1.0, e.tsum);
}

// Copy the multipliers of the last run into w.cert, without the noise on infinite bounds.
template <class A_>
void fill_multipliers(const Workspace<A_>& w, double tol) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  const Index nk = w.n1 + w.m;
  for (Index i = 0; i < n; ++i) w.cert[i] = w.lam_x[i];
  w.cert[n] = T(0);
  for (Index j = 0; j < w.m; ++j) w.cert[w.n1 + j] = w.lam_A[j];
  double size = 0.0;
  for (Index k = 0; k < nk; ++k) size = std::max(size, wide(std::abs(w.cert[k])));
  const double noise = tol * size;
  for (Index k = 0; k < nk; ++k) {
    const T c = w.cert[k];
    if (wide(std::abs(c)) <= noise && unbounded(c, w.lo[k], w.hi[k])) w.cert[k] = T(0);
  }
}

// Store the current direction as a ray (d, A d) with |d| = 1; false if it is zero.
template <class A_>
bool fill_ray(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const Index nF = w.cnt[workspace::NF];
  double dmax = 0.0;
  for (Index r = 0; r < nF; ++r) dmax = std::max(dmax, wide(std::abs(w.d[r])));
  if (dmax == 0.0) return false;
  for (Index i = 0; i < w.n1; ++i) w.cert[i] = T(0);
  for (Index r = 0; r < nF; ++r) w.cert[w.perm[r]] = static_cast<T>(wide(w.d[r]) / dmax);
  for (Index j = 0; j < w.m; ++j) {
    double s = 0.0;
    data::load_row(w.A, j);
    for (Index r = 0; r < nF; ++r) {
      s += wide(data::loaded(w.A, j, w.perm[r]) * w.cert[w.perm[r]]);
    }
    data::unload_row(w.A, j);
    w.cert[w.n1 + j] = static_cast<T>(s);
  }
  return true;
}

// Store the ray v (by variable) and its row activity.
template <class A_>
void set_ray(const Workspace<A_>& w, const typename A_::Entry* v) {
  for (Index i = 0; i < w.n1; ++i) w.cert[i] = v[i];
  data::mul(w.A, v, w.n1 - 1, w.cert + w.n1);
}

// Whether the ray c (max-norm 1) proves that the objective is unbounded below.
template <class H_, class A_>
bool ray_ok(const H_& H, const Workspace<A_>& w, const typename A_::Entry* c, double tol_primal,
            double tol_dual) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  double scale = 1.0;
  for (Index i = 0; i < n; ++i) scale = std::max(scale, wide(std::abs(w.fk[i])));
  double fd = 0.0;
  for (Index i = 0; i < n; ++i) {
    const T d = c[i];
    fd += wide(w.fk[i] * d);
    if (wide(d) > tol_primal && wide(w.ub[i]) < INF) return false;
    if (wide(d) < -tol_primal && wide(w.lb[i]) > -INF) return false;
  }
  if (!(fd < -tol_dual * scale)) return false;
  metric::prepare_dot(H, c);
  for (Index i = 0; i < metric::rows(H); ++i) {
    if (std::abs(metric::row_dot(H, i, c, 0.0)) > tol_dual * scale) return false;
  }
  for (Index j = 0; j < w.m; ++j) {
    const auto [s, size] = data::row_dot_abs0(w.A, j, c, n);
    const double eps = tol_primal * std::max(1.0, size);
    if (s > eps && wide(w.ubA[j]) < INF) return false;
    if (s < -eps && wide(w.lbA[j]) > -INF) return false;
  }
  return true;
}

// The smallest step >= t that gives lam + step c the signs of c.
template <class T>
double lift(const T* lam, const T* c, const T* lo, const T* hi, Index size, double t) {
  for (Index i = 0; i < size; ++i) {
    if (c[i] != T(0) && lo[i] != hi[i]) t = std::max(t, wide(-lam[i] / c[i]));
  }
  return t;
}

// Make the output multipliers satisfy the signs of the original problem by the reducing
// certificate.
template <class A_>
void repair(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  const T *cx = w.cert, *cA = w.cert + w.n1;
  const double t =
      lift<T>(w.lam_A, cA, w.lbA, w.ubA, w.m, lift<T>(w.lam_x, cx, w.lb, w.ub, n, 0.0));
  if (!(t > 0.0)) return;
  for (Index i = 0; i < n; ++i) w.lam_x[i] = static_cast<T>(wide(w.lam_x[i]) + t * wide(cx[i]));
  for (Index j = 0; j < w.m; ++j) {
    w.lam_A[j] = static_cast<T>(wide(w.lam_A[j]) + t * wide(cA[j]));
  }
}

// Row j is an implicit equality at its lower or upper bound: add its certificate, fix what it
// forces.
template <class A_>
void force_row(const Workspace<A_>& w, Index j, bool upper) {
  using T = typename A_::Entry;
  const T sign = upper ? T(1) : T(-1);
  w.cert[w.n1 + j] += sign;
  wset::set_code(w, w.n1 + j, workspace::FIXED);
  const Index end = data::row_end(w.A, j, w.n1 - 1);
  for (Index p = data::row_begin(w.A, j); p < end; ++p) {
    const Index i = data::row_col(w.A, j, p);
    const T a = data::row_val(w.A, j, p);
    if (a == T(0)) continue;
    w.cert[i] -= sign * a;
    const bool at_ub = (a > T(0)) != upper;
    if (w.lb[i] == w.ub[i]) continue;
    w.x[i] = at_ub ? w.ub[i] : w.lb[i];
    wset::set_code(w, i, workspace::FIXED);
  }
}

}  // namespace nppro::certificate
