// Linear solves with the KKT matrix of the final face, for derivatives of the solution: the port of
// nppro/core/sensitivity.py, which explains them.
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

namespace nppro::sensitivity {

using workspace::K;
using workspace::NF;

// out += H x + A'mu and y = A x
template <class H_, class A_, class T = typename A_::Entry>
void add_products(const H_& H, const A_& A, Vector<const T> x, const T* mu, T* out, T* y) {
  if (metric::rows(H) > 0) metric::mul_add(H, x.data, out);
  data::mul_t_add(A, mu, x.size, out);
  data::mul(A, x.data, x.size, y);
}

// Solve with the factor: z into w.d by position, mu into w.lam by column. b is by variable, r by
// row. As face::newton_direction, with a right side for the rows.
template <class A_, class T = typename A_::Entry>
void correct(const Workspace<A_>& w, bool hm, const T* b, const T* r) {
  const Matrix<const T> W = read_only(w.W), RS = read_only(w.RS);
  const Index nF = w.cnt[NF];
  const Index kk = w.cnt[K];
  T* t = w.dy;
  for (Index q = 0; q < nF; ++q) w.w[q] = b[w.perm[q]];
  face::forward(W, w.w, w.lam, nF, kk, hm);
  for (Index q = 0; q < kk; ++q) w.lam[q] -= r[w.rows[q]];
  kernels::ldl_solve(RS, kk, w.lam);
  face::project(W, w.w, w.lam, w.d, t, nF, kk, hm);
  for (Index q = 0; q < kk; ++q) t[q] -= r[w.rows[q]];
  kernels::ldl_solve(RS, kk, t);
  for (Index q = 0; q < kk; ++q) w.lam[q] += t[q];
  face::backward(W, w.d, t, nF, kk, hm);
}

// Solve H_F z + A'mu = b, A z = r on the face, refined with the residual of H itself; z and mu are
// zero off the face. rb, rr and best (n1 + m) are scratch. Returns the residual relative to the
// right side, or -1 if the factor cannot be built.
template <class H_, class A_, class T = typename A_::Entry>
double solve_face(const H_& H, const Workspace<A_>& w, double rho, const Params& p, const T* b,
                  const T* r, T* z, T* mu, T* rb, T* rr, T* best) {
  const Index n1 = w.n1, m = w.m;
  if (face::transition(H, w, rho, p.tau_dep) != face::OK) return -1.0;
  const bool hm = metric::rows(H) > 0;
  const Index nF = w.cnt[NF];
  const Index kk = w.cnt[K];
  double size = 0.0;
  for (Index q = 0; q < nF; ++q) size = std::max(size, wide(std::abs(b[w.perm[q]])));
  for (Index q = 0; q < kk; ++q) size = std::max(size, wide(std::abs(r[w.rows[q]])));
  for (Index i = 0; i < n1; ++i) {
    z[i] = T(0);
    rb[i] = b[i];
  }
  for (Index j = 0; j < m; ++j) {
    mu[j] = T(0);
    rr[j] = r[j];
  }
  if (size == 0.0) return 0.0;
  const double enough = 4.0 * kernels::machine_eps<T>();
  double last = settings::INF;
  for (Index round = 0; round < settings::SENSITIVITY_REFINEMENTS; ++round) {
    correct(w, hm, rb, rr);
    for (Index i = 0; i < n1; ++i) best[i] = z[i];
    for (Index j = 0; j < m; ++j) best[n1 + j] = mu[j];
    for (Index q = 0; q < nF; ++q) z[w.perm[q]] += w.d[q];
    for (Index q = 0; q < kk; ++q) mu[w.rows[q]] += w.lam[q];
    for (Index i = 0; i < n1; ++i) rb[i] = T(0);
    add_products(H, w.A, Vector<const T>{z, n1}, mu, rb, rr);
    double worst = 0.0;
    for (Index q = 0; q < nF; ++q) {
      const Index i = w.perm[q];
      rb[i] = b[i] - rb[i];
      worst = std::max(worst, wide(std::abs(rb[i])));
    }
    for (Index q = 0; q < kk; ++q) {
      const Index j = w.rows[q];
      rr[j] = r[j] - rr[j];
      worst = std::max(worst, wide(std::abs(rr[j])));
    }
    worst /= size;
    if (!(worst < last)) {  // no better than the last iterate: keep that one
      for (Index i = 0; i < n1; ++i) z[i] = best[i];
      for (Index j = 0; j < m; ++j) mu[j] = best[n1 + j];
      return last;
    }
    last = worst;
    if (worst <= enough) break;
  }
  return last;
}

}  // namespace nppro::sensitivity
