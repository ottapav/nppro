// Derivatives of the solution with respect to the data: the port of nppro/convex/derivative.py and
// of FaceSystem in nppro/core/sensitivity.py, which explain them.
//
// Everything is in the units of the problem and in double, but for the solves with the factor.
#pragma once

#include <cmath>
#include <limits>

#include "arrays.hpp"
#include "data.hpp"
#include "given.hpp"
#include "measure.hpp"
#include "scaling.hpp"
#include "sensitivity.hpp"
#include "workspace.hpp"

namespace nppro::derivative {

template <class T>
struct Scratch {
  T *b, *z, *sb, *r, *mu, *sr, *best;    // by turns (n + 1,), with a place for kappa, or (m,)
  double *slope, *right, *dx, *dz, *hx;  // (n,)
  double *moved, *dmu, *ax;              // (m,)
};

// The system of the final face. A constraint k is a variable (k < n) or the row k - n.
template <class H_, class A_>
struct FaceSystem {
  using T = typename A_::Entry;
  const H_& H;
  const Workspace<A_>& w;
  double rho;
  const Params& params;
  const Scaling<T>& scaling;
  const Scratch<T>& s;

  Index n() const { return w.n1 - 1; }
  Index place(Index k) const { return k < n() ? k : k + 1; }
  bool held(Index i) const { return w.ws[i] != workspace::FREE; }

  // The part of the motion of an active bound that its lower one gives; the upper one has the rest.
  double lower(Index k) const {
    const Index at = place(k);
    const auto code = w.ws[at];
    if (code != workspace::FIXED) return code == workspace::LOWER ? 1.0 : 0.0;
    const T lo = w.lo[at], hi = w.hi[at], value = w.val[at];
    if (lo == hi) return 0.5;
    return std::abs(value - lo) <= std::abs(hi - value) ? 1.0 : 0.0;  // forced to one bound
  }
  double upper(Index k) const {
    const auto code = w.ws[place(k)];
    if (code == workspace::UPPER) return 1.0;
    return code == workspace::FIXED ? 1.0 - lower(k) : 0.0;
  }

  // H_F dx + A'dmu = right, A dx = moved on the face; zero off it. False: there is no such
  // solution.
  bool solve(const double* right, const double* moved, double* dx, double* dmu) const {
    const auto& [D, E, c] = scaling;
    for (Index i = 0; i < n(); ++i) s.b[i] = static_cast<T>(right[i] * wide(D[i]) * c);
    s.b[n()] = T(0);
    for (Index j = 0; j < w.m; ++j) s.r[j] = static_cast<T>(moved[j] * wide(E[j]));
    const double residual = sensitivity::solve_face(H, w, rho, params, read(s.b), read(s.r), s.z,
                                                    s.mu, s.sb, s.sr, s.best);
    const double most = std::sqrt(wide(std::numeric_limits<T>::epsilon()));
    if (!(0.0 <= residual && residual <= most)) return false;
    for (Index i = 0; i < n(); ++i) dx[i] = wide(s.z[i]) * wide(D[i]);
    for (Index j = 0; j < w.m; ++j) dmu[j] = wide(s.mu[j]) * wide(E[j]) / c;
    return true;
  }

  // out = H dx + A'dmu and y = A dx
  void apply(const double* dx, const double* dmu, double* out, double* y) const {
    const auto& [D, E, c] = scaling;
    for (Index i = 0; i < n(); ++i) s.z[i] = static_cast<T>(dx[i] / wide(D[i]));
    s.z[n()] = T(0);
    for (Index i = 0; i < w.n1; ++i) s.b[i] = T(0);
    for (Index j = 0; j < w.m; ++j) s.mu[j] = static_cast<T>(dmu[j] * c / wide(E[j]));
    sensitivity::add_products(H, w.A, Vector<const T>{s.z, w.n1}, read(s.mu), s.b, s.r);
    for (Index i = 0; i < n(); ++i) out[i] = wide(s.b[i]) / (wide(D[i]) * c);
    for (Index j = 0; j < w.m; ++j) y[j] = wide(s.r[j]) / wide(E[j]);
  }

 private:
  static const T* read(const T* v) { return v; }
};

// How the forces of the rows of a fit follow its data (mc,).
struct Forces {
  double* force;          // of a row: C x - target, or its limit, or 0 inside the range
  double *lower, *upper;  // how its target follows lbC and ubC
  double* push;           // how it follows wC: 1 or -1 at the limit
};

// The change of the solution for the changes p of the data. C(q, i) is an entry of the rows of a
// fit.
template <class H_, class A_, class Rows, class P, class T = typename A_::Entry>
bool change(const FaceSystem<H_, A_>& face, const Forces& F, Index mc, const Rows& C, const P& p,
            const measure::Output<T>& at, T* x, T* lam_x, T* lam_A) {
  const Index n = face.n(), m = face.w.m;
  const Scratch<T>& s = face.s;
  const auto of = [](const T* v, Index k) { return v == nullptr ? 0.0 : wide(v[k]); };
  for (Index i = 0; i < n; ++i) s.slope[i] = of(p.f, i);  // of the gradient, for a fixed x
  for (Index j = 0; j < m; ++j) s.moved[j] = s.dmu[j] = 0.0;
  if (!given::is_absent(p.H)) {
    given::for_entries(p.H, n, n, [&](Index i, Index k, Index e) {
      s.slope[i] += wide(p.H.values[e]) * wide(at.x[k]);
    });
  }
  if (!given::is_absent(p.A)) {
    given::for_entries(p.A, m, n, [&](Index j, Index k, Index e) {
      s.slope[k] += wide(p.A.values[e]) * wide(at.lam_A[j]);
      s.moved[j] -= wide(p.A.values[e]) * wide(at.x[k]);
    });
  }
  for (Index q = 0; q < mc; ++q) {
    const double force = F.push[q] * of(p.wC, q) - F.lower[q] * of(p.lbC, q) -
                         F.upper[q] * of(p.ubC, q) - (F.lower[q] + F.upper[q]) * of(p.d, q);
    for (Index i = 0; i < n && force != 0.0; ++i) s.slope[i] += C(q, i) * force;
  }
  for (Index i = 0; i < n; ++i) s.dx[i] = face.lower(i) * of(p.lb, i) + face.upper(i) * of(p.ub, i);
  for (Index j = 0; j < m; ++j) {
    s.moved[j] += face.lower(n + j) * of(p.lbA, j) + face.upper(n + j) * of(p.ubA, j);
  }
  face.apply(s.dx, s.dmu, s.hx, s.ax);
  for (Index i = 0; i < n; ++i) s.right[i] = -s.slope[i] - s.hx[i];
  for (Index j = 0; j < m; ++j) s.moved[j] -= s.ax[j];
  if (!face.solve(s.right, s.moved, s.dz, s.dmu)) return false;
  for (Index i = 0; i < n; ++i) s.dx[i] += s.dz[i];
  face.apply(s.dx, s.dmu, s.hx, s.ax);
  for (Index i = 0; i < n; ++i) {
    x[i] = static_cast<T>(s.dx[i]);
    lam_x[i] = face.held(i) ? static_cast<T>(-s.slope[i] - s.hx[i]) : T(0);
  }
  for (Index j = 0; j < m; ++j) lam_A[j] = static_cast<T>(s.dmu[j]);
  return true;
}

// For the gradient of L(x), v = dL/dx: dz and dmu solve the system for v, and dx is what the bounds
// of the variables carry.
template <class H_, class A_, class T = typename A_::Entry>
bool adjoint(const FaceSystem<H_, A_>& face, const T* v) {
  const Index n = face.n();
  const Scratch<T>& s = face.s;
  for (Index i = 0; i < n; ++i) s.right[i] = wide(v[i]);
  for (Index j = 0; j < face.w.m; ++j) s.moved[j] = 0.0;
  if (!face.solve(s.right, s.moved, s.dz, s.dmu)) return false;
  face.apply(s.dz, s.dmu, s.hx, s.ax);
  for (Index i = 0; i < n; ++i) s.dx[i] = face.held(i) ? s.right[i] - s.hx[i] : 0.0;
  return true;
}

}  // namespace nppro::derivative
