// Kernels of the dyadic face factor: the port of nppro/core/kernels.py.
//
// The functions have the names of the reference, which documents them. Every operation is done in
// the same order and the same precision, so the results have the same bits (docs/cpp-port.md): a
// product of two entries is a T, and a sum that starts at 0.0 in Python is a double, for float too.
//
// dyadic_delete gets one matrix as M and as X, so these two are not NPPRO_RESTRICT.
#pragma once

#include <cmath>
#include <limits>

#include "arrays.hpp"
#include "settings.hpp"

namespace nppro {
namespace kernels {

// first of dyadic_add_rows for rows without leading zeros
constexpr Index FULL_ROWS = 0;

template <class T>
double machine_eps() {
  return wide(std::numeric_limits<T>::epsilon());
}

// A difference that keeps less than this part of its terms has lost over half of its digits.
inline double half_digits(double eps) { return std::sqrt(eps); }

inline double rounding_gamma(Index k, double eps) {
  const double e = static_cast<double>(k) * eps;
  return e / (1.0 - e);
}

template <class T>
double diag_ratio(Matrix<const T> M, Index n) {
  if (n == 0) return 1.0;
  T mx = M[0][0];
  T mn = M[0][0];
  for (Index i = 1; i < n; ++i) {
    const T d = M[i][i];
    if (d > mx) mx = d;
    if (d < mn) mn = d;
  }
  return wide(mx / mn);
}

template <class T>
double kappa(Matrix<const T> M, Index n) {
  return std::sqrt(diag_ratio(M, n));
}

// The squared relative pivot below which a row of a factor updated with differences is dependent.
template <class T>
double dependent_tol2(Matrix<const T> RS, Index K, double eps) {
  return settings::ROUNDING * eps * diag_ratio(RS, K);
}

// A distinct number of the index k in [0, 1), without a pattern.
inline double scattered(Index k) {
  constexpr double GOLDEN = 0.6180339887498949;
  return std::fmod(static_cast<double>(k) * GOLDEN, 1.0);
}

// ----------------------------------------------------------------------- four rows at a time

// out += r0 y[0] + r1 y[1] + r2 y[2] + r3 y[3], added in this order: the bits of four single rows,
// in one pass over out.
template <class T>
void add_four_rows(const T* r0, const T* r1, const T* r2, const T* r3, const T* y, Index n,
                   T* NPPRO_RESTRICT out) {
  const T y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3];
  for (Index i = 0; i < n; ++i) {
    out[i] = (((out[i] + r0[i] * y0) + r1[i] * y1) + r2[i] * y2) + r3[i] * y3;
  }
}

// s[q] += the sum of r_q[i] x[i], for four rows side by side: each sum keeps its order.
template <class T>
void add_four_sums(const T* r0, const T* r1, const T* r2, const T* r3, const T* x, Index n,
                   double* NPPRO_RESTRICT s) {
  for (Index i = 0; i < n; ++i) {
    const T xi = x[i];
    s[0] += wide(r0[i] * xi);
    s[1] += wide(r1[i] * xi);
    s[2] += wide(r2[i] * xi);
    s[3] += wide(r3[i] * xi);
  }
}

// out += sum_q factor(q) M[row_of(q)] over the factors that are not zero.
template <class T, class R, class F>
void add_scaled_rows(Matrix<const T> M, const R& row_of, const F& factor, Index count, Index ncols,
                     T* NPPRO_RESTRICT out) {
  const T* rows[4];
  T y[4];
  Index held = 0;
  for (Index q = 0; q < count; ++q) {
    const T f = factor(q);
    if (f == T(0)) continue;
    rows[held] = M[row_of(q)];
    y[held] = f;
    if (++held < 4) continue;
    add_four_rows(rows[0], rows[1], rows[2], rows[3], y, ncols, out);
    held = 0;
  }
  for (Index c = 0; c < held; ++c) {
    const T* NPPRO_RESTRICT row = rows[c];
    for (Index i = 0; i < ncols; ++i) out[i] += row[i] * y[c];
  }
}

// ------------------------------------------------------------------------- triangular solves

// The rows i to i + 3 of trsv_unit: the columns behind them first, then the four among themselves.
template <class T>
void substitute_four_back(Matrix<const T> M, Index i, Index n, T* b) {
  const T *r0 = M[i], *r1 = M[i + 1], *r2 = M[i + 2], *r3 = M[i + 3];
  const T* known = b + i + 4;
  const Index c = i + 4;
  double s[4] = {0.0, 0.0, 0.0, 0.0};
  add_four_sums(r0 + c, r1 + c, r2 + c, r3 + c, known, n - c, s);
  T* x = b + i;
  x[3] = static_cast<T>(wide(x[3]) - s[3]);
  s[2] = s[2] + wide(r2[i + 3] * x[3]);
  x[2] = static_cast<T>(wide(x[2]) - s[2]);
  s[1] = s[1] + wide(r1[i + 3] * x[3]) + wide(r1[i + 2] * x[2]);
  x[1] = static_cast<T>(wide(x[1]) - s[1]);
  s[0] = s[0] + wide(r0[i + 3] * x[3]) + wide(r0[i + 2] * x[2]) + wide(r0[i + 1] * x[1]);
  x[0] = static_cast<T>(wide(x[0]) - s[0]);
}

// From the last row back; the rows left over come first, where they are short.
template <class T>
void trsv_unit(Matrix<const T> M, Index n, T* b) {
  Index i = n - 1;
  for (; i >= n - n % 4; --i) {
    const T* row = M[i];
    double s = 0.0;
    for (Index j = i + 1; j < n; ++j) s += wide(row[j] * b[j]);
    b[i] = static_cast<T>(wide(b[i]) - s);
  }
  for (i -= 3; i >= 0; i -= 4) substitute_four_back(M, i, n, b);
}

// The rows i to i + 3 of trsv_unit_t.
template <class T>
void substitute_four(Matrix<const T> M, Index i, Index n, T* b) {
  for (Index r = i + 1; r < i + 4; ++r) {  // the four among themselves
    for (Index c = i; c < r; ++c) b[r] -= M[c][r] * b[c];
  }
  const T minus[4] = {-b[i], -b[i + 1], -b[i + 2], -b[i + 3]};
  const Index below = i + 4;
  add_four_rows(M[i] + below, M[i + 1] + below, M[i + 2] + below, M[i + 3] + below, minus,
                n - below, b + below);
}

template <class T>
void trsv_unit_t(Matrix<const T> M, Index n, T* NPPRO_RESTRICT b) {
  Index i = 0;
  for (; i + 3 < n; i += 4) substitute_four(M, i, n, b);
  for (; i < n; ++i) {
    const T* NPPRO_RESTRICT row = M[i];
    const T bi = b[i];
    for (Index j = i + 1; j < n; ++j) b[j] -= row[j] * bi;
  }
}

// b = D^-1 b. Returns b'D^-1 b.
template <class T>
double div_diag(Matrix<const T> M, Index n, T* b) {
  double total = 0.0;
  for (Index i = 0; i < n; ++i) {
    const double old = wide(b[i]);
    b[i] = b[i] / M[i][i];
    total += old * wide(b[i]);
  }
  return total;
}

// b = (U'DU)^-1 b. Returns b'(U'DU)^-1 b.
template <class T>
double ldl_solve(Matrix<const T> M, Index n, T* b) {
  trsv_unit_t(M, n, b);
  const double total = div_diag(M, n, b);
  trsv_unit(M, n, b);
  return total;
}

// -------------------------------------------------------------- products with X and the data

// Four rows at a time; the sum of each row keeps its order.
template <class T>
void gemv(Matrix<const T> M, const T* NPPRO_RESTRICT x, Index ncols, T* NPPRO_RESTRICT out) {
  Index j = 0;
  for (; j + 3 < M.rows; j += 4) {
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    add_four_sums(M[j], M[j + 1], M[j + 2], M[j + 3], x, ncols, s);
    for (Index q = 0; q < 4; ++q) out[j + q] = static_cast<T>(s[q]);
  }
  for (; j < M.rows; ++j) {
    const T* row = M[j];
    double s = 0.0;
    for (Index i = 0; i < ncols; ++i) s += wide(row[i] * x[i]);
    out[j] = static_cast<T>(s);
  }
}

// out -= M x, row by row as gemv.
template <class T>
void gemv_sub(Matrix<const T> M, const T* NPPRO_RESTRICT x, Index ncols, T* NPPRO_RESTRICT out) {
  Index j = 0;
  for (; j + 3 < M.rows; j += 4) {
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    add_four_sums(M[j], M[j + 1], M[j + 2], M[j + 3], x, ncols, s);
    for (Index q = 0; q < 4; ++q) out[j + q] = static_cast<T>(wide(out[j + q]) - s[q]);
  }
  for (; j < M.rows; ++j) {
    const T* row = M[j];
    double s = 0.0;
    for (Index i = 0; i < ncols; ++i) s += wide(row[i] * x[i]);
    out[j] = static_cast<T>(wide(out[j]) - s);
  }
}

template <class T>
void gemv_t_add(Matrix<const T> M, const T* y, Index ncols, T* NPPRO_RESTRICT out) {
  add_scaled_rows(M, [](Index j) { return j; }, [y](Index j) { return y[j]; }, M.rows, ncols, out);
}

template <class T>
void gemv_xt(Matrix<const T> W, Index nF, Index K, const T* w, T* NPPRO_RESTRICT out) {
  const Index x = W.rows;  // X starts at column n'
  for (Index q = 0; q < K; ++q) out[q] = T(0);
  Index r = 0;
  for (; r + 3 < nF; r += 4) {
    add_four_rows(W[r] + x, W[r + 1] + x, W[r + 2] + x, W[r + 3] + x, w + r, K, out);
  }
  for (; r < nF; ++r) {
    const T wr = w[r];
    const T* NPPRO_RESTRICT row = W[r] + x;
    for (Index q = 0; q < K; ++q) out[q] += row[q] * wr;
  }
}

template <class T>
void gemv_x(Matrix<const T> W, Index nF, Index K, const T* lam, T* out) {
  gemv(Matrix<const T>{W.data + W.rows, nF, K, W.ld}, lam, K, out);
}

template <class T>
T max_abs(const T* a, Index count) {
  constexpr Index LANES = 8;  // for the vector units: the largest is the same in any order
  T out[LANES] = {};
  const auto look = [&out](T v, Index t) { out[t] = v > out[t] ? v : out[t]; };
  Index i = 0;
  for (; i + LANES <= count; i += LANES) {
    for (Index t = 0; t < LANES; ++t) look(std::abs(a[i + t]), t);
  }
  for (; i < count; ++i) look(std::abs(a[i]), 0);
  for (Index t = 1; t < LANES; ++t) look(out[t], 0);
  return out[0];
}

// ------------------------------------------------------------------------- dyadic rotations

template <class T>
struct Rotation {
  T a, c, m, g, d;  // the coefficients, then the new weights of v and u
};

template <class T>
Rotation<T> rotation(T a, T g, T d) {
  const T t = g * a * a;
  if (!(t > static_cast<T>(settings::SMALL_WEIGHT * settings::SMALL_WEIGHT)))
    return {T(0), T(1), T(0), g, d};
  const T h = t + d;
  const T c = d / h;
  return {a, c, a * g / h, g * c, h};
}

// n: the length of v.
template <class T>
T settle(T* v, Index n, T g) {
  if (!(g > T(0) && g < static_cast<T>(settings::SMALL_WEIGHT))) return g;
  const T root = std::sqrt(g);
  for (Index j = 0; j < n; ++j) v[j] *= root;
  return T(1);
}

template <class T>
void pass_down(T* NPPRO_RESTRICT top, T* NPPRO_RESTRICT bot, Index n, const Rotation<T>& r) {
  const T a = r.a, c = r.c, m = r.m;
  for (Index j = 0; j < n; ++j) {
    const T x = bot[j];
    const T y = top[j];
    bot[j] = y - x * a;
    top[j] = c * x + m * y;
  }
}

// M and X may be the same matrix: each pass works on two different rows of one of them.
template <class T>
double dyadic_delete(Matrix<T> M, Index p, Index n, Matrix<T> X, Index xc0, Index xc1) {
  for (Index i = 0; i < p; ++i) {
    T* row = M[i];
    for (Index j = p; j < n - 1; ++j) row[j] = row[j + 1];
  }
  T g = M[p][p];
  for (Index j = p; j < n - 1; ++j) M[p][j] = M[p][j + 1];
  settle(X[p] + xc0, xc1 - xc0, g);
  g = settle(M[p] + p, n - 1 - p, g);
  for (Index r = p; r < n - 1; ++r) {
    T* top = M[r];
    T* bot = M[r + 1];
    const T d = bot[r + 1];
    for (Index j = r + 1; j < n - 1; ++j) bot[j] = bot[j + 1];
    const Rotation<T> rot = rotation(top[r], g, d);
    g = rot.g;
    top[r] = rot.d;
    pass_down(top + r + 1, bot + r + 1, n - 2 - r, rot);
    pass_down(X[r] + xc0, X[r + 1] + xc0, xc1 - xc0, rot);
    settle(X[r + 1] + xc0, xc1 - xc0, g);
    g = settle(bot + r + 1, n - 2 - r, g);
  }
  return wide(g);
}

// ------------------------------------------------------ products with a unit lower triangle

template <class T>
void trmv_unit(Matrix<const T> L, const T* NPPRO_RESTRICT x, T* NPPRO_RESTRICT out) {
  const Index n = L.rows;
  Index q = 0;
  for (; q + 3 < n; q += 4) {
    const T *r0 = L[q], *r1 = L[q + 1], *r2 = L[q + 2], *r3 = L[q + 3];
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (Index i = 0; i < q; ++i) {
      const T xi = x[i];
      s0 += wide(r0[i] * xi);
      s1 += wide(r1[i] * xi);
      s2 += wide(r2[i] * xi);
      s3 += wide(r3[i] * xi);
    }
    const T x0 = x[q], x1 = x[q + 1], x2 = x[q + 2], x3 = x[q + 3];
    out[q] = static_cast<T>(s0 + wide(x0));
    out[q + 1] = static_cast<T>(s1 + wide(r1[q] * x0) + wide(x1));
    out[q + 2] = static_cast<T>(s2 + wide(r2[q] * x0) + wide(r2[q + 1] * x1) + wide(x2));
    s3 += wide(r3[q] * x0 + r3[q + 1] * x1 + r3[q + 2] * x2);
    out[q + 3] = static_cast<T>(s3 + wide(x3));
  }
  for (; q < n; ++q) {
    const T* row = L[q];
    double s = 0.0;
    for (Index i = 0; i < q; ++i) s += wide(row[i] * x[i]);
    out[q] = static_cast<T>(s + wide(x[q]));
  }
}

// Four rows at a time: what they share, then the triangle between them.
template <class T>
void trmv_unit_t_add(Matrix<const T> L, const T* y, T* NPPRO_RESTRICT out) {
  Index q = 0;
  for (; q + 3 < L.rows; q += 4) {
    add_four_rows(L[q], L[q + 1], L[q + 2], L[q + 3], y + q, q, out);
    for (Index r = q; r < q + 4; ++r) {
      out[r] += y[r];
      for (Index i = q; i < r; ++i) out[i] += L[r][i] * y[r];
    }
  }
  for (; q < L.rows; ++q) {
    const T* NPPRO_RESTRICT row = L[q];
    const T yq = y[q];
    out[q] += yq;
    for (Index i = 0; i < q; ++i) out[i] += row[i] * yq;
  }
}

// ------------------------------------------------------------------- rows enter and leave

// nv: the length of v, the columns that take the rotations.
template <class T>
double dyadic_add_row(Matrix<T> W, Index n, T* NPPRO_RESTRICT v, Index nv, double g) {
  T carry = settle(v, nv, static_cast<T>(g));
  for (Index i = 0; i < n; ++i) {
    T* NPPRO_RESTRICT row = W[i];
    const Rotation<T> r = rotation(v[i], carry, row[i]);
    carry = r.g;
    if (r.a == T(0)) continue;
    row[i] = r.d;
    for (Index j = i + 1; j < nv; ++j) {
      const T x = row[j];
      const T y = v[j];
      v[j] = y - x * r.a;
      row[j] = r.c * x + r.m * y;
    }
    carry = settle(v + i + 1, nv - i - 1, carry);
  }
  return wide(carry);
}

template <class T>
void add_four(Matrix<T> W, Index n, Matrix<T> V, const T* g, Index q, Index nc, Index first) {
  T* NPPRO_RESTRICT v0 = V[q];
  T* NPPRO_RESTRICT v1 = V[q + 1];
  T* NPPRO_RESTRICT v2 = V[q + 2];
  T* NPPRO_RESTRICT v3 = V[q + 3];
  T g0 = settle(v0 + first, nc - first, g[q]);
  T g1 = settle(v1 + first, nc - first, g[q + 1]);
  T g2 = settle(v2 + first, nc - first, g[q + 2]);
  T g3 = settle(v3 + first, nc - first, g[q + 3]);
  for (Index i = first; i < n; ++i) {
    T* NPPRO_RESTRICT row = W[i];
    const Rotation<T> r0 = rotation(v0[i], g0, row[i]);
    const Rotation<T> r1 = rotation(v1[i], g1, r0.d);
    const Rotation<T> r2 = rotation(v2[i], g2, r1.d);
    const Rotation<T> r3 = rotation(v3[i], g3, r2.d);
    g0 = r0.g;
    g1 = r1.g;
    g2 = r2.g;
    g3 = r3.g;
    if (r0.a == T(0) && r1.a == T(0) && r2.a == T(0) && r3.a == T(0)) continue;
    row[i] = r3.d;
    for (Index j = i + 1; j < nc; ++j) {
      T x = row[j];
      T y = v0[j];
      v0[j] = y - x * r0.a;
      x = r0.c * x + r0.m * y;
      y = v1[j];
      v1[j] = y - x * r1.a;
      x = r1.c * x + r1.m * y;
      y = v2[j];
      v2[j] = y - x * r2.a;
      x = r2.c * x + r2.m * y;
      y = v3[j];
      v3[j] = y - x * r3.a;
      row[j] = r3.c * x + r3.m * y;
    }
    const Index rest = nc - i - 1;
    g0 = settle(v0 + i + 1, rest, g0);
    g1 = settle(v1 + i + 1, rest, g1);
    g2 = settle(v2 + i + 1, rest, g2);
    g3 = settle(v3 + i + 1, rest, g3);
  }
}

template <class T>
void dyadic_add_rows(Matrix<T> W, Index n, Matrix<T> V, const T* g, Index rows, Index nc,
                     Index first) {
  const Index grouped = rows - rows % 4;
  for (Index q = 0; q < grouped; q += 4) add_four(W, n, V, g, q, nc, first);
  for (Index q = grouped; q < rows; ++q) dyadic_add_row(W, n, V[q], nc, wide(g[q]));
}

// nv: the length of v and q.
template <class T>
double dyadic_remove_row(Matrix<T> W, Index n, const T* v, Index nv, double g, T* NPPRO_RESTRICT q,
                         T* sig, double tau2) {
  for (Index i = 0; i < n; ++i) q[i] = v[i];
  trsv_unit_t(Matrix<const T>{W.data, W.rows, W.cols, W.ld}, n, q);
  double s2 = 0.0;
  for (Index i = 0; i < n; ++i) {
    if (!(W[i][i] > T(0))) return 0.0;
    s2 += wide(q[i] * q[i] / W[i][i]);
  }
  const double alpha2 = 1.0 - g * s2;
  if (!(alpha2 > tau2)) return 0.0;
  const double last = alpha2 / g;
  double acc = last;
  for (Index i = n - 1; i >= 0; --i) {
    acc += wide(q[i] * q[i] / W[i][i]);
    sig[i] = static_cast<T>(acc);
  }
  for (Index i = 0; i < nv; ++i) q[i] = v[i];
  for (Index k = 0; k < n; ++k) {
    T* NPPRO_RESTRICT row = W[k];
    const T dk = row[k];
    const T a = q[k];
    const double sk = wide(sig[k]);
    const double sk1 = k + 1 < n ? wide(sig[k + 1]) : last;
    const T c = static_cast<T>(sk / sk1);
    const T m = static_cast<T>(wide(a / dk) / sk1);
    for (Index j = k + 1; j < nv; ++j) {
      const T x = row[j];
      const T y = q[j];
      q[j] = y - x * a;
      row[j] = c * x - m * y;
    }
    row[k] = static_cast<T>(wide(dk) * (sk1 / sk));
  }
  return alpha2;
}

// S: the precision of the scaling.
template <class T, class S>
void scale_into(Matrix<const T> M, const S* left, const S* right, double c, Matrix<T> out) {
  for (Index i = 0; i < M.rows; ++i) {
    const double li = c * wide(left[i]);
    const T* row = M[i];
    T* to = out[i];
    for (Index j = 0; j < M.cols; ++j) to[j] = static_cast<T>((li * wide(row[j])) * wide(right[j]));
  }
}

}  // namespace kernels
}  // namespace nppro
