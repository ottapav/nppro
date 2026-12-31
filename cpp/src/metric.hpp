// Metric access, every read of H by the core: the port of nppro/core/metric.py.
//
// Three storages: a dense symmetric Matrix, a sparse symmetric Csr (without the slot of kappa), and
// the Factor of least squares, H = C'GC, which is never formed. The reference has a dense and a
// sparse version of each function. They differ only in the walk over the entries, so here one
// template M serves both, on the accessors of data.hpp, and Factor has an overload of its own.
//
// Before many rows are read against one vector (row_dot, row_gather_dot, row_abs_dot), the
// matching prepare_* is called with it. rows(H) = 0 is the identity metric of a linear program.
//
// A running sum that the caller starts (s0) is kept in the wider type of s0 and the data.
#pragma once

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "arrays.hpp"
#include "data.hpp"
#include "kernels.hpp"
#include "pairs.hpp"
#include "settings.hpp"

namespace nppro {

// The fit 1/2 |G^(1/2) (C x - d)|^2 of least squares. C has mc rows and is stored as Ct = C'. A
// tall fit is held as its dyadic QR: C = U unit upper triangular (tri), g = D.
template <class T>
struct Factor {
  using Entry = T;
  Matrix<T> Ct;        // (n, mc)
  T *g, *d;            // (mc,) weights and target
  T *e, *b, *cn, *bn;  // (n,) |C|'G|d|, C'Gd, diag(H), row sums of |C|'G|C|
  T* rest;             // (1,) half the residual sum of squares that no x can fit
  T *r, *u;            // (mc,) scratch
  T *z, *s;            // (n,) scratch
  Matrix<T> block;     // scratch: rows of C on their way into a factor
  T* weights;          // scratch: their weights
  bool tri;
};

namespace metric {

// ------------------------------------------------------------- the terms that a Factor carries

// Entries of column i of C that may be nonzero.
template <class T>
Index height(const Factor<T>& H, Index i) {
  return H.tri ? i + 1 : H.Ct.cols;
}

// b and e, which follow from the target d.
template <class T>
void describe_target(const Factor<T>& H) {
  for (Index i = 0; i < H.Ct.rows; ++i) {
    const T* ci = H.Ct[i];
    const Index count = height(H, i);
    double term = 0.0;
    double size = 0.0;
    for (Index q = 0; q < count; ++q) {
      const T t = ci[q] * (H.g[q] * H.d[q]);
      term += wide(t);
      size += wide(std::abs(t));
    }
    H.b[i] = static_cast<T>(term);
    H.e[i] = static_cast<T>(size);
  }
}

// cn and bn, which follow from C and g, and the terms of d.
template <class T>
void describe(const Factor<T>& H) {
  for (Index q = 0; q < H.Ct.cols; ++q) {
    double s = 0.0;
    for (Index i = 0; i < H.Ct.rows; ++i) s += wide(std::abs(H.Ct[i][q]));
    H.u[q] = static_cast<T>(wide(H.g[q]) * s);
  }
  for (Index i = 0; i < H.Ct.rows; ++i) {
    const T* ci = H.Ct[i];
    const Index count = height(H, i);
    double square = 0.0;
    double size = 0.0;
    for (Index q = 0; q < count; ++q) {
      square += wide(H.g[q] * ci[q] * ci[q]);
      size += wide(std::abs(ci[q]) * H.u[q]);
    }
    H.cn[i] = static_cast<T>(square);
    H.bn[i] = static_cast<T>(size);
  }
  describe_target(H);
}

// Make H, a triangle, the fit whose rows [C | d] are reduced to W (rows::RowFactor).
template <class T>
void load_triangle(const Factor<T>& H, Matrix<const double> W) {
  const Index n = H.Ct.rows;
  for (Index i = 0; i < n; ++i) {
    T* ci = H.Ct[i];
    for (Index q = 0; q < n; ++q) ci[q] = q < i ? static_cast<T>(W[q][i]) : T(0);
    ci[i] = T(1);
    H.g[i] = static_cast<T>(W[i][i]);
    H.d[i] = static_cast<T>(W[i][n]);
  }
  H.rest[0] = static_cast<T>(0.5 * W[n][n]);
  describe(H);
}

// ----------------------------------------------------------------- products with C of a Factor

// out = C x
template <class T>
void apply(const Factor<T>& H, const T* x, T* out) {
  for (Index q = 0; q < H.Ct.cols; ++q) out[q] = T(0);
  if (H.tri) {
    kernels::trmv_unit_t_add(read_only(H.Ct), x, out);
  } else {
    kernels::gemv_t_add(read_only(H.Ct), x, H.Ct.cols, out);
  }
}

// out = C' y
template <class T>
void apply_t(const Factor<T>& H, const T* y, T* out) {
  if (H.tri) {
    kernels::trmv_unit(read_only(H.Ct), y, out);
  } else {
    kernels::gemv(read_only(H.Ct), y, H.Ct.cols, out);
  }
}

// out += C' y
template <class T>
void add_apply_t(const Factor<T>& H, const T* y, T* out) {
  apply_t(H, y, H.s);
  for (Index i = 0; i < H.Ct.rows; ++i) out[i] += H.s[i];
}

// y = G y
template <class T>
void weigh(const Factor<T>& H, T* y) {
  for (Index q = 0; q < H.Ct.cols; ++q) y[q] *= H.g[q];
}

template <class T>
double column_dot(const Factor<T>& H, Index i, const T* u) {
  const T* col = H.Ct[i];
  const Index count = height(H, i);
  double s = 0.0;
  for (Index q = 0; q < count; ++q) s += wide(col[q] * u[q]);
  return s;
}

// --------------------------------------------------------------------------- what H is

template <class M>
Index rows(const M& H) {
  return H.rows;
}

template <class T>
Index rows(const Factor<T>& H) {
  return H.Ct.rows;
}

// H as a matrix for row walks. A Factor has none to walk and gives its C': nothing reads it.
template <class M>
M entries(const M& H) {
  return H;
}

template <class T>
Matrix<T> entries(const Factor<T>& H) {
  return H.Ct;
}

template <class M>
double max_abs(const M& H) {
  return data::max_abs(H);
}

template <class T>
double max_abs(const Factor<T>& H) {
  double out = 0.0;  // max|C'GC| is on the diagonal
  for (Index i = 0; i < H.Ct.rows; ++i) out = std::max(out, wide(H.cn[i]));
  return out;
}

// Terms per component of the gradient's product beyond those of H x.
template <class M>
Index extra_terms(const M&) {
  return 0;
}

template <class T>
Index extra_terms(const Factor<T>& H) {
  return H.Ct.cols;
}

template <class M>
auto entry(const M& H, Index i, Index j) {
  return data::entry(H, i, j);
}

template <class T>
double entry(const Factor<T>& H, Index i, Index j) {
  const Index count = std::min(height(H, i), height(H, j));
  double s = 0.0;
  for (Index q = 0; q < count; ++q) s += wide(H.g[q] * H.Ct[i][q] * H.Ct[j][q]);
  return s;
}

// Relative pivot of the face factor up to which a column is dependent.
template <class M>
double rank_floor(const M&, double eps) {
  return eps;
}

template <class T>
double rank_floor(const Factor<T>&, double eps) {
  return (settings::FACTOR_RANK * eps) * (settings::FACTOR_RANK * eps);
}

// Whether the engine refines the optimum by its Newton steps.
template <class M>
constexpr bool refines_by_step(const M&) {
  return false;
}

template <class T>
constexpr bool refines_by_step(const Factor<T>&) {
  return true;
}

// ----------------------------------------------------------------------- products with H

// out = H x, or C'G(C x - d)
template <class M>
void gradient_term(const M& H, const typename M::Entry* x, typename M::Entry* out) {
  data::mul(H, x, H.rows, out);
}

template <class T>
void gradient_term(const Factor<T>& H, const T* x, T* out) {
  T* r = H.r;
  apply(H, x, r);
  // the cancellation, in the space of the fit
  for (Index q = 0; q < H.Ct.cols; ++q) r[q] = H.g[q] * (r[q] - H.d[q]);
  apply_t(H, r, out);
}

// hi + lo += the gradient term, accurately. a, b: scratch of pairs::LANES entries each.
template <class M>
void add_term(const M& H, const typename M::Entry* x, typename M::Entry* hi, typename M::Entry* lo,
              typename M::Entry*, typename M::Entry*) {
  pairs::mul_t_add(H, x, H.rows, hi, lo);
}

template <class T>
void add_term(const Factor<T>& H, const T* x, T* hi, T* lo, T* a, T* b) {
  using pairs::Pair;
  T *r = H.r, *u = H.u;  // r + u = G (C x - d)
  for (Index q = 0; q < H.Ct.cols; ++q) {
    r[q] = T(0);
    u[q] = T(0);
  }
  for (Index i = 0; i < H.Ct.rows; ++i) pairs::add_scaled(H.Ct[i], x[i], height(H, i), r, u);
  for (Index q = 0; q < H.Ct.cols; ++q) {
    const Pair<T> s = pairs::two_sum(r[q], -H.d[q]);
    const Pair<T> p = pairs::two_product(H.g[q], s.hi);
    const Pair<T> v = pairs::two_sum(p.hi, p.lo + H.g[q] * (s.lo + u[q]));
    r[q] = v.hi;
    u[q] = v.lo;
  }
  for (Index i = 0; i < H.Ct.rows; ++i) {
    const Pair<T> s = pairs::row_dot(H.Ct, i, r, height(H, i), a, b);
    const Pair<T> t = pairs::two_sum(hi[i], s.hi);
    hi[i] = t.hi;
    lo[i] = static_cast<T>(wide(lo[i]) + (wide(t.lo + s.lo) + column_dot(H, i, u)));
  }
}

// |G^(1/2) C v|, the size of a refining step
template <class M>
double fit_norm(const M&, const typename M::Entry*) {
  return 0.0;
}

template <class T>
double fit_norm(const Factor<T>& H, const T* v) {
  T* r = H.r;
  apply(H, v, r);
  double s = 0.0;
  for (Index q = 0; q < H.Ct.cols; ++q) s += wide(H.g[q] * r[q] * r[q]);
  return std::sqrt(s);
}

// 1/2 |G^(1/2) (C x - d)|^2 over all rows of the fit
template <class M>
double fit_cost(const M&, const typename M::Entry*) {
  return 0.0;
}

template <class T>
double fit_cost(const Factor<T>& H, const T* x) {
  T* r = H.r;
  apply(H, x, r);
  double s = 0.0;
  for (Index q = 0; q < H.Ct.cols; ++q) {
    const T miss = r[q] - H.d[q];
    s += wide(H.g[q] * miss * miss);
  }
  return 0.5 * s + wide(H.rest[0]);
}

// max (|C|'G|d|), the part of the gradient term's rounding bound that x does not scale
template <class M>
double offset_norm(const M&) {
  return 0.0;
}

template <class T>
double offset_norm(const Factor<T>& H) {
  double out = 0.0;
  for (Index i = 0; i < H.Ct.rows; ++i) out = std::max(out, wide(H.e[i]));
  return out;
}

// C'Gd, what gradient_term subtracts from H x; empty without a fit
template <class M>
Vector<const typename M::Entry> fit_target(const M&) {
  return {nullptr, 0};
}

template <class T>
Vector<const T> fit_target(const Factor<T>& H) {
  return {H.b, H.Ct.rows};
}

// out += H x, the terms with x[j] = 0 skipped
template <class M>
void mul_add(const M& H, const typename M::Entry* x, typename M::Entry* out) {
  data::mul_t_add(H, x, H.rows, out);
}

template <class T>
void mul_add(const Factor<T>& H, const T* x, T* out) {
  apply(H, x, H.r);
  weigh(H, H.r);
  add_apply_t(H, H.r, out);
}

// ----------------------------------------------------------------------- rows of H

template <class M>
void prepare_dot(const M&, const typename M::Entry*) {}

template <class T>
void prepare_dot(const Factor<T>& H, const T* x) {
  apply(H, x, H.u);
  weigh(H, H.u);
}

template <class M>
void prepare_gather(const M&, const std::int32_t*, const typename M::Entry*, Index) {}

template <class T>
void prepare_gather(const Factor<T>& H, const std::int32_t* perm, const T* v, Index count) {
  T* NPPRO_RESTRICT u = H.u;
  for (Index q = 0; q < H.Ct.cols; ++q) u[q] = T(0);
  for (Index t = 0; t < count; ++t) {
    const T vt = v[t];
    if (vt == T(0)) continue;
    const T* NPPRO_RESTRICT col = H.Ct[perm[t]];
    const Index tall = height(H, perm[t]);
    for (Index q = 0; q < tall; ++q) u[q] += col[q] * vt;
  }
  weigh(H, u);
}

template <class M>
void prepare_abs(const M&, const typename M::Entry*) {}

template <class T>
void prepare_abs(const Factor<T>& H, const T* x) {
  T* NPPRO_RESTRICT u = H.u;  // u = G |C||x|
  for (Index q = 0; q < H.Ct.cols; ++q) u[q] = T(0);
  for (Index i = 0; i < H.Ct.rows; ++i) {
    const T xi = std::abs(x[i]);
    if (xi == T(0)) continue;
    const T* NPPRO_RESTRICT col = H.Ct[i];
    const Index tall = height(H, i);
    for (Index q = 0; q < tall; ++q) u[q] += std::abs(col[q]) * xi;
  }
  weigh(H, u);
}

// s0 + sum_j H[i, j] x[j]
template <class M, class S>
auto row_dot(const M& H, Index i, const typename M::Entry* x, S s0) {
  using Sum = Wider<S, typename M::Entry>;
  Sum s = s0;
  const Index end = data::row_end(H, i, H.rows);
  for (Index p = data::row_begin(H, i); p < end; ++p) {
    s += Sum(data::row_val(H, i, p) * x[data::row_col(H, i, p)]);
  }
  return s;
}

template <class T, class S>
double row_dot(const Factor<T>& H, Index i, const T*, S s0) {
  return wide(s0) + column_dot(H, i, H.u);  // after prepare_dot
}

// s0 + sum_{t < count} H[i, perm[t]] v[t]
template <class M, class S>
auto row_gather_dot(const M& H, Index i, const std::int32_t* perm, const typename M::Entry* v,
                    Index count, S s0) {
  using Sum = Wider<S, typename M::Entry>;
  Sum s = s0;
  data::load_row(H, i);
  for (Index t = 0; t < count; ++t) s += Sum(data::loaded(H, i, perm[t]) * v[t]);
  data::unload_row(H, i);
  return s;
}

template <class T, class S>
double row_gather_dot(const Factor<T>& H, Index i, const std::int32_t*, const T*, Index, S s0) {
  return wide(s0) + column_dot(H, i, H.u);  // after prepare_gather
}

// s0 + sum_j |H[i, j] x[j]|, the rounding bound of the gradient term; Factor: |C|'G(|C||x| + |d|)
template <class M, class S>
auto row_abs_dot(const M& H, Index i, const typename M::Entry* x, S s0) {
  using Sum = Wider<S, typename M::Entry>;
  Sum s = s0;
  const Index end = data::row_end(H, i, H.rows);
  for (Index p = data::row_begin(H, i); p < end; ++p) {
    s += Sum(std::abs(data::row_val(H, i, p) * x[data::row_col(H, i, p)]));
  }
  return s;
}

template <class T, class S>
auto row_abs_dot(const Factor<T>& H, Index i, const T*, S s0) {
  using Sum = Wider<S, T>;
  Sum s = Sum(s0) + Sum(H.e[i]);  // after prepare_abs
  const T* col = H.Ct[i];
  const Index count = height(H, i);
  for (Index q = 0; q < count; ++q) s += Sum(std::abs(col[q]) * H.u[q]);
  return s;
}

// s0 + sum_j |H[i, j]|
template <class M, class S>
auto row_norm1(const M& H, Index i, S s0) {
  using Sum = Wider<S, typename M::Entry>;
  Sum s = s0;
  const Index end = data::row_end(H, i, H.rows);
  for (Index p = data::row_begin(H, i); p < end; ++p) s += Sum(std::abs(data::row_val(H, i, p)));
  return s;
}

template <class T, class S>
auto row_norm1(const Factor<T>& H, Index i, S s0) {
  using Sum = Wider<S, T>;
  return Sum(s0) + Sum(H.bn[i]);
}

// y += alpha H[:, j]
template <class M, class S>
void column_axpy(const M& H, Index j, S alpha, typename M::Entry* y) {
  using T = typename M::Entry;
  using Sum = Wider<S, T>;
  const Index end = data::col_end(H, j);
  for (Index p = data::col_begin(H, j); p < end; ++p) {
    T& yi = y[data::col_row(H, j, p)];
    yi = static_cast<T>(Sum(yi) + Sum(alpha) * Sum(data::col_val(H, j, p)));
  }
}

template <class T, class S>
void column_axpy(const Factor<T>& H, Index j, S alpha, T* y) {
  using Sum = Wider<S, T>;
  const T* col = H.Ct[j];
  for (Index q = 0; q < H.Ct.cols; ++q) {
    H.r[q] = static_cast<T>(Sum(alpha) * Sum(H.g[q]) * Sum(col[q]));
  }
  add_apply_t(H, H.r, y);
}

// ------------------------------------------------------------------- the factor of H[F,F] + rho I

constexpr Index CHOL_BLOCK = 8;  // rows of the pivot block

// W[:nF, :nF] = the upper triangle of H[F,F] + rho I, F = perm[:nF]
template <class M>
void gather(const M& H, const std::int32_t* perm, Index nF, double rho,
            Matrix<typename M::Entry> W) {
  using T = typename M::Entry;
  const bool empty = rows(H) == 0;  // an LP: H = 0
  for (Index i = 0; i < nF; ++i) {
    T* w = W[i];
    if (empty) {
      for (Index j = i; j < nF; ++j) w[j] = T(0);
    } else {
      data::load_row(H, perm[i]);
      for (Index j = i; j < nF; ++j) w[j] = data::loaded(H, perm[i], perm[j]);
      data::unload_row(H, perm[i]);
    }
    w[i] = static_cast<T>(wide(w[i]) + rho);
    for (Index j = 0; j < i; ++j) w[j] = T(0);
  }
}

template <class T>
void gather(const Factor<T>& H, const std::int32_t* perm, Index nF, double rho, Matrix<T> W) {
  for (Index i = 0; i < nF; ++i) {
    T* w = W[i];
    for (Index j = 0; j < nF; ++j) {
      w[j] = j >= i ? static_cast<T>(entry(H, perm[i], perm[j])) : T(0);
    }
    w[i] = static_cast<T>(wide(w[i]) + rho);
  }
}

// Factor W[:nF, :nF], filled by gather or more, in place. Returns 0, or i + 1 if pivot i is not
// positive relative to its diagonal entry. Right-looking: CHOL_BLOCK pivot rows are factored,
// then all rows below take their updates in one pass.
template <class H_, class T>
Index eliminate(const H_& H, const std::int32_t* perm, Index nF, double rho, Matrix<T> W) {
  const double eps = kernels::machine_eps<T>();
  const Index nh = rows(H);
  for (Index i0 = 0; i0 < nF; i0 += CHOL_BLOCK) {
    const Index i1 = std::min(i0 + CHOL_BLOCK, nF);
    for (Index i = i0; i < i1; ++i) {
      T* NPPRO_RESTRICT wi = W[i];
      for (Index q = i0; q < i; ++q) {  // the earlier pivot rows of this block
        const T* NPPRO_RESTRICT wq = W[q];
        const T a = wq[i] * wq[q];
        for (Index j = i; j < nF; ++j) wi[j] -= a * wq[j];
      }
      const double d0 = (perm[i] < nh ? wide(entry(H, perm[i], perm[i])) : 0.0) + rho;
      const double pivot = wide(wi[i]);
      if (!(d0 > 0.0 && pivot > eps * d0)) return i + 1;
      const double inv = 1.0 / pivot;
      for (Index j = i + 1; j < nF; ++j) wi[j] = static_cast<T>(wide(wi[j]) * inv);
    }
    if (i1 - i0 < CHOL_BLOCK) break;  // the last block: no rows below
    const T *r0 = W[i0], *r1 = W[i0 + 1], *r2 = W[i0 + 2], *r3 = W[i0 + 3];
    const T *r4 = W[i0 + 4], *r5 = W[i0 + 5], *r6 = W[i0 + 6], *r7 = W[i0 + 7];
    for (Index k = i1; k < nF; ++k) {
      T* NPPRO_RESTRICT wk = W[k];
      const T a0 = r0[k] * r0[i0], a1 = r1[k] * r1[i0 + 1];
      const T a2 = r2[k] * r2[i0 + 2], a3 = r3[k] * r3[i0 + 3];
      const T a4 = r4[k] * r4[i0 + 4], a5 = r5[k] * r5[i0 + 5];
      const T a6 = r6[k] * r6[i0 + 6], a7 = r7[k] * r7[i0 + 7];
      for (Index j = k; j < nF; ++j) {
        wk[j] -= a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j] + a4 * r4[j] + a5 * r5[j] +
                 a6 * r6[j] + a7 * r7[j];
      }
    }
  }
  return 0;
}

// U, D of H[F,F] + rho I into W[:nF, :nF]. Returns 0, or i + 1 if pivot i is too small.
template <class M>
Index ldl_inplace(const M& H, const std::int32_t* perm, Index nF, double rho,
                  Matrix<typename M::Entry> W) {
  gather(H, perm, nF, rho, W);
  return eliminate(H, perm, nF, rho, W);
}

// The dyadic QR of [G^(1/2) C[:, F]; sqrt(rho) I]: no pivot can turn negative.
template <class T>
Index ldl_inplace(const Factor<T>& H, const std::int32_t* perm, Index nF, double rho, Matrix<T> W) {
  const Index mc = H.Ct.cols;
  const double floor = rank_floor(H, kernels::machine_eps<T>());
  if (rho == 0.0 && nF > mc) return mc + 1;  // more columns than rows
  for (Index i = 0; i < nF; ++i) {
    for (Index j = 0; j < nF; ++j) W[i][j] = T(0);
    W[i][i] = static_cast<T>(rho);
  }
  for (Index begin = 0; begin < mc; begin += H.block.rows) {
    const Index count = std::min(H.block.rows, mc - begin);
    for (Index r = 0; r < nF; ++r) {
      const T* col = H.Ct[perm[r]];
      for (Index q = 0; q < count; ++q) H.block[q][r] = col[begin + q];
    }
    for (Index q = 0; q < count; ++q) H.weights[q] = H.g[begin + q];
    kernels::dyadic_add_rows(W, nF, H.block, H.weights, count, nF, kernels::FULL_ROWS);
  }
  for (Index i = 0; i < nF; ++i) {
    const double d0 = wide(H.cn[perm[i]]) + rho;
    if (!(d0 > 0.0 && wide(W[i][i]) > floor * d0)) return i + 1;
  }
  return 0;
}

// The pivot of variable i joining the factor. u = U^-T H[F, i] and g, the pivot as a difference,
// are the caller's.
template <class M>
double join_pivot(const M&, Index, const std::int32_t*, Index, Matrix<const typename M::Entry>,
                  const typename M::Entry*, double, double g) {
  return g;
}

// Factor: the same Schur complement as the sum of squares |r|^2 + rho |z|^2 + rho, where z fits
// column i of C on the columns F, with one corrected seminormal step, and r is its residual.
template <class T>
double join_pivot(const Factor<T>& H, Index i, const std::int32_t* perm, Index nF,
                  Matrix<const T> W, const T* u, double rho, double) {
  T *z = H.z, *s = H.s;
  T* NPPRO_RESTRICT r = H.r;
  const Index mc = H.Ct.cols;
  const auto residual = [&] {  // r = c - C_F z
    const T* c = H.Ct[i];
    for (Index q = 0; q < mc; ++q) r[q] = c[q];
    for (Index t = 0; t < nF; ++t) {
      const T* NPPRO_RESTRICT col = H.Ct[perm[t]];
      const T zt = z[t];
      for (Index q = 0; q < mc; ++q) r[q] -= col[q] * zt;
    }
  };
  for (Index t = 0; t < nF; ++t) z[t] = u[t];
  kernels::div_diag(W, nF, z);
  kernels::trsv_unit(W, nF, z);
  residual();
  weigh(H, H.r);
  for (Index t = 0; t < nF; ++t) {  // s = C_F' G r - rho z, then z += (U'DU)^-1 s
    double v = -rho * wide(z[t]);
    const T* col = H.Ct[perm[t]];
    for (Index q = 0; q < mc; ++q) v += wide(col[q] * r[q]);
    s[t] = static_cast<T>(v);
  }
  kernels::ldl_solve(W, nF, s);
  for (Index t = 0; t < nF; ++t) z[t] += s[t];
  residual();
  double out = rho;
  for (Index q = 0; q < mc; ++q) out += wide(H.g[q] * r[q] * r[q]);
  for (Index t = 0; t < nF; ++t) out += rho * wide(z[t]) * wide(z[t]);
  return out;
}

// 0 if H + shift_strict I factors, else 1 if H + shift I factors, else 2. perm is set to 0..n-1.
template <class M>
int definiteness(const M& H, std::int32_t* perm, double shift_strict, double shift,
                 Matrix<typename M::Entry> W) {
  const Index n = H.rows;
  for (Index i = 0; i < n; ++i) perm[i] = static_cast<std::int32_t>(i);
  if (ldl_inplace(H, perm, n, shift_strict, W) == 0) return 0;
  if (ldl_inplace(H, perm, n, shift, W) == 0) return 1;
  return 2;
}

// Factor: 0 if every pivot of the QR of C is well above rounding, else 1 (C'GC is semidefinite).
template <class T>
int definiteness(const Factor<T>& H, std::int32_t* perm, double, double, Matrix<T> W) {
  const Index n = H.Ct.rows;
  if (!H.tri) {  // else C = U is its own QR, and perm is left as it is
    for (Index i = 0; i < n; ++i) perm[i] = static_cast<std::int32_t>(i);
    if (ldl_inplace(H, perm, n, 0.0, W) != 0) return 1;
  }
  const double least = settings::FACTOR_DIRECT_MARGIN * std::sqrt(kernels::machine_eps<T>());
  for (Index i = 0; i < n; ++i) {
    const T pivot = H.tri ? H.g[i] : W[i][i];
    if (!(wide(pivot) > least * least * wide(H.cn[i]))) return 1;
  }
  return 0;
}

}  // namespace metric
}  // namespace nppro
