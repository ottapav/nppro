// Setup of the scaled matrices and of a least-squares fit: the port of nppro/core/setup.py.
//
// Where the reference uses products of NumPy, whose order of summation is not defined, the results
// agree to rounding only: compressed_target.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "arrays.hpp"
#include "data.hpp"
#include "kernels.hpp"
#include "metric.hpp"
#include "rows.hpp"
#include "settings.hpp"

namespace nppro::setup {

// M = c diag(left) M diag(right) in place, for the first right.size columns: kappa is not scaled.
template <class T>
void scale(const Matrix<T>& M, const double* left, Vector<const double> right, double c) {
  const Matrix<T> part{M.data, M.rows, right.size, M.ld};
  kernels::scale_into(read_only(part), left, right.data, c, part);
}
template <class T>
void scale(const Csr<T>& M, const double* left, Vector<const double> right, double c) {
  for (Index i = 0; i < M.rows; ++i) {
    const double li = c * left[i];
    for (Index p = M.indptr[i]; p < M.indptr[i + 1]; ++p) {
      const Index k = M.indices[p];
      if (k < right.size) M.values[p] = static_cast<T>((li * wide(M.values[p])) * right[k]);
    }
  }
}

// The rows of a least-squares problem in the units of the problem, and the factor R of its scaled
// rows [C~ | d~] with C~ = sqrt(c) C D, for a fit with more rows than variables.
struct Fit {
  Matrix<const double> C;  // (mc, n)
  double* d;               // (mc,)
  rows::RowFactor R;
  rows::Tree tree;
  std::int64_t* all;   // (mc,) 0, 1, ...: every row
  double* r;           // (mc,) scratch
  double *e, *de, *x;  // (n,) scratch
};

// The factor R of all rows of [C | d].
inline void factor_rows(const Fit& fit) {
  rows::clear(fit.R);
  rows::add(fit.R, fit.C, fit.d, {fit.all, fit.C.rows}, fit.tree);
}

// Reduce all rows of [C | d] to H, a triangle.
template <class T>
void reduce_rows(const Fit& fit, const Factor<T>& H) {
  factor_rows(fit);
  metric::load_triangle(H, read_only(fit.R.W));
}

// The metric of a fit with at most as many rows as variables: C~ and d~ themselves. d: NULL to keep
// the target that H holds.
template <class T>
void load_rows(Matrix<const T> C, const T* d, const double* D, double c, const Factor<T>& H) {
  const double s = std::sqrt(c);
  for (Index q = 0; q < C.rows; ++q) {
    for (Index i = 0; i < C.cols; ++i) H.Ct[i][q] = static_cast<T>(s * wide(C[q][i]) * D[i]);
    H.g[q] = T(1);
    if (d != nullptr) H.d[q] = static_cast<T>(s * wide(d[q]));
  }
  H.rest[0] = T(0);
  metric::describe(H);
}

// The rotated target e for the factor U, g of C~ that H holds, from the seminormal equations
// U'G e = C~'d~ and one correction, and half the residual sum of squares. False: e is not
// accurate enough (the reference explains the criterion).
template <class T>
bool compressed_target(const Fit& fit, const Factor<T>& H) {
  const Index n = fit.C.cols, mc = fit.C.rows;
  const double s = fit.R.s;
  const double* D = fit.R.scale;
  const auto solve_t = [&](const double* v, double* out) {  // out = (U'G)^-1 C~'v
    for (Index i = 0; i < n; ++i) out[i] = 0.0;
    kernels::gemv_t_add(fit.C, v, n, out);
    for (Index i = 0; i < n; ++i) {
      double sum = s * D[i] * out[i];
      for (Index q = 0; q < i; ++q) sum -= wide(H.Ct[i][q]) * out[q];
      out[i] = sum;
    }
    for (Index i = 0; i < n; ++i) out[i] /= wide(H.g[i]);
  };
  double *r = fit.r, *e = fit.e, *de = fit.de, *x = fit.x;
  for (Index q = 0; q < mc; ++q) r[q] = s * fit.d[q];
  solve_t(r, e);
  for (Index i = n - 1; i >= 0; --i) {  // x = D U^-1 e
    double sum = e[i];
    for (Index j = i + 1; j < n; ++j) sum -= wide(H.Ct[j][i]) * x[j];
    x[i] = sum;
  }
  for (Index i = 0; i < n; ++i) x[i] *= D[i];
  for (Index q = 0; q < mc; ++q) {
    double sum = 0.0;
    for (Index i = 0; i < n; ++i) sum += fit.C[q][i] * x[i];
    r[q] = s * (fit.d[q] - sum);
  }
  solve_t(r, de);
  double correction = 0.0, size = 0.0, rest = 0.0, total = 0.0;
  for (Index i = 0; i < n; ++i) {
    correction += wide(H.g[i]) * de[i] * de[i];
    size += wide(H.g[i]) * e[i] * e[i];
  }
  for (Index q = 0; q < mc; ++q) {
    rest += r[q] * r[q];
    total += (s * fit.d[q]) * (s * fit.d[q]);
  }
  const double left = std::sqrt(correction) * std::sqrt(rest);
  const double limit = settings::TARGET_ERROR * wide(std::numeric_limits<T>::epsilon());
  if (!(left <= limit * std::sqrt(total) * std::sqrt(size))) return false;  // or NaN
  for (Index i = 0; i < n; ++i) H.d[i] = static_cast<T>(e[i] + de[i]);
  H.rest[0] = static_cast<T>(0.5 * std::max(rest - correction, 0.0));
  return true;
}

// Take the target fit.d for the triangle H.
template <class T>
void set_target(const Fit& fit, const Factor<T>& H) {
  if (!compressed_target(fit, H)) {
    // the target of the row factor of [C~ | d~]; the triangle is that of the last one to rounding
    factor_rows(fit);
    const Index n = fit.C.cols;
    for (Index i = 0; i < n; ++i) H.d[i] = static_cast<T>(fit.R.W[i][n]);
    H.rest[0] = static_cast<T>(0.5 * fit.R.W[n][n]);
  }
  metric::describe_target(H);
}

}  // namespace nppro::setup
