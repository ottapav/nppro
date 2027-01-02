// Ruiz equilibration of the problem and the way back to the units of the caller: the port of
// nppro/core/scaling.py, which explains the scaling.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "data.hpp"
#include "settings.hpp"

namespace nppro {

// x = D x~; the multipliers of the variables are lam~ / (c D), those of the rows E lam~ / c.
template <class T>
struct Scaling {
  const T *D, *E;  // (n,), (m,): powers of two
  double c;
};

namespace scaling {

// The nearest power of two to v > 0, within the limits: scaling by it is exact.
inline double pow2(double v, const double (&limits)[2]) {
  const double p = std::pow(2.0, std::rint(std::log2(v)));
  if (p < limits[0]) return limits[0];
  return p > limits[1] ? limits[1] : p;
}

// Ruiz iterations on [H A'; A 0] into D (n), E (m); returns c. H has no rows for an LP. col (n) and
// row (m) are scratch. The scaled matrix is never formed; H is symmetric, so its columns are read
// as rows.
template <class H_, class A_>
double compute(const H_& H, const A_& A, Vector<const typename A_::Entry> f, Vector<double> D,
               Vector<double> E, double* col, double* row) {
  const Index n = D.size, m = E.size, nh = H.rows;
  for (Index i = 0; i < n; ++i) D[i] = 1.0;
  for (Index j = 0; j < m; ++j) E[j] = 1.0;
  const auto far_from_one = [](double norm) {
    return norm > 0.0 && std::abs(norm - 1.0) > settings::RUIZ_TOL;
  };
  for (Index round = 0; round < settings::RUIZ_ITERATIONS; ++round) {
    for (Index k = 0; k < n; ++k) col[k] = 0.0;
    for (Index i = 0; i < nh; ++i) {
      for (Index p = data::row_begin(H, i); p < data::row_end(H, i, nh); ++p) {
        const Index k = data::row_col(H, i, p);
        const double a = wide(std::abs(data::row_val(H, i, p))) * D[i] * D[k];
        col[k] = a > col[k] ? a : col[k];
      }
    }
    for (Index j = 0; j < m; ++j) {
      double largest = 0.0;
      for (Index p = data::row_begin(A, j); p < data::row_end(A, j, n); ++p) {
        const Index k = data::row_col(A, j, p);
        const double a = wide(std::abs(data::row_val(A, j, p))) * E[j] * D[k];
        col[k] = a > col[k] ? a : col[k];
        largest = a > largest ? a : largest;
      }
      row[j] = largest;
    }
    if (!std::any_of(col, col + n, far_from_one) && !std::any_of(row, row + m, far_from_one)) break;
    for (Index k = 0; k < n; ++k) {
      if (col[k] > 0.0) D[k] /= std::sqrt(col[k]);
    }
    for (Index j = 0; j < m; ++j) {
      if (row[j] > 0.0) E[j] /= std::sqrt(row[j]);
    }
  }
  const double range[2] = {1.0 / settings::SCALE_LIMIT, settings::SCALE_LIMIT};
  for (Index k = 0; k < n; ++k) D[k] = pow2(D[k], range);
  for (Index j = 0; j < m; ++j) E[j] = pow2(E[j], range);
  // cost: the larger of the mean column norm of D H D and |D f| becomes about one
  double size = 0.0;
  for (Index k = 0; k < n; ++k) size = std::max(size, wide(std::abs(f[k])) * D[k]);
  if (nh > 0) {
    double sum = 0.0;
    for (Index k = 0; k < nh; ++k) {
      double norm = 0.0;
      for (Index p = data::row_begin(H, k); p < data::row_end(H, k, nh); ++p) {
        const Index i = data::row_col(H, k, p);
        norm = std::max(norm, wide(std::abs(data::row_val(H, k, p))) * D[i] * D[k]);
      }
      sum += norm;
    }
    size = std::max(size, sum / static_cast<double>(nh));
  }
  // c stays within the square root of the range of D and E
  const double root = std::sqrt(settings::SCALE_LIMIT);
  const double narrow[2] = {1.0 / root, root};
  return size == 0.0 ? 1.0 : pow2(1.0 / size, narrow);
}

// lb /= D, ub /= D, lbA *= E, ubA *= E
template <class T>
void apply_bounds(Vector<const T> D, Vector<const T> E, T* lb, T* ub, T* lbA, T* ubA) {
  for (Index i = 0; i < D.size; ++i) {
    lb[i] /= D[i];
    ub[i] /= D[i];
  }
  for (Index j = 0; j < E.size; ++j) {
    lbA[j] *= E[j];
    ubA[j] *= E[j];
  }
}

template <class T>
void unscale(const Scaling<T>& s, Index n, Index m, const T* x, const T* lam_x, const T* lam_A,
             T* out_x, T* out_lam_x, T* out_lam_A) {
  for (Index i = 0; i < n; ++i) {
    out_x[i] = s.D[i] * x[i];
    out_lam_x[i] = static_cast<T>(wide(lam_x[i]) / (s.c * wide(s.D[i])));
  }
  for (Index j = 0; j < m; ++j) {
    out_lam_A[j] = static_cast<T>(wide(s.E[j] * lam_A[j]) / s.c);
  }
}

// cert: by constraint, with the slot of kappa; out: without it. ray: (d, A d), else multipliers.
template <class T>
void unscale_certificate(const Scaling<T>& s, Index n, Index m, bool ray, const T* cert, T* out) {
  for (Index i = 0; i < n; ++i) {
    out[i] = ray ? s.D[i] * cert[i] : static_cast<T>(wide(cert[i]) / (s.c * wide(s.D[i])));
  }
  for (Index j = 0; j < m; ++j) {
    const T v = cert[n + 1 + j];
    out[n + j] = ray ? v / s.E[j] : static_cast<T>(wide(s.E[j] * v) / s.c);
  }
}

}  // namespace scaling
}  // namespace nppro
