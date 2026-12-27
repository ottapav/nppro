// From the scaled problem of a solve back to the units of the caller: a part of the port of
// nppro/core/scaling.py, which explains the scaling. Its setup is still in Python.
#pragma once

#include "arrays.hpp"

namespace nppro {

// x = D x~; the multipliers of the variables are lam~ / (c D), those of the rows E lam~ / c.
template <class T>
struct Scaling {
  const T *D, *E;  // (n,), (m,): powers of two
  double c;
};

namespace scaling {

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
