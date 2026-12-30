// Products and sums carried in pairs of numbers: the port of nppro/core/pairs.py.
//
// The errors of a sum and a product are exact only without contraction and without reassociation.
#pragma once

#include <cmath>

#include "arrays.hpp"
#include "data.hpp"

namespace nppro::pairs {

constexpr Index LANES = 16;  // partial sums of a dot product, for the vector units

// Veltkamp's constant 2^ceil(p/2) + 1 for the p bits of the precision.
template <class T>
constexpr T splitter() {
  return std::is_same_v<T, float> ? T(4097) : T(134217729);
}

template <class T>
struct Pair {
  T hi, lo;
};

template <class T>
Pair<T> two_sum(T a, T b) {
  const T s = a + b;
  const T z = s - a;
  return {s, (a - (s - z)) + (b - z)};
}

template <class T>
Pair<T> two_product(T a, T b) {
  const T p = a * b;
#ifdef __FMA__
  return {p, std::fma(a, b, -p)};  // the same pair: the error of a product is a number
#else
  T t = splitter<T>() * a;
  const T ah = t - (t - a);
  const T al = a - ah;
  t = splitter<T>() * b;
  const T bh = t - (t - b);
  const T bl = b - bh;
  return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
#endif
}

// hi + lo += a b
template <class T>
void add_product(T a, T b, T& hi, T& lo) {
  const Pair<T> v = two_product(a, b);
  const Pair<T> s = two_sum(hi, v.hi);
  hi = s.hi;
  lo += s.lo + v.lo;
}

template <class T>
void add(const T* v, Index count, T* NPPRO_RESTRICT hi, T* NPPRO_RESTRICT lo) {
  for (Index i = 0; i < count; ++i) {
    const Pair<T> s = two_sum(hi[i], v[i]);
    hi[i] = s.hi;
    lo[i] += s.lo;
  }
}

template <class T>
void add_scaled(const T* v, T b, Index count, T* NPPRO_RESTRICT hi, T* NPPRO_RESTRICT lo) {
  for (Index i = 0; i < count; ++i) add_product(v[i], b, hi[i], lo[i]);
}

template <class M, class T>
void mul_t_add(const M& A, const T* y, Index ncols, T* NPPRO_RESTRICT hi, T* NPPRO_RESTRICT lo) {
  for (Index j = 0; j < A.rows; ++j) {
    const T b = y[j];
    if (b == T(0)) continue;
    const Index end = data::row_end(A, j, ncols);
    for (Index p = data::row_begin(A, j); p < end; ++p) {
      const Index i = data::row_col(A, j, p);
      add_product(T(data::row_val(A, j, p)), b, hi[i], lo[i]);
    }
  }
}

// hi, lo: scratch of LANES entries each.
template <class M, class T>
Pair<T> row_dot(const M& A, Index j, const T* x, Index ncols, T* NPPRO_RESTRICT hi,
                T* NPPRO_RESTRICT lo) {
  for (Index t = 0; t < LANES; ++t) {
    hi[t] = T(0);
    lo[t] = T(0);
  }
  const auto term = [&](Index p, Index t) {
    add_product(T(data::row_val(A, j, p)), x[data::row_col(A, j, p)], hi[t], lo[t]);
  };
  const Index end = data::row_end(A, j, ncols);
  Index at = data::row_begin(A, j);
  for (; at + LANES <= end; at += LANES) {
    for (Index t = 0; t < LANES; ++t) term(at + t, t);
  }
  for (Index t = 0; at + t < end; ++t) term(at + t, t);
  T total = hi[0];
  T rest = lo[0];
  for (Index t = 1; t < LANES; ++t) {
    const Pair<T> s = two_sum(total, hi[t]);
    total = s.hi;
    rest += s.lo + lo[t];
  }
  return two_sum(total, rest);
}

template <class M, class T>
void mul(const M& A, const T* x, Index ncols, T* out, T* low, T* hi, T* lo) {
  for (Index j = 0; j < A.rows; ++j) {
    const Pair<T> s = row_dot(A, j, x, ncols, hi, lo);
    out[j] = s.hi;
    low[j] = s.lo;
  }
}

}  // namespace nppro::pairs
