// Matrices as a caller of nppro.h gives them: by rows, dense, or sparse with row_start and column.
// M is nppro_matrix or nppro_matrix_f32.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "arrays.hpp"
#include "settings.hpp"

namespace nppro::given {

template <class M>
bool is_sparse(const M& A) {
  return A.row_start != nullptr;
}
template <class M>
bool is_absent(const M& A) {
  return A.values == nullptr && A.row_start == nullptr;
}
template <class M>
Index entries(const M& A, Index rows, Index cols) {
  return is_sparse(A) ? static_cast<Index>(A.row_start[rows]) : rows * cols;
}

// The rows of a sparse matrix are in order, and their columns ascend within it.
template <class M>
bool has_pattern(const M& A, Index rows, Index cols) {
  if (!is_sparse(A)) return true;
  if (A.row_start[0] != 0) return false;
  for (Index i = 0; i < rows; ++i) {
    if (A.row_start[i + 1] < A.row_start[i]) return false;
  }
  if (A.row_start[rows] > static_cast<std::int64_t>(rows) * cols) return false;
  const auto size = static_cast<Index>(A.row_start[rows]);
  if (size > 0 && (A.column == nullptr || A.values == nullptr)) return false;
  for (Index i = 0; i < rows; ++i) {
    std::int64_t last = -1;
    for (auto p = static_cast<Index>(A.row_start[i]); p < A.row_start[i + 1]; ++p) {
      if (A.column[p] <= last || A.column[p] >= cols) return false;
      last = A.column[p];
    }
  }
  return true;
}

// Where the entry (i, k) of a matrix with n columns is, or -1.
template <class M>
Index find(const M& A, Index n, Index i, Index k) {
  if (!is_sparse(A)) return i * n + k;
  const std::int64_t *begin = A.column + A.row_start[i], *end = A.column + A.row_start[i + 1];
  const std::int64_t* found = std::lower_bound(begin, end, static_cast<std::int64_t>(k));
  return found != end && *found == k ? static_cast<Index>(found - A.column) : -1;
}

// Call f(i, k, p) for the entries (i, k) of A; p is their position.
template <class M, class F>
void for_entries(const M& A, Index rows, Index cols, F f) {
  for (Index i = 0; i < rows; ++i) {
    if (is_sparse(A)) {
      for (auto p = static_cast<Index>(A.row_start[i]); p < A.row_start[i + 1]; ++p) {
        f(i, static_cast<Index>(A.column[p]), p);
      }
    } else {
      for (Index k = 0; k < cols; ++k) f(i, k, i * cols + k);
    }
  }
}

// Call f(i, k, p, q) for the entries (i, k) of a square A; p is their position and q that of (k,
// i), or -1. A dense one by tiles, so that both are read by short rows.
template <class M, class F>
void for_pairs(const M& A, Index n, F f) {
  if (is_sparse(A)) {
    for_entries(A, n, n, [&](Index i, Index k, Index p) { f(i, k, p, find(A, n, k, i)); });
    return;
  }
  constexpr Index TILE = 16;
  for (Index top = 0; top < n; top += TILE) {
    for (Index left = 0; left < n; left += TILE) {
      for (Index i = top; i < std::min(top + TILE, n); ++i) {
        for (Index k = left; k < std::min(left + TILE, n); ++k) f(i, k, i * n + k, k * n + i);
      }
    }
  }
}

// H is symmetric to rounding, and its pattern symmetric.
template <class M>
bool is_symmetric(const M& H, Index n) {
  double largest = 0.0, difference = 0.0;
  bool pattern = true;
  for_pairs(H, n, [&](Index, Index, Index p, Index q) {
    if (q < 0) {
      pattern = false;
      return;
    }
    largest = std::max(largest, wide(std::abs(H.values[p])));
    difference = std::max(difference, wide(std::abs(H.values[p] - H.values[q])));
  });
  return pattern && difference <= settings::SYMMETRY_RTOL * std::max(1.0, largest);
}

template <class M>
bool is_zero(const M& H, Index n) {
  return std::all_of(H.values, H.values + entries(H, n, n), [](auto x) { return x == 0; });
}

}  // namespace nppro::given
