// The row factor of least squares, [C | d] as U'DU: the port of nppro/core/rows.py.
//
// It is held in double whatever the solver works in. Sizing the arrays is part of the setup.
#pragma once

#include <algorithm>

#include "arrays.hpp"
#include "kernels.hpp"
#include "settings.hpp"

namespace nppro::rows {

// A row may leave if alpha^2 > sqrt(eps), so that half of the digits are kept.
constexpr double MIN_ALPHA2 = 0x1p-26;

using Rows = Vector<const std::int64_t>;

struct RowFactor {
  Matrix<double> W;     // (n+1, n+1)
  const double* scale;  // (n,)
  double s;
  Matrix<double> block;  // (FIT_BLOCK, n+1) scratch: rows on their way in or out
  double* weights;       // (FIT_BLOCK,) scratch
  double* q;             // (n+1,) scratch
  double* sig;           // (n,) scratch
};

// Scratch of rotate_in_tree: triangles that wait for a partner, one after the other.
struct Tree {
  double* stack;
  std::int64_t* level;  // how many leaves (2^level) each stands for
};

// v = s [C[i] scale | d[i]]
inline void scaled_row(Matrix<const double> C, const double* d, Index i, const double* scale,
                       double s, double* NPPRO_RESTRICT v) {
  const double* c = C[i];
  for (Index j = 0; j < C.cols; ++j) v[j] = s * c[j] * scale[j];
  v[C.cols] = s * d[i];
}

inline void rotate_in(Matrix<double> W, Matrix<const double> C, const double* d, Rows rows,
                      const double* scale, double s, Matrix<double> V, double* g) {
  const Index n1 = C.cols + 1;
  for (Index begin = 0; begin < rows.size; begin += V.rows) {
    const Index count = std::min(V.rows, rows.size - begin);
    for (Index q = 0; q < count; ++q) {
      scaled_row(C, d, rows[begin + q], scale, s, V[q]);
      g[q] = 1.0;
    }
    kernels::dyadic_add_rows(W, n1, V, g, count, n1, kernels::FULL_ROWS);
  }
}

inline void merge(Matrix<double> W, Matrix<const double> S, Matrix<double> V, double* g) {
  const Index n1 = W.rows;
  for (Index begin = 0; begin < n1; begin += V.rows) {
    const Index count = std::min(V.rows, n1 - begin);
    for (Index q = 0; q < count; ++q) {
      const Index i = begin + q;
      double* v = V[q];
      for (Index j = 0; j < n1; ++j) v[j] = j > i ? S[i][j] : 0.0;
      v[i] = 1.0;
      g[q] = S[i][i];
    }
    kernels::dyadic_add_rows(W, n1, V, g, count, n1, begin);
  }
}

inline void clear(Matrix<double> W) {
  for (Index i = 0; i < W.rows; ++i) {
    for (Index j = 0; j < W.cols; ++j) W[i][j] = 0.0;
  }
}

inline void rotate_in_tree(Matrix<double> W, Matrix<const double> C, const double* d, Rows rows,
                           const double* scale, double s, Matrix<double> V, double* g, Index leaf,
                           const Tree& tree) {
  const Index n1 = W.rows;
  const auto triangle = [&](Index k) {
    return Matrix<double>{tree.stack + k * n1 * n1, n1, n1, n1};
  };
  const auto merge_last = [&](Index top) {
    merge(triangle(top - 2), read_only(triangle(top - 1)), V, g);
  };
  std::int64_t* level = tree.level;
  Index top = 0;
  for (Index begin = 0; begin < rows.size; begin += leaf) {
    clear(triangle(top));
    const Rows part{rows.data + begin, std::min(leaf, rows.size - begin)};
    rotate_in(triangle(top), C, d, part, scale, s, V, g);
    level[top] = 0;
    ++top;
    while (top > 1 && level[top - 2] == level[top - 1]) {
      merge_last(top);
      level[top - 2] += 1;
      --top;
    }
  }
  for (; top > 1; --top) merge_last(top);  // the odd ones out, the smallest first
  merge(W, read_only(triangle(0)), V, g);
}

inline bool rotate_out(Matrix<double> W, Matrix<const double> C, const double* d, Rows rows,
                       const double* scale, double s, double* v, double* q, double* sig,
                       double tau2) {
  const Index n = C.cols;
  for (Index k = 0; k < rows.size; ++k) {
    scaled_row(C, d, rows[k], scale, s, v);
    const double alpha2 = kernels::dyadic_remove_row(W, n, v, n + 1, 1.0, q, sig, tau2);
    if (alpha2 == 0.0) return false;
    const double rest = W[n][n] - q[n] * q[n] / alpha2;
    W[n][n] = rest > 0.0 ? rest : 0.0;
  }
  return true;
}

inline void clear(const RowFactor& R) { clear(R.W); }

inline void forget(const RowFactor& R, double factor) {
  for (Index i = 0; i < R.W.rows; ++i) R.W[i][i] *= factor;
}

inline void add(const RowFactor& R, Matrix<const double> C, const double* d, Rows rows,
                const Tree& tree) {
  const Index leaf = settings::FIT_LEAF * R.W.rows;
  if (rows.size <= leaf) {
    rotate_in(R.W, C, d, rows, R.scale, R.s, R.block, R.weights);
  } else {
    rotate_in_tree(R.W, C, d, rows, R.scale, R.s, R.block, R.weights, leaf, tree);
  }
}

inline bool remove(const RowFactor& R, Matrix<const double> C, const double* d, Rows rows) {
  return rotate_out(R.W, C, d, rows, R.scale, R.s, R.block[0], R.q, R.sig, MIN_ALPHA2);
}

}  // namespace nppro::rows
