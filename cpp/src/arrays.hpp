// The array types of the core: the port of nppro/core/arrays.py.
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Marks arrays that never overlap.
#if defined(_MSC_VER)
#define NPPRO_RESTRICT __restrict
#else
#define NPPRO_RESTRICT __restrict__
#endif

namespace nppro {

using Index = std::ptrdiff_t;

// View of a vector.
template <class E>
struct Vector {
  E* data;
  Index size;
  E& operator[](Index i) const { return data[i]; }
};

// View of a row-major matrix: rows, cols, and the distance ld between two rows.
template <class E>
struct Matrix {
  using Entry = std::remove_const_t<E>;
  E* data;
  Index rows, cols, ld;
  E* operator[](Index i) const { return data + i * ld; }
};

// The same matrix, not to be written: what the kernels take for a matrix they only read.
template <class E>
Matrix<const E> read_only(const Matrix<E>& M) {
  return {M.data, M.rows, M.cols, M.ld};
}

// A float or a double as a double. A sum that starts at 0.0 in the reference is a double and takes
// each term this way, after the term was rounded to the type of the data.
template <class T>
double wide(T x) {
  return static_cast<double>(x);
}

// The type of a sum that the caller starts with an S and that takes terms of type T.
template <class S, class T>
using Wider = std::common_type_t<S, T>;

}  // namespace nppro
