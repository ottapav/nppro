// Data access, every read of A by the core: the port of nppro/core/data.py.
//
// Two storages, a dense Matrix and a Csr. Where the reference chooses between two versions of an
// accessor by the type of its argument, there are two overloads here. A row is walked as
//
//   for (Index p = row_begin(A, j); p < row_end(A, j, ncols); ++p)
//     ... row_col(A, j, p) ... row_val(A, j, p) ...
//
// and everything else is written once, for any storage M with these accessors.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include "arrays.hpp"
#include "kernels.hpp"

namespace nppro {

// Compressed rows with a column index into the same values.
template <class T>
struct Csr {
  using Entry = T;
  const std::int64_t *indptr, *indices;
  T* values;
  const std::int64_t *cptr, *crow, *cpos;
  T* row;  // scratch of load_row, zero between uses
  Index rows, cols;
};

// The symmetric H of a caller, read as a solver will hold it: its symmetric part, scaled to c D H
// D. So a new H is judged before the old one is given up. (Only in C++: the reference makes a
// copy.) It is read by whole rows, with load_row, and on the diagonal.
template <class T>
struct GivenHessian {
  using Entry = T;
  const T* values;
  const std::int64_t *start, *column;  // by rows, or NULL: dense
  const T* D;
  double c;
  T* row;  // (n,) scratch, zero between uses
  Index rows, cols;
};

namespace data {

// The arrays of a Csr with size entries, to be written once.
template <class T>
struct CsrArrays {
  std::int64_t *indptr, *indices;    // (rows + 1,), (size,)
  T* values;                         // (size,)
  std::int64_t *cptr, *crow, *cpos;  // (cols + 1,), (size,), (size,)
  T* row;                            // (cols,)
};

// The Csr of the rows start, column, values (columns ascending). kappa: every row gets a zero slot
// for kappa at its end (column ncols), for the A of the workspace; H has none.
template <class T>
Csr<T> from_rows(const std::int64_t* start, const std::int64_t* column, const T* values, Index rows,
                 Index ncols, bool kappa, const CsrArrays<T>& to) {
  const Index cols = ncols + (kappa ? 1 : 0);
  Index at = 0;
  for (Index j = 0; j < rows; ++j) {
    to.indptr[j] = at;
    for (Index p = start[j]; p < start[j + 1]; ++p, ++at) {
      to.indices[at] = column[p];
      to.values[at] = values[p];
    }
    if (kappa) {
      to.indices[at] = ncols;
      to.values[at++] = T(0);
    }
  }
  to.indptr[rows] = at;
  // by column, the rows ascending in each: cptr[i + 1] is first the next free place of column i
  for (Index i = 0; i <= cols; ++i) to.cptr[i] = 0;
  for (Index p = 0; p < at; ++p) {
    if (to.indices[p] + 2 <= cols) ++to.cptr[to.indices[p] + 2];
  }
  for (Index i = 2; i <= cols; ++i) to.cptr[i] += to.cptr[i - 1];
  for (Index j = 0; j < rows; ++j) {
    for (Index p = to.indptr[j]; p < to.indptr[j + 1]; ++p) {
      const std::int64_t q = to.cptr[to.indices[p] + 1]++;
      to.crow[q] = j;
      to.cpos[q] = p;
    }
  }
  for (Index i = 0; i < cols; ++i) to.row[i] = T(0);
  return {to.indptr, to.indices, to.values, to.cptr, to.crow, to.cpos, to.row, rows, cols};
}

// ------------------------------------------------------------------------ the accessors, dense

template <class E>
Index row_begin(const Matrix<E>&, Index) {
  return 0;
}

template <class E>
Index row_end(const Matrix<E>&, Index, Index ncols) {
  return ncols;
}

template <class E>
Index row_col(const Matrix<E>&, Index, Index p) {
  return p;
}

template <class E>
E row_val(const Matrix<E>& A, Index j, Index p) {
  return A[j][p];
}

template <class E>
E* values(const Matrix<E>& A) {
  return A.data;
}

// The entries of values().
template <class E>
Index size(const Matrix<E>& A) {
  return A.rows * A.cols;
}

template <class E>
Index place(const Matrix<E>& A, Index j, Index p) {
  return j * A.ld + p;
}

template <class E>
Index col_begin(const Matrix<E>&, Index) {
  return 0;
}

template <class E>
Index col_end(const Matrix<E>& A, Index) {
  return A.rows;
}

template <class E>
Index col_row(const Matrix<E>&, Index, Index p) {
  return p;
}

template <class E>
E col_val(const Matrix<E>& A, Index i, Index p) {
  return A[p][i];
}

template <class E>
E entry(const Matrix<E>& A, Index j, Index i) {
  return A[j][i];
}

template <class E>
void load_row(const Matrix<E>&, Index) {}

template <class E>
E loaded(const Matrix<E>& A, Index j, Index i) {
  return A[j][i];
}

template <class E>
void unload_row(const Matrix<E>&, Index) {}

template <class E>
E kappa(const Matrix<E>& A, Index j) {
  return A[j][A.cols - 1];
}

template <class T>
void set_kappa(const Matrix<T>& A, Index j, double value) {
  A[j][A.cols - 1] = static_cast<T>(value);
}

template <class E, class T>
void mul(const Matrix<E>& A, const T* x, Index ncols, T* out) {
  kernels::gemv(read_only(A), x, ncols, out);
}

template <class E, class T>
void mul_t_add(const Matrix<E>& A, const T* y, Index ncols, T* out) {
  kernels::gemv_t_add(read_only(A), y, ncols, out);
}

// -------------------------------------------------------------------------- the accessors, CSR

template <class T>
Index row_begin(const Csr<T>& A, Index j) {
  return A.indptr[j];
}

// Among the columns below ncols: they are ascending, so the tail is dropped.
template <class T>
Index row_end(const Csr<T>& A, Index j, Index ncols) {
  const Index begin = A.indptr[j];
  Index end = A.indptr[j + 1];
  while (end > begin && A.indices[end - 1] >= ncols) --end;
  return end;
}

template <class T>
Index row_col(const Csr<T>& A, Index, Index p) {
  return A.indices[p];
}

template <class T>
T row_val(const Csr<T>& A, Index, Index p) {
  return A.values[p];
}

template <class T>
T* values(const Csr<T>& A) {
  return A.values;
}

template <class T>
Index size(const Csr<T>& A) {
  return A.indptr[A.rows];
}

template <class T>
Index place(const Csr<T>&, Index, Index p) {
  return p;
}

template <class T>
Index col_begin(const Csr<T>& A, Index i) {
  return A.cptr[i];
}

template <class T>
Index col_end(const Csr<T>& A, Index i) {
  return A.cptr[i + 1];
}

template <class T>
Index col_row(const Csr<T>& A, Index, Index p) {
  return A.crow[p];
}

template <class T>
T col_val(const Csr<T>& A, Index, Index p) {
  return A.values[A.cpos[p]];
}

template <class T>
T entry(const Csr<T>& A, Index j, Index i) {
  Index lo = A.indptr[j];
  Index hi = A.indptr[j + 1];
  while (lo < hi) {
    const Index mid = (lo + hi) / 2;
    if (A.indices[mid] < i) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < A.indptr[j + 1] && A.indices[lo] == i ? A.values[lo] : T(0);
}

template <class T>
void load_row(const Csr<T>& A, Index j) {
  for (Index p = A.indptr[j]; p < A.indptr[j + 1]; ++p) A.row[A.indices[p]] = A.values[p];
}

template <class T>
T loaded(const Csr<T>& A, Index, Index i) {
  return A.row[i];
}

template <class T>
void unload_row(const Csr<T>& A, Index j) {
  for (Index p = A.indptr[j]; p < A.indptr[j + 1]; ++p) A.row[A.indices[p]] = T(0);
}

template <class T>
T kappa(const Csr<T>& A, Index j) {
  return A.values[A.indptr[j + 1] - 1];
}

template <class T>
void set_kappa(const Csr<T>& A, Index j, double value) {
  A.values[A.indptr[j + 1] - 1] = static_cast<T>(value);
}

template <class T>
void mul(const Csr<T>& A, const T* x, Index ncols, T* out) {
  for (Index j = 0; j < A.rows; ++j) {
    const Index end = row_end(A, j, ncols);
    double s = 0.0;
    for (Index p = A.indptr[j]; p < end; ++p) s += wide(A.values[p] * x[A.indices[p]]);
    out[j] = static_cast<T>(s);
  }
}

template <class T>
void mul_t_add(const Csr<T>& A, const T* y, Index ncols, T* out) {
  for (Index j = 0; j < A.rows; ++j) {
    const T yj = y[j];
    if (yj == T(0)) continue;
    const Index end = row_end(A, j, ncols);
    for (Index p = A.indptr[j]; p < end; ++p) out[A.indices[p]] += A.values[p] * yj;
  }
}

// ---------------------------------------------------------------------------- the H of a caller

template <class T>
Index row_begin(const GivenHessian<T>& H, Index i) {
  return H.start == nullptr ? i * H.cols : static_cast<Index>(H.start[i]);
}
template <class T>
Index row_end(const GivenHessian<T>& H, Index i, Index) {
  return row_begin(H, i + 1);
}
template <class T>
Index row_col(const GivenHessian<T>& H, Index i, Index p) {
  return H.start == nullptr ? p - i * H.cols : static_cast<Index>(H.column[p]);
}

// Where the entry (i, k) is, or -1.
template <class T>
Index find(const GivenHessian<T>& H, Index i, Index k) {
  if (H.start == nullptr) return i * H.cols + k;
  const std::int64_t *begin = H.column + H.start[i], *end = H.column + H.start[i + 1];
  const std::int64_t* found = std::lower_bound(begin, end, static_cast<std::int64_t>(k));
  return found != end && *found == k ? static_cast<Index>(found - H.column) : -1;
}

// (The pattern is symmetric.)
template <class T>
T row_val(const GivenHessian<T>& H, Index i, Index p) {
  const T half = (H.values[p] + H.values[find(H, row_col(H, i, p), i)]) / T(2);
  return static_cast<T>(((H.c * wide(H.D[i])) * wide(half)) * wide(H.D[row_col(H, i, p)]));
}

template <class T>
void load_row(const GivenHessian<T>& H, Index i) {
  for (Index p = row_begin(H, i); p < row_end(H, i, H.cols); ++p) {
    H.row[row_col(H, i, p)] = row_val(H, i, p);
  }
}
template <class T>
T loaded(const GivenHessian<T>& H, Index, Index k) {
  return H.row[k];
}
template <class T>
void unload_row(const GivenHessian<T>& H, Index i) {
  for (Index p = row_begin(H, i); p < row_end(H, i, H.cols); ++p) H.row[row_col(H, i, p)] = T(0);
}

template <class T>
T entry(const GivenHessian<T>& H, Index i, Index k) {
  const Index p = find(H, i, k);
  return p < 0 ? T(0) : row_val(H, i, p);
}

// ------------------------------------------------------------------- the kernels, any storage

// A sum s and the sum of the magnitudes of its terms.
template <class S>
struct SumSize {
  double s;
  S size;
};

template <class M>
double row_dot(const M& A, Index j, const typename M::Entry* x, Index ncols) {
  const Index end = row_end(A, j, ncols);
  double s = 0.0;
  for (Index p = row_begin(A, j); p < end; ++p) s += wide(row_val(A, j, p) * x[row_col(A, j, p)]);
  return s;
}

// The size is summed in the wider type of size0 and the data (the reference starts it at a bound).
template <class M, class S>
auto row_dot_abs(const M& A, Index j, const typename M::Entry* x, Index ncols, S size0) {
  using Size = Wider<S, typename M::Entry>;
  const Index end = row_end(A, j, ncols);
  SumSize<Size> out{0.0, size0};
  for (Index p = row_begin(A, j); p < end; ++p) {
    const auto t = row_val(A, j, p) * x[row_col(A, j, p)];
    out.s += wide(t);
    out.size += Size(std::abs(t));
  }
  return out;
}

template <class M>
SumSize<double> row_dot_abs0(const M& A, Index j, const typename M::Entry* x, Index ncols) {
  return row_dot_abs(A, j, x, ncols, 0.0);
}

template <class M>
double row_norm1(const M& A, Index j, Index ncols) {
  const Index end = row_end(A, j, ncols);
  double s = 0.0;
  for (Index p = row_begin(A, j); p < end; ++p) s += wide(std::abs(row_val(A, j, p)));
  return s;
}

template <class M>
SumSize<double> row_dot_gather_abs(const M& A, Index j, const std::int32_t* perm,
                                   const typename M::Entry* v, Index nF) {
  SumSize<double> out{0.0, 0.0};
  load_row(A, j);
  for (Index r = 0; r < nF; ++r) {
    const auto t = loaded(A, j, perm[r]) * v[r];
    out.s += wide(t);
    out.size += wide(std::abs(t));
  }
  unload_row(A, j);
  return out;
}

template <class M>
void row_gather(const M& A, Index j, const std::int32_t* perm, Index nF, typename M::Entry* out) {
  load_row(A, j);
  for (Index r = 0; r < nF; ++r) out[r] = loaded(A, j, perm[r]);
  unload_row(A, j);
}

template <class M>
double row_dot_gather(const M& A, Index j, const std::int32_t* perm, const typename M::Entry* v,
                      Index nF) {
  double s = 0.0;
  load_row(A, j);
  for (Index r = 0; r < nF; ++r) s += wide(loaded(A, j, perm[r]) * v[r]);
  unload_row(A, j);
  return s;
}

// The product and the sum are rounded in the wider type of alpha and the data.
template <class M, class S>
void row_gather_axpy(const M& A, Index j, const std::int32_t* perm, S alpha, typename M::Entry* out,
                     Index nF) {
  using T = typename M::Entry;
  using Sum = Wider<S, T>;
  load_row(A, j);
  for (Index r = 0; r < nF; ++r) {
    out[r] = static_cast<T>(Sum(out[r]) + Sum(loaded(A, j, perm[r])) * Sum(alpha));
  }
  unload_row(A, j);
}

template <class M>
void column(const M& A, Index i, typename M::Entry* out) {
  for (Index j = 0; j < A.rows; ++j) out[j] = 0;
  const Index end = col_end(A, i);
  for (Index p = col_begin(A, i); p < end; ++p) out[col_row(A, i, p)] = col_val(A, i, p);
}

template <class M>
double column_abs_dot(const M& A, Index i, const std::int32_t* rows, const typename M::Entry* v,
                      Index count) {
  double s = 0.0;
  for (Index q = 0; q < count; ++q) s += wide(std::abs(entry(A, rows[q], i) * v[q]));
  return s;
}

template <class M>
double max_abs(const M& A) {
  typename M::Entry out = 0;
  for (Index j = 0; j < A.rows; ++j) {
    const Index end = row_end(A, j, A.cols);
    for (Index p = row_begin(A, j); p < end; ++p) {
      const auto a = std::abs(row_val(A, j, p));
      if (a > out) out = a;
    }
  }
  return wide(out);
}

}  // namespace data
}  // namespace nppro
