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

// A symmetric matrix whose entries value(i, k) are computed when they are read: a new H is judged
// this way before the old one is given up. (Only in C++: the reference makes a copy.)
template <class T, class F>
struct Computed {
  using Entry = T;
  F value;
  T* row;  // (n,) scratch
  Index rows, cols;
};
template <class T, class F>
Computed<T, F> computed(Index n, T* row, F value) {
  return {value, row, n, n};
}

namespace data {

// The arrays of a Csr with size entries, to be written once.
template <class T>
struct CsrArrays {
  std::int64_t *indptr, *indices;    // (rows + 1,), (size,)
  T* values;                         // (size,)
  std::int64_t *cptr, *crow, *cpos;  // (cols + 1,), (size,), (size,)
  T* row;                            // (cols,)
};

// The Csr in these arrays.
template <class T>
Csr<T> held_rows(const CsrArrays<T>& in, Index rows, Index cols) {
  return {in.indptr, in.indices, in.values, in.cptr, in.crow, in.cpos, in.row, rows, cols};
}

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
  return held_rows(to, rows, cols);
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

// out += sum_q A[rows[q]] y[q] over the entries of y that are not zero.
template <class E, class T>
void add_scaled_rows(const Matrix<E>& A, const std::int32_t* rows, const T* y, Index count,
                     Index ncols, T* out) {
  kernels::add_scaled_rows(
      read_only(A), [rows](Index q) { return Index{rows[q]}; }, [y](Index q) { return y[q]; },
      count, ncols, out);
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

template <class T>
void add_scaled_rows(const Csr<T>& A, const std::int32_t* rows, const T* y, Index count,
                     Index ncols, T* out) {
  for (Index q = 0; q < count; ++q) {
    if (y[q] == T(0)) continue;
    const Index end = row_end(A, rows[q], ncols);
    for (Index p = A.indptr[rows[q]]; p < end; ++p) out[A.indices[p]] += A.values[p] * y[q];
  }
}

// ------------------------------------------------- the accessors, computed: what a check of H
// needs

template <class T, class F>
Index row_begin(const Computed<T, F>&, Index) {
  return 0;
}
template <class T, class F>
Index row_end(const Computed<T, F>&, Index, Index ncols) {
  return ncols;
}
template <class T, class F>
T row_val(const Computed<T, F>& H, Index i, Index p) {
  return H.value(i, p);
}
template <class T, class F>
void load_row(const Computed<T, F>& H, Index i) {
  for (Index k = 0; k < H.cols; ++k) H.row[k] = H.value(i, k);
}
template <class T, class F>
T loaded(const Computed<T, F>& H, Index, Index k) {
  return H.row[k];
}
template <class T, class F>
void unload_row(const Computed<T, F>&, Index) {}
template <class T, class F>
T entry(const Computed<T, F>& H, Index i, Index k) {
  return H.value(i, k);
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

template <class E>
double max_abs(const Matrix<E>& A) {
  if (A.ld == A.cols) return wide(kernels::max_abs(read_only(A).data, A.rows * A.cols));
  double out = 0.0;
  for (Index j = 0; j < A.rows; ++j) {
    out = std::max(out, wide(kernels::max_abs(read_only(A)[j], A.cols)));
  }
  return out;
}

template <class T>
double max_abs(const Csr<T>& A) {
  const auto entries = static_cast<Index>(A.indptr[A.rows]);
  return wide(kernels::max_abs(static_cast<const T*>(A.values), entries));
}

template <class T, class F>
double max_abs(const Computed<T, F>& H) {
  T out = T(0);
  for (Index i = 0; i < H.rows; ++i) {
    for (Index k = 0; k < H.cols; ++k) out = std::max(out, std::abs(H.value(i, k)));
  }
  return wide(out);
}

}  // namespace data
}  // namespace nppro
