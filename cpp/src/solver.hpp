// A solver in memory of the caller, from the problem to its result: what nppro.h offers.
//
// It does what nppro.Solver does in Python (convex/api.py and convex/_engine_run.py), without
// presolve, derivatives and changes of the matrices. The names are those of the reference.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#include "arrays.hpp"
#include "data.hpp"
#include "face.hpp"
#include "ldl.hpp"
#include "measure.hpp"
#include "metric.hpp"
#include "nppro.h"
#include "penalty.hpp"
#include "prox.hpp"
#include "refinement.hpp"
#include "rows.hpp"
#include "scaling.hpp"
#include "settings.hpp"
#include "setup.hpp"
#include "soft.hpp"
#include "workspace.hpp"

// What every solver begins with. (No virtual functions: a C program links without a C++ library.)
struct nppro_solver {
  nppro_error (*update)(nppro_solver*, const nppro_problem*);
  nppro_status (*solve)(nppro_solver*, nppro_result*);
};
struct nppro_solver_f32 {
  nppro_error (*update)(nppro_solver_f32*, const nppro_problem_f32*);
  nppro_status (*solve)(nppro_solver_f32*, nppro_result_f32*);
};

namespace nppro::solver {

using settings::INF;

// The structs of nppro.h for a precision.
template <class T>
struct Interface;
template <>
struct Interface<double> {
  using Matrix = nppro_matrix;
  using Problem = nppro_problem;
  using Result = nppro_result;
  using Solver = nppro_solver;
};
template <>
struct Interface<float> {
  using Matrix = nppro_matrix_f32;
  using Problem = nppro_problem_f32;
  using Result = nppro_result_f32;
  using Solver = nppro_solver_f32;
};
template <class T>
using Problem = typename Interface<T>::Problem;

// ------------------------------------------------------------------------------- the memory

// Gives out parts of the memory, one after the other. Without memory it only counts them.
class Arena {
 public:
  explicit Arena(void* memory) : memory_(static_cast<char*>(memory)) {}

  template <class E>
  E* take(Index count) {
    static_assert(alignof(E) <= ALIGNMENT);
    used_ = (used_ + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    void* out = memory_ == nullptr ? nullptr : memory_ + used_;
    used_ += static_cast<std::size_t>(count) * sizeof(E);
    most_ = std::max(most_, used_);
    return static_cast<E*>(out);
  }
  template <class E>
  Matrix<E> take(Index rows, Index cols) {
    return {take<E>(rows * cols), rows, cols, cols};
  }

  // Give out again what was taken since used() was mark.
  void rewind(std::size_t mark) { used_ = mark; }
  std::size_t used() const { return used_; }
  std::size_t most() const { return most_; }

  static constexpr std::size_t ALIGNMENT = 8;

 private:
  char* memory_;
  std::size_t used_ = 0, most_ = 0;
};

// What the memory depends on.
struct Shape {
  Index n, m, mc;
  Index nnz_h, nnz_a;  // the entries of H and A
  bool has_h;          // or a fit, or an LP
  bool fit, soft;      // a fit; its rows have ranges or limits
  bool penalized;
  bool predict;

  // Whether the metric of the fit is a triangle, made of a row factor.
  bool tri() const { return soft || mc > n; }
};

// The arrays of a solver for the metric H_ and the rows A_.
template <class H_, class A_>
struct Memory {
  using T = typename A_::Entry;
  Buffers<T> buffers;
  data::CsrArrays<T> A, H;  // for sparse matrices
  Matrix<T> dense;          // or a dense H
  Factor<T> factor;         // or the metric of a fit
  double *C, *scale;        // the rows and the scaling of a fit in double, which these two read:
  setup::Fit fit;
  soft::SoftRows soft;
  T* weights;  // of the penalties, and their other arrays
  std::int64_t* penalized;
  std::int8_t* side;
  T *lo, *hi, *f, *force;
  T *D, *E;
  measure::Output<T> out;
  // scratch of the setup: the first part and the second use the same memory
  Vector<double> D_wide, E_wide;
  double *col, *row;
  ldl::PlanArrays plan;
};

template <class T>
data::CsrArrays<T> take_csr(Arena& a, Index rows, Index cols, Index size) {
  data::CsrArrays<T> out{};
  out.indptr = a.take<std::int64_t>(rows + 1);
  out.indices = a.take<std::int64_t>(size);
  out.values = a.take<T>(size);
  out.cptr = a.take<std::int64_t>(cols + 1);
  out.crow = a.take<std::int64_t>(size);
  out.cpos = a.take<std::int64_t>(size);
  out.row = a.take<T>(cols);
  return out;
}

template <class T>
Factor<T> take_factor(Arena& a, Index n, Index mc, bool tri) {
  Factor<T> H{};
  H.tri = tri;
  H.Ct = a.take<T>(n, mc);
  for (T** v : {&H.g, &H.d, &H.r, &H.u}) *v = a.take<T>(mc);
  for (T** v : {&H.e, &H.b, &H.cn, &H.bn, &H.z, &H.s}) *v = a.take<T>(n);
  H.rest = a.take<T>(1);
  H.block = a.take<T>(settings::FIT_BLOCK, n);
  H.weights = a.take<T>(settings::FIT_BLOCK);
  return H;
}

// scale and s are set later.
inline rows::RowFactor take_row_factor(Arena& a, const double* scale, Index n) {
  rows::RowFactor R{};
  R.W = a.take<double>(n + 1, n + 1);
  R.scale = scale;
  R.block = a.take<double>(settings::FIT_BLOCK, n + 1);
  R.weights = a.take<double>(settings::FIT_BLOCK);
  R.q = a.take<double>(n + 1);
  R.sig = a.take<double>(n);
  return R;
}

// What rows::add needs for mc rows at once: nothing, if they are few.
inline rows::Tree take_tree(Arena& a, Index mc, Index n) {
  const Index leaf = settings::FIT_LEAF * (n + 1);
  const Index leaves = (mc + leaf - 1) / leaf;
  Index depth = 0;  // the triangles that can wait at once
  if (leaves > 1) {
    for (Index k = leaves; k > 0; k /= 2) ++depth;
    ++depth;
  }
  return {a.take<double>(depth * (n + 1) * (n + 1)), a.take<std::int64_t>(depth)};
}

inline soft::SoftRows take_soft(Arena& a, Matrix<const double> C, const double* scale, Index n) {
  soft::SoftRows S{};
  const Index mc = C.rows;
  S.C = C;
  for (double** v : {&S.lo, &S.hi, &S.cap, &S.target, &S.aim, &S.y, &S.y_new, &S.v, &S.r}) {
    *v = a.take<double>(mc);
  }
  for (double** v : {&S.f, &S.tilted, &S.x, &S.x_new, &S.p, &S.grad}) *v = a.take<double>(n);
  S.R = take_row_factor(a, scale, n);
  S.active = a.take<std::int8_t>(mc);
  S.on = a.take<std::int8_t>(mc);
  S.fresh = a.take<std::int64_t>(1);
  S.pick = a.take<std::int64_t>(mc);
  S.breaks = a.take<double>(4 * mc);
  S.tree = take_tree(a, mc, n);
  return S;
}

// Lay out all arrays: the one place that knows the size of a solver.
template <class H_, class A_>
Memory<H_, A_> lay_out(Arena& a, const Shape& shape) {
  using T = typename A_::Entry;
  constexpr bool SPARSE_A = std::is_same_v<A_, Csr<T>>;
  const Index n = shape.n, m = shape.m, mc = shape.mc, N = n + m, all = n + 1 + m;
  Memory<H_, A_> to{};
  const workspace::Counts counts = workspace::counts(n, m, !SPARSE_A);
  to.buffers.f = {a.take<T>(counts.floats), counts.floats};
  to.buffers.i = {a.take<std::int32_t>(counts.ints), counts.ints};
  to.buffers.b = {a.take<std::int8_t>(counts.bytes), counts.bytes};
  to.buffers.cnt = a.take<std::int64_t>(workspace::N_COUNTERS);
  if constexpr (SPARSE_A) to.A = take_csr<T>(a, m, n + 1, shape.nnz_a + m);
  if constexpr (std::is_same_v<H_, Csr<T>>) to.H = take_csr<T>(a, n, n, shape.nnz_h);
  if constexpr (std::is_same_v<H_, Matrix<T>>) {
    if (shape.has_h) to.dense = a.take<T>(n, n);
  }
  to.D = a.take<T>(n);
  to.E = a.take<T>(m);
  if (shape.fit) {
    to.factor = take_factor<T>(a, n, shape.tri() ? n : mc, shape.tri());
    if (shape.tri()) {
      to.C = a.take<double>(mc * n);
      to.scale = a.take<double>(n);
      const Matrix<const double> C{to.C, mc, n, n};
      if (shape.soft) {
        to.soft = take_soft(a, C, to.scale, n);
      } else {
        to.fit.C = C;
        to.fit.d = a.take<double>(mc);
        to.fit.R = take_row_factor(a, to.scale, n);
        to.fit.tree = take_tree(a, mc, n);
        to.fit.all = a.take<std::int64_t>(mc);
        to.fit.r = a.take<double>(mc);
        for (double** v : {&to.fit.e, &to.fit.de, &to.fit.x}) *v = a.take<double>(n);
      }
    }
  }
  if (shape.penalized) {
    to.weights = a.take<T>(all);
    to.penalized = a.take<std::int64_t>(all);
    to.side = a.take<std::int8_t>(all);
    for (T** v : {&to.lo, &to.hi, &to.force}) *v = a.take<T>(all);
    to.f = a.take<T>(n + 1);
  }
  to.out.x = a.take<T>(n);
  to.out.lam_x = a.take<T>(n);
  to.out.lam_A = a.take<T>(m);
  to.out.cert = a.take<T>(N);
  to.out.ws = {a.take<std::int8_t>(N), N};

  const bool plan = shape.predict && !shape.fit && m > 0;
  const ldl::PlanSize size = ldl::plan_size(shape.has_h ? n : 0, n, m, shape.nnz_h, shape.nnz_a);
  if (plan) to.buffers.plan.data = a.take<std::int32_t>(size.plan);
  const std::size_t scratch = a.used();
  to.D_wide = {a.take<double>(n), n};
  to.E_wide = {a.take<double>(m), m};
  to.col = a.take<double>(n);
  to.row = a.take<double>(m);
  if (plan) {
    a.rewind(scratch);
    ldl::PlanArrays& p = to.plan;
    for (std::int64_t** v : {&p.start, &p.size, &p.start_copy, &p.size_copy}) {
      *v = a.take<std::int64_t>(N);
    }
    p.work = a.take<std::int64_t>(8 * N);
    p.adj = a.take<std::int32_t>(size.adj);
    p.adj_copy = a.take<std::int32_t>(size.adj);
    for (std::int32_t** v : {&p.order, &p.rank, &p.parent, &p.flag, &p.column}) {
      *v = a.take<std::int32_t>(N);
    }
  }
  return to;
}

// ------------------------------------------------------------------------------- the checks

// The vector v (NULL: absent, which is fine) holds numbers x with ok(x).
template <class T, class F>
bool each(const T* v, Index size, F ok) {
  return v == nullptr || std::all_of(v, v + size, ok);
}
template <class T>
bool finite(const T* v, Index size) {
  return each(v, size, [](T x) { return std::isfinite(x); });
}
// Bounds of the side sign (-1: lower): the other infinity is no bound that a point satisfies.
template <class T>
bool bounds(const T* v, Index size, double sign) {
  return each(v, size, [sign](T x) { return !std::isnan(x) && wide(x) != -sign * INF; });
}
template <class T>
bool weights(const T* v, Index size) {
  return each(v, size, [](T x) { return x >= T(0); });
}
template <class T>
bool any_finite(const T* v, Index size) {
  return v != nullptr && std::any_of(v, v + size, [](T x) { return std::isfinite(x); });
}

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

// The shape of a problem; false if its sizes and what is given do not go together.
template <class T>
bool examine(const Problem<T>& p, const nppro_options& o, Shape& shape) {
  constexpr std::int64_t LARGEST = 268435456;  // 2^28, so that no size overflows
  if (p.n < 1 || p.m < 0 || p.mc < 0 || std::max({p.n, p.m, p.mc}) > LARGEST) return false;
  const auto n = static_cast<Index>(p.n), m = static_cast<Index>(p.m);
  const auto mc = static_cast<Index>(p.mc);
  const bool has_h = !is_absent(p.H), fit = p.C != nullptr;
  if ((m > 0 && is_absent(p.A)) || (fit && has_h) || (mc > 0 && !fit)) return false;
  if (!has_pattern(p.H, has_h ? n : 0, n) || !has_pattern(p.A, m, n)) return false;
  const bool ranges = p.lbC != nullptr || p.ubC != nullptr;
  if (!fit && (ranges || p.d != nullptr || p.wC != nullptr)) return false;
  if (ranges && p.d != nullptr) return false;
  shape.n = n;
  shape.m = m;
  shape.mc = mc;
  shape.has_h = has_h;
  shape.nnz_h = has_h ? entries(p.H, n, n) : 0;
  shape.nnz_a = m > 0 ? entries(p.A, m, n) : 0;
  shape.fit = fit;
  shape.soft = ranges || any_finite(p.wC, mc);
  shape.penalized = any_finite(p.wx, n) || any_finite(p.wA, m);
  shape.predict = o.no_prediction == 0;
  return !(shape.penalized && shape.soft);
}

// The numbers of the vectors, given or not.
template <class T>
bool vectors_ok(const Problem<T>& p, const Shape& s) {
  return finite(p.f, s.n) && finite(p.d, s.mc) && finite(p.x0, s.n) && bounds(p.lb, s.n, -1.0) &&
         bounds(p.ub, s.n, 1.0) && bounds(p.lbA, s.m, -1.0) && bounds(p.ubA, s.m, 1.0) &&
         bounds(p.lbC, s.mc, -1.0) && bounds(p.ubC, s.mc, 1.0) && weights(p.wC, s.mc) &&
         weights(p.wx, s.n) && weights(p.wA, s.m);
}

inline bool options_ok(const nppro_options& o) {
  for (const double v :
       {o.tol_primal, o.tol_dual, o.prox_rho, o.gamma_x, o.gamma_y, o.time_limit}) {
    if (!(v >= 0.0 && v < INF)) return false;
  }
  return o.tol_rel < INF && !std::isnan(o.tol_rel) && o.max_iter >= 0 && o.refactor_every >= 0 &&
         !(o.time_limit > 0.0 && o.clock == nullptr);
}

// H is symmetric to rounding.
template <class T>
bool is_symmetric(T largest, T difference) {
  return wide(difference) <= settings::SYMMETRY_RTOL * std::max(1.0, wide(largest));
}

// ------------------------------------------------------------------------------- the solver

template <class H_, class A_>
class Solver : public Interface<typename A_::Entry>::Solver {
 public:
  using T = typename A_::Entry;
  using Base = typename Interface<T>::Solver;

  static std::size_t size(const Shape& shape) {
    Arena arena(nullptr);
    arena.take<Solver>(1);
    lay_out<H_, A_>(arena, shape);
    return arena.most();
  }

  // Make a solver at the beginning of the memory, which has size(shape) bytes.
  static nppro_error create(void* memory, const Shape& shape, const Problem<T>& p,
                            const nppro_options& options, Base** solver) {
    std::memset(memory, 0, size(shape));
    Arena arena(memory);
    auto* s = new (arena.take<Solver>(1)) Solver;
    s->shape_ = shape;
    s->options_ = options;
    const nppro_error error = s->init(lay_out<H_, A_>(arena, shape), p);
    if (error == NPPRO_OK) *solver = s;
    return error;
  }

 private:
  static constexpr bool FIT = std::is_same_v<H_, Factor<T>>;

  Shape shape_{};
  nppro_options options_{};
  H_ H_metric_{};
  Workspace<A_> w_{};
  Scaling<T> scaling_{};
  Params params_{};
  prox::Policy policy_{};
  prox::Weights weights_{};
  refinement::Tolerances wanted_{};
  Index max_iter_ = 0;
  setup::Fit fit_{};
  soft::SoftRows soft_{};
  penalty::Penalties<T> penalties_{};
  measure::Output<T> out_{};
  bool started_ = false;  // w.x is a solution, or a start that was given

  nppro_error init(const Memory<H_, A_>& to, const Problem<T>& p);
  bool take_matrices(const Memory<H_, A_>& to, const Problem<T>& p);
  double scale(const Memory<H_, A_>& to, const Problem<T>& p);
  void take_fit(const Memory<H_, A_>& to, const Problem<T>& p);
  void take_penalties(const Memory<H_, A_>& to, const Problem<T>& p);
  void set_options();
  bool ranges_ok(const Problem<T>& p) const;
  void set_vectors(const Problem<T>& p);
  void set_target(const T* d);

  static nppro_error change(Base* solver, const Problem<T>* changes);
  static nppro_status run(Base* solver, typename Interface<T>::Result* result);
};

template <class H_, class A_>
nppro_error Solver<H_, A_>::init(const Memory<H_, A_>& to, const Problem<T>& p) {
  this->update = &Solver::change;
  this->solve = &Solver::run;
  const Index n = shape_.n, m = shape_.m;
  out_ = to.out;
  if (!vectors_ok<T>(p, shape_) || !take_matrices(to, p)) return NPPRO_BAD_ARGUMENT;
  std::fill(w_.cap, w_.cap + m, static_cast<T>(INF));
  face::invalidate(w_);
  const double c = scale(to, p);
  for (Index i = 0; i < n; ++i) to.D[i] = static_cast<T>(to.D_wide[i]);
  for (Index j = 0; j < m; ++j) to.E[j] = static_cast<T>(to.E_wide[j]);
  scaling_ = {to.D, to.E, c};
  const Vector<const double> D{to.D_wide.data, n};
  setup::scale(w_.A, to.E_wide.data, D, 1.0);
  if constexpr (!FIT) setup::scale(H_metric_, D.data, D, c);
  take_penalties(to, p);
  std::fill(w_.lb, w_.lb + n, static_cast<T>(-INF));
  std::fill(w_.ub, w_.ub + n, static_cast<T>(INF));
  std::fill(w_.lbA, w_.lbA + m, static_cast<T>(-INF));
  std::fill(w_.ubA, w_.ubA + m, static_cast<T>(INF));
  if constexpr (FIT) take_fit(to, p);
  if (!ranges_ok(p)) return NPPRO_BAD_ARGUMENT;
  Problem<T> vectors = p;
  vectors.d = nullptr;  // (taken by take_fit)
  set_vectors(vectors);
  set_options();
  if (metric::rows(H_metric_) > 0 && !shape_.soft) {  // (a soft fit chooses at every step)
    const prox::Choice choice = prox::choose_weights(H_metric_, policy_, 1.0, false, w_.perm, w_.W);
    if (!choice.convex) return NPPRO_NOT_CONVEX;
    weights_ = choice.weights;
  }
  max_iter_ = weights_.first > 0.0 ? policy_.proximal_limit : policy_.limit;
  if constexpr (!FIT) {
    if (to.plan.start != nullptr) {
      w_.buffers.plan.size =
          ldl::make_plan(H_metric_, w_.A, n, w_.W.rows * w_.W.cols, to.plan, w_.buffers.plan.data);
    }
  }
  return NPPRO_OK;
}

// Copy H and A into the solver, not yet scaled. False: an entry is not finite, or H not symmetric.
template <class H_, class A_>
bool Solver<H_, A_>::take_matrices(const Memory<H_, A_>& to, const Problem<T>& p) {
  const Index n = shape_.n, m = shape_.m;
  if (!finite(p.A.values, shape_.nnz_a) || !finite(p.H.values, shape_.nnz_h) ||
      !finite(p.C, shape_.mc * n)) {
    return false;
  }
  if constexpr (std::is_same_v<A_, Csr<T>>) {
    const A_ A = data::from_rows(p.A.row_start, p.A.column, p.A.values, m, n, true, to.A);
    w_ = workspace::carve<A_>(n, m, to.buffers, &A);
  } else {
    w_ = workspace::carve<A_>(n, m, to.buffers);
    for (Index j = 0; j < m; ++j) std::copy_n(p.A.values + j * n, n, w_.A[j]);
  }
  if constexpr (FIT) {
    H_metric_ = to.factor;
    return true;
  } else {
    if (!shape_.has_h) return true;
    T largest = T(0), difference = T(0);
    if constexpr (std::is_same_v<H_, Csr<T>>) {
      H_metric_ = data::from_rows(p.H.row_start, p.H.column, p.H.values, n, n, false, to.H);
      const H_& H = H_metric_;  // symmetric: row i and column i have the same entries
      for (Index i = 0; i < n; ++i) {
        if (H.cptr[i] != H.indptr[i]) return false;
        for (Index q = H.indptr[i]; q < H.indptr[i + 1]; ++q) {
          if (H.crow[q] != H.indices[q]) return false;
          const T a = p.H.values[q], b = p.H.values[H.cpos[q]];
          largest = std::max(largest, std::abs(a));
          difference = std::max(difference, std::abs(a - b));
          H.values[q] = (a + b) / T(2);
        }
      }
    } else {
      H_metric_ = to.dense;
      for (Index i = 0; i < n; ++i) {
        for (Index k = 0; k < n; ++k) {
          const T a = p.H.values[i * n + k], b = p.H.values[k * n + i];
          largest = std::max(largest, std::abs(a));
          difference = std::max(difference, std::abs(a - b));
          H_metric_[i][k] = (a + b) / T(2);
        }
      }
    }
    if (largest == T(0)) H_metric_.rows = 0;  // a linear program
    return is_symmetric(largest, difference);
  }
}

// Find the scaling D, E of the problem and return c.
template <class H_, class A_>
double Solver<H_, A_>::scale(const Memory<H_, A_>& to, const Problem<T>& p) {
  const Index n = shape_.n;
  if (options_.no_scaling != 0) {
    std::fill_n(to.D_wide.data, n, 1.0);
    std::fill_n(to.E_wide.data, shape_.m, 1.0);
    return 1.0;
  }
  T* f = w_.tmp;  // the linear term of the problem as a QP
  for (Index i = 0; i < n; ++i) f[i] = p.f == nullptr ? T(0) : p.f[i];
  const Vector<const T> linear{f, n};
  if constexpr (!FIT) {
    return scaling::compute(H_metric_, w_.A, linear, to.D_wide, to.E_wide, to.col, to.row);
  } else {  // H = C'C and f - C'd; W is still free
    const Matrix<const T> C{p.C, shape_.mc, n, n};
    const Matrix<T> CtC{w_.W.data, n, n, n};
    for (Index i = 0; i < n; ++i) {
      for (Index k = 0; k <= i; ++k) {
        double sum = 0.0;
        for (Index q = 0; q < C.rows; ++q) sum += wide(C[q][i] * C[q][k]);
        CtC[i][k] = CtC[k][i] = static_cast<T>(sum);
      }
      if (p.d != nullptr && !shape_.soft) {
        double sum = 0.0;
        for (Index q = 0; q < C.rows; ++q) sum += wide(C[q][i] * p.d[q]);
        f[i] = static_cast<T>(wide(f[i]) - sum);
      }
    }
    return scaling::compute(CtC, w_.A, linear, to.D_wide, to.E_wide, to.col, to.row);
  }
}

// Take the rows of C with their target or ranges.
template <class H_, class A_>
void Solver<H_, A_>::take_fit(const Memory<H_, A_>& to, const Problem<T>& p) {
  const Index n = shape_.n, mc = shape_.mc;
  const double s = std::sqrt(scaling_.c);
  if (shape_.tri()) {
    for (Index k = 0; k < mc * n; ++k) to.C[k] = wide(p.C[k]);
    std::copy_n(to.D_wide.data, n, to.scale);
  }
  if (shape_.soft) {
    soft_ = to.soft;
    soft_.R.s = s;
    soft_.fresh[0] = 1;
    const bool ranges = p.lbC != nullptr || p.ubC != nullptr;
    for (Index q = 0; q < mc; ++q) {
      const double target = p.d == nullptr ? 0.0 : wide(p.d[q]);
      soft_.lo[q] = ranges ? -INF : target;
      soft_.hi[q] = ranges ? INF : target;
      soft_.cap[q] = INF;
    }
    metric::load_triangle(H_metric_, read_only(soft_.R.W));
  } else if (shape_.tri()) {
    fit_ = to.fit;
    fit_.R.s = s;
    for (Index q = 0; q < mc; ++q) {
      fit_.all[q] = q;
      fit_.d[q] = p.d == nullptr ? 0.0 : wide(p.d[q]);
    }
    setup::reduce_rows(fit_, H_metric_);
  } else {
    setup::load_rows(Matrix<const T>{p.C, mc, n, n}, p.d, to.D_wide.data, scaling_.c, H_metric_);
  }
}

template <class H_, class A_>
void Solver<H_, A_>::take_penalties(const Memory<H_, A_>& to, const Problem<T>& p) {
  if (!shape_.penalized) return;
  const Index n = shape_.n, all = w_.n1 + shape_.m;
  const double c = scaling_.c;
  std::fill_n(to.weights, all, static_cast<T>(INF));
  for (Index i = 0; i < n && p.wx != nullptr; ++i) {
    to.weights[i] = static_cast<T>(wide(p.wx[i]) * c * wide(scaling_.D[i]));
  }
  for (Index j = 0; j < shape_.m && p.wA != nullptr; ++j) {
    to.weights[w_.n1 + j] = static_cast<T>(wide(p.wA[j]) * c / wide(scaling_.E[j]));
  }
  Index count = 0;
  for (Index k = 0; k < all; ++k) {
    if (std::isfinite(to.weights[k])) to.penalized[count++] = k;
  }
  penalties_ = {to.weights, {to.penalized, count}, to.side, to.lo, to.hi, to.f, to.force};
}

// The settings as the core takes them.
template <class H_, class A_>
void Solver<H_, A_>::set_options() {
  const nppro_options& o = options_;
  const Index n = shape_.n, m = shape_.m;
  const auto given = [](double value, double otherwise) { return value > 0.0 ? value : otherwise; };
  const double tol_dual = given(o.tol_dual, settings::TOLERANCE<T>);
  const double tol_rel = o.tol_rel < 0.0 ? 0.0 : given(o.tol_rel, tol_dual);
  // a scaled residual is c D_i times that of the problem: the largest factor is on the safe side
  const double smallest = wide(*std::min_element(scaling_.D, scaling_.D + n));
  wanted_ = {tol_dual, tol_rel};
  params_.tau_dep = settings::FACE_TAU_DEP<T>;
  params_.tol_primal =
      std::min(given(o.tol_primal, settings::TOLERANCE<T>), settings::TOLERANCE<T>);
  params_.tol_dual = tol_dual * std::min(1.0, scaling_.c * smallest);
  params_.tol_rel = tol_rel;
  params_.gamma_x = given(o.gamma_x, 1.0);
  params_.gamma_y = given(o.gamma_y, 1.0);
  const auto limit = [](std::int64_t value) {
    return static_cast<Index>(value > 0 ? value : workspace::NO_LIMIT);
  };
  params_.refactor_every = limit(o.refactor_every);
  params_.max_solves = limit(o.max_iter);
  params_.deadline = INF;
  params_.interruptible = false;
  params_.predict = shape_.predict;
  params_.clock = o.clock;
  params_.context = o.context;
  const bool own = o.prox_rho > 0.0;
  params_.prox_floor = own ? 1.0 : settings::PROX_FLOOR<T>;
  if (own) {
    policy_.relative = {o.prox_rho, o.prox_rho, 0.0};
  } else {
    policy_.relative = {settings::PROX_WEIGHTS<T>[0], settings::PROX_WEIGHTS<T>[1],
                        settings::PROX_LAST_WEIGHT<T>};
  }
  policy_.margin = settings::DIRECT_MARGIN<T>;
  policy_.given = own;
  const Index usual = settings::ITERATIONS_PER_SIZE * (n + m) + settings::ITERATIONS_BASE;
  policy_.limit = o.max_iter > 0 ? static_cast<Index>(o.max_iter) : usual;
  policy_.proximal_limit = o.max_iter > 0 ? policy_.limit : settings::ITERATIONS_PROXIMAL * usual;
}

// ------------------------------------------------------------------------------- the vectors

// With the new vectors no range is inverted that must not be: of a soft row, or of a bound that may
// be violated. (A hard one makes the problem infeasible.)
template <class H_, class A_>
bool Solver<H_, A_>::ranges_ok(const Problem<T>& p) const {
  const auto now = [](const T* given, Index k, double held) {
    return given == nullptr ? held : wide(given[k]);
  };
  for (Index q = 0; q < shape_.mc && shape_.soft; ++q) {
    if (now(p.lbC, q, soft_.lo[q]) > now(p.ubC, q, soft_.hi[q])) return false;
  }
  for (Index q = 0; q < penalties_.soft.size; ++q) {
    const Index k = penalties_.soft[q], j = k - w_.n1;
    if (k < w_.n1) {
      const double D = wide(scaling_.D[k]);
      if (now(p.lb, k, wide(w_.lb[k]) * D) > now(p.ub, k, wide(w_.ub[k]) * D)) return false;
    } else {
      const double E = wide(scaling_.E[j]);
      if (now(p.lbA, j, wide(w_.lbA[j]) / E) > now(p.ubA, j, wide(w_.ubA[j]) / E)) return false;
    }
  }
  return true;
}

// Take the vectors that are given, all but wx and wA.
template <class H_, class A_>
void Solver<H_, A_>::set_vectors(const Problem<T>& p) {
  const Index n = shape_.n, m = shape_.m, mc = shape_.mc;
  const T *D = scaling_.D, *E = scaling_.E;
  if (p.f != nullptr) {
    for (Index i = 0; i < n; ++i) {
      w_.f[i] = static_cast<T>(wide(p.f[i]) * wide(D[i]) * scaling_.c);
    }
  }
  const auto divide = [&](const T* from, T* to) {
    for (Index i = 0; i < n && from != nullptr; ++i) to[i] = from[i] / D[i];
  };
  const auto multiply = [&](const T* from, T* to) {
    for (Index j = 0; j < m && from != nullptr; ++j) to[j] = from[j] * E[j];
  };
  divide(p.lb, w_.lb);
  divide(p.ub, w_.ub);
  multiply(p.lbA, w_.lbA);
  multiply(p.ubA, w_.ubA);
  divide(p.x0, w_.x);
  if (p.x0 != nullptr) started_ = true;
  if (p.d != nullptr) set_target(p.d);
  for (const auto& [from, to] :
       {std::pair{p.lbC, soft_.lo}, {p.ubC, soft_.hi}, {p.wC, soft_.cap}}) {
    for (Index q = 0; q < mc && from != nullptr && to != nullptr; ++q) to[q] = wide(from[q]);
  }
}

template <class H_, class A_>
void Solver<H_, A_>::set_target([[maybe_unused]] const T* d) {
  if constexpr (FIT) {
    const Index mc = shape_.mc;
    if (shape_.soft) {
      for (Index q = 0; q < mc; ++q) soft_.lo[q] = soft_.hi[q] = wide(d[q]);
    } else if (shape_.tri()) {
      for (Index q = 0; q < mc; ++q) fit_.d[q] = wide(d[q]);
      setup::set_target(fit_, H_metric_);
    } else {
      const double s = std::sqrt(scaling_.c);
      for (Index q = 0; q < mc; ++q) H_metric_.d[q] = static_cast<T>(s * wide(d[q]));
      metric::describe_target(H_metric_);
    }
  }
}

template <class H_, class A_>
nppro_error Solver<H_, A_>::change(Base* solver, const Problem<T>* changes) {
  auto& self = *static_cast<Solver*>(solver);
  const Problem<T>& p = *changes;
  const Shape& shape = self.shape_;
  const bool ranges = p.lbC != nullptr || p.ubC != nullptr;
  if (!is_absent(p.H) || !is_absent(p.A) || p.C != nullptr || p.wx != nullptr || p.wA != nullptr ||
      (p.d != nullptr && (!shape.fit || ranges)) || ((ranges || p.wC != nullptr) && !shape.soft) ||
      !vectors_ok<T>(p, shape) || !self.ranges_ok(p)) {
    return NPPRO_BAD_ARGUMENT;
  }
  self.set_vectors(p);
  return NPPRO_OK;
}

// ------------------------------------------------------------------------------- the solve

template <class H_, class A_>
nppro_status Solver<H_, A_>::run(Base* solver, typename Interface<T>::Result* result) {
  auto& s = *static_cast<Solver*>(solver);
  std::int64_t* cnt = s.w_.cnt;
  cnt[workspace::TOTAL_UPDATES] = 0;
  cnt[workspace::TOTAL_REFACTS] = 0;
  std::fill_n(cnt + workspace::EV_RELEASES, workspace::N_EVENTS, 0);
  if (s.options_.clock != nullptr) {
    // without a limit the clock can still stop the solve: infinity is later than any number
    s.params_.deadline = s.options_.time_limit > 0.0
                             ? s.options_.clock(s.options_.context) + s.options_.time_limit
                             : std::numeric_limits<double>::max();
  }
  refinement::Report report{};
  double shift = 0.0;
  if (s.shape_.penalized) {
    const penalty::Solution found =
        penalty::minimize(s.H_metric_, s.w_, s.penalties_, s.weights_, s.params_, s.max_iter_,
                          s.scaling_, s.out_, s.wanted_);
    report = found.report;
    shift = found.shift;
  } else if (s.shape_.soft) {
    if constexpr (FIT) {
      report = soft::minimize(s.H_metric_, s.w_, s.soft_, s.policy_, s.params_, s.scaling_, s.out_,
                              s.wanted_, s.started_)
                   .report;
    }
  } else {
    report = refinement::minimize_refined(s.H_metric_, s.w_, s.weights_, s.params_, s.max_iter_,
                                          s.scaling_, s.out_, s.wanted_);
  }
  const auto status = static_cast<nppro_status>(report.code);
  s.started_ = !(s.shape_.soft && status == NPPRO_UNBOUNDED);
  if (!s.started_) {  // far out on the ray: no start to choose the first rows from
    std::fill_n(s.w_.x, s.shape_.n, T(0));
  }
  const bool infeasible = status == NPPRO_INFEASIBLE, unbounded = status == NPPRO_UNBOUNDED;
  const bool point = !infeasible && !unbounded;
  typename Interface<T>::Result& r = *result;
  r.status = status;
  r.x = s.out_.x;
  r.lam_x = s.out_.lam_x;
  r.lam_A = s.out_.lam_A;
  r.working_set = s.out_.ws.data;
  r.certificate = report.has_cert && !point ? s.out_.cert : nullptr;
  r.objective = infeasible ? INF : unbounded ? -INF : report.measures.objective + shift;
  r.primal_residual = point ? report.measures.primal : INF;
  r.dual_residual = point ? report.measures.dual : INF;
  r.duality_gap = point ? report.measures.gap : INF;
  r.iterations = report.counts.iterations;
  r.newton_solves = cnt[workspace::EV_SOLVES];
  return status;
}

}  // namespace nppro::solver
