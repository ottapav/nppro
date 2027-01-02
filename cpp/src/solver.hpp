// A solver in memory of the caller, from the problem to its result: what nppro.h offers.
//
// It does what nppro.Solver does in Python (convex/api.py and convex/_engine_run.py), without
// presolve. The names are those of the reference.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <type_traits>
#include <utility>

#include "arrays.hpp"
#include "data.hpp"
#include "derivative.hpp"
#include "face.hpp"
#include "given.hpp"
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

// What the library contains (the options of CMake with these names): all, unless told otherwise.
#ifndef NPPRO_DOUBLE
#define NPPRO_DOUBLE 1
#endif
#ifndef NPPRO_SINGLE
#define NPPRO_SINGLE 1
#endif
#ifndef NPPRO_SPARSE
#define NPPRO_SPARSE 1
#endif
#ifndef NPPRO_LEAST_SQUARES
#define NPPRO_LEAST_SQUARES 1
#endif

namespace nppro::solver {
// The account of a solve: what nppro_result does not hold, for a caller in C++ (cpp/python).
template <class T>
struct Account {
  std::int64_t* counters;             // of the workspace; INTERRUPT is for the clock to set
  const measure::Output<T>* out;      // the arrays of the results
  refinement::Report report;          // of the last solve
  refinement::Tolerances tolerances;  // that its residuals have to meet
  // Why data were refused.
  double floor;          // NPPRO_NOT_CONVEX: H has an eigenvalue below it
  const char* inverted;  // the range that must not be: of "lbC", "wx" or "wA"; NULL: none
};
}  // namespace nppro::solver

// What every solver begins with. (No virtual functions: a C program links without a C++ library.)
struct nppro_solver {
  nppro_error (*update)(nppro_solver*, const nppro_problem*);
  nppro_status (*solve)(nppro_solver*, nppro_result*);
  nppro_error (*low_rank)(nppro_solver*, std::int64_t, const double*, const double*);
  nppro_error (*rows)(nppro_solver*, std::int64_t, const double*, const double*, double);
  std::size_t derivative_bytes;
  nppro_error (*derivative)(nppro_solver*, void*, const nppro_problem*, nppro_derivative_result*);
  nppro_error (*gradient)(nppro_solver*, void*, const double*, nppro_gradient_result*);
  nppro::solver::Account<double> account;
};
struct nppro_solver_f32 {
  nppro_error (*update)(nppro_solver_f32*, const nppro_problem_f32*);
  nppro_status (*solve)(nppro_solver_f32*, nppro_result_f32*);
  nppro_error (*low_rank)(nppro_solver_f32*, std::int64_t, const float*, const float*);
  nppro_error (*rows)(nppro_solver_f32*, std::int64_t, const float*, const float*, double);
  std::size_t derivative_bytes;
  nppro_error (*derivative)(nppro_solver_f32*, void*, const nppro_problem_f32*,
                            nppro_derivative_result_f32*);
  nppro_error (*gradient)(nppro_solver_f32*, void*, const float*, nppro_gradient_result_f32*);
  nppro::solver::Account<float> account;
};

namespace nppro::solver {

using given::entries;
using given::find;
using given::for_entries;
using given::for_pairs;
using given::has_pattern;
using given::is_absent;
using given::is_sparse;
using given::is_symmetric;
using given::is_zero;
using settings::INF;

// The structs of nppro.h for a precision.
template <class T>
struct Interface;
template <>
struct Interface<double> {
  using Matrix = nppro_matrix;
  using Problem = nppro_problem;
  using Result = nppro_result;
  using Derivative = nppro_derivative_result;
  using Gradient = nppro_gradient_result;
  using Solver = nppro_solver;
};
template <>
struct Interface<float> {
  using Matrix = nppro_matrix_f32;
  using Problem = nppro_problem_f32;
  using Result = nppro_result_f32;
  using Derivative = nppro_derivative_result_f32;
  using Gradient = nppro_gradient_result_f32;
  using Solver = nppro_solver_f32;
};
template <class T>
using Problem = typename Interface<T>::Problem;

// ------------------------------------------------------------------------------- the memory

// Where the arrays of a solver are: the same array has the same number in every shape.
struct Places {
  struct Place {
    std::size_t at, bytes;
  };
  static constexpr int GROUPS = 9, MOST = 32;  // of arrays that are there together, and in each
  Place place[GROUPS][MOST];
};

// Gives out parts of the memory, one after the other. Without memory it only counts them.
class Arena {
 public:
  explicit Arena(void* memory, Places* places = nullptr)
      : memory_(static_cast<char*>(memory)), places_(places) {}

  // The next arrays are those of this group.
  void group(int number) {
    group_ = number;
    next_ = 0;
  }
  // The next arrays are scratch.
  void scratch() { places_ = nullptr; }

  template <class E>
  E* take(Index count) {
    static_assert(alignof(E) <= ALIGNMENT);
    used_ = (used_ + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    void* out = memory_ == nullptr ? nullptr : memory_ + used_;
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(E);
    if (places_ != nullptr) places_->place[group_][next_++] = {used_, bytes};
    used_ += bytes;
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
  Places* places_;
  int group_ = 0, next_ = 0;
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
  bool rows_change;  // a fit of few rows to which others were added

  // Whether the metric of the fit is a triangle, made of a row factor.
  bool tri() const { return soft || rows_change || mc > n; }
  // How many rows a triangle has memory for; rows that are added go through it.
  Index room() const { return rows_change ? std::max(mc, settings::FIT_BLOCK) : mc; }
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
  to.D = a.take<T>(n);
  to.E = a.take<T>(m);
  to.out.x = a.take<T>(n);
  to.out.lam_x = a.take<T>(n);
  to.out.lam_A = a.take<T>(m);
  to.out.cert = a.take<T>(N);
  to.out.ws = {a.take<std::int8_t>(N), N};
  a.group(1);
  if constexpr (SPARSE_A) to.A = take_csr<T>(a, m, n + 1, shape.nnz_a + m);
  a.group(2);
  if constexpr (std::is_same_v<H_, Csr<T>>) to.H = take_csr<T>(a, n, n, shape.nnz_h);
  if constexpr (std::is_same_v<H_, Matrix<T>>) {
    if (shape.has_h) to.dense = a.take<T>(n, n);
  }
  if (shape.fit) {
    a.group(3);
    to.factor = take_factor<T>(a, n, shape.tri() ? n : mc, shape.tri());
    if (shape.tri()) {
      a.group(4);
      to.C = a.take<double>(shape.room() * n);
      to.scale = a.take<double>(n);
      const Matrix<const double> C{to.C, mc, n, n};
      if (shape.soft) {
        a.group(5);
        to.soft = take_soft(a, C, to.scale, n);
      } else {
        a.group(6);
        to.fit.C = C;
        to.fit.d = a.take<double>(shape.room());
        to.fit.R = take_row_factor(a, to.scale, n);
        to.fit.tree = take_tree(a, shape.room(), n);
        to.fit.all = a.take<std::int64_t>(shape.room());
        to.fit.r = a.take<double>(std::max(mc, n + 1));
        for (double** v : {&to.fit.e, &to.fit.de, &to.fit.x}) *v = a.take<double>(n);
      }
    }
  }
  if (shape.penalized) {
    a.group(7);
    to.weights = a.take<T>(all);
    to.penalized = a.take<std::int64_t>(all);
    to.side = a.take<std::int8_t>(all);
    for (T** v : {&to.lo, &to.hi, &to.force}) *v = a.take<T>(all);
    to.f = a.take<T>(n + 1);
  }

  const bool plan = shape.predict && !shape.fit && m > 0;
  const ldl::PlanSize size = ldl::plan_size(shape.has_h ? n : 0, n, m, shape.nnz_h, shape.nnz_a);
  a.group(8);
  if (plan) to.buffers.plan.data = a.take<std::int32_t>(size.plan);
  a.scratch();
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

// What the derivatives need: memory of the caller, for one call.
template <class T>
struct DerivativeMemory {
  derivative::Scratch<T> scratch;
  derivative::Forces forces;
  // the results
  T *x, *lam_x, *lam_A;
  T *f, *lb, *ub, *lbA, *ubA, *d, *lbC, *ubC, *wC, *force;
};
template <class T>
DerivativeMemory<T> lay_out_derivative(Arena& a, const Shape& shape) {
  const Index n = shape.n, m = shape.m, mc = shape.mc;
  DerivativeMemory<T> to{};
  derivative::Scratch<T>& s = to.scratch;
  for (T** v : {&s.b, &s.z, &s.sb}) *v = a.take<T>(n + 1);
  for (T** v : {&s.r, &s.mu, &s.sr}) *v = a.take<T>(m);
  s.best = a.take<T>(n + 1 + m);
  for (double** v : {&s.slope, &s.right, &s.dx, &s.dz, &s.hx}) *v = a.take<double>(n);
  for (double** v : {&s.moved, &s.dmu, &s.ax}) *v = a.take<double>(m);
  derivative::Forces& F = to.forces;
  for (double** v : {&F.force, &F.lower, &F.upper, &F.push}) *v = a.take<double>(mc);
  for (T** v : {&to.x, &to.lam_x, &to.f, &to.lb, &to.ub}) *v = a.take<T>(n);
  for (T** v : {&to.lam_A, &to.lbA, &to.ubA}) *v = a.take<T>(m);
  for (T** v : {&to.d, &to.lbC, &to.ubC, &to.wC, &to.force}) *v = a.take<T>(mc);
  return to;
}

// ------------------------------------------------------------------------------- the checks

// The vector v (NULL: absent, which is fine) holds numbers x with ok(x).
template <class T, class F>
bool each(const T* v, Index size, F ok) {
  return v == nullptr || std::all_of(v, v + size, ok);
}
// (By the bits, for the vector units: comparisons of numbers could trap.)
template <class T>
bool finite(const T* v, Index size) {
  using Bits = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
  const auto bits = [](T x) {
    Bits b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
  };
  const Bits exponent = bits(std::numeric_limits<T>::infinity());  // of infinities and NaN
  if (v == nullptr) return true;
  Bits found = 0;
  for (Index i = 0; i < size; ++i) {
    found |= (bits(v[i]) & exponent) == exponent ? Bits{1} : Bits{0};
  }
  return found == 0;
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

constexpr std::int64_t LARGEST = 268435456;  // 2^28: a size that is not more cannot overflow

// The memory of a solver, estimated from above, has an address: a question for 32 bits only, where
// n + m can be about 5000.
inline bool addressable(Index n, Index m, Index mc) {
  const double n1 = static_cast<double>(n) + 1.0, N = n1 + static_cast<double>(m);
  const double rows = static_cast<double>(mc);
  const double numbers = 10.0 * N * N + 3.0 * rows * n1 + 200.0 * (N + rows) +
                         (rows > 4.0 * n1 ? 30.0 * n1 * n1 : 0.0);
  return 8.0 * numbers < static_cast<double>(std::numeric_limits<Index>::max());
}

// The shape of a problem; false if its sizes and what is given do not go together.
template <class T>
bool examine(const Problem<T>& p, const nppro_options& o, Shape& shape) {
  if (p.n < 0 || p.m < 0 || p.mc < 0 || std::max({p.n, p.m, p.mc}) > LARGEST) return false;
  const auto n = static_cast<Index>(p.n), m = static_cast<Index>(p.m);
  const auto mc = static_cast<Index>(p.mc);
  if (!addressable(n, m, mc)) return false;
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
  for (const double v : {o.tol_primal, o.tol_dual, o.time_limit}) {
    if (!(v >= 0.0 && v < INF)) return false;
  }
  return o.tol_rel < INF && !std::isnan(o.tol_rel) && o.max_iter >= 0 &&
         !(o.time_limit > 0.0 && o.clock == nullptr);
}

// ------------------------------------------------------------------------------- the solver

template <class H_, class A_>
struct Nodes;

template <class H_, class A_>
class Solver : public Interface<typename A_::Entry>::Solver {
 public:
  using Metric = H_;
  using Rows = A_;
  using T = typename A_::Entry;
  using Base = typename Interface<T>::Solver;

  static std::size_t size(const Shape& shape) {
    Arena arena(nullptr);
    arena.take<Solver>(1);
    lay_out<H_, A_>(arena, shape);
    return arena.most();
  }

  // Make a solver at the beginning of the memory, which has size(shape) bytes, all 0.
  static nppro_error create(void* memory, const Shape& shape, const Problem<T>& p,
                            const nppro_options& options, Base** solver) {
    Arena arena(memory);
    auto* s = new (arena.take<Solver>(1)) Solver;
    s->shape_ = shape;
    s->options_ = options;
    s->to_ = lay_out<H_, A_>(arena, shape);
    const nppro_error error = s->init(p);
    if (error == NPPRO_OK) *solver = s;
    return error;
  }

 private:
  static constexpr bool FIT = std::is_same_v<H_, Factor<T>>;
  static constexpr bool SPARSE_H = std::is_same_v<H_, Csr<T>>;
  static constexpr bool SPARSE_A = std::is_same_v<A_, Csr<T>>;
  using Given = typename Interface<T>::Matrix;

  Shape shape_{};
  nppro_options options_{};
  Memory<H_, A_> to_{};
  H_ H_metric_{};
  Workspace<A_> w_{};
  Scaling<T> scaling_{};
  Params params_{};
  prox::Policy policy_{};
  prox::Weights weights_{};
  double unit_ = 1.0;  // of the proximal weights: max|H|
  Index max_iter_ = 0;
  penalty::Penalties<T> penalties_{};
  bool started_ = false;       // w.x is a solution, or a start that was given
  bool optimal_ = false;       // to_.out is the solution of the present data
  bool rows_changed_ = false;  // the rows of the fit are those in to_.fit.R, not C and d
  // Memory lent for a call (nodes.hpp; (n + 1)(n + 2) numbers), or NULL. The tests of a new H and
  // of rows to remove use it. Without it they take the memory of the face factor, which is lost
  // then.
  double* spare_ = nullptr;

  // How often H, or the rows of a fit, and A changed: a saved state can be too old for them.
  std::int64_t changes_of_h_ = 0, changes_of_a_ = 0;

  void connect();
  nppro_error init(const Problem<T>& p);
  double scale(const Problem<T>& p);
  void set_options();
  T held(const Given& H, Index i, Index k, Index p, Index q) const;
  nppro_error matrices_ok(const Problem<T>& p) const;
  const char* inverted(const Problem<T>& p) const;
  template <class M>
  bool choose_weights(const M& H, bool definite = false);
  void take_hessian(const Given& given);
  void take_rows(const Given& given);
  void take_fit(const T* C, const T* d);
  void take_weights(const T* wx, const T* wA);
  void set_vectors(const Problem<T>& p);
  void set_target(const T* d);
  void plan();

  static nppro_error change(Base* solver, const Problem<T>* changes);
  static nppro_status run(Base* solver, typename Interface<T>::Result* result);
  static nppro_error change_hessian(Base* solver, std::int64_t count, const T* V, const T* g);
  static nppro_error change_rows(Base* solver, std::int64_t count, const T* C, const T* d,
                                 double forget);
  bool take_rows_out(Index count, const T* C, const T* d);
  static nppro_error derive(Base* solver, void* memory, const Problem<T>* changes,
                            typename Interface<T>::Derivative* result);
  static nppro_error differentiate(Base* solver, void* memory, const T* v,
                                   typename Interface<T>::Gradient* result);
  double row_entry(Index q, Index i) const;
  void take_forces(const derivative::Forces& F) const;
  void put_rows_in(Index count, const T* C, const T* d);

  // nodes.hpp
  friend struct Nodes<H_, A_>;
  void begin_rows(const Solver& old);
  void drop_face() {
    face::invalidate(w_);
    optimal_ = false;
  }
};

// Set all pointers of this solver from those in to_. The numbers beside them (how many bounds may
// be violated, whether H is 0, the size of a plan, c) stay.
template <class H_, class A_>
void Solver<H_, A_>::connect() {
  const Index n = shape_.n, m = shape_.m;
  this->update = &Solver::change;
  this->solve = &Solver::run;
  this->low_rank = &Solver::change_hessian;
  this->rows = &Solver::change_rows;
  this->derivative = &Solver::derive;
  this->gradient = &Solver::differentiate;
  Arena counted(nullptr);
  lay_out_derivative<T>(counted, shape_);
  this->derivative_bytes = counted.most();
  const Index plan = w_.buffers.plan.size;
  if constexpr (SPARSE_A) w_.A = data::held_rows(to_.A, m, n + 1);
  w_ = workspace::carve<A_>(n, m, to_.buffers, &w_.A);
  w_.buffers.plan.size = plan;
  this->account.counters = w_.cnt;
  this->account.out = &to_.out;
  scaling_ = {to_.D, to_.E, scaling_.c};
  const Index rows_h = metric::rows(H_metric_);
  if constexpr (FIT) {
    H_metric_ = to_.factor;
  } else {
    if constexpr (SPARSE_H) {
      H_metric_ = data::held_rows(to_.H, n, n);
    } else {
      H_metric_ = to_.dense;
    }
    H_metric_.rows = rows_h;
  }
  const Index soft = penalties_.soft.size;
  penalties_ = {to_.weights, {to_.penalized, soft}, to_.side, to_.lo, to_.hi, to_.f, to_.force};
}

template <class H_, class A_>
nppro_error Solver<H_, A_>::init(const Problem<T>& p) {
  const Index n = shape_.n, m = shape_.m;
  scaling_.c = 1.0;  // until it is found
  connect();
  std::fill_n(to_.D, n, T(1));
  if (!vectors_ok<T>(p, shape_) || matrices_ok(p) != NPPRO_OK) return NPPRO_BAD_ARGUMENT;
  take_rows(p.A);
  if constexpr (!FIT) {
    if (shape_.has_h) take_hessian(p.H);
  }
  std::fill(w_.cap, w_.cap + m, static_cast<T>(INF));
  face::invalidate(w_);
  const double c = scale(p);
  for (Index i = 0; i < n; ++i) to_.D[i] = static_cast<T>(to_.D_wide[i]);
  for (Index j = 0; j < m; ++j) to_.E[j] = static_cast<T>(to_.E_wide[j]);
  scaling_.c = c;
  const Vector<const double> D{to_.D_wide.data, n};
  setup::scale(w_.A, to_.E_wide.data, D, 1.0);
  if constexpr (!FIT) setup::scale(H_metric_, D.data, D, c);
  if (shape_.penalized) {
    std::fill_n(to_.weights, w_.n1 + m, static_cast<T>(INF));
    take_weights(p.wx, p.wA);
  }
  std::fill(w_.lb, w_.lb + n, static_cast<T>(-INF));
  std::fill(w_.ub, w_.ub + n, static_cast<T>(INF));
  std::fill(w_.lbA, w_.lbA + m, static_cast<T>(-INF));
  std::fill(w_.ubA, w_.ubA + m, static_cast<T>(INF));
  Problem<T> vectors = p;
  if (shape_.tri()) std::copy_n(D.data, n, to_.scale);
  if (shape_.soft) {
    const bool ranges = p.lbC != nullptr || p.ubC != nullptr;  // else a target, 0 if absent
    std::fill_n(to_.soft.lo, shape_.mc, ranges ? -INF : 0.0);
    std::fill_n(to_.soft.hi, shape_.mc, ranges ? INF : 0.0);
    std::fill_n(to_.soft.cap, shape_.mc, INF);
    to_.soft.R.s = std::sqrt(c);
    take_fit(p.C, nullptr);
    if constexpr (FIT) metric::load_triangle(H_metric_, read_only(to_.soft.R.W));
  } else if (shape_.fit) {
    to_.fit.R.s = std::sqrt(c);
    if (shape_.tri()) std::iota(to_.fit.all, to_.fit.all + shape_.mc, std::int64_t{0});
    take_fit(p.C, p.d);
    vectors.d = nullptr;
  }
  this->account.inverted = inverted(p);
  if (this->account.inverted != nullptr) return NPPRO_BAD_ARGUMENT;
  set_vectors(vectors);
  set_options();
  if (!shape_.soft && !choose_weights(H_metric_)) return NPPRO_NOT_CONVEX;
  if (shape_.soft) max_iter_ = policy_.limit;  // (a soft fit chooses at every step)
  plan();
  return NPPRO_OK;
}

// Choose the proximal weights and the limit of iterations for H; false, and no change, if it is not
// convex. If no memory is lent the face factor must be empty: its memory is scratch. definite: H is
// known to be so.
template <class H_, class A_>
template <class M>
bool Solver<H_, A_>::choose_weights(const M& H, bool definite) {
  if (metric::rows(H) == 0) {
    weights_ = {0.0, 0.0, 0.0};
  } else {
    std::int32_t* perm = w_.perm;
    Matrix<T> W = w_.W;
    if (spare_ != nullptr) {
      const Index n1 = w_.n1;
      W = {reinterpret_cast<T*>(spare_), n1, n1, n1};
      perm = reinterpret_cast<std::int32_t*>(spare_ + n1 * n1);
    }
    const prox::Choice choice = prox::choose_weights(H, policy_, unit_, definite, perm, W);
    if (!choice.convex) {
      this->account.floor = -choice.weights.retry;
      return false;
    }
    weights_ = choice.weights;
    unit_ = choice.unit;
  }
  max_iter_ = weights_.first > 0.0 ? policy_.proximal_limit : policy_.limit;
  return true;
}

// Choose sparse or dense Newton systems for the prediction, for the present matrices.
template <class H_, class A_>
void Solver<H_, A_>::plan() {
  if constexpr (!FIT) {
    if (to_.plan.start != nullptr) {
      w_.buffers.plan.size = ldl::make_plan(H_metric_, w_.A, shape_.n, w_.W.rows * w_.W.cols,
                                            to_.plan, w_.buffers.plan.data);
    }
  }
}

// ------------------------------------------------------------------------------- the matrices

// The entry (i, k) of a given H, at p, as it is held: of its symmetric part, scaled. (k, i) is at
// q.
template <class H_, class A_>
typename A_::Entry Solver<H_, A_>::held(const Given& H, Index i, Index k, Index p, Index q) const {
  const T half = (H.values[p] + H.values[q]) / T(2);
  return static_cast<T>(((scaling_.c * wide(scaling_.D[i])) * wide(half)) * wide(scaling_.D[k]));
}

// The matrices that are given fit in the solver, and are numbers, and H is symmetric.
template <class H_, class A_>
nppro_error Solver<H_, A_>::matrices_ok(const Problem<T>& p) const {
  const Index n = shape_.n, m = shape_.m;
  if (!is_absent(p.H)) {
    if (!shape_.has_h || is_sparse(p.H) != SPARSE_H || !has_pattern(p.H, n, n)) {
      return NPPRO_BAD_ARGUMENT;
    }
    if (entries(p.H, n, n) > shape_.nnz_h) return NPPRO_BAD_MEMORY;
    if (!finite(p.H.values, entries(p.H, n, n)) || !is_symmetric(p.H, n)) {
      return NPPRO_BAD_ARGUMENT;
    }
  }
  if (!is_absent(p.A)) {
    if (is_sparse(p.A) != SPARSE_A || !has_pattern(p.A, m, n)) return NPPRO_BAD_ARGUMENT;
    if (entries(p.A, m, n) > shape_.nnz_a) return NPPRO_BAD_MEMORY;
    if (!finite(p.A.values, entries(p.A, m, n))) return NPPRO_BAD_ARGUMENT;
  }
  if (p.C != nullptr && (!shape_.fit || !finite(p.C, shape_.mc * n))) return NPPRO_BAD_ARGUMENT;
  return NPPRO_OK;
}

template <class H_, class A_>
void Solver<H_, A_>::take_hessian([[maybe_unused]] const Given& given) {
  if constexpr (!FIT) {
    const Index n = shape_.n;
    T* values = nullptr;
    if constexpr (SPARSE_H) {
      H_metric_ = data::from_rows(given.row_start, given.column, given.values, n, n, false, to_.H);
      values = to_.H.values;
    } else {
      H_metric_ = to_.dense;
      values = to_.dense.data;
    }
    for_pairs(given, n,
              [&](Index i, Index k, Index p, Index q) { values[p] = held(given, i, k, p, q); });
    if (is_zero(given, n)) H_metric_.rows = 0;  // a linear program
  }
}

// Copy A, not scaled.
template <class H_, class A_>
void Solver<H_, A_>::take_rows(const Given& given) {
  const Index n = shape_.n, m = shape_.m;
  if constexpr (SPARSE_A) {
    w_.A = data::from_rows(given.row_start, given.column, given.values, m, n, true, to_.A);
  } else {
    for (Index j = 0; j < m; ++j) std::copy_n(given.values + j * n, n, w_.A[j]);
  }
}

// Take the rows C, and their target d if it is given.
template <class H_, class A_>
void Solver<H_, A_>::take_fit([[maybe_unused]] const T* C, [[maybe_unused]] const T* d) {
  if constexpr (FIT) {
    const Index n = shape_.n, mc = shape_.mc;
    if (!shape_.tri()) {
      for (Index i = 0; i < n; ++i) to_.D_wide[i] = wide(scaling_.D[i]);
      setup::load_rows({C, mc, n, n}, d, to_.D_wide.data, scaling_.c, H_metric_);
      return;
    }
    std::transform(C, C + mc * n, to_.C, [](T x) { return wide(x); });
    if (shape_.soft) {  // no row is active, and the factor is empty
      const soft::SoftRows& S = to_.soft;
      std::fill_n(S.active, mc, std::int8_t{0});
      std::fill_n(S.target, mc, 0.0);
      rows::clear(S.R);
      S.fresh[0] = 1;
    } else {
      if (d != nullptr) std::transform(d, d + mc, to_.fit.d, [](T x) { return wide(x); });
      setup::reduce_rows(to_.fit, H_metric_);
    }
  }
}

// Take the weights of the bounds that may be violated; NULL: they stay.
template <class H_, class A_>
void Solver<H_, A_>::take_weights(const T* wx, const T* wA) {
  const Index n = shape_.n, m = shape_.m, all = w_.n1 + m;
  const double c = scaling_.c;
  for (Index i = 0; i < n && wx != nullptr; ++i) {
    to_.weights[i] = static_cast<T>(wide(wx[i]) * c * wide(scaling_.D[i]));
  }
  for (Index j = 0; j < m && wA != nullptr; ++j) {
    to_.weights[w_.n1 + j] = static_cast<T>(wide(wA[j]) * c / wide(scaling_.E[j]));
  }
  Index count = 0;
  for (Index k = 0; k < all; ++k) {
    if (std::isfinite(to_.weights[k])) to_.penalized[count++] = k;
  }
  std::fill_n(to_.side, all, std::int8_t{0});
  for (T* v : {to_.lo, to_.hi, to_.force}) std::fill_n(v, all, T(0));
  std::fill_n(to_.f, w_.n1, T(0));
  penalties_ = {to_.weights, {to_.penalized, count}, to_.side, to_.lo, to_.hi, to_.f, to_.force};
}

// Find the scaling D, E of the problem and return c.
template <class H_, class A_>
double Solver<H_, A_>::scale(const Problem<T>& p) {
  const Index n = shape_.n;
  if (options_.no_scaling != 0) {
    std::fill_n(to_.D_wide.data, n, 1.0);
    std::fill_n(to_.E_wide.data, shape_.m, 1.0);
    return 1.0;
  }
  T* f = w_.tmp;  // the linear term of the problem as a QP
  for (Index i = 0; i < n; ++i) f[i] = p.f == nullptr ? T(0) : p.f[i];
  const Vector<const T> linear{f, n};
  if constexpr (!FIT) {
    return scaling::compute(H_metric_, w_.A, linear, to_.D_wide, to_.E_wide, to_.col, to_.row);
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
    return scaling::compute(CtC, w_.A, linear, to_.D_wide, to_.E_wide, to_.col, to_.row);
  }
}

// The settings as the core takes them.
template <class H_, class A_>
void Solver<H_, A_>::set_options() {
  const nppro_options& o = options_;
  const Index n = shape_.n, m = shape_.m;
  const auto given = [](double value, double otherwise) { return value > 0.0 ? value : otherwise; };
  const double tol_primal = given(o.tol_primal, settings::TOLERANCE<T>);
  const double tol_dual = given(o.tol_dual, settings::TOLERANCE<T>);
  const double tol_rel = o.tol_rel < 0.0 ? 0.0 : given(o.tol_rel, tol_dual);
  // a scaled residual is c D_i times that of the problem: the largest factor is on the safe side
  const double smallest = n > 0 ? wide(*std::min_element(scaling_.D, scaling_.D + n)) : 1.0;
  this->account.tolerances = {tol_primal, tol_dual, tol_rel};
  params_.tol_primal = std::min(tol_primal, settings::TOLERANCE<T>);
  params_.tol_dual = tol_dual * std::min(1.0, scaling_.c * smallest);
  params_.tol_rel = tol_rel;
  params_.max_solves = o.max_iter > 0 ? o.max_iter : workspace::NO_LIMIT;
  params_.deadline = INF;
  params_.interruptible = false;
  params_.predict = shape_.predict;
  params_.clock = o.clock;
  params_.context = o.context;
  params_.prox_floor = settings::PROX_FLOOR<T>;
  policy_.relative = {settings::PROX_WEIGHTS<T>[0], settings::PROX_WEIGHTS<T>[1], 0.0};
  policy_.margin = settings::DIRECT_MARGIN<T>;
  const Index usual = settings::ITERATIONS_PER_SIZE * (n + m) + settings::ITERATIONS_BASE;
  constexpr std::int64_t MOST = std::numeric_limits<Index>::max();
  policy_.limit = o.max_iter > 0 ? static_cast<Index>(std::min(o.max_iter, MOST)) : usual;
  policy_.proximal_limit = o.max_iter > 0 ? policy_.limit : settings::ITERATIONS_PROXIMAL * usual;
}

// ------------------------------------------------------------------------------- the vectors

// Which range is inverted with the new vectors and must not be: of a soft row, or of a bound that
// may be violated; NULL: none. (A hard one makes the problem infeasible.)
template <class H_, class A_>
const char* Solver<H_, A_>::inverted(const Problem<T>& p) const {
  const auto now = [](const T* given, Index k, double held) {
    return given == nullptr ? held : wide(given[k]);
  };
  for (Index q = 0; q < shape_.mc && shape_.soft; ++q) {
    if (now(p.lbC, q, to_.soft.lo[q]) > now(p.ubC, q, to_.soft.hi[q])) return "lbC";
  }
  if (!shape_.penalized) return nullptr;
  for (Index i = 0; i < shape_.n; ++i) {
    const double D = wide(scaling_.D[i]);
    if (std::isfinite(now(p.wx, i, wide(to_.weights[i]))) &&
        now(p.lb, i, wide(w_.lb[i]) * D) > now(p.ub, i, wide(w_.ub[i]) * D)) {
      return "wx";
    }
  }
  for (Index j = 0; j < shape_.m; ++j) {
    const double E = wide(scaling_.E[j]);
    if (std::isfinite(now(p.wA, j, wide(to_.weights[w_.n1 + j]))) &&
        now(p.lbA, j, wide(w_.lbA[j]) / E) > now(p.ubA, j, wide(w_.ubA[j]) / E)) {
      return "wA";
    }
  }
  return nullptr;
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
       {std::pair{p.lbC, to_.soft.lo}, {p.ubC, to_.soft.hi}, {p.wC, to_.soft.cap}}) {
    for (Index q = 0; q < mc && from != nullptr && to != nullptr; ++q) to[q] = wide(from[q]);
  }
}

template <class H_, class A_>
void Solver<H_, A_>::set_target([[maybe_unused]] const T* d) {
  if constexpr (FIT) {
    const Index mc = shape_.mc;
    if (shape_.soft) {
      for (Index q = 0; q < mc; ++q) to_.soft.lo[q] = to_.soft.hi[q] = wide(d[q]);
    } else if (shape_.tri()) {
      for (Index q = 0; q < mc; ++q) to_.fit.d[q] = wide(d[q]);
      setup::set_target(to_.fit, H_metric_);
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
  const bool weights = any_finite(p.wx, shape.n) || any_finite(p.wA, shape.m);
  if ((p.d != nullptr && (!shape.fit || ranges)) || ((ranges || p.wC != nullptr) && !shape.soft) ||
      (weights && !shape.penalized) || !vectors_ok<T>(p, shape)) {
    return NPPRO_BAD_ARGUMENT;
  }
  self.account.inverted = self.inverted(p);
  if (self.account.inverted != nullptr) return NPPRO_BAD_ARGUMENT;
  if (self.rows_changed_ && (p.d != nullptr) != (p.C != nullptr)) return NPPRO_BAD_ARGUMENT;
  const nppro_error error = self.matrices_ok(p);
  if (error != NPPRO_OK) return error;
  const bool new_h = !is_absent(p.H), new_a = !is_absent(p.A);
  if (new_h && self.spare_ == nullptr) self.drop_face();
  if constexpr (!FIT) {
    if (new_h) {
      auto H = computed(shape.n, self.w_.tmp, [&](Index i, Index k) {
        const Index at = find(p.H, shape.n, i, k);
        return at < 0 ? T(0) : self.held(p.H, i, k, at, find(p.H, shape.n, k, i));
      });
      if (is_zero(p.H, shape.n)) H.rows = 0;
      if (!self.choose_weights(H)) return NPPRO_NOT_CONVEX;  // the last step that can fail
      self.take_hessian(p.H);
    }
  }
  self.optimal_ = false;
  if (new_h || p.C != nullptr) ++self.changes_of_h_;
  if (new_a) ++self.changes_of_a_;
  if (new_h || new_a || (p.C != nullptr && !shape.soft)) face::invalidate(self.w_);
  if (new_a) {
    for (Index i = 0; i < shape.n; ++i) self.to_.D_wide[i] = wide(self.scaling_.D[i]);
    for (Index j = 0; j < shape.m; ++j) self.to_.E_wide[j] = wide(self.scaling_.E[j]);
    self.take_rows(p.A);
    setup::scale(self.w_.A, self.to_.E_wide.data, {self.to_.D_wide.data, shape.n}, 1.0);
  }
  if (new_h || new_a) self.plan();
  Problem<T> vectors = p;
  if (p.C != nullptr) {
    self.take_fit(p.C, p.d);
    self.rows_changed_ = false;
    if (!shape.soft) {
      self.choose_weights(self.H_metric_);
      vectors.d = nullptr;
    }
  }
  if (shape.penalized && (p.wx != nullptr || p.wA != nullptr)) self.take_weights(p.wx, p.wA);
  self.set_vectors(vectors);
  return NPPRO_OK;
}

// ------------------------------------------------------------------------------- changes of low
// rank

// Add the terms g vv' to a dense H, v from the rows of V. The factor of the face follows while its
// proximal weight stays. A term that is negative, or a semidefinite H, needs a check of H, and that
// needs the memory of the factor if none is lent.
template <class H_, class A_>
nppro_error Solver<H_, A_>::change_hessian(Base* solver, std::int64_t count, const T* V,
                                           const T* g) {
  const Shape& shape = static_cast<const Solver*>(solver)->shape_;
  const Index n = shape.n;
  if (FIT || SPARSE_H || !shape.has_h || count < 0 || count > LARGEST ||
      (count > 0 && V == nullptr) || !finite(V, static_cast<Index>(count) * n) ||
      !finite(g, static_cast<Index>(count))) {
    return NPPRO_BAD_ARGUMENT;
  }
  if constexpr (!FIT && !SPARSE_H) {
    auto& self = *static_cast<Solver*>(solver);
    const Workspace<A_>& w = self.w_;
    const Matrix<T> H = self.to_.dense;
    const auto terms = static_cast<Index>(count);
    const auto weight = [&](Index q) {
      return (g == nullptr ? 1.0 : wide(g[q])) * self.scaling_.c;
    };
    const auto v = [&](Index q, Index i) {
      return static_cast<T>(wide(V[q * n + i]) * wide(self.scaling_.D[i]));
    };
    const auto value = [&](Index i, Index k) {
      double above = 0.0, below = 0.0;  // equal but for rounding
      for (Index q = 0; q < terms; ++q) {
        above += wide(v(q, i)) * weight(q) * wide(v(q, k));
        below += wide(v(q, k)) * weight(q) * wide(v(q, i));
      }
      return T(0.5) * ((H[i][k] + static_cast<T>(above)) + (H[i][k] + static_cast<T>(below)));
    };
    const auto positive = [](T x) { return x >= T(0); };
    const bool linear = metric::rows(self.H_metric_) == 0;
    const double before = self.weights_.first;
    const bool definite = !linear && before == 0.0 && each(g, terms, positive);
    bool follow = definite;
    if (!definite) {
      if (self.spare_ == nullptr) self.drop_face();
      if (!self.choose_weights(computed(n, w.tmp, value))) return NPPRO_NOT_CONVEX;
      follow = !linear && self.weights_.first == before;
    }
    self.optimal_ = false;
    ++self.changes_of_h_;
    for (Index i = 0; i < n; ++i) {
      for (Index k = i; k < n; ++k) H[i][k] = H[k][i] = value(i, k);
    }
    self.H_metric_ = H;
    self.plan();
    if (definite) self.choose_weights(self.H_metric_, true);
    if (!follow) face::invalidate(w);
    w.tmp[n] = T(0);
    for (const double sign : {1.0, -1.0}) {  // what is added comes first
      for (Index q = 0; q < terms && w.cnt[workspace::NF] > 0; ++q) {
        if (!(sign * weight(q) > 0.0)) continue;
        for (Index i = 0; i < n; ++i) w.tmp[i] = v(q, i);
        if (face::change_metric(w, w.tmp, weight(q)) != face::OK) face::invalidate(w);
      }
    }
  }
  return NPPRO_OK;
}

// Add rows to a fit whose rows are held in a triangle, after the weight forget for the old ones, or
// remove them (forget = 0).
template <class H_, class A_>
nppro_error Solver<H_, A_>::change_rows(Base* solver, std::int64_t count, const T* C, const T* d,
                                        double forget) {
  const Shape& shape = static_cast<const Solver*>(solver)->shape_;
  if (!shape.fit || !shape.tri() || shape.soft || count < 0 || count > LARGEST ||
      (count > 0 && (C == nullptr || d == nullptr)) ||
      !finite(C, static_cast<Index>(count) * shape.n) || !finite(d, static_cast<Index>(count))) {
    return NPPRO_BAD_ARGUMENT;
  }
  if constexpr (FIT) {
    auto& self = *static_cast<Solver*>(solver);
    const rows::RowFactor& R = self.to_.fit.R;
    if (!self.rows_changed_) setup::factor_rows(self.to_.fit);  // of C and d until now
    if (forget == 0.0) {
      if (!self.take_rows_out(static_cast<Index>(count), C, d)) return NPPRO_NOT_CONVEX;
    } else {
      if (forget != 1.0) rows::forget(R, forget);
      self.put_rows_in(static_cast<Index>(count), C, d);
    }
    self.rows_changed_ = true;
    self.optimal_ = false;
    ++self.changes_of_h_;
    metric::load_triangle(self.H_metric_, read_only(R.W));
    face::invalidate(self.w_);
    self.choose_weights(self.H_metric_);
  }
  return NPPRO_OK;
}

// C and d are not needed any more: their memory takes the new rows, as many at a time as fit in.
template <class H_, class A_>
void Solver<H_, A_>::put_rows_in(Index count, const T* C, const T* d) {
  const setup::Fit& fit = to_.fit;
  const Index n = shape_.n, room = shape_.room(), block = settings::FIT_BLOCK;
  const Index most = room < block ? room : room / block * block;
  for (Index begin = 0; begin < count; begin += most) {
    const Index size = std::min(most, count - begin);
    for (Index k = 0; k < size * n; ++k) to_.C[k] = wide(C[begin * n + k]);
    for (Index q = 0; q < size; ++q) fit.d[q] = wide(d[begin + q]);
    rows::add(fit.R, fit.C, fit.d, {fit.all, size}, fit.tree);
  }
}

// False, and no change, if the rows left would not determine x.
template <class H_, class A_>
bool Solver<H_, A_>::take_rows_out(Index count, const T* C, const T* d) {
  const setup::Fit& fit = to_.fit;
  const Matrix<double> R = fit.R.W;
  const Index n = shape_.n;
  // a copy of R, if it cannot be made from C and d: above the diagonal in memory that is lent or
  // that of the face factor; the diagonal in scratch of the fit
  auto* copy = reinterpret_cast<char*>(w_.W.data);
  if (spare_ != nullptr) copy = reinterpret_cast<char*>(spare_);
  const auto each_row = [&](const auto& f) {
    std::size_t at = 0;
    for (Index i = 0; i < n; ++i) {
      const std::size_t bytes = static_cast<std::size_t>(n - i) * sizeof(double);
      f(R[i] + i + 1, copy + at, bytes);
      at += bytes;
    }
  };
  if (rows_changed_) {
    if (spare_ == nullptr) drop_face();
    each_row([](double* row, char* to, std::size_t bytes) { std::memcpy(to, row, bytes); });
    for (Index i = 0; i < n; ++i) fit.e[i] = R[i][i];
    fit.de[0] = R[n][n];
  }
  double* row = fit.r;  // it has more than n entries
  for (Index q = 0; q < count; ++q) {
    for (Index i = 0; i < n; ++i) row[i] = wide(C[q * n + i]);
    row[n] = wide(d[q]);
    if (rows::remove(fit.R, {row, 1, n, n}, row + n, {fit.all, 1})) continue;
    if (rows_changed_) {
      each_row(
          [](double* to, const char* from, std::size_t bytes) { std::memcpy(to, from, bytes); });
      for (Index i = 0; i < n; ++i) R[i][i] = fit.e[i];
      R[n][n] = fit.de[0];
    }
    return false;
  }
  return true;
}

// ------------------------------------------------------------------------------- derivatives

// The entry of the rows C of a fit, in the units of the problem.
template <class H_, class A_>
double Solver<H_, A_>::row_entry([[maybe_unused]] Index q, [[maybe_unused]] Index i) const {
  if constexpr (FIT) {
    if (shape_.tri()) return to_.C[q * shape_.n + i];
    return wide(H_metric_.Ct[i][q]) / (std::sqrt(scaling_.c) * wide(scaling_.D[i]));
  }
  return 0.0;
}

// The forces of the rows of a fit at the solution, and what they follow.
template <class H_, class A_>
void Solver<H_, A_>::take_forces([[maybe_unused]] const derivative::Forces& F) const {
  if constexpr (FIT) {
    const double s = std::sqrt(scaling_.c);
    for (Index q = 0; q < shape_.mc; ++q) {
      double y = 0.0;
      for (Index i = 0; i < shape_.n; ++i) y += row_entry(q, i) * wide(to_.out.x[i]);
      F.push[q] = 0.0;
      if (!shape_.soft) {
        F.force[q] = y - (shape_.tri() ? to_.fit.d[q] : wide(H_metric_.d[q]) / s);
        F.lower[q] = F.upper[q] = 0.5;  // lbC = ubC = d
        continue;
      }
      const soft::SoftRows& S = to_.soft;
      const bool fitted = S.active[q] == soft::FITTED, equal = S.lo[q] == S.hi[q];
      F.force[q] = fitted ? y - S.target[q] : S.target[q];
      const bool below = S.target[q] == S.lo[q] && (!equal || F.force[q] < 0.0);
      F.lower[q] = !fitted ? 0.0 : equal && F.force[q] == 0.0 ? 0.5 : below ? 1.0 : 0.0;
      F.upper[q] = fitted ? 1.0 - F.lower[q] : 0.0;
      if (S.active[q] == soft::PUSHED) F.push[q] = S.target[q] < 0.0 ? -1.0 : 1.0;
    }
  }
}

template <class H_, class A_>
nppro_error Solver<H_, A_>::derive(Base* solver, void* memory, const Problem<T>* changes,
                                   typename Interface<T>::Derivative* result) {
  const auto& self = *static_cast<const Solver*>(solver);
  const Problem<T>& p = *changes;
  const Shape& shape = self.shape_;
  const Index n = shape.n, m = shape.m, mc = shape.mc;
  const bool new_h = !is_absent(p.H), new_a = !is_absent(p.A);
  if ((new_h && (shape.fit || !has_pattern(p.H, n, n))) || (new_a && !has_pattern(p.A, m, n)) ||
      (p.d != nullptr && !shape.fit) || p.C != nullptr || p.wx != nullptr || p.wA != nullptr ||
      ((p.lbC != nullptr || p.ubC != nullptr || p.wC != nullptr) && !shape.soft) ||
      p.x0 != nullptr || (new_h && !finite(p.H.values, entries(p.H, n, n))) ||
      (new_a && !finite(p.A.values, entries(p.A, m, n))) || !finite(p.f, n) || !finite(p.lb, n) ||
      !finite(p.ub, n) || !finite(p.lbA, m) || !finite(p.ubA, m) || !finite(p.d, mc) ||
      !finite(p.lbC, mc) || !finite(p.ubC, mc) || !finite(p.wC, mc)) {
    return NPPRO_BAD_ARGUMENT;
  }
  if (!self.optimal_ || self.rows_changed_) return NPPRO_NO_DERIVATIVE;
  Arena arena(memory);
  const DerivativeMemory<T> to = lay_out_derivative<T>(arena, shape);
  self.take_forces(to.forces);
  const derivative::FaceSystem<H_, A_> face{self.H_metric_, self.w_, self.weights_.first,
                                            self.scaling_, to.scratch};
  const auto C = [&](Index q, Index i) { return self.row_entry(q, i); };
  if (!derivative::change(face, to.forces, mc, C, p, self.to_.out, to.x, to.lam_x, to.lam_A)) {
    return NPPRO_NO_DERIVATIVE;
  }
  *result = {to.x, to.lam_x, to.lam_A};
  return NPPRO_OK;
}

template <class H_, class A_>
nppro_error Solver<H_, A_>::differentiate(Base* solver, void* memory, const T* v,
                                          typename Interface<T>::Gradient* result) {
  const auto& self = *static_cast<const Solver*>(solver);
  const Shape& shape = self.shape_;
  const Index n = shape.n, m = shape.m, mc = shape.mc;
  if (!finite(v, n)) return NPPRO_BAD_ARGUMENT;
  if (!self.optimal_ || self.rows_changed_) return NPPRO_NO_DERIVATIVE;
  Arena arena(memory);
  const DerivativeMemory<T> to = lay_out_derivative<T>(arena, shape);
  const derivative::Forces& F = to.forces;
  self.take_forces(F);
  const derivative::Scratch<T>& s = to.scratch;
  const derivative::FaceSystem<H_, A_> face{self.H_metric_, self.w_, self.weights_.first,
                                            self.scaling_, s};
  if (!derivative::adjoint(face, v)) return NPPRO_NO_DERIVATIVE;
  for (Index i = 0; i < n; ++i) {
    to.f[i] = static_cast<T>(0.0 - s.dz[i]);
    to.lb[i] = static_cast<T>(s.dx[i] * face.lower(i));
    to.ub[i] = static_cast<T>(s.dx[i] * face.upper(i));
  }
  for (Index j = 0; j < m; ++j) {
    to.lbA[j] = static_cast<T>(s.dmu[j] * face.lower(n + j));
    to.ubA[j] = static_cast<T>(s.dmu[j] * face.upper(n + j));
  }
  for (Index q = 0; q < mc; ++q) {
    double pull = 0.0;
    for (Index i = 0; i < n; ++i) pull += self.row_entry(q, i) * s.dz[i];
    to.lbC[q] = static_cast<T>(F.lower[q] * pull);
    to.ubC[q] = static_cast<T>(F.upper[q] * pull);
    to.d[q] = static_cast<T>((F.lower[q] + F.upper[q]) * pull);
    to.wC[q] = static_cast<T>(-F.push[q] * pull);
    to.force[q] = static_cast<T>(F.force[q]);
  }
  const auto if_soft = [&](const T* values) { return shape.soft ? values : nullptr; };
  const auto if_fit = [&](const T* values) { return shape.fit ? values : nullptr; };
  *result = {to.f,         to.lb,           to.ub,           to.lbA,         to.ubA,
             if_fit(to.d), if_soft(to.lbC), if_soft(to.ubC), if_soft(to.wC), if_fit(to.force)};
  return NPPRO_OK;
}

// ------------------------------------------------------------------------------- the solve

template <class H_, class A_>
nppro_status Solver<H_, A_>::run(Base* solver, typename Interface<T>::Result* result) {
  auto& s = *static_cast<Solver*>(solver);
  std::int64_t* cnt = s.w_.cnt;
  cnt[workspace::INTERRUPT] = 0;
  cnt[workspace::TOTAL_UPDATES] = 0;
  cnt[workspace::TOTAL_REFACTS] = 0;
  std::fill_n(cnt + workspace::EV_RELEASES, workspace::N_EVENTS, 0);
  journal::reset(cnt);
  if (s.options_.clock != nullptr) {
    // without a limit the clock can still stop the solve: infinity is later than any number
    s.params_.deadline = s.options_.time_limit > 0.0
                             ? s.options_.clock(s.options_.context) + s.options_.time_limit
                             : std::numeric_limits<double>::max();
  }
  refinement::Report report{};
  double shift = 0.0;
  if (s.penalties_.soft.size > 0) {
    const penalty::Solution found =
        penalty::minimize(s.H_metric_, s.w_, s.penalties_, s.weights_, s.params_, s.max_iter_,
                          s.scaling_, s.to_.out, s.account.tolerances);
    report = found.report;
    shift = found.shift;
  } else if (s.shape_.soft) {
    ++s.changes_of_h_;  // (every solve loads its rows)
    if constexpr (FIT) {
      const soft::Solution found =
          soft::minimize(s.H_metric_, s.w_, s.to_.soft, s.policy_, s.params_, s.scaling_, s.to_.out,
                         s.account.tolerances, s.started_);
      report = found.report;
      s.weights_ = found.weights;
    }
  } else {
    report = refinement::minimize_refined(s.H_metric_, s.w_, s.weights_, s.params_, s.max_iter_,
                                          s.scaling_, s.to_.out, s.account.tolerances);
  }
  s.account.report = report;
  const auto status = static_cast<nppro_status>(report.code);
  s.started_ = !(s.shape_.soft && status == NPPRO_UNBOUNDED);
  s.optimal_ = status == NPPRO_OPTIMAL || status == NPPRO_SUBOPTIMAL;
  if (!s.started_) {  // far out on the ray: no start to choose the first rows from
    std::fill_n(s.w_.x, s.shape_.n, T(0));
  }
  const bool infeasible = status == NPPRO_INFEASIBLE, unbounded = status == NPPRO_UNBOUNDED;
  const bool point = !infeasible && !unbounded;
  typename Interface<T>::Result& r = *result;
  r.status = status;
  r.x = s.to_.out.x;
  r.lam_x = s.to_.out.lam_x;
  r.lam_A = s.to_.out.lam_A;
  r.working_set = s.to_.out.ws.data;
  r.certificate = report.has_cert && !point ? s.to_.out.cert : nullptr;
  r.objective = infeasible ? INF : unbounded ? -INF : report.measures.objective + shift;
  r.primal_residual = point ? report.measures.primal : INF;
  r.dual_residual = point ? report.measures.dual : INF;
  r.duality_gap = point ? report.measures.gap : INF;
  r.iterations = report.counts.iterations;
  r.newton_solves = cnt[workspace::EV_SOLVES];
  return status;
}

// ------------------------------------------------------------------- the choice of the solver

template <class S>
struct Type {
  using type = S;
};

// f(Type<Solver<H, A>>) for the storage of the problem; absent if the library has no such solver.
template <class T, class R, class F>
R with_solver(const Problem<T>& p, R absent, const F& f) {
  const auto with_rows = [&](auto metric) -> R {
    using H = typename decltype(metric)::type;
    if (is_sparse(p.A)) {
      if constexpr (NPPRO_SPARSE) return f(Type<Solver<H, Csr<T>>>{});
      return absent;
    }
    return f(Type<Solver<H, Matrix<T>>>{});
  };
  if (p.C != nullptr) {
    if constexpr (NPPRO_LEAST_SQUARES) return with_rows(Type<Factor<T>>{});
    return absent;
  }
  if (is_sparse(p.H)) {
    if constexpr (NPPRO_SPARSE) return with_rows(Type<Csr<T>>{});
    return absent;
  }
  return with_rows(Type<Matrix<T>>{});
}

inline constexpr nppro_options DEFAULTS{};

template <class T>
std::size_t size(const Problem<T>* p, const nppro_options* options) {
  const nppro_options& o = options == nullptr ? DEFAULTS : *options;
  Shape shape{};
  if (p == nullptr || !options_ok(o) || !examine<T>(*p, o, shape)) return 0;
  return with_solver<T>(*p, std::size_t{0},
                        [&](auto type) { return decltype(type)::type::size(shape); });
}

// clear: the memory is not 0 yet. (Large memory of calloc is 0 without being touched.)
template <class T>
nppro_error setup(void* memory, std::size_t bytes, const Problem<T>* p,
                  const nppro_options* options, typename Interface<T>::Solver** out,
                  bool clear = true) {
  const nppro_options& o = options == nullptr ? DEFAULTS : *options;
  Shape shape{};
  if (p == nullptr || out == nullptr || !options_ok(o) || !examine<T>(*p, o, shape)) {
    return NPPRO_BAD_ARGUMENT;
  }
  return with_solver<T>(*p, NPPRO_NOT_BUILT, [&](auto type) {
    using Made = typename decltype(type)::type;
    if (memory == nullptr || bytes < Made::size(shape) ||
        reinterpret_cast<std::uintptr_t>(memory) % Arena::ALIGNMENT != 0) {
      return NPPRO_BAD_MEMORY;
    }
    if (clear) std::memset(memory, 0, Made::size(shape));
    return Made::create(memory, shape, *p, o, out);
  });
}

}  // namespace nppro::solver
