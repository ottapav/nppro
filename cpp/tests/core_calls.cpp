#include "core_calls.hpp"

#include <cstring>
#include <tuple>

#include "data.hpp"
#include "kernels.hpp"
#include "metric.hpp"
#include "pairs.hpp"
#include "rows.hpp"

namespace {

using nppro::Csr;
using nppro::Factor;
using nppro::Index;
using nppro::Matrix;
using nppro::Vector;
namespace data = nppro::data;
namespace k = nppro::kernels;
namespace metric = nppro::metric;
namespace pairs = nppro::pairs;
namespace rows = nppro::rows;
using Int32s = const std::int32_t*;
using rows::Rows;

// Takes the arguments one after the other.
class Reader {
 public:
  explicit Reader(const CoreArgs& args) : a_(args) {}

  void get(Index& v) { v = a_.integer[integer_++]; }
  void get(bool& v) { v = a_.integer[integer_++] != 0; }
  void get(double& v) { v = a_.number[number_++]; }
  void get(float& v) { v = static_cast<float>(a_.number[number_++]); }
  template <class E>
  void get(E*& v) {
    v = static_cast<E*>(a_.array[array_++]);
  }
  template <class E>
  void get(Vector<E>& v) {
    v.size = a_.rows[array_];
    get(v.data);
  }
  template <class E>
  void get(Matrix<E>& v) {
    v.rows = a_.rows[array_];
    v.cols = v.ld = a_.cols[array_];
    get(v.data);
  }
  template <class T>
  void get(Csr<T>& v) {
    all(v.indptr, v.indices, v.values, v.cptr, v.crow, v.cpos, v.row, v.rows, v.cols);
  }
  template <class T>
  void get(Factor<T>& v) {
    all(v.Ct, v.g, v.d, v.e, v.b, v.cn, v.bn, v.rest, v.r, v.u, v.z, v.s, v.block, v.weights,
        v.tri);
  }
  void get(rows::RowFactor& v) { all(v.W, v.scale, v.s, v.block, v.weights, v.q, v.sig); }
  void get(rows::Tree& v) { all(v.stack, v.level); }

  template <class... A>
  void all(A&... v) {
    (get(v), ...);
  }

 private:
  const CoreArgs& a_;
  int array_ = 0, integer_ = 0, number_ = 0;
};

template <class N>
void put(CoreArgs& a, N v) {
  a.result[0] = static_cast<double>(v);
}
template <class T>
void put(CoreArgs& a, pairs::Pair<T> v) {
  a.result[0] = nppro::wide(v.hi);
  a.result[1] = nppro::wide(v.lo);
}
template <class S>
void put(CoreArgs& a, data::SumSize<S> v) {
  a.result[0] = v.s;
  a.result[1] = static_cast<double>(v.size);
}

// Call f with arguments of the types A.
template <class... A, class F>
bool run(CoreArgs& a, F f) {
  std::tuple<A...> v;
  std::apply([&](auto&... x) { Reader(a).all(x...); }, v);
  if constexpr (std::is_void_v<decltype(std::apply(f, v))>) {
    std::apply(f, v);
  } else {
    put(a, std::apply(f, v));
  }
  return true;
}

#define CALL(function) [](auto&&... x) { return function(x...); }

template <class T>
bool call_kernels(const char* name, CoreArgs& a) {
  using In = Matrix<const T>;
  using Out = Matrix<T>;
  using V = const T*;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("machine_eps")) return run<In>(a, [](In) { return k::machine_eps<T>(); });
  if (is("rounding_gamma")) return run<Index, double>(a, CALL(k::rounding_gamma));
  if (is("diag_ratio")) return run<In, Index>(a, CALL(k::diag_ratio));
  if (is("kappa")) return run<In, Index>(a, CALL(k::kappa));
  if (is("dependent_tol2_from_kappa")) {
    return run<double, double, double>(a, CALL(k::dependent_tol2_from_kappa));
  }
  if (is("evidenced_tol2")) return run<double, double>(a, CALL(k::evidenced_tol2));
  if (is("dependent_tol2")) return run<In, Index, double, double>(a, CALL(k::dependent_tol2));
  if (is("trsv_unit")) return run<In, Index, T*>(a, CALL(k::trsv_unit));
  if (is("trsv_unit_t")) return run<In, Index, T*>(a, CALL(k::trsv_unit_t));
  if (is("div_diag")) return run<In, Index, T*>(a, CALL(k::div_diag));
  if (is("ldl_solve")) return run<In, Index, T*>(a, CALL(k::ldl_solve));
  if (is("gemv_xt")) return run<In, Index, Index, V, T*>(a, CALL(k::gemv_xt));
  if (is("gemv_x")) return run<In, Index, Index, V, T*>(a, CALL(k::gemv_x));
  if (is("gemv")) return run<In, V, Index, T*>(a, CALL(k::gemv));
  if (is("gemv_t_add")) return run<In, V, Index, T*>(a, CALL(k::gemv_t_add));
  if (is("dyadic_delete")) {
    return run<Out, Index, Index, Out, Index, Index>(a, CALL(k::dyadic_delete));
  }
  if (is("trmv_unit")) return run<In, V, T*>(a, CALL(k::trmv_unit));
  if (is("trmv_unit_t_add")) return run<In, V, T*>(a, CALL(k::trmv_unit_t_add));
  if (is("dyadic_add_row")) {
    return run<Out, Index, Vector<T>, double>(a, [](Out W, Index n, Vector<T> v, double g) {
      return k::dyadic_add_row(W, n, v.data, v.size, g);
    });
  }
  if (is("dyadic_add_rows")) {
    return run<Out, Index, Out, T*, Index, Index, Index>(a, CALL(k::dyadic_add_rows));
  }
  if (is("dyadic_remove_row")) {
    return run<Out, Index, Vector<const T>, double, T*, T*, double>(
        a, [](Out W, Index n, Vector<const T> v, double g, T* q, T* sig, double tau2) {
          return k::dyadic_remove_row(W, n, v.data, v.size, g, q, sig, tau2);
        });
  }
  if (is("scale_into")) return run<In, V, V, double, Out>(a, CALL(k::scale_into));
  return false;
}

// M: the storage of A. S: the type of a number that starts a sum.
template <class M, class S>
bool call_data(const char* name, CoreArgs& a) {
  using T = typename M::Entry;
  using V = const T*;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("row_begin")) return run<M, Index>(a, CALL(data::row_begin));
  if (is("row_end")) return run<M, Index, Index>(a, CALL(data::row_end));
  if (is("row_col")) return run<M, Index, Index>(a, CALL(data::row_col));
  if (is("row_val")) return run<M, Index, Index>(a, CALL(data::row_val));
  if (is("place")) return run<M, Index, Index>(a, CALL(data::place));
  if (is("values")) {  // the entry at a place, to compare the array
    return run<M, Index>(a, [](const M& A, Index at) { return data::values(A)[at]; });
  }
  if (is("col_begin")) return run<M, Index>(a, CALL(data::col_begin));
  if (is("col_end")) return run<M, Index>(a, CALL(data::col_end));
  if (is("col_row")) return run<M, Index, Index>(a, CALL(data::col_row));
  if (is("col_val")) return run<M, Index, Index>(a, CALL(data::col_val));
  if (is("entry")) return run<M, Index, Index>(a, CALL(data::entry));
  if (is("load_row")) return run<M, Index>(a, CALL(data::load_row));
  if (is("loaded")) return run<M, Index, Index>(a, CALL(data::loaded));
  if (is("unload_row")) return run<M, Index>(a, CALL(data::unload_row));
  if (is("kappa")) return run<M, Index>(a, CALL(data::kappa));
  if (is("set_kappa")) return run<M, Index, double>(a, CALL(data::set_kappa));
  if (is("mul")) return run<M, V, Index, T*>(a, CALL(data::mul));
  if (is("mul_t_add")) return run<M, V, Index, T*>(a, CALL(data::mul_t_add));
  if (is("row_dot")) return run<M, Index, V, Index>(a, CALL(data::row_dot));
  if (is("row_dot_abs0")) return run<M, Index, V, Index>(a, CALL(data::row_dot_abs0));
  if (is("row_dot_abs")) return run<M, Index, V, Index, S>(a, CALL(data::row_dot_abs));
  if (is("row_norm1")) return run<M, Index, Index>(a, CALL(data::row_norm1));
  if (is("row_dot_gather_abs")) {
    return run<M, Index, Int32s, V, Index>(a, CALL(data::row_dot_gather_abs));
  }
  if (is("row_gather")) return run<M, Index, Int32s, Index, T*>(a, CALL(data::row_gather));
  if (is("row_dot_gather")) {
    return run<M, Index, Int32s, V, Index>(a, CALL(data::row_dot_gather));
  }
  if (is("row_gather_axpy")) {
    return run<M, Index, Int32s, S, T*, Index>(a, CALL(data::row_gather_axpy));
  }
  if (is("column")) return run<M, Index, T*>(a, CALL(data::column));
  if (is("column_abs_dot")) {
    return run<M, Index, Int32s, V, Index>(a, CALL(data::column_abs_dot));
  }
  if (is("max_abs")) return run<M>(a, CALL(data::max_abs));
  return false;
}

template <class M>
bool call_pairs(const char* name, CoreArgs& a) {
  using T = typename M::Entry;
  using V = const T*;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("add")) return run<V, Index, T*, T*>(a, CALL(pairs::add));
  if (is("add_scaled")) return run<V, T, Index, T*, T*>(a, CALL(pairs::add_scaled));
  if (is("mul_t_add")) return run<M, V, Index, T*, T*>(a, CALL(pairs::mul_t_add));
  if (is("row_dot")) return run<M, Index, V, Index, T*, T*>(a, CALL(pairs::row_dot));
  if (is("mul")) return run<M, V, Index, T*, T*, T*, T*>(a, CALL(pairs::mul));
  return false;
}

bool call_rows(const char* name, CoreArgs& a) {
  using In = Matrix<const double>;
  using V = const double*;
  using rows::RowFactor;
  using rows::Tree;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("clear")) return run<RowFactor>(a, CALL(rows::clear));
  if (is("forget")) return run<RowFactor, double>(a, CALL(rows::forget));
  if (is("add")) return run<RowFactor, In, V, Rows, Tree>(a, CALL(rows::add));
  if (is("remove")) return run<RowFactor, In, V, Rows>(a, CALL(rows::remove));
  return false;
}

template <class H, class S>
bool call_metric(const char* name, CoreArgs& a) {
  using T = typename H::Entry;
  using V = const T*;
  using W = Matrix<T>;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if constexpr (std::is_same_v<H, Factor<T>>) {
    if (is("describe")) return run<H>(a, CALL(metric::describe));
    if (is("describe_target")) return run<H>(a, CALL(metric::describe_target));
    if (is("load_triangle")) {
      return run<H, Matrix<const double>>(a, CALL(metric::load_triangle));
    }
  }
  if (is("rows")) return run<H>(a, CALL(metric::rows));
  if (is("max_abs")) return run<H>(a, CALL(metric::max_abs));
  if (is("extra_terms")) return run<H>(a, CALL(metric::extra_terms));
  if (is("entry")) return run<H, Index, Index>(a, CALL(metric::entry));
  if (is("rank_floor")) return run<H, double>(a, CALL(metric::rank_floor));
  if (is("refines_by_step")) return run<H>(a, CALL(metric::refines_by_step));
  if (is("gradient_term")) return run<H, V, T*>(a, CALL(metric::gradient_term));
  if (is("add_term")) return run<H, V, T*, T*, T*, T*>(a, CALL(metric::add_term));
  if (is("fit_norm")) return run<H, V>(a, CALL(metric::fit_norm));
  if (is("fit_cost")) return run<H, V>(a, CALL(metric::fit_cost));
  if (is("offset_norm")) return run<H>(a, CALL(metric::offset_norm));
  if (is("fit_target")) {  // its size and its first entry
    return run<H>(a, [](const H& M) {
      const auto t = metric::fit_target(M);
      return data::SumSize<T>{static_cast<double>(t.size), t.size > 0 ? t[0] : T(0)};
    });
  }
  if (is("mul_add")) return run<H, V, T*>(a, CALL(metric::mul_add));
  if (is("prepare_dot")) return run<H, V>(a, CALL(metric::prepare_dot));
  if (is("prepare_gather")) return run<H, Int32s, V, Index>(a, CALL(metric::prepare_gather));
  if (is("prepare_abs")) return run<H, V>(a, CALL(metric::prepare_abs));
  if (is("row_dot")) return run<H, Index, V, S>(a, CALL(metric::row_dot));
  if (is("row_gather_dot")) {
    return run<H, Index, Int32s, V, Index, S>(a, CALL(metric::row_gather_dot));
  }
  if (is("row_abs_dot")) return run<H, Index, V, S>(a, CALL(metric::row_abs_dot));
  if (is("row_norm1")) return run<H, Index, S>(a, CALL(metric::row_norm1));
  if (is("column_axpy")) return run<H, Index, S, T*>(a, CALL(metric::column_axpy));
  if (is("gather")) return run<H, Int32s, Index, double, W>(a, CALL(metric::gather));
  if (is("eliminate")) return run<H, Int32s, Index, double, W>(a, CALL(metric::eliminate));
  if (is("ldl_inplace")) return run<H, Int32s, Index, double, W>(a, CALL(metric::ldl_inplace));
  if (is("join_pivot")) {
    return run<H, Index, Int32s, Index, Matrix<const T>, V, double, double>(
        a, CALL(metric::join_pivot));
  }
  if (is("definiteness")) {
    return run<H, std::int32_t*, double, double, W>(a, CALL(metric::definiteness));
  }
  return false;
}

template <class T, class S>
bool call(const char* name, CoreArgs& a) {
  const char* dot = std::strchr(name, '.');
  if (dot == nullptr) return false;
  const char* function = dot + 1;
  const auto in = [&](const char* module) {
    const auto n = static_cast<std::size_t>(dot - name);
    return std::strlen(module) == n && std::strncmp(name, module, n) == 0;
  };
  const char storage = a.storage;
  if (in("kernels")) return call_kernels<T>(function, a);
  if (in("rows") && sizeof(T) == 8) return call_rows(function, a);
  if (storage == 's') {
    if (in("data")) return call_data<Csr<T>, S>(function, a);
    if (in("pairs")) return call_pairs<Csr<T>>(function, a);
    if (in("metric")) return call_metric<Csr<T>, S>(function, a);
  } else if (storage == 'f') {
    if (in("metric")) return call_metric<Factor<T>, S>(function, a);
  } else {
    if (in("data")) return call_data<Matrix<T>, S>(function, a);
    if (in("pairs")) return call_pairs<Matrix<T>>(function, a);
    if (in("metric")) return call_metric<Matrix<T>, S>(function, a);
  }
  return false;
}

}  // namespace

int core_call(const char* name, CoreArgs* args) {
  args->result[0] = args->result[1] = 0.0;
  const bool done = args->bits == 64    ? call<double, double>(name, *args)
                    : args->single == 1 ? call<float, float>(name, *args)
                                        : call<float, double>(name, *args);
  return done ? 0 : 1;
}
