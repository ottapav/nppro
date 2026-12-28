// The Python module around the core (nppro/core/backend.py loads it). It takes the arguments of the
// reference, refinement.minimize_refined and penalty.minimize, and works in their memory: nothing
// is copied.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "core.hpp"
#include "data.hpp"
#include "metric.hpp"

namespace nb = nanobind;

namespace {

using nppro::Csr;
using nppro::Factor;
using nppro::Index;
using nppro::Matrix;
using nppro::Vector;
namespace core = nppro::core;

// ---------------------------------------------------------------- the arguments, field by field

// An array of the entries E. One that is not const has to be writeable.
template <class E>
auto view(nb::handle array) {
  constexpr bool CONVERT = false;  // that would be a copy
  return nb::cast<nb::ndarray<E, nb::c_contig, nb::device::cpu>>(array, CONVERT);
}

template <class E>
void get(nb::handle v, E*& out) {
  out = view<E>(v).data();
}
template <class E>
void get(nb::handle v, Vector<E>& out) {
  const auto a = view<E>(v);
  out = {a.data(), static_cast<Index>(a.size())};
}
// The core takes a matrix that it only reads (H, C) without const.
template <class T>
void get(nb::handle v, Matrix<T>& out) {
  const auto a = view<const T>(v);
  if (a.ndim() != 2) throw nb::type_error("a matrix is needed");
  const auto rows = static_cast<Index>(a.shape(0));
  const auto cols = static_cast<Index>(a.shape(1));
  out = {const_cast<T*>(a.data()), rows, cols, cols};
}
void get(nb::handle v, Index& out) { out = nb::cast<Index>(v); }
void get(nb::handle v, double& out) { out = nb::cast<double>(v); }
void get(nb::handle v, bool& out) { out = nb::cast<bool>(v); }

// The fields of a struct (a NamedTuple) in their order.
template <class... F>
void fields(nb::handle v, F&... out) {
  const auto t = nb::cast<nb::tuple>(v);
  if (t.size() != sizeof...(F)) throw nb::type_error("a struct has other fields than the port");
  std::size_t k = 0;
  (get(t[k++], out), ...);
}

struct Shape {
  Index rows, cols;
};
void get(nb::handle v, Shape& out) { fields(v, out.rows, out.cols); }

template <class T>
void get(nb::handle v, Csr<T>& out) {
  Shape shape{};
  fields(v, out.indptr, out.indices, out.values, out.cptr, out.crow, out.cpos, out.row, shape);
  out.rows = shape.rows;
  out.cols = shape.cols;
}
template <class T>
void get(nb::handle v, Factor<T>& out) {
  fields(v, out.Ct, out.g, out.d, out.e, out.b, out.cn, out.bn, out.rest, out.r, out.u, out.z,
         out.s, out.block, out.weights, out.tri);
}
void get(nb::handle v, nppro::prox::Weights& out) { fields(v, out.first, out.retry, out.last); }
void get(nb::handle v, nppro::Params& out) {
  fields(v, out.tau_dep, out.tol_primal, out.tol_dual, out.tol_rel, out.gamma_x, out.gamma_y,
         out.refactor_every, out.deadline, out.interruptible, out.predict, out.prox_floor,
         out.max_solves);
}
template <class T>
void get(nb::handle v, nppro::Scaling<T>& out) {
  fields(v, out.D, out.E, out.c);
}
template <class T>
void get(nb::handle v, nppro::measure::Output<T>& out) {
  fields(v, out.x, out.lam_x, out.lam_A, out.cert, out.ws);
}

template <class T>
void get(nb::handle v, nppro::penalty::Penalties<T>& out) {
  fields(v, out.weights, out.soft, out.side, out.lo, out.hi, out.f, out.force);
}

// The workspace: its sizes, its buffers and a sparse A. The core finds the arrays in the buffers.
template <class A_>
void get(nb::handle v, nppro::Workspace<A_>& out) {
  nppro::Buffers<typename A_::Entry> buffers{};
  get(v.attr("fbuf"), buffers.f);
  get(v.attr("ibuf"), buffers.i);
  get(v.attr("bbuf"), buffers.b);
  get(v.attr("cnt"), buffers.cnt);
  get(v.attr("plan"), buffers.plan);
  A_ A{};
  get(v.attr("A"), A);
  const nb::object x = v.attr("x");
  const nb::object y = v.attr("y");
  const auto n = static_cast<Index>(nb::len(x)) - 1;
  const auto m = static_cast<Index>(nb::len(y));
  out = nppro::workspace::carve<A_>(n, m, buffers, &A);
}

// ------------------------------------------------------------------------------------- the call

// The clock of the reference, for the deadline in Params. Here Python also runs the handlers of
// signals; if one raises, the solve is asked to stop, and the exception is passed on after it.
double clock(void* interrupt) {
  const nb::gil_scoped_acquire gil;
  const nb::object now = nb::module_::import_("time").attr("perf_counter")();
  if (PyErr_CheckSignals() != 0) *static_cast<std::int64_t*>(interrupt) = 1;
  return nb::cast<double>(now);
}

// The arguments as Python gives them.
struct Arguments {
  nb::handle H, w, weights, params;
  Index max_iter;
  nb::handle scaling, out;
  double tol, rel;
  nb::handle penalties;  // None: a problem without
};

nb::tuple as_tuple(const nppro::refinement::Report& report) {
  const auto& [code, q, has_cert, n] = report;
  return nb::make_tuple(
      static_cast<int>(code),
      nb::make_tuple(q.primal, q.dual, q.gap, q.dual_scale, q.gap_scale, q.objective), has_cert,
      nb::make_tuple(n.iterations, n.passes, n.phase1, n.discarded, n.restarts));
}

// Run the solve f without the GIL.
template <class F>
auto run(const F& f) {
  const auto result = [&] {
    const nb::gil_scoped_release no_gil;
    return f();
  }();
  if (PyErr_Occurred() != nullptr) throw nb::python_error();
  return result;
}

template <class H_, class A_>
nb::tuple solve(const Arguments& a) {
  core::Call<H_, A_> call{};
  get(a.H, call.H);
  get(a.w, call.w);
  get(a.weights, call.weights);
  get(a.params, call.params);
  get(a.scaling, call.scaling);
  get(a.out, call.out);
  call.max_iter = a.max_iter;
  call.wanted = {a.tol, a.rel};
  call.params.clock = clock;
  call.params.context = &call.w.cnt[nppro::workspace::INTERRUPT];
  if (a.penalties.is_none()) {
    return as_tuple(run([&] { return core::minimize_refined(call); }));
  }
  nppro::penalty::Penalties<typename A_::Entry> P{};
  get(a.penalties, P);
  const auto [report, shift] = run([&] { return core::minimize_penalized(call, P); });
  return nb::make_tuple(as_tuple(report), shift);
}

// The instantiation for the storage of H and A.
template <class T>
nb::tuple choose(const Arguments& a) {
  const bool sparse_a = nb::hasattr(a.w.attr("A"), "indptr");
  if (nb::hasattr(a.H, "Ct")) {
    return sparse_a ? solve<Factor<T>, Csr<T>>(a) : solve<Factor<T>, Matrix<T>>(a);
  }
  if (nb::hasattr(a.H, "indptr")) {
    return sparse_a ? solve<Csr<T>, Csr<T>>(a) : solve<Csr<T>, Matrix<T>>(a);
  }
  return sparse_a ? solve<Matrix<T>, Csr<T>>(a) : solve<Matrix<T>, Matrix<T>>(a);
}

nb::tuple solve_any(const Arguments& a) {
  const auto size = nb::cast<std::size_t>(a.w.attr("fbuf").attr("itemsize"));
  return size == sizeof(float) ? choose<float>(a) : choose<double>(a);
}

nb::tuple minimize_refined(nb::handle H, nb::handle w, nb::handle weights, nb::handle params,
                           Index max_iter, nb::handle scaling, nb::handle out, double tol,
                           double rel) {
  return solve_any({H, w, weights, params, max_iter, scaling, out, tol, rel, nb::handle(Py_None)});
}

nb::tuple minimize_penalized(nb::handle H, nb::handle w, nb::handle P, nb::handle weights,
                             nb::handle params, Index max_iter, nb::handle scaling, nb::handle out,
                             double tol, double rel) {
  return solve_any({H, w, weights, params, max_iter, scaling, out, tol, rel, P});
}

// Whether this processor runs the module that is compiled for AVX2 (x86-64-v3).
bool has_avx2() {
#if defined(__x86_64__) && defined(__GNUC__)
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("bmi2");
#else
  return false;
#endif
}

}  // namespace

NB_MODULE(NPPRO_MODULE, m) {  // NOLINT: what the macro expands to
  m.def("minimize_refined", &minimize_refined);
  m.def("minimize_penalized", &minimize_penalized);
  m.def("has_avx2", &has_avx2);
}
