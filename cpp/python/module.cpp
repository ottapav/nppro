// The Python module around the core (nppro/core/backend.py loads it): the functions that Python
// calls (nppro.core.jit.jit_entry), each in a submodule with the name of its module. They take the
// arguments of the reference and work in their memory: nothing is copied.
#include "module.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <tuple>
#include <type_traits>

#include "data.hpp"
#include "face.hpp"
#include "kernels.hpp"
#include "ldl.hpp"
#include "metric.hpp"
#include "penalty.hpp"
#include "presolve_map.hpp"
#include "prox.hpp"
#include "refinement.hpp"
#include "rows.hpp"
#include "scaling.hpp"
#include "sensitivity.hpp"
#include "soft.hpp"
#include "workspace.hpp"

#ifdef _WIN32
#include <windows.h>  // last: it defines names like min and FAR
#endif

namespace nb = nanobind;

namespace {

using nppro::Csr;
using nppro::Factor;
using nppro::Index;
using nppro::Matrix;
using nppro::Vector;
using nppro::Workspace;

// ---------------------------------------------------------------- the arguments, field by field

// An array of the entries E. One that is not const has to be writeable.
template <class E>
auto view(nb::handle array) {
  nb::ndarray<E, nb::c_contig, nb::device::cpu> out;
  constexpr bool CONVERT = false;  // that would be a copy
  if (!nb::try_cast(array, out, CONVERT)) {
    throw nb::type_error("an array of another type, not contiguous by rows, or read-only");
  }
  return out;
}

// An argument that the port does not need: the empty metric of Phase I, which it has itself.
struct Unused {};

struct Read {
  template <class E>
  static void get(nb::handle v, E*& out) {
    out = view<E>(v).data();
  }
  template <class E>
  static void get(nb::handle v, Vector<E>& out) {
    const auto a = view<E>(v);
    out = {a.data(), static_cast<Index>(a.size())};
  }
  // The core takes a matrix that it only reads (H, C) without const.
  template <class T>
  static void get(nb::handle v, Matrix<T>& out) {
    const auto a = view<const T>(v);  // (of a T that is const already: the same)
    if (a.ndim() != 2) throw nb::type_error("a matrix is needed");
    const auto rows = static_cast<Index>(a.shape(0));
    const auto cols = static_cast<Index>(a.shape(1));
    out = {const_cast<T*>(a.data()), rows, cols, cols};
  }
  // Index and std::int64_t, which are different types on macOS
  template <class I, class = std::enable_if_t<std::is_integral_v<I>>>
  static void get(nb::handle v, I& out) {
    out = nb::cast<I>(v);
  }
  static void get(nb::handle v, double& out) { out = nb::cast<double>(v); }
  static void get(nb::handle v, bool& out) {  // also a bool of NumPy
    out = static_cast<bool>(nb::bool_(v));
  }

  static void get(nb::handle, Unused&) {}
  static void get(nb::handle v, nb::handle& out) { out = v; }

  // The fields of a struct (a NamedTuple), or the arguments of a call, in their order.
  template <class... F>
  static void fields(nb::handle v, F&... out) {
    const auto t = nb::cast<nb::tuple>(v);
    if (t.size() != sizeof...(F))
      throw nb::type_error("other fields or arguments than in the port");
    std::size_t k = 0;
    (get(t[k++], out), ...);
  }

  template <class T>
  static void get(nb::handle v, Csr<T>& out) {
    nb::handle shape;
    fields(v, out.indptr, out.indices, out.values, out.cptr, out.crow, out.cpos, out.row, shape);
    fields(shape, out.rows, out.cols);
  }
  template <class T>
  static void get(nb::handle v, Factor<T>& out) {
    fields(v, out.Ct, out.g, out.d, out.e, out.b, out.cn, out.bn, out.rest, out.r, out.u, out.z,
           out.s, out.block, out.weights, out.tri);
  }
  static void get(nb::handle v, nppro::prox::Weights& out) {
    fields(v, out.first, out.retry, out.last);
  }
  static void get(nb::handle v, nppro::refinement::Tolerances& out) {
    fields(v, out.primal, out.dual, out.rel);
  }
  static void get(nb::handle v, nppro::Params& out) {
    fields(v, out.tol_primal, out.tol_dual, out.tol_rel, out.deadline, out.interruptible,
           out.predict, out.prox_floor, out.max_solves);
  }
  template <class T>
  static void get(nb::handle v, nppro::Scaling<T>& out) {
    fields(v, out.D, out.E, out.c);
  }
  template <class T>
  static void get(nb::handle v, nppro::measure::Output<T>& out) {
    fields(v, out.x, out.lam_x, out.lam_A, out.cert, out.ws);
  }

  template <class T>
  static void get(nb::handle v, nppro::penalty::Penalties<T>& out) {
    fields(v, out.weights, out.soft, out.side, out.lo, out.hi, out.f, out.force);
  }

  static void get(nb::handle v, nppro::prox::Policy& out) {
    fields(v, out.relative, out.margin, out.limit, out.proximal_limit);
  }
  static void get(nb::handle v, nppro::rows::RowFactor& out) {
    fields(v, out.W, out.scale, out.s, out.block, out.weights, out.q, out.sig);
  }
  static void get(nb::handle v, nppro::rows::Tree& out) { fields(v, out.stack, out.level); }
  static void get(nb::handle v, nppro::soft::SoftRows& out) {
    fields(v, out.C, out.lo, out.hi, out.cap, out.R, out.active, out.target, out.fresh, out.on,
           out.aim, out.pick, out.f, out.tilted, out.x, out.y, out.x_new, out.y_new, out.p, out.v,
           out.r, out.grad, out.breaks, out.tree);
  }

  // The workspace: its sizes, its buffers and a sparse A. The core finds the arrays in the buffers.
  template <class A_>
  static void get(nb::handle v, Workspace<A_>& out) {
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

  static void get(nb::handle v, nppro::ldl::Plan& out) {
    Vector<std::int32_t> node{}, Li{};
    fields(v, node, out.parent, out.begin, out.filled, out.first, out.split, out.flag, out.stack,
           out.on, Li, out.Ki, out.at);
    out.N = node.size;
    out.node = node.data;
    out.entries = Li.size;
    out.Li = Li.data;
  }
  template <class T>
  static void get(nb::handle v, nppro::presolve_map::PresolveMap<T>& out) {
    fields(v, out.kind, out.target, out.scale);
  }
  static void get(nb::handle v, nppro::presolve_map::MapState& out) {
    fields(v, out.lo_x, out.hi_x, out.lo_r, out.hi_r);
  }
};

// ---------------------------------------------------------------------------------- the results

template <class V>
nb::object give(const V& v) {
  return nb::cast(v);
}
nb::object give(const nppro::prox::Weights& w) {
  return nb::module_::import_("nppro.core.prox").attr("Weights")(w.first, w.retry, w.last);
}
nb::object give(const nppro::refinement::Report& report) {
  const auto& [code, q, has_cert, n] = report;
  const auto refinement = nb::module_::import_("nppro.core.refinement");
  const nb::object measures = refinement.attr("Measures")(q.primal, q.violation, q.dual, q.gap,
                                                          q.dual_scale, q.gap_scale, q.objective);
  const nb::object counts =
      refinement.attr("Counts")(n.iterations, n.passes, n.phase1, n.discarded, n.restarts);
  return refinement.attr("Report")(static_cast<int>(code), measures, has_cert, counts);
}
nb::object give(const nppro::penalty::Solution& v) {
  return nb::make_tuple(give(v.report), v.shift);
}
nb::object give(const nppro::soft::Solution& v) {
  return nb::make_tuple(give(v.report), give(v.weights));
}
nb::object give(const nppro::prox::Choice& v) {
  return nb::make_tuple(give(v.weights), v.unit, v.convex);
}
nb::object give(const nppro::presolve_map::Mapped& v) {
  return nb::make_tuple(static_cast<int>(v.outcome), v.index);
}
nb::object give(const nppro::measure::Violation& v) {
  return nb::make_tuple(v.absolute, v.relative);
}
nb::object give(nppro::face::Code v) { return nb::cast(static_cast<int>(v)); }

// ------------------------------------------------------------------------------------- the call

// Call f with arguments of the types A, without the GIL.
template <class... A, class F>
nb::object run(const nb::args& args, const F& f) {
  std::tuple<A...> v{};
  std::apply([&](auto&... x) { Read::fields(args, x...); }, v);
  const auto call = [&] {
    const nb::gil_scoped_release no_gil;
    return std::apply(f, v);
  };
  if constexpr (std::is_void_v<decltype(call())>) {
    call();
    return nb::none();
  } else {
    const auto result = call();
    if (PyErr_Occurred() != nullptr) throw nb::python_error();  // from the clock
    return give(result);
  }
}

#define CALL(function) [](auto&... x) { return function(x...); }

// The clock of the reference, for the deadline in Params. Here Python also runs the handlers of
// signals; if one raises, the solve is asked to stop, and the exception is passed on after it.
double clock(void* interrupt) {
  const nb::gil_scoped_acquire gil;
  const nb::object now = nb::module_::import_("time").attr("perf_counter")();
  if (PyErr_CheckSignals() != 0) *static_cast<std::int64_t*>(interrupt) = 1;
  return nb::cast<double>(now);
}

template <class A_>
nppro::Params with_clock(nppro::Params p, const Workspace<A_>& w) {
  p.clock = clock;
  p.context = &w.cnt[nppro::workspace::INTERRUPT];
  return p;
}

// ---------------------------------------------------- the types of a call, from what is given

template <class V>
struct Type {
  using type = V;
};
#define TYPE(tag) typename decltype(tag)::type

// f(Type<T>) with the precision of an array
template <class F>
nb::object for_precision(nb::handle array, const F& f) {
  if (nb::cast<int>(array.attr("itemsize")) == sizeof(float)) return f(Type<float>{});
  return f(Type<double>{});
}

bool is_sparse(nb::handle M) { return nb::hasattr(M, "indptr"); }

// f(Type<H_<T>>, Type<A_>) with the storage and the precision of A
template <template <class> class H_, class F>
nb::object for_storage(nb::handle A, const F& f) {
  const bool sparse = is_sparse(A);
  return for_precision(sparse ? nb::object(A.attr("values")) : nb::borrow(A), [&](auto t) {
    using T = TYPE(t);
    return sparse ? f(Type<H_<T>>{}, Type<Csr<T>>{}) : f(Type<H_<T>>{}, Type<Matrix<T>>{});
  });
}

// The same for any two matrices, and for any metric H and the A of a workspace.
template <class F>
nb::object for_matrices(nb::handle H, nb::handle A, const F& f) {
  return is_sparse(H) ? for_storage<Csr>(A, f) : for_storage<Matrix>(A, f);
}
template <class F>
nb::object for_metric(nb::handle H, nb::handle A, const F& f) {
  return nb::hasattr(H, "Ct") ? for_storage<Factor>(A, f) : for_matrices(H, A, f);
}

// ------------------------------------------------------------------------------- the functions

using Ints = std::int32_t*;
using Longs = std::int64_t*;
using nppro::Params;
using nppro::prox::Weights;
using nppro::refinement::Tolerances;

nb::object minimize_refined(const nb::args& a) {
  return for_metric(a[0], a[2].attr("A"), [&](auto h, auto s) {
    using H = TYPE(h);
    using W = Workspace<TYPE(s)>;
    using T = typename H::Entry;
    return run<H, Unused, W, Weights, Params, Index, nppro::Scaling<T>, nppro::measure::Output<T>,
               Tolerances>(
        a, [](const H& H0, Unused, const W& w, const Weights& weights, const Params& p, Index limit,
              const auto& scaling, const auto& out, const Tolerances& wanted) {
          return nppro::refinement::minimize_refined(H0, w, weights, with_clock(p, w), limit,
                                                     scaling, out, wanted);
        });
  });
}

nb::object minimize_penalized(const nb::args& a) {
  return for_metric(a[0], a[2].attr("A"), [&](auto h, auto s) {
    using H = TYPE(h);
    using W = Workspace<TYPE(s)>;
    using T = typename H::Entry;
    using P = nppro::penalty::Penalties<T>;
    return run<H, Unused, W, P, Weights, Params, Index, nppro::Scaling<T>,
               nppro::measure::Output<T>, Tolerances>(
        a, [](const H& M, Unused, const W& w, const P& penalties, const Weights& weights,
              const Params& p, Index limit, const auto& scaling, const auto& out,
              const Tolerances& wanted) {
          return nppro::penalty::minimize(M, w, penalties, weights, with_clock(p, w), limit,
                                          scaling, out, wanted);
        });
  });
}

nb::object minimize_soft(const nb::args& a) {
  return for_storage<Factor>(a[2].attr("A"), [&](auto h, auto s) {
    using H = TYPE(h);
    using W = Workspace<TYPE(s)>;
    using T = typename H::Entry;
    using S = nppro::soft::SoftRows;
    using nppro::prox::Policy;
    return run<H, Unused, W, S, Policy, Params, nppro::Scaling<T>, nppro::measure::Output<T>,
               Tolerances, bool>(
        a, [](const H& M, Unused, const W& w, const S& rows, const Policy& policy, const Params& p,
              const auto& scaling, const auto& out, const Tolerances& wanted, bool warm) {
          return nppro::soft::minimize(M, w, rows, policy, with_clock(p, w), scaling, out, wanted,
                                       warm);
        });
  });
}

void define_kernels(nb::module_ m) {
  namespace kernels = nppro::kernels;
  m.def("scale_into", [](const nb::args& a) {
    return for_precision(a[0], [&](auto t) {
      return for_precision(a[1], [&](auto u) {
        using T = TYPE(t);
        using S = const TYPE(u)*;
        return run<Matrix<const T>, S, S, double, Matrix<T>>(a, CALL(kernels::scale_into));
      });
    });
  });
  m.def("trsv_unit", [](const nb::args& a) {
    return for_precision(a[0], [&](auto t) {
      using T = TYPE(t);
      return run<Matrix<const T>, Index, T*>(a, CALL(kernels::trsv_unit));
    });
  });
  m.def("trsv_unit_t", [](const nb::args& a) {
    return for_precision(a[0], [&](auto t) {
      using T = TYPE(t);
      return run<Matrix<const T>, Index, T*>(a, CALL(kernels::trsv_unit_t));
    });
  });
}

void define_scaling(nb::module_ m) {
  namespace scaling = nppro::scaling;
  m.def("_compute", [](const nb::args& a) {
    return for_matrices(a[0], a[1], [&](auto h, auto s) {
      using A = TYPE(s);
      using V = Vector<double>;
      return run<TYPE(h), A, Vector<const typename A::Entry>, V, V, double*, double*>(
          a, CALL(scaling::compute));
    });
  });
  m.def("apply_bounds", [](const nb::args& a) {
    return for_precision(a[0], [&](auto t) {
      using T = TYPE(t);
      using V = Vector<const T>;
      return run<V, V, T*, T*, T*, T*>(a, CALL(scaling::apply_bounds));
    });
  });
}

void define_ldl(nb::module_ m) {
  namespace ldl = nppro::ldl;
  m.def("_count", [](const nb::args& a) {
    return for_matrices(a[0], a[1], [&](auto h, auto s) {
      return run<TYPE(h), TYPE(s), Index, Index, Index, Longs>(a, CALL(ldl::count));
    });
  });
  m.def("_fill", [](const nb::args& a) {
    return for_matrices(a[0], a[1], [&](auto h, auto s) {
      return run<TYPE(h), TYPE(s), Index, Index, Index, Longs, Longs, Ints>(a, CALL(ldl::fill));
    });
  });
  m.def("_minimum_degree", [](const nb::args& a) {
    return run<Index, Longs, Longs, Vector<std::int32_t>, Index, Ints, Longs>(
        a, CALL(ldl::minimum_degree));
  });
  m.def("_tree", [](const nb::args& a) {
    return run<Longs, Longs, Ints, Vector<const std::int32_t>, Ints, Ints, Ints, Ints, double>(
        a, CALL(ldl::tree));
  });
  m.def("_place", [](const nb::args& a) {
    return for_matrices(a[0], a[1], [&](auto h, auto s) {
      return run<TYPE(h), TYPE(s), Index, Index, Index, Ints, ldl::Plan>(a, CALL(ldl::place));
    });
  });
}

void define_fits(nb::module_ metric, nb::module_ rows) {
  using nppro::rows::RowFactor;
  using nppro::rows::Rows;
  using In = Matrix<const double>;
  metric.def("describe", [](const nb::args& a) {
    return for_precision(a[0].attr("Ct"), [&](auto t) {
      return run<Factor<TYPE(t)>>(a, CALL(nppro::metric::describe));
    });
  });
  metric.def("describe_target", [](const nb::args& a) {
    return for_precision(a[0].attr("Ct"), [&](auto t) {
      return run<Factor<TYPE(t)>>(a, CALL(nppro::metric::describe_target));
    });
  });
  metric.def("load_triangle", [](const nb::args& a) {
    return for_precision(a[0].attr("Ct"), [&](auto t) {
      return run<Factor<TYPE(t)>, In>(a, CALL(nppro::metric::load_triangle));
    });
  });
  rows.def("forget",
           [](const nb::args& a) { return run<RowFactor, double>(a, CALL(nppro::rows::forget)); });
  rows.def("add", [](const nb::args& a) {
    return run<RowFactor, In, const double*, Rows, nppro::rows::Tree>(a, CALL(nppro::rows::add));
  });
  rows.def("remove", [](const nb::args& a) {
    return run<RowFactor, In, const double*, Rows>(a, CALL(nppro::rows::remove));
  });
}

void define_face(nb::module_ face, nb::module_ prox, nb::module_ sensitivity) {
  face.def("change_metric", [](const nb::args& a) {
    return for_storage<Matrix>(a[0].attr("A"), [&](auto h, auto s) {
      using T = TYPE(h)::Entry;
      return run<Workspace<TYPE(s)>, const T*, double>(a, CALL(nppro::face::change_metric));
    });
  });
  face.def("invalidate", [](const nb::args& a) {
    return for_storage<Matrix>(a[0].attr("A"), [&](auto, auto s) {
      return run<Workspace<TYPE(s)>>(a, CALL(nppro::face::invalidate));
    });
  });
  prox.def("choose_weights", [](const nb::args& a) {
    return for_metric(a[0], a[5], [&](auto h, auto) {
      using H = TYPE(h);
      return run<H, nppro::prox::Policy, double, bool, Ints, Matrix<typename H::Entry>>(
          a, CALL(nppro::prox::choose_weights));
    });
  });
  sensitivity.def("_add_products", [](const nb::args& a) {
    return for_metric(a[0], a[1], [&](auto h, auto s) {
      using T = TYPE(h)::Entry;
      return run<TYPE(h), TYPE(s), Vector<const T>, const T*, T*, T*>(
          a, CALL(nppro::sensitivity::add_products));
    });
  });
  sensitivity.def("solve_face", [](const nb::args& a) {
    return for_metric(a[0], a[1].attr("A"), [&](auto h, auto s) {
      using T = TYPE(h)::Entry;
      using In = const T*;
      return run<TYPE(h), Workspace<TYPE(s)>, double, In, In, T*, T*, T*, T*, T*>(
          a, CALL(nppro::sensitivity::solve_face));
    });
  });
}

void define_presolve_map(nb::module_ m) {
  namespace map = nppro::presolve_map;
  using map::MapState;
  m.def("apply", [](const nb::args& a) {
    return for_precision(a[2], [&](auto t) {
      using T = TYPE(t);
      using In = Vector<const T>;
      using Out = Vector<T>;
      return run<map::PresolveMap<T>, MapState, In, In, In, In, Out, Out, Out, Out, double>(
          a, [](const auto& pm, const MapState& ms, In lb, In ub, In lbA, In ubA, Out out_lb,
                Out out_ub, Out out_lbA, Out out_ubA, double tol) {
            return map::apply(pm, ms, {lb, ub, lbA, ubA}, {out_lb, out_ub, out_lbA, out_ubA}, tol);
          });
    });
  });
  m.def("farkas", [](const nb::args& a) {
    return for_precision(a[2], [&](auto t) {
      using T = TYPE(t);
      return run<map::PresolveMap<T>, MapState, const T*, Index, Index, Index, Vector<T>>(
          a, [](const auto& pm, const MapState& ms, const T* lbA, Index outcome, Index index,
                Index n, Vector<T> cert) {
            return map::farkas(pm, ms, lbA, static_cast<map::Outcome>(outcome), index, n, cert);
          });
    });
  });
  m.def("postsolve_dual", [](const nb::args& a) {
    return for_precision(a[2], [&](auto t) {
      using T = TYPE(t);
      using V = Vector<T>;
      return run<map::PresolveMap<T>, MapState, const T*, const T*, V, V>(
          a, CALL(map::postsolve_dual));
    });
  });
  m.def("postsolve_primal", [](const nb::args& a) {
    return for_storage<Matrix>(a[1].attr("A"), [&](auto, auto s) {
      using A = TYPE(s);
      using W = Workspace<A>;
      using T = typename A::Entry;
      using In = Vector<const T>;
      return run<map::PresolveMap<T>, W, nppro::Scaling<T>, In, In, In, In>(
          a, [](const auto& pm, const W& w, const auto& scaling, In lb, In ub, In lbA, In ubA) {
            return map::postsolve_primal(pm, w, scaling, {lb, ub, lbA, ubA});
          });
    });
  });
  m.def("postsolve_ray", [](const nb::args& a) {
    return for_precision(a[1], [&](auto t) {
      using T = TYPE(t);
      using V = Vector<T>;
      return run<map::PresolveMap<T>, const T*, const T*, V, V>(a, CALL(map::postsolve_ray));
    });
  });
  m.def("postsolve_ws", [](const nb::args& a) {
    return for_precision(a[2], [&](auto t) {
      using T = TYPE(t);
      using In = Vector<const T>;
      using Codes = const std::int8_t*;
      return run<map::PresolveMap<T>, MapState, In, In, In, In, Codes, Codes, Index, std::int8_t*>(
          a, [](const auto& pm, const MapState& ms, In lb, In ub, In lbA, In ubA, Codes ws,
                Codes dep, Index n1, std::int8_t* out) {
            map::postsolve_ws(pm, ms, {lb, ub, lbA, ubA}, ws, dep, n1, out);
          });
    });
  });
}

// Whether this processor runs the module that is compiled for AVX2 (x86-64-v3).
bool has_avx2() {
#if defined(_WIN32) && defined(__x86_64__)
  return IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
#elif defined(__x86_64__)
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("bmi2");
#else
  return false;
#endif
}

}  // namespace

const void* nothing() {
  static const double none = 0.0;
  return &none;
}

NB_MODULE(NPPRO_MODULE, m) {  // NOLINT: what the macro expands to
  m.def("has_avx2", &has_avx2);
#ifdef NPPRO_SWEEP
  m.def("scale_setting", &nppro::settings::scale);  // benchmarks/sweep.py
#endif
  define_presolve_map(m.def_submodule("presolve_map"));
  nb::module_ checks = m.def_submodule("checks");
  define_checks(checks);
  define_solver(m.def_submodule("solver"));
#if NPPRO_REFERENCE
  m.def_submodule("refinement").def("minimize_refined", &minimize_refined);
  m.def_submodule("penalty").def("minimize", &minimize_penalized);
  m.def_submodule("soft").def("minimize", &minimize_soft);
  define_kernels(m.def_submodule("kernels"));
  define_scaling(m.def_submodule("scaling"));
  define_ldl(m.def_submodule("ldl"));
  define_fits(m.def_submodule("metric"), m.def_submodule("rows"));
  define_face(m.def_submodule("face"), m.def_submodule("prox"), m.def_submodule("sensitivity"));
#endif
}
