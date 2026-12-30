#include "arguments.hpp"
#include "face.hpp"
#include "ldl.hpp"
#include "wset.hpp"

namespace core_calls {
namespace {

namespace face = nppro::face;
namespace workspace = nppro::workspace;
namespace wset = nppro::wset;
using nppro::Workspace;
using workspace::Counts;

std::int8_t code(Index v) { return static_cast<std::int8_t>(v); }

// The address of every array, in the order of the fields of the reference.
template <class A>
void addresses(const Workspace<A>& w, std::int64_t* out) {
  const auto put = [&](auto*... p) { ((*out++ = reinterpret_cast<std::int64_t>(p)), ...); };
  put(w.f, w.lb, w.ub, w.lbA, w.ubA, data::values(w.A), w.val, w.lo, w.hi, w.dv, w.mu, w.vslack,
      w.vside, w.x, w.g, w.d, w.hd, w.w, w.tmp, w.xk, w.fk, w.y, w.dy, w.r, w.cap, w.W.data,
      w.RS.data, w.lam, w.t, w.u, w.v, w.zb.data, w.tb.data, w.sb.data, w.rb.data, w.cb.data,
      w.perm, w.pos, w.rows, w.rpos, w.order, w.block, w.dep, w.ws, w.wk, w.snap_x, w.safe, w.best,
      w.snap_ws, w.cnt, w.lam_x, w.lam_A, w.cert);
}

template <class A>
bool call_workspace(const char* name, CoreArgs& a) {
  using W = Workspace<A>;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("addresses")) {
    return run<W, std::int64_t*>(a, [](const W& w, std::int64_t* p) { addresses(w, p); });
  }
  if (is("counts")) {
    return run<Index, Index, bool, std::int64_t*>(
        a, [](Index n, Index m, bool dense, std::int64_t* out) {
          const Counts c = workspace::counts(n, m, dense);
          out[0] = c.floats;
          out[1] = c.ints;
          out[2] = c.bytes;
        });
  }
  return false;
}

template <class A>
bool call_wset(const char* name, CoreArgs& a) {
  using T = typename A::Entry;
  using W = Workspace<A>;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("set_code")) {
    return run<W, Index, Index>(
        a, [](const W& w, Index k, Index c) { wset::set_code(w, k, code(c)); });
  }
  if (is("relabel")) {
    return run<W, Index, Index>(a,
                                [](const W& w, Index k, Index c) { wset::relabel(w, k, code(c)); });
  }
  if (is("public_code")) {
    return run<Index, Index>(a,
                             [](Index c, Index d) { return wset::public_code(code(c), code(d)); });
  }
  if (is("margin")) return run<double, T>(a, CALL(wset::margin));
  if (is("toward")) return run<T, T, T, T, double>(a, CALL(wset::toward));
  if (is("at_bound")) return run<T, T, T, double>(a, CALL(wset::at_bound));
  return false;
}

template <class H, class A>
bool call_face_of(const char* name, CoreArgs& a) {
  using T = typename A::Entry;
  using W = Workspace<A>;
  using V = const T*;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("row_active")) return run<Index>(a, [](Index c) { return face::row_active(code(c)); });
  if (is("wants_factor")) {
    return run<Index, Index>(a,
                             [](Index c, Index d) { return face::wants_factor(code(c), code(d)); });
  }
  if (is("any_measured")) return run<Vector<const std::int8_t>>(a, CALL(face::any_measured));
  if (is("forget_measured")) return run<W>(a, CALL(face::forget_measured));
  if (is("remove_rows")) return run<W>(a, CALL(face::remove_rows));
  if (is("invalidate")) return run<W>(a, CALL(face::invalidate));
  if (is("change_metric")) return run<W, V, double, double>(a, CALL(face::change_metric));
  if (is("prove")) return run<H, W>(a, CALL(face::prove));
  if (is("correct_multipliers")) return run<H, W>(a, CALL(face::correct_multipliers));
  if (is("fix_var")) return run<H, W, Index, double>(a, CALL(face::fix_var));
  if (is("free_var")) return run<H, W, Index, double>(a, CALL(face::free_var));
  if (is("reset")) return run<H, W, double, double>(a, CALL(face::reset));
  if (is("transition")) return run<H, W, double, double>(a, CALL(face::transition));
  if (is("newton_direction")) return run<H, W>(a, CALL(face::newton_direction));
  if (is("reduced_gradient")) return run<W>(a, CALL(face::reduced_gradient));
  if (is("restore")) return run<H, W>(a, CALL(face::restore));
  return false;
}

template <class H, class A>
bool call_ldl(const char* name, CoreArgs& a) {
  using T = typename A::Entry;
  using V = const T*;
  using Longs = std::int64_t*;
  using Ints = std::int32_t*;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("count")) return run<H, A, Index, Index, Index, Longs>(a, CALL(ldl::count));
  if (is("fill")) return run<H, A, Index, Index, Index, Longs, Longs, Ints>(a, CALL(ldl::fill));
  if (is("compress")) return run<Index, Longs, Longs, Ints, Longs, Index>(a, CALL(ldl::compress));
  if (is("minimum_degree")) {
    return run<Index, Longs, Longs, Vector<std::int32_t>, Index, Ints, Longs>(
        a, CALL(ldl::minimum_degree));
  }
  if (is("tree")) {
    return run<Longs, Longs, Ints, Vector<const std::int32_t>, Ints, Ints, Ints, Ints, double>(
        a, CALL(ldl::tree));
  }
  if (is("place")) return run<H, A, Index, Index, Index, Ints, ldl::Plan>(a, CALL(ldl::place));
  if (is("newton")) {
    return run<H, A, Matrix<T>, Ints, double, V, V, V, T*>(a, CALL(ldl::newton));
  }
  return false;
}

template <class H, class A>
bool call_modules(const char* module, const char* function, CoreArgs& a) {
  switch (module[0]) {
    case 'w':
      return module[1] == 'o' ? call_workspace<A>(function, a) : call_wset<A>(function, a);
    case 'f':
      return call_face_of<H, A>(function, a);
    default:
      if constexpr (std::is_same_v<H, Factor<typename A::Entry>>) {
        return false;  // it has no entries to walk, and no plan
      } else {
        return call_ldl<H, A>(function, a);
      }
  }
}

}  // namespace

template <class T>
bool call_face(const char* module, const char* function, CoreArgs& a) {
  const auto with_a = [&](auto h) {
    using H = decltype(h);
    return a.storage_a == 's' ? call_modules<H, Csr<T>>(module, function, a)
                              : call_modules<H, Matrix<T>>(module, function, a);
  };
  if (a.storage == 'f') return with_a(Factor<T>{});
  if (a.storage == 's') return with_a(Csr<T>{});
  return with_a(Matrix<T>{});
}

template bool call_face<float>(const char*, const char*, CoreArgs&);
template bool call_face<double>(const char*, const char*, CoreArgs&);

}  // namespace core_calls
