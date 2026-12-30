#include "arguments.hpp"
#include "presolve_map.hpp"
#include "scaling.hpp"
#include "sensitivity.hpp"

namespace core_calls {
namespace {

namespace map = nppro::presolve_map;
namespace scaling = nppro::scaling;
namespace sensitivity = nppro::sensitivity;

template <class T>
bool call_map(const char* function, CoreArgs& a) {
  using PM = map::PresolveMap<T>;
  using MS = map::MapState;
  using In = map::Bounds<const T>;
  using Out = map::Bounds<T>;
  using V = Vector<T>;
  using Codes = const std::int8_t*;
  const auto is = [&](const char* s) { return std::strcmp(function, s) == 0; };
  if (is("apply")) return run<PM, MS, In, Out, double>(a, CALL(map::apply));
  if (is("farkas")) {
    return run<PM, MS, const T*, Index, Index, Index, V>(
        a, [](const PM& pm, const MS& ms, const T* lbA, Index outcome, Index index, Index n, V v) {
          return map::farkas(pm, ms, lbA, static_cast<map::Outcome>(outcome), index, n, v);
        });
  }
  if (is("postsolve_dual")) {
    return run<PM, MS, const T*, const T*, V, V>(a, CALL(map::postsolve_dual));
  }
  if (is("postsolve_ray")) {
    return run<PM, const T*, const T*, V, V>(a, CALL(map::postsolve_ray));
  }
  if (is("postsolve_ws")) {
    return run<PM, MS, In, Codes, Codes, Index, std::int8_t*>(a, CALL(map::postsolve_ws));
  }
  return false;
}

template <class H, class A>
bool call_with(const char* name, CoreArgs& a) {
  using T = typename A::Entry;
  using V = Vector<double>;
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if constexpr (!std::is_same_v<H, Factor<T>>) {
    if (is("scaling.compute")) {
      return run<H, A, Vector<const T>, V, V, double*, double*>(a, CALL(scaling::compute));
    }
  }
  if (is("presolve_map.postsolve_primal")) {
    return run<map::PresolveMap<T>, nppro::Workspace<A>, nppro::Scaling<T>, map::Bounds<const T>>(
        a, CALL(map::postsolve_primal));
  }
  if (is("sensitivity.add_products")) {
    return run<H, A, Vector<const T>, const T*, T*, T*>(a, CALL(sensitivity::add_products));
  }
  if (is("sensitivity.solve_face")) {
    return run<H, nppro::Workspace<A>, double, nppro::Params, const T*, const T*, T*, T*, T*, T*,
               T*>(a, CALL(sensitivity::solve_face));
  }
  return false;
}

template <class A>
bool call_any(const char* name, CoreArgs& a) {
  using T = typename A::Entry;
  if (a.storage == 'f') return call_with<Factor<T>, A>(name, a);
  if (a.storage == 's') return call_with<Csr<T>, A>(name, a);
  return call_with<Matrix<T>, A>(name, a);
}

}  // namespace

template <class T>
bool call_setup(const char* name, CoreArgs& a) {
  if (std::strncmp(name, "presolve_map.", 13) == 0 && call_map<T>(name + 13, a)) return true;
  if (std::strcmp(name, "scaling.apply_bounds") == 0) {
    using V = Vector<const T>;
    return run<V, V, T*, T*, T*, T*>(a, CALL(scaling::apply_bounds));
  }
  return a.storage_a == 's' ? call_any<Csr<T>>(name, a) : call_any<Matrix<T>>(name, a);
}

template bool call_setup<float>(const char*, CoreArgs&);
template bool call_setup<double>(const char*, CoreArgs&);

}  // namespace core_calls
