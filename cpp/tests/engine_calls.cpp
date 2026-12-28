#include <chrono>

#include "arguments.hpp"
#include "driver.hpp"
#include "penalty.hpp"
#include "refinement.hpp"
#include "soft.hpp"

namespace core_calls {
namespace {

namespace driver = nppro::driver;
namespace engine = nppro::engine;
namespace prox = nppro::prox;
namespace refinement = nppro::refinement;
using nppro::Params;
using nppro::Workspace;

double seconds(void*) {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double>(now).count();
}

template <class H, class A>
bool call_solve(const char* name, CoreArgs& a) {
  using W = Workspace<A>;
  using Empty = Matrix<typename A::Entry>;  // the metric of Phase I, which the port has itself
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  if (is("driver.minimize_with_restart")) {
    return run<H, Empty, W, prox::Weights, Params, Index>(
        a, [](const H& h, Empty, const W& w, const prox::Weights& weights, Params p, Index limit) {
          p.clock = seconds;
          return driver::minimize_with_restart(h, w, weights, p, limit);
        });
  }
  using T = typename A::Entry;
  using Scale = nppro::Scaling<T>;
  using Output = nppro::measure::Output<T>;
  using refinement::Tolerances;
  if (is("refinement.minimize_refined")) {
    return run<H, Empty, W, prox::Weights, Params, Index, Scale, Output, Tolerances>(
        a, [](const H& h, Empty, const W& w, const prox::Weights& weights, Params p, Index limit,
              const Scale& scale, const Output& out, const Tolerances& wanted) {
          p.clock = seconds;
          return refinement::minimize_refined(h, w, weights, p, limit, scale, out, wanted);
        });
  }
  if (is("penalty.minimize")) {
    using P = nppro::penalty::Penalties<T>;
    return run<H, Empty, W, P, prox::Weights, Params, Index, Scale, Output, Tolerances>(
        a,
        [](const H& h, Empty, const W& w, const P& penalties, const prox::Weights& weights,
           Params p, Index limit, const Scale& scale, const Output& out, const Tolerances& wanted) {
          p.clock = seconds;
          return nppro::penalty::minimize(h, w, penalties, weights, p, limit, scale, out, wanted);
        });
  }
  if constexpr (std::is_same_v<H, Factor<T>>) {
    if (is("soft.minimize")) {
      using S = nppro::soft::SoftRows;
      return run<H, Empty, W, S, prox::Policy, Params, Scale, Output, Tolerances, bool>(
          a, [](const H& h, Empty, const W& w, const S& rows, const prox::Policy& policy, Params p,
                const Scale& scale, const Output& out, const Tolerances& wanted, bool warm) {
            p.clock = seconds;
            return nppro::soft::minimize(h, w, rows, policy, p, scale, out, wanted, warm);
          });
    }
  }
  if (is("engine.iterate")) {
    return run<H, W, double, Params, Index, bool, bool, bool>(
        a, [](const H& h, const W& w, double rho, Params p, Index limit, bool fresh, bool final,
              bool refine) {
          p.clock = seconds;
          return engine::iterate(h, w, rho, p, limit, fresh, final, refine);
        });
  }
  // what a solve rarely needs
  if (is("rules.pull_back")) return run<W, double>(a, CALL(nppro::rules::pull_back));
  if (is("rules.virtual_step")) {
    return run<H, W, double, Index, double>(a, CALL(nppro::rules::virtual_step));
  }
  if (is("start.phase1_setup")) return run<W, double>(a, CALL(nppro::start::phase1_setup));
  return false;
}

// The weights to out[0:3], their unit to out[3]; returns whether H is convex.
template <class H>
bool call_weights(CoreArgs& a) {
  using T = typename H::Entry;
  return run<H, prox::Policy, double, bool, std::int32_t*, Matrix<T>, double*>(
      a, [](const H& h, const prox::Policy& policy, double unit, bool definite, std::int32_t* perm,
            Matrix<T> scratch, double* out) {
        const auto [weights, new_unit, convex] =
            prox::choose_weights(h, policy, unit, definite, perm, scratch);
        out[0] = weights.first;
        out[1] = weights.retry;
        out[2] = weights.last;
        out[3] = new_unit;
        return convex;
      });
}

template <class H>
bool call_with(const char* name, CoreArgs& a) {
  using T = typename H::Entry;
  if (std::strcmp(name, "prox.choose_weights") == 0) return call_weights<H>(a);
  return a.storage_a == 's' ? call_solve<H, Csr<T>>(name, a) : call_solve<H, Matrix<T>>(name, a);
}

}  // namespace

template <class T>
bool call_engine(const char* name, CoreArgs& a) {
  if (a.storage == 'f') return call_with<Factor<T>>(name, a);
  if (a.storage == 's') return call_with<Csr<T>>(name, a);
  return call_with<Matrix<T>>(name, a);
}

template bool call_engine<float>(const char*, CoreArgs&);
template bool call_engine<double>(const char*, CoreArgs&);

}  // namespace core_calls
