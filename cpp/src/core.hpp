// What the compiled core offers to a binding. core.cpp defines it, once for each instruction set;
// who includes this header compiles no code of the solver itself.
#pragma once

#include "arrays.hpp"
#include "metric.hpp"
#include "penalty.hpp"
#include "refinement.hpp"
#include "soft.hpp"
#include "workspace.hpp"

namespace nppro::core {

// The arguments that all calls have. H_ = Matrix, Csr or Factor and A_ = Matrix or Csr, of float or
// double.
template <class H_, class A_>
struct Call {
  using T = typename A_::Entry;
  H_ H;
  Workspace<A_> w;
  Params params;
  Scaling<T> scaling;
  measure::Output<T> out;
  refinement::Tolerances wanted;
};

template <class H_, class A_>
refinement::Report minimize_refined(const Call<H_, A_>& call, const prox::Weights& weights,
                                    Index max_iter);
template <class H_, class A_>
penalty::Solution minimize_penalized(const Call<H_, A_>& call,
                                     const penalty::Penalties<typename A_::Entry>& P,
                                     const prox::Weights& weights, Index max_iter);
template <class T, class A_>
soft::Solution minimize_soft(const Call<Factor<T>, A_>& call, const soft::SoftRows& S,
                             const prox::Policy& policy, bool warm);

}  // namespace nppro::core
