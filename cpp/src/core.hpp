// What the compiled core offers to a binding. core.cpp defines it, once for each instruction set;
// who includes this header compiles no code of the solver itself.
#pragma once

#include "arrays.hpp"
#include "penalty.hpp"
#include "refinement.hpp"
#include "workspace.hpp"

namespace nppro::core {

// The arguments of refinement::minimize_refined.
template <class H_, class A_>
struct Call {
  using T = typename A_::Entry;
  H_ H;
  Workspace<A_> w;
  prox::Weights weights;
  Params params;
  Index max_iter;
  Scaling<T> scaling;
  measure::Output<T> out;
  refinement::Tolerances wanted;
};

// Both for H_ = Matrix, Csr or Factor and A_ = Matrix or Csr, of float or double.
template <class H_, class A_>
refinement::Report minimize_refined(const Call<H_, A_>& call);
template <class H_, class A_>
penalty::Solution minimize_penalized(const Call<H_, A_>& call,
                                     const penalty::Penalties<typename A_::Entry>& P);

}  // namespace nppro::core
