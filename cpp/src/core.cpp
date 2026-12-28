#include "core.hpp"

#include "data.hpp"

namespace nppro::core {

using penalty::Penalties;
using prox::Policy;
using prox::Weights;
using refinement::Report;
using soft::SoftRows;

template <class H_, class A_>
Report minimize_refined(const Call<H_, A_>& c, const Weights& weights, Index max_iter) {
  return refinement::minimize_refined(c.H, c.w, weights, c.params, max_iter, c.scaling, c.out,
                                      c.wanted);
}

template <class H_, class A_>
penalty::Solution minimize_penalized(const Call<H_, A_>& c, const Penalties<typename A_::Entry>& P,
                                     const Weights& weights, Index max_iter) {
  return penalty::minimize(c.H, c.w, P, weights, c.params, max_iter, c.scaling, c.out, c.wanted);
}

template <class T, class A_>
soft::Solution minimize_soft(const Call<Factor<T>, A_>& c, const SoftRows& S, const Policy& policy,
                             bool warm) {
  return soft::minimize(c.H, c.w, S, policy, c.params, c.scaling, c.out, c.wanted, warm);
}

template Report minimize_refined(const Call<Matrix<double>, Matrix<double>>&, const Weights&,
                                 Index);
template penalty::Solution minimize_penalized(const Call<Matrix<double>, Matrix<double>>&,
                                              const Penalties<double>&, const Weights&, Index);
template Report minimize_refined(const Call<Matrix<double>, Csr<double>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Matrix<double>, Csr<double>>&,
                                              const Penalties<double>&, const Weights&, Index);
template Report minimize_refined(const Call<Csr<double>, Matrix<double>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Csr<double>, Matrix<double>>&,
                                              const Penalties<double>&, const Weights&, Index);
template Report minimize_refined(const Call<Csr<double>, Csr<double>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Csr<double>, Csr<double>>&,
                                              const Penalties<double>&, const Weights&, Index);
template Report minimize_refined(const Call<Factor<double>, Matrix<double>>&, const Weights&,
                                 Index);
template penalty::Solution minimize_penalized(const Call<Factor<double>, Matrix<double>>&,
                                              const Penalties<double>&, const Weights&, Index);
template soft::Solution minimize_soft(const Call<Factor<double>, Matrix<double>>&, const SoftRows&,
                                      const Policy&, bool);
template Report minimize_refined(const Call<Factor<double>, Csr<double>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Factor<double>, Csr<double>>&,
                                              const Penalties<double>&, const Weights&, Index);
template soft::Solution minimize_soft(const Call<Factor<double>, Csr<double>>&, const SoftRows&,
                                      const Policy&, bool);
template Report minimize_refined(const Call<Matrix<float>, Matrix<float>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Matrix<float>, Matrix<float>>&,
                                              const Penalties<float>&, const Weights&, Index);
template Report minimize_refined(const Call<Matrix<float>, Csr<float>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Matrix<float>, Csr<float>>&,
                                              const Penalties<float>&, const Weights&, Index);
template Report minimize_refined(const Call<Csr<float>, Matrix<float>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Csr<float>, Matrix<float>>&,
                                              const Penalties<float>&, const Weights&, Index);
template Report minimize_refined(const Call<Csr<float>, Csr<float>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Csr<float>, Csr<float>>&,
                                              const Penalties<float>&, const Weights&, Index);
template Report minimize_refined(const Call<Factor<float>, Matrix<float>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Factor<float>, Matrix<float>>&,
                                              const Penalties<float>&, const Weights&, Index);
template soft::Solution minimize_soft(const Call<Factor<float>, Matrix<float>>&, const SoftRows&,
                                      const Policy&, bool);
template Report minimize_refined(const Call<Factor<float>, Csr<float>>&, const Weights&, Index);
template penalty::Solution minimize_penalized(const Call<Factor<float>, Csr<float>>&,
                                              const Penalties<float>&, const Weights&, Index);
template soft::Solution minimize_soft(const Call<Factor<float>, Csr<float>>&, const SoftRows&,
                                      const Policy&, bool);

}  // namespace nppro::core
