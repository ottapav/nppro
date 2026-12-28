#include "core.hpp"

#include "data.hpp"
#include "metric.hpp"

namespace nppro::core {

template <class H_, class A_>
refinement::Report minimize_refined(const Call<H_, A_>& c) {
  return refinement::minimize_refined(c.H, c.w, c.weights, c.params, c.max_iter, c.scaling, c.out,
                                      c.wanted);
}

template <class H_, class A_>
penalty::Solution minimize_penalized(const Call<H_, A_>& c,
                                     const penalty::Penalties<typename A_::Entry>& P) {
  return penalty::minimize(c.H, c.w, P, c.weights, c.params, c.max_iter, c.scaling, c.out,
                           c.wanted);
}

using penalty::Penalties;
using penalty::Solution;
using refinement::Report;

template Report minimize_refined(const Call<Matrix<double>, Matrix<double>>&);
template Solution minimize_penalized(const Call<Matrix<double>, Matrix<double>>&,
                                     const Penalties<double>&);
template Report minimize_refined(const Call<Matrix<double>, Csr<double>>&);
template Solution minimize_penalized(const Call<Matrix<double>, Csr<double>>&,
                                     const Penalties<double>&);
template Report minimize_refined(const Call<Csr<double>, Matrix<double>>&);
template Solution minimize_penalized(const Call<Csr<double>, Matrix<double>>&,
                                     const Penalties<double>&);
template Report minimize_refined(const Call<Csr<double>, Csr<double>>&);
template Solution minimize_penalized(const Call<Csr<double>, Csr<double>>&,
                                     const Penalties<double>&);
template Report minimize_refined(const Call<Factor<double>, Matrix<double>>&);
template Solution minimize_penalized(const Call<Factor<double>, Matrix<double>>&,
                                     const Penalties<double>&);
template Report minimize_refined(const Call<Factor<double>, Csr<double>>&);
template Solution minimize_penalized(const Call<Factor<double>, Csr<double>>&,
                                     const Penalties<double>&);
template Report minimize_refined(const Call<Matrix<float>, Matrix<float>>&);
template Solution minimize_penalized(const Call<Matrix<float>, Matrix<float>>&,
                                     const Penalties<float>&);
template Report minimize_refined(const Call<Matrix<float>, Csr<float>>&);
template Solution minimize_penalized(const Call<Matrix<float>, Csr<float>>&,
                                     const Penalties<float>&);
template Report minimize_refined(const Call<Csr<float>, Matrix<float>>&);
template Solution minimize_penalized(const Call<Csr<float>, Matrix<float>>&,
                                     const Penalties<float>&);
template Report minimize_refined(const Call<Csr<float>, Csr<float>>&);
template Solution minimize_penalized(const Call<Csr<float>, Csr<float>>&, const Penalties<float>&);
template Report minimize_refined(const Call<Factor<float>, Matrix<float>>&);
template Solution minimize_penalized(const Call<Factor<float>, Matrix<float>>&,
                                     const Penalties<float>&);
template Report minimize_refined(const Call<Factor<float>, Csr<float>>&);
template Solution minimize_penalized(const Call<Factor<float>, Csr<float>>&,
                                     const Penalties<float>&);

}  // namespace nppro::core
