#include "core.hpp"

#include "data.hpp"
#include "metric.hpp"

namespace nppro::core {

template <class H_, class A_>
refinement::Report minimize_refined(const Call<H_, A_>& c) {
  return refinement::minimize_refined(c.H, c.w, c.weights, c.params, c.max_iter, c.scaling, c.out,
                                      c.wanted);
}

using refinement::Report;
template Report minimize_refined(const Call<Matrix<double>, Matrix<double>>&);
template Report minimize_refined(const Call<Matrix<double>, Csr<double>>&);
template Report minimize_refined(const Call<Csr<double>, Matrix<double>>&);
template Report minimize_refined(const Call<Csr<double>, Csr<double>>&);
template Report minimize_refined(const Call<Factor<double>, Matrix<double>>&);
template Report minimize_refined(const Call<Factor<double>, Csr<double>>&);
template Report minimize_refined(const Call<Matrix<float>, Matrix<float>>&);
template Report minimize_refined(const Call<Matrix<float>, Csr<float>>&);
template Report minimize_refined(const Call<Csr<float>, Matrix<float>>&);
template Report minimize_refined(const Call<Csr<float>, Csr<float>>&);
template Report minimize_refined(const Call<Factor<float>, Matrix<float>>&);
template Report minimize_refined(const Call<Factor<float>, Csr<float>>&);

}  // namespace nppro::core
