#include "kernel_calls.hpp"

#include <cstring>

#include "kernels.hpp"

namespace {

using nppro::Index;
using nppro::Matrix;
namespace k = nppro::kernels;

template <class T>
int call(const char* name, const KernelArgs& a, double& result) {
  const auto is = [&](const char* s) { return std::strcmp(name, s) == 0; };
  const auto vec = [&](int i) { return static_cast<T*>(a.array[i]); };
  const auto mat = [&](int i) { return Matrix<T>{vec(i), a.rows[i], a.cols[i], a.cols[i]}; };
  const auto in = [&](int i) { return Matrix<const T>{vec(i), a.rows[i], a.cols[i], a.cols[i]}; };
  const std::ptrdiff_t* n = a.integer;
  const double* x = a.number;
  if (is("machine_eps")) {
    result = k::machine_eps<T>();
  } else if (is("rounding_gamma")) {
    result = k::rounding_gamma(n[0], x[0]);
  } else if (is("diag_ratio")) {
    result = k::diag_ratio(in(0), n[0]);
  } else if (is("kappa")) {
    result = k::kappa(in(0), n[0]);
  } else if (is("dependent_tol2_from_kappa")) {
    result = k::dependent_tol2_from_kappa(x[0], x[1], x[2]);
  } else if (is("evidenced_tol2")) {
    result = k::evidenced_tol2(x[0], x[1]);
  } else if (is("dependent_tol2")) {
    result = k::dependent_tol2(in(0), n[0], x[0], x[1]);
  } else if (is("trsv_unit")) {
    k::trsv_unit(in(0), n[0], vec(1));
  } else if (is("trsv_unit_t")) {
    k::trsv_unit_t(in(0), n[0], vec(1));
  } else if (is("div_diag")) {
    k::div_diag(in(0), n[0], vec(1));
  } else if (is("ldl_solve")) {
    k::ldl_solve(in(0), n[0], vec(1));
  } else if (is("gemv_xt")) {
    k::gemv_xt(in(0), n[0], n[1], vec(1), vec(2));
  } else if (is("gemv_x")) {
    k::gemv_x(in(0), n[0], n[1], vec(1), vec(2));
  } else if (is("gemv")) {
    k::gemv(in(0), vec(1), n[0], vec(2));
  } else if (is("gemv_t_add")) {
    k::gemv_t_add(in(0), vec(1), n[0], vec(2));
  } else if (is("dyadic_delete")) {
    result = k::dyadic_delete(mat(0), n[0], n[1], mat(1), n[2], n[3]);
  } else if (is("trmv_unit")) {
    k::trmv_unit(in(0), vec(1), vec(2));
  } else if (is("trmv_unit_t_add")) {
    k::trmv_unit_t_add(in(0), vec(1), vec(2));
  } else if (is("dyadic_add_row")) {
    result = k::dyadic_add_row(mat(0), n[0], vec(1), a.rows[1], x[0]);
  } else if (is("dyadic_add_rows")) {
    k::dyadic_add_rows(mat(0), n[0], mat(1), vec(2), n[1], n[2], n[3]);
  } else if (is("dyadic_remove_row")) {
    result = k::dyadic_remove_row(mat(0), n[0], vec(1), a.rows[1], x[0], vec(2), vec(3), x[1]);
  } else if (is("scale_into")) {
    k::scale_into(in(0), vec(1), vec(2), x[0], mat(3));
  } else {
    return 1;
  }
  return 0;
}

}  // namespace

int kernel_call(const char* name, int bits, const KernelArgs* args, double* result) {
  *result = 0.0;
  return bits == 32 ? call<float>(name, *args, *result) : call<double>(name, *args, *result);
}
