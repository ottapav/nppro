// What the library was built with (the options NPPRO_* of CMake) solves; the rest is refused with
// NPPRO_NOT_BUILT and leaves the memory alone.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "nppro.h"

namespace {

#if NPPRO_DOUBLE
struct Double {
  using Real = double;
  using Problem = nppro_problem;
  using Result = nppro_result;
  using Solver = nppro_solver;
  static constexpr auto size = nppro_size;
  static constexpr auto setup = nppro_setup;
  static constexpr auto update = nppro_update;
  static constexpr auto solve = nppro_solve;
};
#endif
#if NPPRO_SINGLE
struct Single {
  using Real = float;
  using Problem = nppro_problem_f32;
  using Result = nppro_result_f32;
  using Solver = nppro_solver_f32;
  static constexpr auto size = nppro_size_f32;
  static constexpr auto setup = nppro_setup_f32;
  static constexpr auto update = nppro_update_f32;
  static constexpr auto solve = nppro_solve_f32;
};
#endif

bool check(bool condition, const char* problem, const char* what) {
  if (!condition) std::printf("%s: %s\n", problem, what);
  return condition;
}

template <class T, class Result>
bool is_at(const Result& r, double x0, double x1) {
  const double tol = sizeof(T) == sizeof(double) ? 1e-9 : 1e-4;
  return r.status == NPPRO_OPTIMAL && std::abs(static_cast<double>(r.x[0]) - x0) <= tol &&
         std::abs(static_cast<double>(r.x[1]) - x1) <= tol;
}

// The solution is at (0.25, 1.75), and at (0, 1) with 1 as the limit of the row.
template <class P>
bool solves(const char* name, typename P::Problem p, bool built) {
  using T = typename P::Real;
  const std::size_t size = P::size(&p, nullptr);
  std::vector<double> memory(size / sizeof(double) + 1, 7.0);
  typename P::Solver* solver = nullptr;
  const nppro_error error =
      P::setup(memory.data(), memory.size() * sizeof(double), &p, nullptr, &solver);
  if (!built) {
    const bool refused = check(size == 0, name, "a size without the code");
    return check(error == NPPRO_NOT_BUILT && solver == nullptr && memory[0] == 7.0, name,
                 "not refused") &&
           refused;
  }
  if (!check(size > 0 && error == NPPRO_OK, name, "setup")) return false;
  typename P::Result r{};
  P::solve(solver, &r);
  bool ok = check(is_at<T>(r, 0.25, 1.75), name, "first solution");
  const T limit[] = {1};
  typename P::Problem changes{};
  changes.ubA = limit;
  ok &= check(P::update(solver, &changes) == NPPRO_OK, name, "update");
  P::solve(solver, &r);
  return check(is_at<T>(r, 0.0, 1.0), name, "second solution") && ok;
}

template <class P>
bool all_kinds() {
  using T = typename P::Real;
  const T H[] = {2, 0, 0, 2}, f[] = {-2, -5}, A[] = {1, 1}, limit[] = {2}, lb[] = {0, 0};
  const T diagonal[] = {2, 2}, C[] = {1, 0, 0, 1}, d[] = {1, 2.5};
  const std::int64_t rows_H[] = {0, 1, 2}, rows_A[] = {0, 2}, columns[] = {0, 1};
  typename P::Problem p{};
  p.n = 2;
  p.m = 1;
  p.A.values = A;
  p.ubA = limit;
  p.lb = lb;
  typename P::Problem dense = p;
  dense.H.values = H;
  dense.f = f;
  typename P::Problem sparse_rows = dense;
  sparse_rows.A = {A, rows_A, columns};
  typename P::Problem sparse_metric = dense;
  sparse_metric.H = {diagonal, rows_H, columns};
  typename P::Problem fit = p;  // half of the objective above, but for a constant
  fit.mc = 2;
  fit.C = C;
  fit.d = d;
  typename P::Problem fit_sparse_rows = fit;
  fit_sparse_rows.A = sparse_rows.A;
  bool ok = solves<P>("dense", dense, true);
  ok &= solves<P>("sparse A", sparse_rows, NPPRO_SPARSE);
  ok &= solves<P>("sparse H", sparse_metric, NPPRO_SPARSE);
  ok &= solves<P>("least squares", fit, NPPRO_LEAST_SQUARES);
  ok &= solves<P>("least squares, sparse A", fit_sparse_rows, NPPRO_LEAST_SQUARES && NPPRO_SPARSE);
  typename P::Problem bad = sparse_rows;  // wrong whatever the library contains
  bad.n = 0;
  typename P::Solver* solver = nullptr;
  ok &= check(P::setup(nullptr, 0, &bad, nullptr, &solver) == NPPRO_BAD_ARGUMENT, "n = 0", "error");
  ok &= check(P::setup(nullptr, 0, &dense, nullptr, &solver) == NPPRO_BAD_MEMORY, "no memory",
              "error");
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
#if NPPRO_DOUBLE
  ok &= all_kinds<Double>();
#endif
#if NPPRO_SINGLE
  ok &= all_kinds<Single>();
#endif
  return ok ? 0 : 1;
}
