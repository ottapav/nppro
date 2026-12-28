// The functions of nppro.h: they choose the solver for the storage of H and A.

// They are all that a shared library shows.
#if defined(__GNUC__)
#pragma GCC visibility push(default)
#endif
#include "nppro.h"
#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

#include <cstdint>

#include "solver.hpp"

namespace {

using nppro::Csr;
using nppro::Factor;
using nppro::Matrix;
namespace solver = nppro::solver;

template <class S>
struct Type {
  using type = S;
};

// f(Type<Solver<H, A>>) for the storage of the problem.
template <class T, class F>
auto with_solver(const solver::Problem<T>& p, const F& f) {
  const auto with_rows = [&](auto metric) {
    using H = typename decltype(metric)::type;
    if (solver::is_sparse(p.A)) return f(Type<solver::Solver<H, Csr<T>>>{});
    return f(Type<solver::Solver<H, Matrix<T>>>{});
  };
  if (p.C != nullptr) return with_rows(Type<Factor<T>>{});
  return solver::is_sparse(p.H) ? with_rows(Type<Csr<T>>{}) : with_rows(Type<Matrix<T>>{});
}

constexpr nppro_options DEFAULTS{};

template <class T>
std::size_t size(const solver::Problem<T>* p, const nppro_options* options) {
  const nppro_options& o = options == nullptr ? DEFAULTS : *options;
  solver::Shape shape{};
  if (p == nullptr || !solver::options_ok(o) || !solver::examine<T>(*p, o, shape)) return 0;
  return with_solver<T>(*p, [&](auto type) { return decltype(type)::type::size(shape); });
}

template <class T>
nppro_error setup(void* memory, std::size_t bytes, const solver::Problem<T>* p,
                  const nppro_options* options, typename solver::Interface<T>::Solver** out) {
  const nppro_options& o = options == nullptr ? DEFAULTS : *options;
  solver::Shape shape{};
  if (p == nullptr || out == nullptr || !solver::options_ok(o) ||
      !solver::examine<T>(*p, o, shape)) {
    return NPPRO_BAD_ARGUMENT;
  }
  if (memory == nullptr || bytes < size<T>(p, &o) ||
      reinterpret_cast<std::uintptr_t>(memory) % solver::Arena::ALIGNMENT != 0) {
    return NPPRO_BAD_MEMORY;
  }
  return with_solver<T>(
      *p, [&](auto type) { return decltype(type)::type::create(memory, shape, *p, o, out); });
}

template <class S, class P>
nppro_error update(S* solver, const P* changes) {
  if (solver == nullptr || changes == nullptr) return NPPRO_BAD_ARGUMENT;
  return solver->update(solver, changes);
}

}  // namespace

size_t nppro_size(const nppro_problem* problem, const nppro_options* options) {
  return size<double>(problem, options);
}
size_t nppro_size_f32(const nppro_problem_f32* problem, const nppro_options* options) {
  return size<float>(problem, options);
}

nppro_error nppro_setup(void* memory, size_t bytes, const nppro_problem* problem,
                        const nppro_options* options, nppro_solver** solver) {
  return setup<double>(memory, bytes, problem, options, solver);
}
nppro_error nppro_setup_f32(void* memory, size_t bytes, const nppro_problem_f32* problem,
                            const nppro_options* options, nppro_solver_f32** solver) {
  return setup<float>(memory, bytes, problem, options, solver);
}

nppro_error nppro_update(nppro_solver* solver, const nppro_problem* changes) {
  return update(solver, changes);
}
nppro_error nppro_update_f32(nppro_solver_f32* solver, const nppro_problem_f32* changes) {
  return update(solver, changes);
}

nppro_status nppro_solve(nppro_solver* solver, nppro_result* result) {
  return solver->solve(solver, result);
}
nppro_status nppro_solve_f32(nppro_solver_f32* solver, nppro_result_f32* result) {
  return solver->solve(solver, result);
}
