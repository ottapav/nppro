// The functions of nppro.h.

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

namespace solver = nppro::solver;

template <class S, class P>
nppro_error update(S* solver, const P* changes) {
  if (solver == nullptr || changes == nullptr) return NPPRO_BAD_ARGUMENT;
  return solver->update(solver, changes);
}

template <class S, class T>
nppro_error update_hessian(S* solver, std::int64_t count, const T* V, const T* g) {
  return solver == nullptr ? NPPRO_BAD_ARGUMENT : solver->low_rank(solver, count, V, g);
}
template <class S, class T>
nppro_error add_rows(S* solver, std::int64_t count, const T* C, const T* d, double forget) {
  if (solver == nullptr || !(forget > 0.0 && forget <= 1.0)) return NPPRO_BAD_ARGUMENT;
  return solver->rows(solver, count, C, d, forget);
}
template <class S>
nppro_error memory_ok(const S* solver, const void* memory, std::size_t bytes) {
  if (solver == nullptr) return NPPRO_BAD_ARGUMENT;
  const bool aligned = reinterpret_cast<std::uintptr_t>(memory) % solver::Arena::ALIGNMENT == 0;
  const bool ok = memory != nullptr && bytes >= solver->derivative_bytes && aligned;
  return ok ? NPPRO_OK : NPPRO_BAD_MEMORY;
}
template <class S, class P, class R>
nppro_error derivative(S* solver, void* memory, std::size_t bytes, const P* changes, R* result) {
  const nppro_error error = memory_ok(solver, memory, bytes);
  if (error != NPPRO_OK) return error;
  if (changes == nullptr || result == nullptr) return NPPRO_BAD_ARGUMENT;
  return solver->derivative(solver, memory, changes, result);
}
template <class S, class T, class R>
nppro_error gradient(S* solver, void* memory, std::size_t bytes, const T* v, R* result) {
  const nppro_error error = memory_ok(solver, memory, bytes);
  if (error != NPPRO_OK) return error;
  if (v == nullptr || result == nullptr) return NPPRO_BAD_ARGUMENT;
  return solver->gradient(solver, memory, v, result);
}
template <class S, class T>
nppro_error remove_rows(S* solver, std::int64_t count, const T* C, const T* d) {
  return solver == nullptr ? NPPRO_BAD_ARGUMENT : solver->rows(solver, count, C, d, 0.0);
}

}  // namespace

#if NPPRO_DOUBLE
size_t nppro_size(const nppro_problem* problem, const nppro_options* options) {
  return solver::size<double>(problem, options);
}
nppro_error nppro_setup(void* memory, size_t bytes, const nppro_problem* problem,
                        const nppro_options* options, nppro_solver** solver) {
  return solver::setup<double>(memory, bytes, problem, options, solver);
}
nppro_error nppro_update(nppro_solver* solver, const nppro_problem* changes) {
  return update(solver, changes);
}
nppro_error nppro_update_hessian(nppro_solver* solver, int64_t count, const double* V,
                                 const double* g) {
  return update_hessian(solver, count, V, g);
}
nppro_error nppro_add_rows(nppro_solver* solver, int64_t count, const double* C, const double* d,
                           double forget) {
  return add_rows(solver, count, C, d, forget);
}
nppro_error nppro_remove_rows(nppro_solver* solver, int64_t count, const double* C,
                              const double* d) {
  return remove_rows(solver, count, C, d);
}
nppro_status nppro_solve(nppro_solver* solver, nppro_result* result) {
  return solver->solve(solver, result);
}
int64_t nppro_log(const nppro_solver* solver, nppro_log_line* lines, int64_t capacity,
                  int64_t* omitted) {
  return solver == nullptr
             ? 0
             : nppro::journal::read(solver->account.counters, lines, capacity, omitted);
}
size_t nppro_derivative_size(const nppro_solver* solver) {
  return solver == nullptr ? 0 : solver->derivative_bytes;
}
nppro_error nppro_derivative(nppro_solver* solver, void* memory, size_t bytes,
                             const nppro_problem* changes, nppro_derivative_result* result) {
  return derivative(solver, memory, bytes, changes, result);
}
nppro_error nppro_gradient(nppro_solver* solver, void* memory, size_t bytes, const double* v,
                           nppro_gradient_result* result) {
  return gradient(solver, memory, bytes, v, result);
}
#endif

#if NPPRO_SINGLE
size_t nppro_size_f32(const nppro_problem_f32* problem, const nppro_options* options) {
  return solver::size<float>(problem, options);
}
nppro_error nppro_setup_f32(void* memory, size_t bytes, const nppro_problem_f32* problem,
                            const nppro_options* options, nppro_solver_f32** solver) {
  return solver::setup<float>(memory, bytes, problem, options, solver);
}
nppro_error nppro_update_f32(nppro_solver_f32* solver, const nppro_problem_f32* changes) {
  return update(solver, changes);
}
nppro_error nppro_update_hessian_f32(nppro_solver_f32* solver, int64_t count, const float* V,
                                     const float* g) {
  return update_hessian(solver, count, V, g);
}
nppro_error nppro_add_rows_f32(nppro_solver_f32* solver, int64_t count, const float* C,
                               const float* d, double forget) {
  return add_rows(solver, count, C, d, forget);
}
nppro_error nppro_remove_rows_f32(nppro_solver_f32* solver, int64_t count, const float* C,
                                  const float* d) {
  return remove_rows(solver, count, C, d);
}
nppro_status nppro_solve_f32(nppro_solver_f32* solver, nppro_result_f32* result) {
  return solver->solve(solver, result);
}
int64_t nppro_log_f32(const nppro_solver_f32* solver, nppro_log_line* lines, int64_t capacity,
                      int64_t* omitted) {
  return solver == nullptr
             ? 0
             : nppro::journal::read(solver->account.counters, lines, capacity, omitted);
}
size_t nppro_derivative_size_f32(const nppro_solver_f32* solver) {
  return solver == nullptr ? 0 : solver->derivative_bytes;
}
nppro_error nppro_derivative_f32(nppro_solver_f32* solver, void* memory, size_t bytes,
                                 const nppro_problem_f32* changes,
                                 nppro_derivative_result_f32* result) {
  return derivative(solver, memory, bytes, changes, result);
}
nppro_error nppro_gradient_f32(nppro_solver_f32* solver, void* memory, size_t bytes, const float* v,
                               nppro_gradient_result_f32* result) {
  return gradient(solver, memory, bytes, v, result);
}
#endif
