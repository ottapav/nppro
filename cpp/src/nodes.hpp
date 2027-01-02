// A solver that moves: a copy of it, also with room for more data, and states that come back. For
// a tree of problems and for Python (cpp/python/solver.cpp); nppro.h does not offer it.
//
// A solver is one block of memory and holds pointers into it. A copy has the same arrays at other
// places, so its pointers are set anew from the layout (Solver::connect).
#pragma once

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>

#include "measure.hpp"
#include "presolve_map.hpp"
#include "solver.hpp"

namespace nppro::solver {

// The working set of a workspace (n + 1 + m), and the state of the active rows (m).
struct Codes {
  const std::int8_t *ws, *dep;
};

// What can be done with a solver whose type is not known, beside what it begins with.
template <class T>
struct Operations {
  using Base = typename Interface<T>::Solver;
  std::size_t (*size)(const Shape&);
  Shape (*shape)(const Base*);
  // The solver at from, or a copy of its bytes, in memory with size(shape) bytes. Arrays that the
  // shape makes larger or smaller are empty: the next update has to give them.
  Base* (*copy)(const void* from, void* memory, const Shape& shape, void* context);
  nppro_error (*set_bounds)(Base*, std::int64_t count, const std::int64_t* index, const T* lb,
                            const T* ub);
  // x in the units of the problem (n), and the codes of the working set (n + 1 + m)
  void (*snapshot)(const Base*, T* x, std::int8_t* ws);
  // A state: iterate, working set, factor, f and bounds.
  std::size_t (*state_bytes)(const Base*);
  void (*save)(const Base*, void* state);
  bool (*restore)(Base*, const void* state);  // false, and no change: A is another one now
  // Lend (n + 1)(n + 2) numbers of memory for the next calls; NULL: take it back. What is refused
  // then leaves the face factor and the solution as they are.
  void (*lend)(Base*, double* memory);
  // For a presolved problem: how far the point is from its bounds, and the codes of the workspace.
  measure::Violation (*violation)(const Base*, const presolve_map::PresolveMap<T>&,
                                  const presolve_map::Bounds<const T>&);
  Codes (*codes)(const Base*);
  bool (*optimal)(const Base*);  // the result is the solution of the present data
};

// Go over from the rows C and d of a small fit, held as they are, to a row factor of them.
template <class H_, class A_>
void Solver<H_, A_>::begin_rows([[maybe_unused]] const Solver& old) {
  if constexpr (FIT) {
    const Index n = shape_.n, mc = shape_.mc;
    const Factor<T>& H = old.H_metric_;
    const setup::Fit& fit = to_.fit;
    for (Index q = 0; q < mc; ++q) {
      for (Index i = 0; i < n; ++i) to_.C[q * n + i] = wide(H.Ct[i][q]);
      fit.d[q] = wide(H.d[q]);
    }
    for (Index i = 0; i < n; ++i) to_.scale[i] = 1.0;  // they are scaled
    rows::RowFactor R = fit.R;
    R.s = 1.0;
    rows::clear(R);
    rows::add(R, fit.C, fit.d, {fit.all, mc}, fit.tree);
    for (Index i = 0; i < n; ++i) to_.scale[i] = wide(scaling_.D[i]);
    rows_changed_ = true;
  }
}

template <class H_, class A_>
struct Nodes {
  using Made = Solver<H_, A_>;
  using T = typename Made::T;
  using Base = typename Made::Base;

  static Shape shape(const Base* solver) { return of(solver).shape_; }

  static Base* copy(const void* from, void* memory, const Shape& shape, void* context) {
    std::memset(memory, 0, Made::size(shape));
    const auto& old = *static_cast<const Made*>(from);  // its pointers can be those of another run
    Arena arena(memory);
    auto* s = new (arena.take<Made>(1)) Made(old);
    Places was{}, is{};
    places(old.shape_, was);
    places(shape, is);
    const char* source = static_cast<const char*>(from);
    char* target = static_cast<char*>(memory);
    for (int g = 0; g < Places::GROUPS; ++g) {
      for (int k = 0; k < Places::MOST; ++k) {
        const Places::Place &a = was.place[g][k], &b = is.place[g][k];
        if (a.bytes == b.bytes && a.bytes > 0) std::memcpy(target + b.at, source + a.at, a.bytes);
      }
    }
    s->shape_ = shape;
    s->to_ = lay_out<H_, A_>(arena, shape);
    const double root = std::sqrt(s->scaling_.c);
    s->to_.fit.R.s = s->to_.soft.R.s = root;
    s->options_.context = s->params_.context = context;
    s->connect();
    const Index n = shape.n, mc = shape.mc;
    if (shape.fit && shape.tri() && (!old.shape_.tri() || mc != old.shape_.mc)) {
      for (Index i = 0; i < n; ++i) s->to_.scale[i] = wide(s->scaling_.D[i]);
      if (shape.soft) {
        std::fill_n(s->to_.soft.cap, mc, INF);
      } else {
        std::iota(s->to_.fit.all, s->to_.fit.all + shape.room(), std::int64_t{0});
      }
      if (shape.rows_change && mc == old.shape_.mc) s->begin_rows(old);
    }
    if (shape.penalized && !old.shape_.penalized) {
      std::fill_n(s->to_.weights, s->w_.n1 + shape.m, static_cast<T>(INF));
    }
    return s;
  }

  static nppro_error set_bounds(Base* solver, std::int64_t count, const std::int64_t* index,
                                const T* lb, const T* ub) {
    Made& s = of(solver);
    const Workspace<A_>& w = s.w_;
    const auto size = static_cast<Index>(count);
    const auto scaled = [&](const T* given, const T* held, Index k) {
      const auto i = static_cast<Index>(index[k]);
      return given == nullptr ? held[i] : given[k] / s.scaling_.D[i];
    };
    for (Index k = 0; k < size; ++k) {
      if (index[k] < 0 || index[k] >= s.shape_.n) return NPPRO_BAD_ARGUMENT;
      const bool soft = s.shape_.penalized && std::isfinite(s.to_.weights[index[k]]);
      if (soft && scaled(lb, w.lb, k) > scaled(ub, w.ub, k)) {
        s.account.inverted = "wx";
        return NPPRO_BAD_ARGUMENT;
      }
    }
    s.optimal_ = false;
    for (Index k = 0; k < size; ++k) {
      const T lower = scaled(lb, w.lb, k), upper = scaled(ub, w.ub, k);
      w.lb[index[k]] = lower;
      w.ub[index[k]] = upper;
    }
    return NPPRO_OK;
  }

  static void snapshot(const Base* solver, T* x, std::int8_t* ws) {
    const Made& s = of(solver);
    for (Index i = 0; i < s.shape_.n; ++i) x[i] = s.w_.x[i] * s.scaling_.D[i];
    std::copy_n(s.w_.ws, s.w_.n1 + s.shape_.m, ws);
  }

  // The state is what the buffers of the workspace hold: they come first and follow each other.
  static std::size_t state_bytes(const Base* solver) {
    const Buffers<T>& b = of(solver).w_.buffers;
    const char* end = reinterpret_cast<const char*>(b.cnt + workspace::N_COUNTERS);
    return sizeof(Made::changes_of_h_) * 2 +
           static_cast<std::size_t>(end - reinterpret_cast<const char*>(b.f.data));
  }

  static void save(const Base* solver, void* state) {
    const Made& s = of(solver);
    auto* changes = static_cast<std::int64_t*>(state);
    changes[0] = s.changes_of_h_;
    changes[1] = s.changes_of_a_;
    std::memcpy(changes + 2, s.w_.buffers.f.data, state_bytes(solver) - 2 * sizeof(*changes));
  }

  static bool restore(Base* solver, const void* state) {
    Made& s = of(solver);
    const auto* changes = static_cast<const std::int64_t*>(state);
    if (changes[1] != s.changes_of_a_) return false;
    std::memcpy(s.w_.buffers.f.data, changes + 2, state_bytes(solver) - 2 * sizeof(*changes));
    s.optimal_ = false;
    if (changes[0] != s.changes_of_h_) face::invalidate(s.w_);  // the factor of another H
    return true;
  }

  // NOLINTNEXTLINE(readability-non-const-parameter)
  static void lend(Base* solver, double* memory) { of(solver).spare_ = memory; }

  static measure::Violation violation(const Base* solver, const presolve_map::PresolveMap<T>& map,
                                      const presolve_map::Bounds<const T>& bounds) {
    const Made& s = of(solver);
    return presolve_map::postsolve_primal(map, s.w_, s.scaling_, bounds);
  }

  static Codes codes(const Base* solver) { return {of(solver).w_.ws, of(solver).w_.dep}; }
  static bool optimal(const Base* solver) { return of(solver).optimal_; }

  static constexpr Operations<T> OPERATIONS{&Made::size, &shape,       &copy,  &set_bounds,
                                            &snapshot,   &state_bytes, &save,  &restore,
                                            &lend,       &violation,   &codes, &optimal};

 private:
  static Made& of(Base* solver) { return *static_cast<Made*>(solver); }
  static const Made& of(const Base* solver) { return *static_cast<const Made*>(solver); }

  static void places(const Shape& shape, Places& out) {
    Arena arena(nullptr, &out);
    arena.take<Made>(1);
    lay_out<H_, A_>(arena, shape);
  }
};

// The operations of the solver for a problem of this kind: only which matrices it has counts.
template <class T>
const Operations<T>* operations(const Problem<T>& p) {
  const Operations<T>* none = nullptr;
  return with_solver<T>(p, none, [](auto type) {
    using Made = typename decltype(type)::type;
    return &Nodes<typename Made::Metric, typename Made::Rows>::OPERATIONS;
  });
}

}  // namespace nppro::solver
