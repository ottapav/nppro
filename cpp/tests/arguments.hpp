// Takes the arguments of a core call and calls a ported function with them.
#pragma once

#include <cstring>
#include <tuple>
#include <type_traits>

#include "core_calls.hpp"
#include "data.hpp"
#include "ldl.hpp"
#include "metric.hpp"
#include "pairs.hpp"
#include "penalty.hpp"
#include "presolve_map.hpp"
#include "refinement.hpp"
#include "rows.hpp"
#include "soft.hpp"
#include "workspace.hpp"

namespace core_calls {

using nppro::Csr;
using nppro::Factor;
using nppro::Index;
using nppro::Matrix;
using nppro::Vector;
namespace data = nppro::data;
namespace ldl = nppro::ldl;
namespace pairs = nppro::pairs;
namespace rows = nppro::rows;
using Int32s = const std::int32_t*;
using rows::Rows;

// Takes the arguments one after the other.
class Reader {
 public:
  explicit Reader(const CoreArgs& args) : a_(args) {}

  template <class I, class = std::enable_if_t<std::is_integral_v<I>>>
  void get(I& v) {
    v = static_cast<I>(a_.integer[integer_++]);
  }
  void get(bool& v) { v = a_.integer[integer_++] != 0; }
  void get(double& v) { v = a_.number[number_++]; }
  void get(float& v) { v = static_cast<float>(a_.number[number_++]); }
  template <class E>
  void get(E*& v) {
    v = static_cast<E*>(a_.array[array_++]);
  }
  template <class E>
  void get(Vector<E>& v) {
    v.size = a_.rows[array_];
    get(v.data);
  }
  template <class E>
  void get(Matrix<E>& v) {
    v.rows = a_.rows[array_];
    v.cols = v.ld = a_.cols[array_];
    get(v.data);
  }
  template <class T>
  void get(Csr<T>& v) {
    all(v.indptr, v.indices, v.values, v.cptr, v.crow, v.cpos, v.row, v.rows, v.cols);
  }
  template <class T>
  void get(Factor<T>& v) {
    all(v.Ct, v.g, v.d, v.e, v.b, v.cn, v.bn, v.rest, v.r, v.u, v.z, v.s, v.block, v.weights,
        v.tri);
  }
  void get(rows::RowFactor& v) { all(v.W, v.scale, v.s, v.block, v.weights, v.q, v.sig); }
  void get(rows::Tree& v) { all(v.stack, v.level); }
  void get(ldl::Plan& v) {
    v.N = a_.rows[array_];
    all(v.node, v.parent, v.begin, v.filled, v.first, v.split, v.flag, v.stack, v.on);
    v.entries = a_.rows[array_];
    all(v.Li, v.Ki, v.at);
  }
  template <class A>
  void get(nppro::Workspace<A>& v) {
    Index n = 0;
    Index m = 0;
    A sparse{};
    nppro::Buffers<typename A::Entry> buffers{};
    all(n, m);
    if constexpr (std::is_same_v<A, Csr<typename A::Entry>>) get(sparse);
    all(buffers.f, buffers.i, buffers.b, buffers.cnt, buffers.plan);
    v = nppro::workspace::carve(n, m, buffers, &sparse);
  }

  void get(nppro::Params& v) {
    all(v.tau_dep, v.tol_primal, v.tol_dual, v.tol_rel, v.gamma_x, v.gamma_y, v.refactor_every,
        v.deadline, v.interruptible, v.predict, v.prox_floor, v.max_solves);
  }
  void get(nppro::prox::Weights& v) { all(v.first, v.retry, v.last); }
  void get(nppro::prox::Policy& v) {
    all(v.relative, v.margin, v.given, v.limit, v.proximal_limit);
  }

  template <class T>
  void get(nppro::Scaling<T>& v) {
    all(v.D, v.E, v.c);
  }
  template <class T>
  void get(nppro::measure::Output<T>& v) {
    all(v.x, v.lam_x, v.lam_A, v.cert, v.ws);
  }
  template <class T>
  void get(nppro::penalty::Penalties<T>& v) {
    all(v.weights, v.soft, v.side, v.lo, v.hi, v.f, v.force);
  }
  void get(nppro::soft::SoftRows& v) {
    all(v.C, v.lo, v.hi, v.cap, v.R, v.active, v.target, v.fresh, v.on, v.aim, v.pick, v.f,
        v.tilted, v.x, v.y, v.x_new, v.y_new, v.p, v.v, v.r, v.grad, v.breaks, v.tree);
  }
  void get(nppro::refinement::Tolerances& v) { all(v.primal, v.dual, v.rel); }
  template <class T>
  void get(nppro::presolve_map::PresolveMap<T>& v) {
    all(v.kind, v.target, v.scale);
  }
  void get(nppro::presolve_map::MapState& v) { all(v.lo_x, v.hi_x, v.lo_r, v.hi_r); }
  template <class E>
  void get(nppro::presolve_map::Bounds<E>& v) {
    all(v.lb, v.ub, v.lbA, v.ubA);
  }

  template <class... A>
  void all(A&... v) {
    (get(v), ...);
  }

 private:
  const CoreArgs& a_;
  int array_ = 0, integer_ = 0, number_ = 0;
};

template <class N>
void put(CoreArgs& a, N v) {
  a.result[0] = static_cast<double>(v);
}
template <class T>
void put(CoreArgs& a, pairs::Pair<T> v) {
  a.result[0] = nppro::wide(v.hi);
  a.result[1] = nppro::wide(v.lo);
}
template <class S>
void put(CoreArgs& a, data::SumSize<S> v) {
  a.result[0] = v.s;
  a.result[1] = static_cast<double>(v.size);
}
inline void put(CoreArgs& a, const nppro::presolve_map::Mapped& v) {
  a.result[0] = static_cast<double>(v.outcome);
  a.result[1] = static_cast<double>(v.index);
}
inline void put(CoreArgs& a, const nppro::measure::Violation& v) {
  a.result[0] = v.absolute;
  a.result[1] = v.relative;
}
inline void put(CoreArgs& a, const nppro::refinement::Report& v) {
  const auto& [code, q, has_cert, n] = v;
  double* at = a.result;
  for (const double x :
       {q.primal, q.violation, q.dual, q.gap, q.dual_scale, q.gap_scale, q.objective}) {
    *++at = x;
  }
  a.result[0] = static_cast<double>(code);
  *++at = has_cert ? 1.0 : 0.0;
  for (const Index x : {n.iterations, n.passes, n.phase1, n.discarded, n.restarts}) {
    *++at = static_cast<double>(x);
  }
}
inline void put(CoreArgs& a, const nppro::penalty::Solution& v) {
  put(a, v.report);
  a.result[14] = v.shift;  // after the 14 numbers of the report
}
inline void put(CoreArgs& a, const nppro::soft::Solution& v) {
  put(a, v.report);
  a.result[14] = v.weights.first;
  a.result[15] = v.weights.retry;
  a.result[16] = v.weights.last;
}

// Call f with arguments of the types A.
template <class... A, class F>
bool run(CoreArgs& a, F f) {
  std::tuple<A...> v;
  std::apply([&](auto&... x) { Reader(a).all(x...); }, v);
  if constexpr (std::is_void_v<decltype(std::apply(f, v))>) {
    std::apply(f, v);
  } else {
    put(a, std::apply(f, v));
  }
  return true;
}

#define CALL(function) [](auto&&... x) { return function(x...); }

// workspace, wset, face and ldl: face_calls.cpp
template <class T>
bool call_face(const char* module, const char* function, CoreArgs& a);

// rules, start, engine, prox, driver, refinement, penalty and soft: engine_calls.cpp
template <class T>
bool call_engine(const char* name, CoreArgs& a);

// scaling, presolve_map and sensitivity: setup_calls.cpp
template <class T>
bool call_setup(const char* name, CoreArgs& a);

}  // namespace core_calls
