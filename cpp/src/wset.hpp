// Changes of the working set, in one place: the port of nppro/core/wset.py.
#pragma once

#include <cmath>

#include "arrays.hpp"
#include "settings.hpp"
#include "workspace.hpp"

namespace nppro::wset {

using workspace::DEP_BLOCKED;
using workspace::DEP_FLOOR;
using workspace::DEP_MEASURED;
using workspace::DEP_NONE;
using workspace::DEP_UNRESOLVED;
using workspace::DEPENDENT;
using workspace::FIXED;
using workspace::FREE;
using workspace::LOWER;
using workspace::UPPER;

// Constraint k becomes active at the bound code, or free. An equality is always FIXED.
template <class A_>
void set_code(const Workspace<A_>& w, Index k, std::int8_t code) {
  w.ws[k] = code != FREE && w.lo[k] == w.hi[k] ? FIXED : code;
  if (k >= w.n1) w.dep[k - w.n1] = w.ws[k] == FIXED ? DEP_BLOCKED : DEP_NONE;
}

// Name the bound of an active constraint anew; what was measured about it is kept.
template <class A_>
void relabel(const Workspace<A_>& w, Index k, std::int8_t code) {
  w.ws[k] = code;
}

// The code of a row in Result.working_set.
constexpr std::int8_t public_code(std::int8_t code, std::int8_t dep) {
  const bool dependent = dep == DEP_FLOOR || dep == DEP_MEASURED || dep == DEP_UNRESOLVED;
  return code != FREE && dependent ? DEPENDENT : code;
}

// Distance within which a value counts as at the bound.
template <class T>
double margin(double tol, T bound) {
  const double size = wide(std::abs(bound));
  return tol * (size > 1.0 ? size : 1.0);
}

// The bound that a constraint moving at rate s has reached, or FREE. A difference is rounded in the
// wider type of the value and the bound.
template <class V, class T, class S>
std::int8_t toward(V value, T lo, T hi, S s, double tol) {
  using D = Wider<V, T>;
  if (s < S(0)) {
    if (wide(lo) > -settings::INF && wide(D(value) - D(lo)) <= margin(tol, lo)) return LOWER;
  } else if (s > S(0) && wide(hi) < settings::INF && wide(D(hi) - D(value)) <= margin(tol, hi)) {
    return UPPER;
  }
  return FREE;
}

// The bound that the value is at, the lower one first, or FREE.
template <class V, class T>
std::int8_t at_bound(V value, T lo, T hi, double tol) {
  using D = Wider<V, T>;
  if (wide(lo) > -settings::INF && wide(D(value) - D(lo)) <= margin(tol, lo)) return LOWER;
  if (wide(hi) < settings::INF && wide(D(hi) - D(value)) <= margin(tol, hi)) return UPPER;
  return FREE;
}

}  // namespace nppro::wset
