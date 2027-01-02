// Exact detection of a cycling run, Brent's algorithm on the state of the engine: the port of
// nppro/core/cycle.py.
#pragma once

#include <algorithm>

#include "arrays.hpp"
#include "settings.hpp"
#include "workspace.hpp"

namespace nppro::cycle {

using workspace::CYC_HITS;
using workspace::CYC_KEY;
using workspace::CYC_LEN;
using workspace::CYC_POWER;
using workspace::CYCLED;

// The discrete state of the engine in one integer: stall count, virtual mode.
constexpr std::int64_t state_key(std::int64_t stall, bool is_virtual) {
  const std::int64_t cap = 2 * settings::CYCLE_START;  // stall counts above this are one state
  return std::min(stall, cap) * 2 + (is_virtual ? 1 : 0);
}

// Hash of the state of the active rows: in the factor, or their dep (31 bits).
template <class A_>
std::int64_t membership(const Workspace<A_>& w) {
  std::int64_t h = 0;
  for (Index j = 0; j < w.m; ++j) {
    h *= 31;
    if (w.ws[w.n1 + j] != workspace::FREE) h += (w.rpos[j] >= 0 ? 7 : w.dep[j]) + 1;
    h %= 2147483647;
  }
  return h;
}

// Forget the snapshot.
template <class A_>
void reset(const Workspace<A_>& w) {
  for (const Index c : {CYC_POWER, CYC_LEN, CYC_HITS, CYC_KEY, CYCLED}) w.cnt[c] = 0;
}

// Whether the current state equals the snapshot exactly.
template <class A_>
bool equal(const Workspace<A_>& w, std::int64_t key) {
  return w.cnt[CYC_KEY] == key && std::equal(w.ws, w.ws + w.n1 + w.m, w.snap_ws) &&
         std::equal(w.x, w.x + w.n1, w.snap_x);
}

// Record the state at the start of an iteration; true if the run cycles.
template <class A_>
bool observe(const Workspace<A_>& w, std::int64_t key) {
  if (w.cnt[CYC_POWER] > 0 && equal(w, key)) {
    w.cnt[CYC_HITS] += 1;
    if (w.cnt[CYC_HITS] >= settings::CYCLE_CONFIRM) {
      w.cnt[CYCLED] = 1;
      return true;
    }
  }
  w.cnt[CYC_LEN] += 1;
  if (w.cnt[CYC_LEN] >= w.cnt[CYC_POWER]) {
    std::copy(w.x, w.x + w.n1, w.snap_x);
    std::copy(w.ws, w.ws + w.n1 + w.m, w.snap_ws);
    w.cnt[CYC_KEY] = key;
    w.cnt[CYC_POWER] = w.cnt[CYC_POWER] == 0 ? 1 : 2 * w.cnt[CYC_POWER];
    w.cnt[CYC_LEN] = 0;
    w.cnt[CYC_HITS] = 0;
  }
  return false;
}

}  // namespace nppro::cycle
