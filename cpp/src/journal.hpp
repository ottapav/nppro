// The journal of a solve, one line for each stage and each rescue: the port of
// nppro/core/journal.py, which explains it.
#pragma once

#include <cstdint>
#include <cstring>

#include "arrays.hpp"
#include "nppro.h"
#include "workspace.hpp"

namespace nppro::journal {

// The head, from cnt[workspace::JOURNAL].
constexpr Index LINES = 0;
constexpr Index OMITTED = 1;
constexpr Index SOLVES = 2;
constexpr Index FACTORIZATIONS = 3;

// A line.
constexpr Index STAGE = 0;
constexpr Index OUTCOME = 1;
constexpr Index COUNT = 2;
constexpr Index NEWTON = 3;
constexpr Index FACTORS = 4;
constexpr Index VALUE = 5;  // three doubles, as their bits

// Stages.
constexpr Index START = 0;
constexpr Index PREDICT = 1;
constexpr Index PHASE1 = 2;
constexpr Index RUN = 3;
constexpr Index CHECK = 4;
constexpr Index RESTART = 5;
constexpr Index REFINE = 6;
constexpr Index UNDO = 7;
constexpr Index RESTORE = 8;
constexpr Index REBUILD = 9;
constexpr Index DROP_PREDICTION = 10;
constexpr Index PULL_BACK = 11;
constexpr Index KEEP_BETTER = 12;
constexpr Index RAY_CHECK = 13;
constexpr Index REWEIGHT = 14;

// Empty the journal, at the start of a solve.
inline void reset(std::int64_t* cnt) {
  std::memset(cnt + workspace::JOURNAL, 0, workspace::JOURNAL_HEAD * sizeof(std::int64_t));
}

// Where line i starts.
inline Index line(Index i) {
  return workspace::JOURNAL + workspace::JOURNAL_HEAD + i * workspace::JOURNAL_WIDTH;
}

// Where the next line starts; when the journal is full, that of the last one.
inline Index append(std::int64_t* cnt) {
  std::int64_t* head = cnt + workspace::JOURNAL;
  Index n = static_cast<Index>(head[LINES]);
  if (n == workspace::JOURNAL_LINES) {
    head[OMITTED] += 1;
    n -= 1;
    // the line that goes gives its work back, for the new one to take
    head[SOLVES] -= cnt[line(n) + NEWTON];
    head[FACTORIZATIONS] -= cnt[line(n) + FACTORS];
  } else {
    head[LINES] = n + 1;
  }
  return line(n);
}

inline void write(std::int64_t* at, Index stage, Index outcome, std::int64_t count, double a,
                  double b, double c) {
  at[STAGE] = stage;
  at[OUTCOME] = outcome;
  at[COUNT] = count;
  const double values[3] = {a, b, c};
  std::memcpy(at + VALUE, values, sizeof values);
}

// Record a stage that has ended, with the work done since the line before.
template <class A_>
void stage(const Workspace<A_>& w, Index code, Index outcome, std::int64_t count, double a,
           double b = 0.0, double c = 0.0) {
  std::int64_t* cnt = w.cnt;
  std::int64_t* at = cnt + append(cnt);
  write(at, code, outcome, count, a, b, c);
  std::int64_t* head = cnt + workspace::JOURNAL;
  const std::int64_t solves = cnt[workspace::EV_SOLVES] - head[SOLVES];
  const std::int64_t factors = cnt[workspace::EV_FACTORIZATIONS] - head[FACTORIZATIONS];
  at[NEWTON] = solves;
  at[FACTORS] = factors;
  head[SOLVES] += solves;
  head[FACTORIZATIONS] += factors;
}

// Record a rescue; the same one again only counts.
template <class A_>
void rescue(const Workspace<A_>& w, Index code, Index outcome = 0, double a = 0.0) {
  std::int64_t* cnt = w.cnt;
  const auto n = static_cast<Index>(cnt[workspace::JOURNAL + LINES]);
  if (n > 0) {
    std::int64_t* last = cnt + line(n - 1);
    if (last[STAGE] == code && last[OUTCOME] == outcome) {
      write(last, code, outcome, last[COUNT] + 1, a, 0.0, 0.0);
      return;
    }
  }
  std::int64_t* at = cnt + append(cnt);
  write(at, code, outcome, 1, a, 0.0, 0.0);
  at[NEWTON] = 0;
  at[FACTORS] = 0;
}

// nppro_log(): the journal in the counters cnt as the lines of nppro.h.
inline std::int64_t read(const std::int64_t* cnt, nppro_log_line* lines, std::int64_t capacity,
                         std::int64_t* omitted) {
  static_assert(workspace::JOURNAL_LINES == NPPRO_LOG_LINES);
  static_assert(REWEIGHT == NPPRO_STAGE_REWEIGHT);
  const std::int64_t n = cnt[workspace::JOURNAL + LINES];
  if (omitted != nullptr) *omitted = cnt[workspace::JOURNAL + OMITTED];
  for (std::int64_t i = 0; i < n && i < capacity; ++i) {
    const std::int64_t* at = cnt + line(static_cast<Index>(i));
    nppro_log_line& out = lines[i];
    out.stage = static_cast<nppro_stage>(at[STAGE]);
    out.outcome = static_cast<std::int32_t>(at[OUTCOME]);
    out.count = at[COUNT];
    out.newton_solves = at[NEWTON];
    out.factorizations = at[FACTORS];
    std::memcpy(out.values, at + VALUE, sizeof out.values);
  }
  return n;
}

}  // namespace nppro::journal
