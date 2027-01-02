// The static workspace, every buffer the solver touches: the port of nppro/core/workspace.py.
//
// The arrays are views of a few buffers that the caller owns, in the layout of the reference:
// carve() finds them. The reference passes A next to the workspace; here it is always w.A.
#pragma once

#include <algorithm>
#include <type_traits>

#include "arrays.hpp"
#include "data.hpp"
#include "settings.hpp"

namespace nppro {
namespace workspace {

// Codes of the working set.
constexpr std::int8_t FREE = 0;
constexpr std::int8_t LOWER = -1;
constexpr std::int8_t UPPER = 1;
constexpr std::int8_t FIXED = 2;
constexpr std::int8_t DEPENDENT = 3;  // public code only

// Workspace::dep, what was measured about an active row on the current face.
constexpr std::int8_t DEP_NONE = 0;
constexpr std::int8_t DEP_FLOOR = 1;
constexpr std::int8_t DEP_BLOCKED = 2;
constexpr std::int8_t DEP_MEASURED = 3;

// Indices into the counters cnt.
constexpr Index NF = 0;  // free variables
constexpr Index K = 1;   // independent active rows
constexpr Index ITER = 2;
constexpr Index UPDATES = 3;
constexpr Index REFACTS = 4;
constexpr Index STALL = 5;
constexpr Index PHASE1_ITER = 6;
constexpr Index OUTER_ITER = 7;
constexpr Index CYC_POWER = 8;
constexpr Index CYC_LEN = 9;
constexpr Index CYC_HITS = 10;
constexpr Index CYC_KEY = 11;
constexpr Index CYCLED = 12;
constexpr Index INTERRUPT = 13;
constexpr Index RESTART_ITER = 14;
constexpr Index ATTEMPTS = 15;
constexpr Index TOTAL_UPDATES = 16;
constexpr Index TOTAL_REFACTS = 17;
constexpr Index EV_RELEASES = 18;
constexpr Index EV_ZERO_STEPS = 19;
constexpr Index EV_DEGENERATE = 20;
constexpr Index EV_VIRTUAL_STEPS = 21;
constexpr Index EV_PREDICTION = 22;
constexpr Index EV_SOLVES = 23;
constexpr Index EV_FACTORIZATIONS = 24;
constexpr Index N_EVENTS = 7;
constexpr Index STOPPED_INFEASIBLE = 25;
// The journal of the solve (journal.hpp): a head, then lines of fixed width.
constexpr Index JOURNAL = 26;
constexpr Index JOURNAL_HEAD = 4;
constexpr Index JOURNAL_LINES = 24;
constexpr Index JOURNAL_WIDTH = 8;
constexpr Index N_COUNTERS = JOURNAL + JOURNAL_HEAD + JOURNAL_LINES * JOURNAL_WIDTH;

constexpr std::int64_t NO_LIMIT = 4611686018427387904;  // 2^62: never reached

constexpr Index ROW_BLOCK = 32;  // rows inserted together into the factor

// n' = n + 1, with the slack of Phase I, and p, the most rows in the factor.
struct Sizes {
  Index n1, p;
};

constexpr Sizes sizes(Index n, Index m) { return {n + 1, std::min(m, n + 1)}; }

// Capacity in rows of the projected path, and its numbers at the tails of the buffers.
constexpr Index path_rows(Index n, Index m) { return std::min(ROW_BLOCK, sizes(n, m).p); }

constexpr Index path_floats(Index n, Index m) {
  const Index c = path_rows(n, m);
  return m * c + 2 * m + 2 * (n + 1) + 4 * c;
}

constexpr Index path_ints(Index n, Index m) { return 3 * (n + 1) + m + path_rows(n, m); }

// Entries of the three buffers.
struct Counts {
  Index floats, ints, bytes;
};

constexpr Counts counts(Index n, Index m, bool dense_a) {
  const auto [n1, p] = sizes(n, m);
  const Index floats = (dense_a ? m * n1 : 0) + n1 * (n1 + p) + p * p + 7 * (n1 + m) + 12 * n1 +
                       4 * m + 4 * p + n + (2 * n1 + 2 * p + ROW_BLOCK) * ROW_BLOCK +
                       path_floats(n, m);
  const Index ints = 2 * n1 + 2 * p + m + 2 * ROW_BLOCK + path_ints(n, m);
  return {floats, ints, 3 * n1 + 4 * m};
}

}  // namespace workspace

// The scalar settings of a solve. The reference explains them.
struct Params {
  double tol_primal;
  double tol_dual, tol_rel;
  double deadline;  // the value of clock at which the solve stops
  bool interruptible;
  bool predict;
  double prox_floor;
  std::int64_t max_solves;
  double (*clock)(
      void* context);  // seconds; asked now and then with a deadline or if interruptible
  void* context;       // of the caller
};

// The memory of a workspace: counts() entries, N_COUNTERS counters, and the plan of ldl.hpp.
template <class T>
struct Buffers {
  Vector<T> f;
  Vector<std::int32_t> i;
  Vector<std::int8_t> b;
  std::int64_t* cnt;
  Vector<std::int32_t> plan;
};

// A is a Matrix or a Csr. The reference documents the arrays.
template <class A_>
struct Workspace {
  using T = typename A_::Entry;
  Index n1, m, p;
  T *f, *lb, *ub, *lbA, *ubA;
  A_ A;
  T *val, *lo, *hi, *dv, *mu, *vslack, *vside;
  T *x, *g, *d, *hd, *w, *tmp, *xk, *fk, *y, *dy, *r, *cap;
  Matrix<T> W, RS;
  T *lam, *t, *u, *v;
  Matrix<T> zb, tb, sb, rb, cb;
  std::int32_t *perm, *pos, *rows, *rpos, *order, *block;
  std::int8_t *dep, *ws, *wk;
  T *snap_x, *safe, *best;
  std::int8_t* snap_ws;
  std::int64_t* cnt;
  T *lam_x, *lam_A, *cert;
  Buffers<T> buffers;
};

namespace workspace {

// Takes one array after the other from a buffer.
template <class E>
class Cursor {
 public:
  explicit Cursor(E* at) : at_(at) {}
  E* take(Index size) {
    E* out = at_;
    at_ += size;
    return out;
  }
  Matrix<E> take(Index rows, Index cols) { return {take(rows * cols), rows, cols, cols}; }

 private:
  E* at_;
};

// Find the arrays in the buffers. A dense A lies in them; a sparse one is given.
template <class A_>
Workspace<A_> carve(Index n, Index m, const Buffers<typename A_::Entry>& buffers,
                    [[maybe_unused]] const A_* sparse = nullptr) {
  using T = typename A_::Entry;
  const auto [n1, p] = sizes(n, m);
  const Index all = n1 + m;
  Workspace<A_> w{};
  w.n1 = n1;
  w.m = m;
  w.p = p;
  w.buffers = buffers;
  w.cnt = buffers.cnt;

  Cursor<T> f(buffers.f.data);
  // val, lo, hi, dv hold the variables, then the rows: x, lb, ub and y, lbA, ubA, dy are the parts
  w.x = w.val = f.take(all);
  w.y = w.x + n1;
  w.lb = w.lo = f.take(all);
  w.lbA = w.lb + n1;
  w.ub = w.hi = f.take(all);
  w.ubA = w.ub + n1;
  w.dv = f.take(all);
  w.dy = w.dv + n1;
  w.f = f.take(n1);
  if constexpr (std::is_same_v<A_, Matrix<T>>) {
    w.A = f.take(m, n1);
  } else {
    w.A = *sparse;
  }
  w.mu = f.take(all);
  w.vslack = f.take(all);
  w.vside = f.take(all);
  w.g = f.take(n1);
  w.d = f.take(n1);
  w.hd = f.take(n1);
  w.w = f.take(n1);
  w.tmp = f.take(n1);
  w.xk = f.take(n1);
  w.fk = f.take(n1);
  w.r = f.take(m);
  w.cap = f.take(m);
  w.W = f.take(n1, n1 + p);
  w.RS = f.take(p, p);
  w.lam = f.take(p);
  w.t = f.take(p);
  w.u = f.take(p);
  w.v = f.take(p);
  w.zb = f.take(n1, ROW_BLOCK);
  w.tb = f.take(p, ROW_BLOCK);
  w.sb = f.take(ROW_BLOCK, ROW_BLOCK);
  w.rb = f.take(n1, ROW_BLOCK);
  w.cb = f.take(p, ROW_BLOCK);
  w.snap_x = f.take(n1);
  w.safe = f.take(n1);
  w.best = f.take(n1);
  w.lam_x = f.take(n);
  w.lam_A = f.take(m);
  w.cert = f.take(all);

  Cursor<std::int32_t> i(buffers.i.data);
  w.perm = i.take(n1);
  w.pos = i.take(n1);
  w.rows = i.take(p);
  w.rpos = i.take(m);
  w.order = i.take(p);
  w.block = i.take(2 * ROW_BLOCK);

  Cursor<std::int8_t> b(buffers.b.data);
  w.dep = b.take(m);
  w.ws = b.take(all);
  w.wk = b.take(all);
  w.snap_ws = b.take(all);
  return w;
}

}  // namespace workspace
}  // namespace nppro
