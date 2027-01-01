// Prediction of the working set by the proximal method of multipliers, before the first face: the
// port of nppro/core/predict.py, which explains the method and its weights.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "certificate.hpp"
#include "data.hpp"
#include "engine.hpp"
#include "face.hpp"
#include "kernels.hpp"
#include "ldl.hpp"
#include "line.hpp"
#include "metric.hpp"
#include "path.hpp"
#include "rules.hpp"
#include "settings.hpp"
#include "workspace.hpp"
#include "wset.hpp"

namespace nppro::predict {

using settings::INF;
using workspace::ROW_BLOCK;

constexpr Index NO_FACTOR = -1;  // in place of a number of variables

// ---------------------------------------------------------------------------- the Newton matrix

// P += sign Z'Z for b rows of Z, eight at a time: the rows first <= r < last of the lower triangle.
template <class T>
void add_block(Matrix<T> P, Matrix<const T> Z, Index b, Index first, Index last, T sign) {
  Index q = 0;
  for (; q + 7 < b; q += 8) {
    const T *z0 = Z[q], *z1 = Z[q + 1], *z2 = Z[q + 2], *z3 = Z[q + 3];
    const T *z4 = Z[q + 4], *z5 = Z[q + 5], *z6 = Z[q + 6], *z7 = Z[q + 7];
    for (Index r = first; r < last; ++r) {
      const T a0 = sign * z0[r], a1 = sign * z1[r], a2 = sign * z2[r], a3 = sign * z3[r];
      const T a4 = sign * z4[r], a5 = sign * z5[r], a6 = sign * z6[r], a7 = sign * z7[r];
      T* NPPRO_RESTRICT row = P[r];
      for (Index c = 0; c <= r; ++c) {
        row[c] += a0 * z0[c] + a1 * z1[c] + a2 * z2[c] + a3 * z3[c] + a4 * z4[c] + a5 * z5[c] +
                  a6 * z6[c] + a7 * z7[c];
      }
    }
  }
  for (; q < b; ++q) {
    const T* z = Z[q];
    for (Index r = first; r < last; ++r) {
      const T a = sign * z[r];
      if (a == T(0)) continue;
      T* NPPRO_RESTRICT row = P[r];
      for (Index c = 0; c <= r; ++c) row[c] += a * z[c];
    }
  }
}

// What a build does with a row of the products (w.rpos): it is absent, leaves, stays or joins.
constexpr std::int32_t LEAVES = -2, ABSENT = -1, STAYS = 0, JOINS = 1;

// Add the rows with a mark from lo to hi, or subtract them (sign), in first <= r < last.
template <class A_>
void add_rows(const Workspace<A_>& w, Matrix<typename A_::Entry> P, double penalty,
              const typename A_::Entry* sig, std::int32_t lo, std::int32_t hi, Index first,
              Index last, typename A_::Entry sign) {
  using T = typename A_::Entry;
  if (first == last) return;
  const Matrix<T> Z{w.zb.data, ROW_BLOCK, w.n1, w.n1};
  T* weights = w.sb[0];
  Index b = 0;
  for (Index j = 0; j < w.m; ++j) {
    if (w.rpos[j] < lo || w.rpos[j] > hi) continue;
    T* z = Z[b];
    data::row_gather(w.A, j, w.perm, last, z);
    weights[b] = static_cast<T>(wide(sig[j]) / penalty);
    const T scale = std::sqrt(weights[b]);
    for (Index r = 0; r < last; ++r) z[r] *= scale;
    if (++b == ROW_BLOCK) {
      add_block(P, read_only(Z), b, first, last, sign);
      b = 0;
    }
  }
  add_block(P, read_only(Z), b, first, last, sign);
}

// The products P = sum sig_j / penalty a_j a_j' over the rows with active != 0, for the variables
// perm[:nF] (lower triangle). Between two builds the penalty changes for all rows alike, and few
// rows and variables change. So P is kept, below the diagonal of W, where the factor has nothing:
// the variables that stay come first in perm, the rows that changed enter or leave their part,
// and the variables that join are new rows of P. If as many rows changed as there are, no variable
// stays. That is never more work than to form P anew. w.rpos marks the rows in P (face::invalidate
// forgets them), v.kept lists the variables.
template <class A_>
Matrix<const typename A_::Entry> products(const Workspace<A_>& w, double penalty,
                                          const typename A_::Entry* sig,
                                          const typename A_::Entry* active, Index nF) {
  using T = typename A_::Entry;
  const auto scratch = path::views(w);
  std::int32_t *kept = scratch.kept, *from = scratch.log, *perm = w.perm, *pos = w.pos;
  const Matrix<T> P{w.W[1], nF, nF, w.W.ld};
  Index count = 0;
  Index changes = 0;
  for (Index j = 0; j < w.m; ++j) {
    const bool in = w.rpos[j] != ABSENT;
    if (active[j] != T(0)) ++count;
    if ((active[j] != T(0)) != in) ++changes;
    w.rpos[j] = active[j] != T(0) ? (in ? STAYS : JOINS) : in ? LEAVES : ABSENT;
  }
  const Index before = changes < count ? kept[w.n1 - 1] : 0;  // the variables of P
  Index stay = 0;
  for (Index a = 0; a < before; ++a) {
    const std::int32_t i = kept[a];
    if (pos[i] < 0) continue;
    pos[i] = -1;
    from[stay] = static_cast<std::int32_t>(a);
    for (Index c = 0; c <= stay; ++c) P[stay][c] = P[a][from[c]];
    kept[stay++] = i;
  }
  Index next = stay;
  for (Index r = 0; r < nF; ++r) {
    if (pos[perm[r]] >= 0) kept[next++] = perm[r];
  }
  for (Index r = 0; r < nF; ++r) {
    perm[r] = kept[r];
    pos[perm[r]] = static_cast<std::int32_t>(r);
  }
  kept[w.n1 - 1] = static_cast<std::int32_t>(nF);
  add_rows(w, P, penalty, sig, JOINS, JOINS, 0, stay, T(1));
  add_rows(w, P, penalty, sig, LEAVES, LEAVES, 0, stay, T(-1));
  for (Index r = stay; r < nF; ++r) std::fill(P[r], P[r] + r + 1, T(0));
  add_rows(w, P, penalty, sig, STAYS, JOINS, stay, nF, T(1));
  for (Index j = 0; j < w.m; ++j) w.rpos[j] = active[j] != T(0) ? STAYS : ABSENT;
  return read_only(P);
}

// Factor H_F + rho I + sum sig_j a_j a_j' over the rows with active != 0 into W. F = perm[:nF],
// a set: the order can change. penalty: sig_j |a_j|^2 of every row.
template <class H_, class A_>
bool build(const H_& H, const Workspace<A_>& w, double rho, double penalty,
           const typename A_::Entry* sig, const typename A_::Entry* active, Index nF) {
  using T = typename A_::Entry;
  const std::int32_t* perm = w.perm;
  if (metric::refines_by_step(H)) {  // least squares: no product C'C, the rows are rotated in
    if (metric::ldl_inplace(H, perm, nF, rho, w.W) != 0) return false;
    const Matrix<T> Z{w.zb.data, ROW_BLOCK, w.n1, w.n1};
    T* weights = w.sb[0];
    Index b = 0;
    for (Index j = 0; j < w.m; ++j) {
      if (active[j] == T(0)) continue;
      data::row_gather(w.A, j, perm, nF, Z[b]);
      weights[b++] = sig[j];
      if (b == ROW_BLOCK) {
        kernels::dyadic_add_rows(w.W, nF, Z, weights, b, nF, kernels::FULL_ROWS);
        b = 0;
      }
    }
    kernels::dyadic_add_rows(w.W, nF, Z, weights, b, nF, kernels::FULL_ROWS);
    return true;
  }
  const Matrix<const T> P = products(w, penalty, sig, active, nF);
  metric::gather(H, perm, nF, rho, w.W);
  for (Index c = 0; c < nF; ++c) {
    const T* row = P[c];
    for (Index r = 0; r <= c; ++r) {
      w.W[r][c] = static_cast<T>(wide(w.W[r][c]) + penalty * wide(row[r]));
    }
  }
  return metric::eliminate(H, perm, nF, rho, w.W) == 0;
}

// Bring the factor to the rows active and the variables free (flags); held: the rows it holds.
// Returns its variables, or NO_FACTOR if a rebuild is cheaper or a pivot is not positive.
// Positive pivots give a descent direction; minimize_pass looks at how exact its step was.
template <class H_, class A_>
Index update(const H_& H, const Workspace<A_>& w, double rho, const typename A_::Entry* sig,
             const typename A_::Entry* active, typename A_::Entry* held,
             const typename A_::Entry* free, Index nF, typename A_::Entry* work) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index m = w.m;
  const Matrix<T>& W = w.W;
  std::int32_t *perm = w.perm, *pos = w.pos;
  Index changes = 0;
  Index count = 0;
  for (Index j = 0; j < m; ++j) {
    if (active[j] != T(0)) ++count;
    if ((active[j] != T(0)) != (held[j] != T(0))) ++changes;
  }
  for (Index i = 0; i < n1; ++i) {
    if ((free[i] != T(0)) != (pos[i] >= 0)) ++changes;
  }
  if (settings::PREDICT_UPDATE_COST * changes > nF / 3 + count) return NO_FACTOR;
  const Index nh = metric::rows(H);
  T *v = work, *z = work + n1;
  for (Index j = 0; j < m; ++j) {
    if (active[j] == T(0) || held[j] != T(0)) continue;
    data::row_gather(w.A, j, perm, nF, v);
    kernels::dyadic_add_row(W, nF, v, nF, wide(sig[j]));
    held[j] = T(1);
  }
  for (Index i = 0; i < n1; ++i) {  // variables that leave: the row left over is not needed
    const Index p = pos[i];
    if (p < 0 || free[i] != T(0)) continue;
    kernels::dyadic_delete(W, p, nF, W, n1, n1);
    for (Index r = p; r < nF - 1; ++r) {
      perm[r] = perm[r + 1];
      pos[perm[r]] = static_cast<std::int32_t>(r);
    }
    pos[i] = -1;
    --nF;
  }
  for (Index j = 0; j < m; ++j) {
    if (active[j] != T(0) || held[j] == T(0)) continue;
    data::row_gather(w.A, j, perm, nF, v);
    if (kernels::dyadic_remove_row(W, nF, v, nF, wide(sig[j]), z, w.d, 0.0) == 0.0) {
      return NO_FACTOR;
    }
    held[j] = T(0);
  }
  for (Index i = 0; i < n1; ++i) {  // variables that enter: a new last column
    if (free[i] == T(0) || pos[i] >= 0) continue;
    for (Index r = 0; r < nF; ++r)
      v[r] = i < nh ? static_cast<T>(metric::entry(H, perm[r], i)) : T(0);
    double dd = rho + (i < nh ? wide(metric::entry(H, i, i)) : 0.0);
    for (Index j = 0; j < m; ++j) {
      if (held[j] == T(0)) continue;
      const T a = data::entry(w.A, j, i);
      if (a == T(0)) continue;
      data::row_gather_axpy(w.A, j, perm, sig[j] * a, v, nF);
      dd += wide(sig[j] * a * a);
    }
    kernels::trsv_unit_t(read_only(W), nF, v);
    double g = dd;
    for (Index r = 0; r < nF; ++r) g -= wide(v[r] * v[r] / W[r][r]);
    if (!(g > 0.0)) return NO_FACTOR;
    for (Index r = 0; r < nF; ++r) W[r][nF] = v[r] / W[r][r];
    W[nF][nF] = static_cast<T>(g);
    perm[nF] = static_cast<std::int32_t>(i);
    pos[i] = static_cast<std::int32_t>(nF);
    ++nF;
  }
  return nF;
}

// The Newton step d (on entry: flags of the free variables) with the dense matrix in w.W. nF: its
// variables if update() brought it here, or NO_FACTOR: it is built. NO_FACTOR if that breaks down.
template <class H_, class A_>
Index dense_newton(const H_& H, const Workspace<A_>& w, double rho, double penalty,
                   const typename A_::Entry* sig, const typename A_::Entry* active,
                   typename A_::Entry* held, const typename A_::Entry* g, typename A_::Entry* d,
                   Index nF, typename A_::Entry* t) {
  using T = typename A_::Entry;
  if (nF < 0) {
    nF = 0;
    for (Index i = 0; i < w.n1; ++i) {
      w.pos[i] = -1;
      if (d[i] == T(0)) continue;
      w.perm[nF] = static_cast<std::int32_t>(i);
      w.pos[i] = static_cast<std::int32_t>(nF);
      ++nF;
    }
    w.cnt[workspace::EV_FACTORIZATIONS] += 1;
    if (!build(H, w, rho, penalty, sig, active, nF)) return NO_FACTOR;
    for (Index j = 0; j < w.m; ++j) held[j] = active[j] != T(0) ? T(1) : T(0);
  }
  for (Index r = 0; r < nF; ++r) t[r] = -g[w.perm[r]];
  kernels::ldl_solve(read_only(w.W), nF, t);
  for (Index i = 0; i < w.n1; ++i) d[i] = T(0);
  for (Index r = 0; r < nF; ++r) d[w.perm[r]] = t[r];
  return nF;
}

// ------------------------------------------------------------------------------ the line search

// Signed distance of y to the range [lo, hi].
template <class T>
double miss(T y, T lo, T hi) {
  if (y < lo) return wide(y - lo);
  if (y > hi) return wide(y - hi);
  return 0.0;
}

// Multiplier of a row of value z: sig distance, at most the weight cap in size.
template <class T>
double push(T z, T lo, T hi, T sig, T cap) {
  return std::min(std::max(wide(sig) * miss(z, lo, hi), wide(-cap)), wide(cap));
}

// Distance at which the multiplier of a row reaches its weight.
template <class T>
double reach_of(T cap, T sig) {
  return wide(cap) == INF || sig == T(0) ? INF : wide(cap / sig);
}

// Step to the next point where the cost of row j, of value z, changes its formula. side: 0 inside
// the range, -1 and 1 outside (quadratic), -2 and 2 farther out than reach_of (linear).
template <class A_>
double next_bound(const Workspace<A_>& w, Index j, double z, typename A_::Entry side,
                  typename A_::Entry sig) {
  using T = typename A_::Entry;
  const T rate = w.dy[j];
  if (rate == T(0)) return INF;
  const bool up = rate > T(0);
  const T ahead = up ? side : -side;  // the same, as seen along the motion
  if (ahead == T(2)) return INF;
  const bool at_lo = up ? side < T(0) : side <= T(0);  // the bound that the next point belongs to
  double b = wide(at_lo ? w.lbA[j] : w.ubA[j]);
  if (ahead == T(1) || ahead == T(-2)) {
    const double reach = reach_of(w.cap[j], sig);
    b = at_lo ? b - reach : b + reach;
  }
  return std::abs(b) == INF ? INF : std::max((b - z) / wide(rate), 0.0);
}

// The vectors of a pass, in arrays of the workspace that the engine does not need yet.
template <class T>
struct Pass {
  T* sig;      // (m,) the penalties
  T* shift;    // (m,) lam_j / sig_j
  T* side;     // (m,) which formula the cost of a row follows: next_bound()
  T* col;      // (m,) scratch
  T *tx, *ty;  // (n1,) and (m,) the path parameter of the next event of a variable, of a row
  std::int32_t* order;  // (m,) the rows by their next event
};

// How a search ended: without a minimum, after an event, or with the Newton step of one piece.
enum class Step { UNBOUNDED, CROSSED, FULL };

// The rows of a pass on the line: springs. A row costs sig/2 times the squared distance from its
// range, beyond its limit linearly. y = Ax and dy = Ad follow.
template <class H_, class A_>
struct Springs {
  using T = typename A_::Entry;
  const Workspace<A_>& w;
  const Pass<T>& v;
  line::Line<H_, A_>& l;
  line::Queue<T> events{v.ty, v.order};
  double a_y = 0.0;      // the path parameter of w.y: it follows when it is needed
  bool crossed = false;  // the rows that count are not those of the Newton matrix

  double force(Index j) const {
    return push(static_cast<T>(w.y[j] + v.shift[j]), w.lbA[j], w.ubA[j], v.sig[j], w.cap[j]);
  }
  void next(Index j, double z) const {
    v.ty[j] = static_cast<T>(l.a_cur + next_bound(w, j, z, v.side[j], v.sig[j]));
  }
  void start(Index j) {
    const T z = w.y[j] + v.shift[j];
    const T r = w.dy[j], lo = w.lbA[j], hi = w.ubA[j], cap = w.cap[j];
    T& side = v.side[j];
    const bool counted = side != T(0);
    side = z < lo || (z == lo && r < T(0)) ? T(-1) : z > hi || (z == hi && r > T(0)) ? T(1) : T(0);
    if (side != T(0)) {
      const double mult = force(j);
      const double free = wide(v.sig[j]) * std::abs(miss(z, lo, hi));  // without the limit
      if (free > wide(cap) || (free == wide(cap) && !(mult * wide(r) < 0.0))) side *= T(2);
      l.slope += mult * wide(r);
      if (std::abs(side) == T(1)) l.curv += wide(v.sig[j] * r * r);
    }
    if (counted != (std::abs(side) == T(1))) crossed = true;
    next(j, wide(z));
  }

  line::Event nearest(line::Event e) {
    // the walk ends at the next stop or at the minimizer of this piece; later events wait
    const double end = l.a_cur + std::min(e.t, l.curv > 0.0 ? -l.slope / l.curv : INF);
    if (end > events.end) events.fill(w.m, events.end == -INF ? end : INF);
    const Index j = events.first();
    if (j >= 0 && wide(v.ty[j]) - l.a_cur < e.t) e = {wide(v.ty[j]) - l.a_cur, w.n1 + j};
    return e;
  }
  void advance(double) const {}
  void settle() {
    const double t = l.a_cur - a_y;
    if (t == 0.0) return;
    for (Index j = 0; j < w.m; ++j) {
      w.y[j] = static_cast<T>(wide(w.y[j]) + t * wide(w.dy[j]));
    }
    a_y = l.a_cur;
  }
  bool ends_at(Index) const { return false; }
  void cross(Index j) {  // the row starts or stops to count, or reaches its limit
    const double c = wide(v.sig[j] * w.dy[j] * w.dy[j]);
    const T old = v.side[j];
    const T now = v.side[j] = w.dy[j] > T(0) ? old + T(1) : old - T(1);
    l.curv += std::abs(now) == T(1) ? c : -c;
    const bool below = old + now < T(0);
    double b = wide(below ? w.lbA[j] : w.ubA[j]);
    if (std::max(std::abs(old), std::abs(now)) == T(2)) {
      b += (below ? -1.0 : 1.0) * reach_of(w.cap[j], v.sig[j]);
    }
    next(j, b);
    events.renew();
  }
  void lose(Index i, T di) {  // a variable stopped: so do its terms in the rows
    settle();
    double ge = 0.0, he = 0.0, hee = 0.0;
    data::column(w.A, i, v.col);
    for (Index j = 0; j < w.m; ++j) {
      const T a = v.col[j];
      if (a == T(0)) continue;
      if (v.side[j] != T(0)) ge += wide(a) * force(j);
      if (std::abs(v.side[j]) == T(1)) {
        he += wide(v.sig[j] * a * w.dy[j]);
        hee += wide(v.sig[j] * a * a);
      }
      w.dy[j] -= di * a;
      next(j, wide(w.y[j] + v.shift[j]));
    }
    events.end = -INF;  // all of them changed
    l.slope -= wide(di) * ge;
    l.curv += wide(di) * (wide(di) * hee - 2.0 * he);
  }
};

// Exact minimizer of the pass along the projected direction d from x. q is the gradient of the
// quadratic, hd = (H + rho I)d, y = Ax and dy = Ad; x, q and y follow. nF: the variables in w.perm.
template <class H_, class A_>
Step search(const H_& H, const Workspace<A_>& w, double rho, const Pass<typename A_::Entry>& v,
            typename A_::Entry* q, const typename A_::Entry* d, const typename A_::Entry* hd,
            Index nF) {
  using T = typename A_::Entry;
  const auto scratch = path::views(w);
  T *dp = w.d, *hp = w.vslack;  // by position
  line::Line<H_, A_> l{H, w, rho, q, w.perm, nF, dp, hp, v.tx, scratch.st, scratch.log};
  for (Index r = 0; r < nF; ++r) {
    dp[r] = d[w.perm[r]];
    hp[r] = hd[w.perm[r]];
    if (dp[r] != T(0)) ++l.moving;
    l.start(r);
  }
  Springs<H_, A_> springs{w, v, l};
  for (Index j = 0; j < w.m; ++j) springs.start(j);
  if (l.slope < 0.0 && l.moving > 0) l.follow(springs, false);
  springs.settle();
  if (l.endless) return Step::UNBOUNDED;
  for (Index i = 0; i < w.n1; ++i) q[i] = static_cast<T>(wide(q[i]) + l.a_cur * wide(hd[i]));
  for (Index r = 0; r < nF; ++r) {
    const Index i = w.perm[r];
    if (l.st[r] == line::MOVING) {
      w.x[i] = static_cast<T>(wide(w.x[i]) + l.a_cur * wide(dp[r]));
      continue;
    }
    w.x[i] = l.st[r] == line::AT_UPPER ? w.ub[i] : w.lb[i];
    const double back = (wide(hp[r]) - l.a_cur) * wide(dp[r]);  // it stopped before a_cur
    dp[r] = static_cast<T>(back);
    if (i < metric::rows(H)) metric::column_axpy(H, i, dp[r], q);
    q[i] = static_cast<T>(wide(q[i]) + rho * back);
  }
  return springs.crossed || l.events > 0 ? Step::CROSSED : Step::FULL;
}

// ------------------------------------------------------------------------------------- one pass

// Minimize one pass over the box from x to the residual tol, or until a full Newton step leaves no
// bound to release: that is the minimizer, up to rounding. Returns the Newton solves, or -1 if it
// stopped without a minimizer. y = Ax on return. penalty: sig_j |a_j|^2 of every row.
template <class H_, class A_>
Index minimize_pass(const H_& H, const Workspace<A_>& w, double rho, double penalty,
                    const Params& p, const Pass<typename A_::Entry>& v, double tol, double tol_min,
                    Index budget) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index n = n1 - 1;
  const Index m = w.m;
  const T *x = w.x, *lb = w.lb, *ub = w.ub, *shift = v.shift, *sig = v.sig;
  T *q = w.g, *g = w.tmp, *d = w.dv, *hd = w.hd, *side = v.side;
  T* held = path::views(w).thr;
  metric::gradient_term(H, x, q);
  for (Index i = 0; i < n1; ++i) {
    q[i] =
        static_cast<T>((i < metric::rows(H) ? wide(q[i]) : 0.0) + rho * wide(x[i]) + wide(w.fk[i]));
  }
  data::mul(w.A, x, n1, w.y);
  Index nF = NO_FACTOR;
  bool full = false;     // the last step was the full Newton step of one piece
  bool updated = false;  // and came from a matrix that was updated, not built
  double before = INF;   // the gradient that it started from
  for (Index solves = 0; solves < budget; ++solves) {
    for (Index i = 0; i < n1; ++i) g[i] = q[i];
    for (Index j = 0; j < m; ++j) {
      const T z = w.y[j] + shift[j];
      v.col[j] = static_cast<T>(push(z, w.lbA[j], w.ubA[j], sig[j], w.cap[j]));
      if (solves == 0) {
        side[j] = std::abs(v.col[j]) >= w.cap[j] ? T(0) : v.col[j];  // has curvature
      } else {  // as the search ended: at the bound of a row, y does not tell the side
        side[j] = std::abs(side[j]) == T(1) ? T(1) : T(0);
      }
    }
    data::mul_t_add(w.A, static_cast<const T*>(v.col), n1, g);
    double noise = 0.0;  // the rounding error of Ax, as the penalties amplify it
    for (Index j = 0; j < m; ++j) {
      if (side[j] == T(0)) continue;
      noise = std::max(noise, wide(sig[j] * (std::abs(w.y[j]) + std::abs(shift[j]))));
    }
    const auto inside = [&](Index i) { return lb[i] < x[i] && x[i] < ub[i]; };
    // whether the gradient pulls a variable at a bound off it
    const auto pulled = [&](Index i) {
      return lb[i] < ub[i] && ((x[i] <= lb[i] && g[i] < T(0)) || (x[i] >= ub[i] && g[i] > T(0)));
    };
    double phi = 0.0;  // the largest gradient of a free variable, and of a wrongly held one
    double beta = 0.0;
    for (Index i = 0; i < n; ++i) {
      if (inside(i)) {
        phi = std::max(phi, wide(std::abs(g[i])));
      } else if (pulled(i)) {
        beta = std::max(beta, wide(std::abs(g[i])));
      }
    }
    const double residual = std::max(phi, beta);
    if (solves == 0) tol = std::max(tol_min, std::min(tol, settings::PREDICT_PASS_TOL * residual));
    if (residual <= std::max(tol, settings::ROUNDING * rules::eps_of(w) * noise)) return solves;
    if (full && beta <= phi) {
      if (!updated) return solves;  // the minimizer, up to rounding
      if (!(residual < before / settings::REFINE_GAIN)) nF = NO_FACTOR;  // updates lost it
    }
    before = residual;
    if (engine::asked_to_stop(w, p) != engine::CONTINUE) return -1;
    d[n] = T(0);
    for (Index i = 0; i < n; ++i) {  // the variables of the Newton solve
      d[i] = inside(i) || (beta > phi && pulled(i)) ? T(1) : T(0);
    }
    if (w.buffers.plan.size > 0) {
      w.cnt[workspace::EV_FACTORIZATIONS] += 1;
      if (!ldl::newton(H, w.A, w.W, w.buffers.plan.data, rho, sig, side, g, d)) return -1;
      nF = 0;
      for (Index i = 0; i < n; ++i) {
        if (d[i] != T(0)) w.perm[nF++] = static_cast<std::int32_t>(i);
      }
    } else {
      if (nF >= 0) {
        nF = update(H, w, rho, sig, side, held, static_cast<const T*>(d), nF, w.rb.data);
      }
      updated = nF >= 0;
      nF = dense_newton(H, w, rho, penalty, sig, side, held, g, d, nF, v.tx);
      if (nF < 0) return -1;
    }
    bool clipped = false;
    for (Index i = 0; i < n1; ++i) {  // a variable that would leave its bound the wrong way stays
      if ((x[i] <= lb[i] && d[i] < T(0)) || (x[i] >= ub[i] && d[i] > T(0))) {
        d[i] = T(0);
        clipped = true;
      }
    }
    for (Index i = 0; i < n1; ++i) hd[i] = static_cast<T>(rho * wide(d[i]));
    metric::mul_add(H, static_cast<const T*>(d), hd);
    data::mul(w.A, static_cast<const T*>(d), n1, w.dy);
    w.cnt[workspace::EV_PREDICTION] += 1;
    w.cnt[workspace::EV_SOLVES] += 1;
    const Step status = search(H, w, rho, v, q, d, hd, nF);
    if (status == Step::UNBOUNDED) return -1;
    full = status == Step::FULL && !clipped;
  }
  return budget;
}

// ----------------------------------------------------------------------------------- the passes

struct Size {
  Index free, rows;
};

// Working set from x and the sign of lam_A.
template <class A_>
Size codes(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  Size out{0, 0};
  for (Index i = 0; i < w.n1; ++i) {
    std::int8_t code = workspace::FREE;
    if (w.lb[i] == w.ub[i]) {
      code = workspace::FIXED;
    } else if (w.x[i] <= w.lb[i]) {
      code = workspace::LOWER;
    } else if (w.x[i] >= w.ub[i]) {
      code = workspace::UPPER;
    } else {
      ++out.free;
    }
    wset::set_code(w, i, code);
  }
  for (Index j = 0; j < w.m; ++j) {
    std::int8_t code = workspace::FREE;
    if (w.lbA[j] == w.ubA[j]) {
      code = workspace::FIXED;
    } else if (w.lam_A[j] != T(0) && std::abs(w.lam_A[j]) < w.cap[j]) {
      code = w.lam_A[j] < T(0) ? workspace::LOWER : workspace::UPPER;
    }
    if (code != workspace::FREE) ++out.rows;
    wset::set_code(w, w.n1 + j, code);
  }
  return out;
}

// Largest violation of a row by y, relative to max(1, |bound|); not of one at its weight.
template <class A_>
double violation(const Workspace<A_>& w) {
  double out = 0.0;
  for (Index j = 0; j < w.m; ++j) {
    const double v = miss(w.y[j], w.lbA[j], w.ubA[j]);
    if (v == 0.0 || !(std::abs(w.lam_A[j]) < w.cap[j])) continue;
    const double b = wide(v < 0.0 ? w.lbA[j] : w.ubA[j]);
    out = std::max(out, std::abs(v) / std::max(1.0, std::abs(b)));
  }
  return out;
}

// Whether the violation of the rows by y, weighted by sig, proves that no point of the box
// satisfies them: a Farkas certificate, in w.cert. A penalized row proves nothing.
template <class A_>
bool inconsistent(const Workspace<A_>& w, const typename A_::Entry* sig, double tol) {
  using T = typename A_::Entry;
  const Index n = w.n1 - 1;
  T* c = w.cert;
  T* y = w.cert + w.n1;
  double size = 0.0;
  for (Index j = 0; j < w.m; ++j) {
    const bool hard = wide(w.cap[j]) == INF;
    y[j] = hard ? static_cast<T>(wide(sig[j]) * miss(w.y[j], w.lbA[j], w.ubA[j])) : T(0);
    size = std::max(size, wide(std::abs(y[j])));
  }
  if (size == 0.0) return false;
  for (Index j = 0; j < w.m; ++j) y[j] = static_cast<T>(wide(y[j]) / size);
  c[n] = T(0);
  for (Index i = 0; i < n; ++i) {
    double s = 0.0;
    const Index end = data::col_end(w.A, i);
    for (Index q = data::col_begin(w.A, i); q < end; ++q) {
      s -= wide(data::col_val(w.A, i, q) * y[data::col_row(w.A, i, q)]);
    }
    const bool on_infinite = s > 0.0 ? wide(w.ub[i]) == INF : wide(w.lb[i]) == -INF;
    c[i] = on_infinite && std::abs(s) <= tol ? T(0) : static_cast<T>(s);
  }
  return certificate::farkas_ok(w, tol);
}

// Whether the workspace holds the multipliers of an earlier solve.
template <class A_>
bool has_multipliers(const Workspace<A_>& w) {
  const auto nonzero = [](typename A_::Entry v) { return v != 0; };
  return std::any_of(w.lam_A, w.lam_A + w.m, nonzero) ||
         std::any_of(w.lam_x, w.lam_x + w.n1 - 1, nonzero);
}

// Predict the working set from x and the multipliers lam_A. true: ws is the prediction and x is
// feasible or the point of the last pass. false: x is as it was, ws undefined, the face factor
// empty.
template <class H_, class A_>
bool working_set(const H_& H, const Workspace<A_>& w, double rho, const Params& p, Index max_iter) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index m = w.m;
  const Index nh = metric::rows(H);
  T* lam = w.lam_A;
  const auto scratch = path::views(w);
  T *x0 = scratch.pa, *x_pass = scratch.pb;
  const Pass<T> v{w.r, w.mu + n1, w.vside + n1, w.vslack + n1, w.w, scratch.col, scratch.order};
  const double eps = rules::eps_of(w);
  const bool warm = has_multipliers(w);
  std::copy(w.x, w.x + n1, x0);
  face::invalidate(w);  // and no row is in the products
  const bool proximal = rho > 0.0 || nh == 0;
  const double fnorm = rules::linear_norm(H, w.f, n1);
  const double size = fnorm == 0.0 ? 1.0 : fnorm;
  double weight = proximal ? std::max(rho, settings::PREDICT_WEIGHT * size) : 0.0;
  const double least = std::max(rho, std::sqrt(eps) * size);
  const double settled_below = std::max(settings::PREDICT_SETTLED * size, p.tol_dual);
  double curvature = weight;  // the mean of diag(H + rho I)
  for (Index i = 0; i < nh; ++i) {
    curvature += wide(metric::entry(H, i, i)) / static_cast<double>(nh);
  }
  double penalty = curvature;  // sig_j |a_j|^2 of every row
  for (Index j = 0; j < m; ++j) {
    double s = 0.0;
    const Index end = data::row_end(w.A, j, n1);
    for (Index q = data::row_begin(w.A, j); q < end; ++q) {
      const T a = data::row_val(w.A, j, q);
      s += wide(a * a);
    }
    v.sig[j] = s > 0.0 ? static_cast<T>(penalty / s) : T(0);
    if (v.sig[j] == T(0)) lam[j] = T(0);
  }
  const auto raise = [&](double change) {
    penalty *= change;
    for (Index j = 0; j < m; ++j) v.sig[j] = static_cast<T>(wide(v.sig[j]) * change);
  };
  double tol = settings::PREDICT_PASS_TOL * std::max(1.0, fnorm);
  bool found = false;
  bool feasible = false;  // x_pass holds a feasible point of an earlier pass
  double last = INF;
  Index budget = max_iter;
  if (p.max_solves < workspace::NO_LIMIT) {  // leave the engine a share of the limit
    const auto left = static_cast<double>(p.max_solves - w.cnt[workspace::EV_SOLVES]);
    budget = std::min(budget, static_cast<Index>(settings::PREDICT_SHARE * left));
    if (budget < 1) return false;
  }
  for (Index number = 0; number < settings::PREDICT_MAX_PASSES; ++number) {
    for (Index i = 0; i < n1; ++i) {
      w.xk[i] = w.x[i];
      w.fk[i] = static_cast<T>(wide(w.f[i]) - weight * wide(w.xk[i]));
    }
    for (Index j = 0; j < m; ++j) v.shift[j] = v.sig[j] > T(0) ? lam[j] / v.sig[j] : T(0);
    const auto before = w.cnt[workspace::EV_PREDICTION];
    const Index limit = std::min(budget, n1 - 1 + m);
    const Index solves = minimize_pass(H, w, weight, penalty, p, v, tol, p.tol_dual, limit);
    budget -= static_cast<Index>(w.cnt[workspace::EV_PREDICTION] - before);
    if (solves < 0 || solves == limit || budget <= 0) {  // broken down or not finished
      std::copy(w.xk, w.xk + n1, w.x);  // the point and the working set of the pass before
      break;
    }
    const double used = weight;
    if (proximal) weight = std::max(settings::PREDICT_SHRINK * weight, least);
    for (Index j = 0; j < m; ++j) {
      const T z = w.y[j] + v.shift[j];
      lam[j] = static_cast<T>(push(z, w.lbA[j], w.ubA[j], v.sig[j], w.cap[j]));
    }
    tol = std::max(settings::PREDICT_PASS_TOL * tol, p.tol_dual);
    const double missed = violation(w);
    double step = 0.0;
    for (Index i = 0; i < n1; ++i) step = std::max(step, wide(std::abs(w.x[i] - w.xk[i])));
    const bool settled = used * step <= settled_below;  // always, without a proximal term
    double change = settings::PREDICT_GROWTH;
    if (proximal) {
      const double most = std::pow(eps, settings::PREDICT_MAX_RATIO) * weight / penalty;
      change = std::max(1.0, std::min(change, most));
    }
    raise(change);
    const auto [free, rows] = codes(w);
    last = missed;
    if (solves == 0 && missed > p.tol_primal && inconsistent(w, v.sig, p.tol_primal)) break;
    const bool first = number == 0 && !warm;
    if (missed <= p.tol_primal && !first) {  // feasible as it is
      if (settled) {
        face::invalidate(w);
        found = true;
        break;
      }
      feasible = true;
      std::copy(w.x, w.x + n1, x_pass);
    }
    if (!settled || first || rows > free) continue;
    if (missed > settings::PREDICT_PASS_TOL) continue;  // far from its rows: a face is in vain
    std::copy(w.x, w.x + n1, w.xk);
    face::invalidate(w);
    if (face::reset(H, w, rho) == face::OK) {
      if (face::correction(H, w) == face::STEP) face::shift(w, 1.0);
      rules::row_activity(w);
      if (violation(w) <= p.tol_primal) {
        found = true;
        break;
      }
    }
    std::copy(w.xk, w.xk + n1, w.x);
    face::invalidate(w);  // its rows are not those of the products
  }
  rules::leave_virtual(w);  // its arrays were scratch: no constraint is tied
  std::copy(w.f, w.f + n1, w.fk);
  if (!found) {
    found = last < INF;  // a pass was solved: its point is a better start than the old one
    if (feasible || !found) {
      const T* start = feasible ? x_pass : x0;
      std::copy(start, start + n1, w.x);
    }
    face::invalidate(w);
  }
  return found;
}

}  // namespace nppro::predict
