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

// W[:nF,:nF] += Z'Z (upper triangle) for b rows of Z, eight at a time.
template <class T>
void add_block(Matrix<T> W, Matrix<const T> Z, Index b, Index nF) {
  Index q = 0;
  for (; q + 7 < b; q += 8) {
    const T *z0 = Z[q], *z1 = Z[q + 1], *z2 = Z[q + 2], *z3 = Z[q + 3];
    const T *z4 = Z[q + 4], *z5 = Z[q + 5], *z6 = Z[q + 6], *z7 = Z[q + 7];
    for (Index r = 0; r < nF; ++r) {
      const T a0 = z0[r], a1 = z1[r], a2 = z2[r], a3 = z3[r];
      const T a4 = z4[r], a5 = z5[r], a6 = z6[r], a7 = z7[r];
      T* NPPRO_RESTRICT row = W[r];
      for (Index c = r; c < nF; ++c) {
        row[c] += a0 * z0[c] + a1 * z1[c] + a2 * z2[c] + a3 * z3[c] + a4 * z4[c] + a5 * z5[c] +
                  a6 * z6[c] + a7 * z7[c];
      }
    }
  }
  for (; q < b; ++q) {
    const T* z = Z[q];
    for (Index r = 0; r < nF; ++r) {
      const T a = z[r];
      if (a == T(0)) continue;
      T* NPPRO_RESTRICT row = W[r];
      for (Index c = r; c < nF; ++c) row[c] += a * z[c];
    }
  }
}

// Add b rows of Z with their weights to the factor W (rotate), or to the matrix.
template <class T>
void enter(Matrix<T> W, Matrix<T> Z, const T* weights, Index b, Index nF, bool rotate) {
  if (rotate) {
    kernels::dyadic_add_rows(W, nF, Z, weights, b, nF, kernels::FULL_ROWS);
    return;
  }
  for (Index q = 0; q < b; ++q) {
    const T s = std::sqrt(weights[q]);
    for (Index r = 0; r < nF; ++r) Z[q][r] *= s;
  }
  add_block(W, read_only(Z), b, nF);
}

// Factor H_F + rho I + sum sig_j a_j a_j' over the rows with active != 0 into W, F = perm[:nF].
template <class H_, class A_>
bool build(const H_& H, const Workspace<A_>& w, double rho, const typename A_::Entry* sig,
           const typename A_::Entry* active, Index nF) {
  using T = typename A_::Entry;
  const Matrix<T> Z{w.zb.data, ROW_BLOCK, w.n1, w.n1};
  T* weights = w.sb[0];
  const bool rotate = metric::refines_by_step(H);  // no product C'C for least squares
  if (rotate) {
    if (metric::ldl_inplace(H, w.perm, nF, rho, w.W) != 0) return false;
  } else {
    metric::gather(H, w.perm, nF, rho, w.W);
  }
  Index b = 0;
  for (Index j = 0; j < w.m; ++j) {
    if (active[j] == T(0)) continue;
    data::row_gather(w.A, j, w.perm, nF, Z[b]);
    weights[b++] = sig[j];
    if (b == ROW_BLOCK) {
      enter(w.W, Z, weights, b, nF, rotate);
      b = 0;
    }
  }
  enter(w.W, Z, weights, b, nF, rotate);
  return rotate || metric::eliminate(H, w.perm, nF, rho, w.W) == 0;
}

// Bring the factor to the rows active and the variables free (flags); held: the rows it holds.
// Returns its variables, or NO_FACTOR if a rebuild is cheaper or an update would lose digits.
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
  const double least = settings::PREDICT_PIVOT * kernels::machine_eps<T>();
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
    if (kernels::dyadic_remove_row(W, nF, v, nF, wide(sig[j]), z, w.d, least) == 0.0) {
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
    if (!(g > least * dd)) return NO_FACTOR;
    for (Index r = 0; r < nF; ++r) {
      W[r][nF] = v[r] / W[r][r];
      W[nF][r] = T(0);
    }
    W[nF][nF] = static_cast<T>(g);
    perm[nF] = static_cast<std::int32_t>(i);
    pos[i] = static_cast<std::int32_t>(nF);
    ++nF;
  }
  return nF;
}

// The Newton step d (on entry: flags of the free variables) with the dense matrix in w.W. nF: the
// variables it holds now, or NO_FACTOR. Returns their new number, or NO_FACTOR if it breaks down.
template <class H_, class A_>
Index dense_newton(const H_& H, const Workspace<A_>& w, double rho, const typename A_::Entry* sig,
                   const typename A_::Entry* active, typename A_::Entry* held,
                   const typename A_::Entry* g, typename A_::Entry* d, Index nF,
                   typename A_::Entry* work, typename A_::Entry* t) {
  using T = typename A_::Entry;
  if (nF >= 0) nF = update(H, w, rho, sig, active, held, static_cast<const T*>(d), nF, work);
  if (nF < 0) {
    nF = 0;
    for (Index i = 0; i < w.n1; ++i) {
      w.pos[i] = -1;
      if (d[i] == T(0)) continue;
      w.perm[nF] = static_cast<std::int32_t>(i);
      w.pos[i] = static_cast<std::int32_t>(nF);
      ++nF;
    }
    if (!build(H, w, rho, sig, active, nF)) return NO_FACTOR;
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
};

// How a search ended: without a minimum, after an event, or with the Newton step of one piece.
enum class Step { UNBOUNDED, CROSSED, FULL };

// Exact minimizer of the pass along the projected direction d from x. q is the gradient of the
// quadratic, hd = (H + rho I)d, y = Ax and dy = Ad; all follow.
template <class H_, class A_>
Step search(const H_& H, const Workspace<A_>& w, double rho, const Pass<typename A_::Entry>& v,
            typename A_::Entry* q, typename A_::Entry* d, typename A_::Entry* hd) {
  using T = typename A_::Entry;
  T *x = w.x, *y = w.y, *dy = w.dy;
  const T *lbA = w.lbA, *ubA = w.ubA, *cap = w.cap, *sig = v.sig, *shift = v.shift;
  T *side = v.side, *tx = v.tx, *ty = v.ty;
  const Index n = w.n1;
  const Index m = w.m;
  double slope = 0.0;
  double curv = 0.0;
  Index moving = 0;  // variables
  Step status = Step::FULL;
  for (Index i = 0; i < n; ++i) {
    tx[i] = static_cast<T>(INF);
    if (d[i] != T(0)) {
      ++moving;
      tx[i] = ((d[i] > T(0) ? w.ub[i] : w.lb[i]) - x[i]) / d[i];
    }
    slope += wide(q[i] * d[i]);
    curv += wide(hd[i] * d[i]);
  }
  for (Index j = 0; j < m; ++j) {
    const T z = y[j] + shift[j];
    const T r = dy[j];
    const bool counted = side[j] != T(0);  // in the Newton matrix
    side[j] = T(0);
    if (z < lbA[j] || (z == lbA[j] && r < T(0))) {
      side[j] = T(-1);
    } else if (z > ubA[j] || (z == ubA[j] && r > T(0))) {
      side[j] = T(1);
    }
    if (side[j] != T(0)) {
      const double mult = push(z, lbA[j], ubA[j], sig[j], cap[j]);
      const double force = wide(sig[j]) * std::abs(miss(z, lbA[j], ubA[j]));  // without the limit
      if (force > wide(cap[j]) || (force == wide(cap[j]) && !(mult * wide(r) < 0.0))) {
        side[j] *= T(2);
      }
      slope += mult * wide(r);
      if (std::abs(side[j]) == T(1)) curv += wide(sig[j] * r * r);
    }
    if (counted != (std::abs(side[j]) == T(1))) status = Step::CROSSED;
    ty[j] = static_cast<T>(next_bound(w, j, wide(z), side[j], sig[j]));
  }
  double t = 0.0;
  const Index limit = 10 * (n + m) + 1;  // a row passes at most four such points
  for (Index event = 0; event < limit; ++event) {
    if (slope >= 0.0 || moving == 0) break;  // (without motion the slope is rounding)
    double nearest = INF;
    Index e = -1;
    for (Index i = 0; i < n; ++i) {
      if (wide(tx[i]) < nearest) {
        nearest = wide(tx[i]);
        e = i;
      }
    }
    for (Index j = 0; j < m; ++j) {
      if (wide(ty[j]) < nearest) {
        nearest = wide(ty[j]);
        e = n + j;
      }
    }
    const double t_min = curv > 0.0 ? t - slope / curv : INF;
    const double step = std::min(t_min, nearest) - t;
    if (step == INF) return Step::UNBOUNDED;
    for (Index i = 0; i < n; ++i) {
      x[i] = static_cast<T>(wide(x[i]) + step * wide(d[i]));
      q[i] = static_cast<T>(wide(q[i]) + step * wide(hd[i]));
    }
    for (Index j = 0; j < m; ++j) y[j] = static_cast<T>(wide(y[j]) + step * wide(dy[j]));
    if (t_min <= nearest) break;
    status = Step::CROSSED;
    slope += step * curv;
    t = nearest;
    if (e >= n) {  // a row starts or stops to count
      const Index j = e - n;
      const double c = wide(sig[j] * dy[j] * dy[j]);
      const double reach = reach_of(cap[j], sig[j]);
      const T old = side[j];
      side[j] = dy[j] > T(0) ? old + T(1) : old - T(1);
      curv += std::abs(side[j]) == T(1) ? c : -c;
      // where the cost turns linear, or a bound
      const bool outer = std::max(std::abs(old), std::abs(side[j])) == T(2);
      double b = 0.0;
      if (old + side[j] < T(0)) {
        b = outer ? wide(lbA[j]) - reach : wide(lbA[j]);
      } else {
        b = outer ? wide(ubA[j]) + reach : wide(ubA[j]);
      }
      y[j] = static_cast<T>(b - wide(shift[j]));
      ty[j] = static_cast<T>(t + next_bound(w, j, b, side[j], sig[j]));
      continue;
    }
    // variable e stops: the slope and the curvature lose its terms
    const T di = d[e];
    x[e] = di > T(0) ? w.ub[e] : w.lb[e];
    double ge = wide(q[e]);
    T he = hd[e];
    double hee = rho;
    if (e < metric::rows(H)) {
      hee += wide(metric::entry(H, e, e));
      metric::column_axpy(H, e, -di, hd);
    }
    hd[e] = static_cast<T>(wide(hd[e]) - rho * wide(di));
    data::column(w.A, e, v.col);
    for (Index j = 0; j < m; ++j) {
      const T a = v.col[j];
      if (a == T(0)) continue;
      if (side[j] != T(0)) {
        ge += wide(a) * push(static_cast<T>(y[j] + shift[j]), lbA[j], ubA[j], sig[j], cap[j]);
      }
      if (std::abs(side[j]) == T(1)) {
        he += sig[j] * a * dy[j];
        hee += wide(sig[j] * a * a);
      }
      dy[j] -= di * a;
      ty[j] = static_cast<T>(t + next_bound(w, j, wide(y[j] + shift[j]), side[j], sig[j]));
    }
    slope -= wide(di) * ge;
    curv += wide(di) * (wide(di) * hee - 2.0 * wide(he));
    d[e] = T(0);
    tx[e] = static_cast<T>(INF);
    --moving;
  }
  return status;
}

// ------------------------------------------------------------------------------------- one pass

// Minimize one pass over the box from x to the residual tol, or until a full Newton step leaves no
// bound to release: that is the minimizer, up to rounding. Returns the Newton solves, or -1 if it
// stopped without a minimizer. y = Ax on return.
template <class H_, class A_>
Index minimize_pass(const H_& H, const Workspace<A_>& w, double rho, const Params& p,
                    const Pass<typename A_::Entry>& v, double tol, double tol_min, Index budget) {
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
  bool full = false;  // the last step was the full Newton step of one piece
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
    if (residual <= std::max(tol, settings::PREDICT_NOISE * rules::eps_of(w) * noise) ||
        (full && beta <= phi)) {
      return solves;
    }
    if (engine::asked_to_stop(w, p) != engine::CONTINUE) return -1;
    d[n] = T(0);
    for (Index i = 0; i < n; ++i) {  // the variables of the Newton solve
      d[i] = inside(i) || (beta > phi && pulled(i)) ? T(1) : T(0);
    }
    if (w.buffers.plan.size > 0) {
      if (!ldl::newton(H, w.A, w.W, w.buffers.plan.data, rho, sig, side, g, d)) return -1;
    } else {
      nF = dense_newton(H, w, rho, sig, side, held, g, d, nF, w.rb.data, v.tx);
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
    const Step status = search(H, w, rho, v, q, d, hd);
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

// Proximal weight after a pass of that many Newton solves: smaller after an easy one.
inline double next_weight(double rho, Index solves, double least) {
  if (solves > settings::PREDICT_EASY) return rho;
  const double shrink = solves > settings::PREDICT_VERY_EASY
                            ? settings::PREDICT_SHRINK
                            : settings::PREDICT_SHRINK * settings::PREDICT_SHRINK;
  return std::max(rho * shrink, least);
}

// Predict the working set from x and the multipliers lam_A. true: ws is the prediction and x is
// feasible or nearly so. false: x is as it was, ws undefined, the face factor empty.
template <class H_, class A_>
bool working_set(const H_& H, const Workspace<A_>& w, double rho, const Params& p, Index max_iter) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index m = w.m;
  const Index nh = metric::rows(H);
  T* lam = w.lam_A;
  const auto scratch = path::views(w);
  T *x0 = scratch.pa, *x_pass = scratch.pb;
  const Pass<T> v{w.r, w.mu + n1, w.vside + n1, w.vslack + n1, w.w, scratch.col};
  const double eps = rules::eps_of(w);
  const bool warm = has_multipliers(w);
  std::copy(w.x, w.x + n1, x0);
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
  Index fails = 0;
  Index budget = max_iter;
  if (p.max_solves < workspace::NO_LIMIT) {  // leave the engine a share of the limit
    const auto left = static_cast<double>(p.max_solves - w.cnt[workspace::EV_SOLVES]);
    budget = std::min(budget, static_cast<Index>(settings::PREDICT_SHARE * left));
    if (budget < 1) {
      face::invalidate(w);
      return false;
    }
  }
  for (Index number = 0; number < settings::PREDICT_MAX_PASSES; ++number) {
    for (Index i = 0; i < n1; ++i) {
      w.xk[i] = w.x[i];
      w.fk[i] = static_cast<T>(wide(w.f[i]) - weight * wide(w.xk[i]));
    }
    for (Index j = 0; j < m; ++j) v.shift[j] = v.sig[j] > T(0) ? lam[j] / v.sig[j] : T(0);
    const auto before = w.cnt[workspace::EV_PREDICTION];
    const Index limit = std::min(budget, n1 - 1 + m);
    const Index solves = minimize_pass(H, w, weight, p, v, tol, p.tol_dual, limit);
    const bool broken = solves < 0;
    budget -= static_cast<Index>(w.cnt[workspace::EV_PREDICTION] - before);  // a broken pass too
    if (broken) ++fails;
    // an unfinished pass ends the prediction: nothing is taken from it
    if (solves == limit || budget <= 0 || fails > settings::PREDICT_MAX_FAILS) break;
    const double used = weight;
    if (proximal) {
      weight = broken ? weight * settings::PREDICT_RAISE : next_weight(weight, solves, least);
    }
    if (broken) {  // take the pass back
      std::copy(w.xk, w.xk + n1, w.x);
      raise(std::max(settings::PREDICT_LOWER, curvature / penalty));
      continue;
    }
    for (Index j = 0; j < m; ++j) {
      const T z = w.y[j] + v.shift[j];
      lam[j] = static_cast<T>(push(z, w.lbA[j], w.ubA[j], v.sig[j], w.cap[j]));
    }
    tol = std::max(settings::PREDICT_PASS_TOL * tol, p.tol_dual);
    const double missed = violation(w);
    double step = 0.0;
    for (Index i = 0; i < n1; ++i) step = std::max(step, wide(std::abs(w.x[i] - w.xk[i])));
    const bool settled = used * step <= settled_below;  // always, without a proximal term
    double change = number > 0 && missed > settings::PREDICT_SLOW * last
                        ? settings::PREDICT_FAST_GROWTH
                        : settings::PREDICT_GROWTH;
    if (proximal) {
      change = std::min(change, std::pow(eps, settings::PREDICT_MAX_RATIO) * weight / penalty);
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
    if (!settled || first || rows > free || (4 * rows > free && missed > settings::PREDICT_NEAR)) {
      continue;
    }
    std::copy(w.x, w.x + n1, w.xk);
    face::invalidate(w);
    if (face::reset(H, w, rho, p.tau_dep) == face::OK) {
      face::restore(H, w);
      rules::row_activity(w);
      if (violation(w) <= p.tol_primal) {
        found = true;
        break;
      }
    }
    std::copy(w.xk, w.xk + n1, w.x);
  }
  rules::leave_virtual(w);  // its arrays were scratch: no constraint is tied
  std::copy(w.f, w.f + n1, w.fk);
  if (!found) {
    found = feasible || last <= settings::PREDICT_NEAR;  // far better than starting over
    if (feasible || !found) {
      const T* start = feasible ? x_pass : x0;
      std::copy(start, start + n1, w.x);
    }
    face::invalidate(w);
  }
  return found;
}

}  // namespace nppro::predict
