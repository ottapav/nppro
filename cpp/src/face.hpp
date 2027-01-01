// The dyadic face factor W = [U | X] with R_S and its operations: the port of nppro/core/face.py.
//
// The reference documents the method. Where it computes in double precision for float data (a value
// that starts from a literal, or that a weight in double takes part in), wide() shows it.
// The timers of the reference (NPPRO_PROFILE) are not ported.
#pragma once

#include <algorithm>
#include <cmath>

#include "arrays.hpp"
#include "data.hpp"
#include "kernels.hpp"
#include "metric.hpp"
#include "settings.hpp"
#include "workspace.hpp"

namespace nppro::face {

using workspace::DEP_BLOCKED;
using workspace::DEP_FLOOR;
using workspace::DEP_MEASURED;
using workspace::DEP_NONE;
using workspace::FIXED;
using workspace::FREE;
using workspace::K;
using workspace::LOWER;
using workspace::NF;
using workspace::ROW_BLOCK;
using workspace::UPPER;

enum Code : int {
  OK = 0,
  BREAKDOWN = 1,  // numerical failure: the caller must call reset
  INVALID = 2,    // the change does not match the state of the factor
};

constexpr bool row_active(std::int8_t code) {
  return code == LOWER || code == UPPER || code == FIXED;
}

// Whether an active row is a candidate for the factor.
constexpr bool wants_factor(std::int8_t code, std::int8_t dep) {
  return row_active(code) && (dep == DEP_NONE || dep == DEP_BLOCKED);
}

// Record that active row j was found dependent on this face.
inline void reject(std::int8_t& dep) {
  dep = dep == DEP_BLOCKED ? DEP_MEASURED : std::max(dep, DEP_FLOOR);
}

// The face grew: rows measured dependent may be independent now.
template <class A_>
void forget_measured(const Workspace<A_>& w) {
  for (Index j = 0; j < w.m; ++j) {
    if (w.dep[j] == DEP_MEASURED) {
      w.dep[j] = w.ws[w.n1 + j] == FIXED ? DEP_BLOCKED : DEP_FLOOR;
    }
  }
}

// ---------------------------------------------------------- projections on the rows of the factor
constexpr double GAIN2 = settings::REFINE_GAIN * settings::REFINE_GAIN;

// The relative length below which a row of the face is rounding.
template <class T>
double noise_of(Matrix<const T> W, Index nF, bool hm) {
  const double kappa = hm ? kernels::kappa(W, nF) : 1.0;
  return settings::ROUNDING * kernels::machine_eps<T>() * kappa;
}

// x'Dx
template <class T>
double norm2(Matrix<const T> W, const T* x, Index nF, bool hm) {
  double total = 0.0;
  for (Index r = 0; r < nF; ++r) {
    const double v = wide(x[r]);
    total += (hm ? wide(W[r][r]) : 1.0) * v * v;
  }
  return total;
}

// One projection x -= X (X'DX)^-1 X'D x; U_S^-T X'D x is added to s. Returns the squared length
// that it took away.
template <class A_>
double take_out(const Workspace<A_>& w, typename A_::Entry* x, typename A_::Entry* s, Index kk,
                bool hm) {
  const auto W = read_only(w.W), RS = read_only(w.RS);
  const Index nF = w.cnt[NF];
  auto *z = w.v, *xd = w.hd, *v = w.tmp;
  for (Index r = 0; r < nF; ++r) xd[r] = hm ? x[r] * W[r][r] : x[r];
  kernels::gemv_xt(W, nF, kk, xd, z);
  kernels::trsv_unit_t(RS, kk, z);
  for (Index q = 0; q < kk; ++q) s[q] += z[q];
  const double taken = kernels::div_diag(RS, kk, z);
  kernels::trsv_unit(RS, kk, z);
  kernels::gemv_x(W, nF, kk, z, v);
  for (Index r = 0; r < nF; ++r) x[r] -= v[r];
  return taken;
}

// Project x until that changes only its rounding, no longer halves, or leaves at most least.
// Returns x'Dx.
template <class A_>
double clean(const Workspace<A_>& w, typename A_::Entry* x, typename A_::Entry* s, Index kk,
             bool hm, double least) {
  const auto W = read_only(w.W);
  const Index nF = w.cnt[NF];
  const double eps = settings::ROUNDING * kernels::machine_eps<typename A_::Entry>();
  double last = settings::INF;
  double left = norm2(W, x, nF, hm);
  while (kk > 0) {
    const double taken = take_out(w, x, s, kk, hm);
    left = norm2(W, x, nF, hm);
    if (left <= least || !(taken < last / GAIN2)) break;
    const double rest = last == settings::INF ? taken : taken * (taken / last);
    if (rest <= eps * eps * left) break;
    last = taken;
  }
  return left;
}

// ------------------------------------------------------------------ a block of rows that enter
// The block has b columns, stored by rows of length ROW_BLOCK. hm: H is not the identity metric.

// Y = U^-T A' for the rows cand[0 : b], in zb.
template <class A_, class T>
void block_y(const A_& A, Matrix<const T> W, Matrix<T> zb, const std::int32_t* perm,
             const std::int32_t* cand, Index b, Index nF, bool hm) {
  for (Index c = 0; c < b; ++c) {
    const Index j = cand[c];
    data::load_row(A, j);
    for (Index r = 0; r < nF; ++r) zb[r][c] = data::loaded(A, j, perm[r]);
    data::unload_row(A, j);
  }
  if (!hm) return;
  for (Index i0 = 0; i0 < nF; i0 += 4) {
    const Index i1 = std::min(i0 + 4, nF);
    for (Index i = i0; i < i1; ++i) {  // the four rows among themselves
      const T* NPPRO_RESTRICT zi = zb[i];
      for (Index r = i + 1; r < i1; ++r) {
        const T a = W[i][r];
        if (a == T(0)) continue;
        T* NPPRO_RESTRICT zr = zb[r];
        for (Index c = 0; c < b; ++c) zr[c] -= a * zi[c];
      }
    }
    if (i1 == nF) break;
    const T *w0 = W[i0], *w1 = W[i0 + 1], *w2 = W[i0 + 2], *w3 = W[i0 + 3];
    const T *z0 = zb[i0], *z1 = zb[i0 + 1], *z2 = zb[i0 + 2], *z3 = zb[i0 + 3];
    for (Index r = i1; r < nF; ++r) {  // their terms in the rows below
      const T a0 = w0[r], a1 = w1[r], a2 = w2[r], a3 = w3[r];
      if (a0 == T(0) && a1 == T(0) && a2 == T(0) && a3 == T(0)) continue;
      T* NPPRO_RESTRICT zr = zb[r];
      for (Index c = 0; c < b; ++c) {
        zr[c] = (((zr[c] - a0 * z0[c]) - a1 * z1[c]) - a2 * z2[c]) - a3 * z3[c];
      }
    }
  }
}

// cb = U_S^-T cb
template <class T>
void us_solve_t(Matrix<const T> RS, Matrix<T> cb, Index K0, Index b) {
  for (Index q = 0; q < K0; ++q) {
    const T* NPPRO_RESTRICT cq = cb[q];
    for (Index q2 = q + 1; q2 < K0; ++q2) {
      const T v = RS[q][q2];
      if (v == T(0)) continue;
      T* NPPRO_RESTRICT to = cb[q2];
      for (Index c = 0; c < b; ++c) to[c] -= v * cq[c];
    }
  }
}

// S = U_S^-T X'Y, in tb
template <class T>
void block_s(Matrix<const T> W, Matrix<const T> RS, Matrix<const T> zb, Matrix<T> tb, Index K0,
             Index b, Index nF) {
  const Index n1 = W.rows;
  for (Index q = 0; q < K0; ++q) {
    for (Index c = 0; c < b; ++c) tb[q][c] = T(0);
  }
  Index r = 0;
  for (; r + 3 < nF; r += 4) {  // four rows of X at a time
    const T *x0 = W[r] + n1, *x1 = W[r + 1] + n1, *x2 = W[r + 2] + n1, *x3 = W[r + 3] + n1;
    const T *z0 = zb[r], *z1 = zb[r + 1], *z2 = zb[r + 2], *z3 = zb[r + 3];
    for (Index q = 0; q < K0; ++q) {
      const T a0 = x0[q], a1 = x1[q], a2 = x2[q], a3 = x3[q];
      if (a0 == T(0) && a1 == T(0) && a2 == T(0) && a3 == T(0)) continue;
      T* NPPRO_RESTRICT tq = tb[q];
      for (Index c = 0; c < b; ++c) {
        tq[c] = (((tq[c] + a0 * z0[c]) + a1 * z1[c]) + a2 * z2[c]) + a3 * z3[c];
      }
    }
  }
  for (; r < nF; ++r) {
    const T* zr = zb[r];
    for (Index q = 0; q < K0; ++q) {
      const T x = W[r][n1 + q];
      if (x == T(0)) continue;
      T* NPPRO_RESTRICT tq = tb[q];
      for (Index c = 0; c < b; ++c) tq[c] += x * zr[c];
    }
  }
  us_solve_t(RS, tb, K0, b);
}

// block_y and block_s for a few rows, one after the other: the same bits, and faster, because the
// loops run along a vector and not over the few columns of the block.
template <class A_>
void rows_alone(const Workspace<A_>& w, const std::int32_t* cand, Index K0, Index b, Index nF,
                bool hm) {
  auto *y = w.rb.data, *s = w.cb.data;  // free until block_residual
  const auto W = read_only(w.W);
  for (Index c = 0; c < b; ++c) {
    data::row_gather(w.A, cand[c], w.perm, nF, y);
    if (hm) kernels::trsv_unit_t(W, nF, y);
    kernels::gemv_xt(W, nF, K0, static_cast<const typename A_::Entry*>(y), s);
    kernels::trsv_unit_t(read_only(w.RS), K0, s);
    for (Index r = 0; r < nF; ++r) w.zb[r][c] = y[r];
    for (Index q = 0; q < K0; ++q) w.tb[q][c] = s[q];
  }
}

// The Schur complement Y'D^-1 Y - S'D_S^-1 S of the block (upper triangle of sb), and |z|^2.
template <class T>
void block_schur(Matrix<const T> W, Matrix<const T> RS, Matrix<const T> zb, Matrix<const T> tb,
                 Matrix<T> sb, T* znorm2, Index K0, Index b, Index nF, bool hm) {
  for (Index c = 0; c < b; ++c) {
    for (Index c2 = c; c2 < b; ++c2) sb[c][c2] = T(0);
  }
  for (Index r = 0; r < nF; ++r) {
    const double dinv = hm ? 1.0 / wide(W[r][r]) : 1.0;
    const T* z = zb[r];
    for (Index c = 0; c < b; ++c) {
      const double zc = wide(z[c]) * dinv;
      if (zc == 0.0) continue;
      T* NPPRO_RESTRICT s = sb[c];
      for (Index c2 = c; c2 < b; ++c2) s[c2] = static_cast<T>(wide(s[c2]) + zc * wide(z[c2]));
    }
  }
  for (Index c = 0; c < b; ++c) znorm2[c] = sb[c][c];
  for (Index q = 0; q < K0; ++q) {
    const double dinv = 1.0 / wide(RS[q][q]);
    const T* t = tb[q];
    for (Index c = 0; c < b; ++c) {
      const double tc = wide(t[c]) * dinv;
      if (tc == 0.0) continue;
      T* NPPRO_RESTRICT s = sb[c];
      for (Index c2 = c; c2 < b; ++c2) s[c2] = static_cast<T>(wide(s[c2]) - tc * wide(t[c2]));
    }
  }
}

constexpr std::int32_t LEFT = -1;  // acc of a column that is still a candidate

// The column left with the largest relative pivot, or the first one left; b if there is none.
template <class T>
Index next_pivot(const T* res2, const T* znorm2, const std::int32_t* acc, Index b, bool pivot) {
  Index best = b;
  T ratio = T(0);
  for (Index c = 0; c < b; ++c) {
    if (acc[c] != LEFT || !(znorm2[c] > T(0))) continue;
    const T rc = res2[c] / znorm2[c];
    if (best == b || (pivot && rc > ratio)) {
      best = c;
      ratio = rc;
    }
  }
  return best;
}

// Pivoted LDL' of the block's Schur complement sb, at most budget columns. acc[c]: the order of
// acceptance from 1. False: a pivot lost half of its digits, and a difference cannot decide.
template <class T>
bool block_ldl(Matrix<T> sb, const T* znorm2, T* res2, std::int32_t* acc, Index b, Index budget,
               bool pivot) {
  const double half = kernels::half_digits(kernels::machine_eps<T>());
  const auto at = [&](Index i, Index j) -> T& { return sb[std::min(i, j)][std::max(i, j)]; };
  for (Index c = 0; c < b; ++c) acc[c] = LEFT;
  for (Index accepted = 0; accepted < budget;) {
    for (Index x = 0; x < b; ++x) res2[x] = sb[x][x];
    const Index c = next_pivot(res2, znorm2, acc, b, pivot);
    if (c == b) break;
    const T piv = res2[c];
    if (!(wide(piv) >= half * wide(znorm2[c]))) return false;
    acc[c] = static_cast<std::int32_t>(++accepted);
    const double inv = 1.0 / wide(piv);
    for (Index x = 0; x < b; ++x) {  // S_xy -= S_cx S_cy / d
      if (acc[x] >= 0) continue;
      const T sx = at(c, x);
      if (sx == T(0)) continue;
      const double lx = wide(sx) * inv;
      for (Index y = x; y < b; ++y) {
        if (acc[y] < 0) sb[x][y] = static_cast<T>(wide(sb[x][y]) - lx * wide(at(c, y)));
      }
    }
    for (Index x = 0; x < b; ++x) {  // row c becomes the row of U_S
      if (acc[x] < 0) at(c, x) = static_cast<T>(wide(at(c, x)) * inv);
    }
  }
  return true;
}

// cb = U_S^-1 D_S^-1 cb
template <class T>
void x_solve(Matrix<const T> RS, Matrix<T> cb, Index K0, Index b) {
  for (Index q = 0; q < K0; ++q) {
    const double inv = 1.0 / wide(RS[q][q]);
    for (Index c = 0; c < b; ++c) cb[q][c] = static_cast<T>(wide(cb[q][c]) * inv);
  }
  for (Index q = K0 - 1; q >= 0; --q) {
    T* NPPRO_RESTRICT cq = cb[q];
    for (Index q2 = q + 1; q2 < K0; ++q2) {
      const T v = RS[q][q2];
      if (v == T(0)) continue;
      const T* NPPRO_RESTRICT c2 = cb[q2];
      for (Index c = 0; c < b; ++c) cq[c] -= v * c2[c];
    }
  }
}

// rb -= X cb
template <class T>
void x_subtract(Matrix<const T> W, Matrix<T> rb, Matrix<const T> cb, Index K0, Index b, Index nF) {
  for (Index r = 0; r < nF; ++r) {
    T* NPPRO_RESTRICT rr = rb[r];
    const T* x = W[r] + W.rows;
    for (Index q = 0; q < K0; ++q) {
      if (x[q] == T(0)) continue;
      const T* NPPRO_RESTRICT cq = cb[q];
      for (Index c = 0; c < b; ++c) rr[c] -= x[q] * cq[c];
    }
  }
}

// The residuals of the block's columns D^-1 y against X, in rb, by corrected seminormal equations.
// res2: their squared norms, the pivots as sums of squares. znorm2: those of the columns.
template <class T>
void block_residual(Matrix<const T> W, Matrix<const T> RS, Matrix<const T> zb, Matrix<T> tb,
                    Matrix<T> rb, Matrix<T> cb, T* NPPRO_RESTRICT znorm2, T* NPPRO_RESTRICT res2,
                    Index K0, Index b, Index nF, bool hm) {
  const Index n1 = W.rows;
  const auto weight = [&](Index r) { return hm ? wide(W[r][r]) : 1.0; };
  for (Index c = 0; c < b; ++c) znorm2[c] = T(0);
  for (Index r = 0; r < nF; ++r) {
    const double dr = weight(r);
    const T* zr = zb[r];
    T* rr = rb[r];
    for (Index c = 0; c < b; ++c) {
      const double x = wide(zr[c]) / dr;
      rr[c] = static_cast<T>(x);
      znorm2[c] = static_cast<T>(wide(znorm2[c]) + dr * x * x);
    }
  }
  if (K0 > 0) {
    for (Index q = 0; q < K0; ++q) {
      for (Index c = 0; c < b; ++c) cb[q][c] = tb[q][c];
    }
    x_solve(RS, cb, K0, b);
    x_subtract(W, rb, read_only(cb), K0, b, nF);
    for (Index q = 0; q < K0; ++q) {  // the correction: U_S^-T X'D r
      for (Index c = 0; c < b; ++c) cb[q][c] = T(0);
    }
    for (Index r = 0; r < nF; ++r) {
      const double dr = weight(r);
      const T* NPPRO_RESTRICT rr = rb[r];
      const T* x = W[r] + n1;
      for (Index q = 0; q < K0; ++q) {
        if (x[q] == T(0)) continue;
        const double xd = wide(x[q]) * dr;
        T* NPPRO_RESTRICT cq = cb[q];
        for (Index c = 0; c < b; ++c) cq[c] = static_cast<T>(wide(cq[c]) + xd * wide(rr[c]));
      }
    }
    us_solve_t(RS, cb, K0, b);
    for (Index q = 0; q < K0; ++q) {
      for (Index c = 0; c < b; ++c) tb[q][c] += cb[q][c];
    }
    x_solve(RS, cb, K0, b);
    x_subtract(W, rb, read_only(cb), K0, b, nF);
  }
  for (Index c = 0; c < b; ++c) res2[c] = T(0);
  for (Index r = 0; r < nF; ++r) {
    const double dr = weight(r);
    const T* rr = rb[r];
    for (Index c = 0; c < b; ++c) {
      res2[c] = static_cast<T>(wide(res2[c]) + dr * wide(rr[c]) * wide(rr[c]));
    }
  }
}

// Project the columns x of rb with mask[x] = 1 on the accepted column a.
template <class T>
void block_project(Matrix<const T> W, Matrix<T> rb, Matrix<T> sb, T* NPPRO_RESTRICT res2,
                   const T* NPPRO_RESTRICT mask, T* NPPRO_RESTRICT lx, Index a, Index b, Index nF,
                   bool hm) {
  for (Index x = 0; x < b; ++x) lx[x] = T(0);
  for (Index r = 0; r < nF; ++r) {
    const double dr = hm ? wide(W[r][r]) : 1.0;
    const T* NPPRO_RESTRICT rr = rb[r];
    const double ra = wide(rr[a]) * dr;
    if (ra == 0.0) continue;
    for (Index x = 0; x < b; ++x) lx[x] = static_cast<T>(wide(lx[x]) + ra * wide(rr[x]));
  }
  const double inv = 1.0 / wide(sb[a][a]);
  for (Index x = 0; x < b; ++x) {
    lx[x] = static_cast<T>(wide(lx[x]) * (inv * wide(mask[x])));
    sb[a][x] += lx[x];
  }
  for (Index r = 0; r < nF; ++r) {  // rows where column a is zero do not change
    T* NPPRO_RESTRICT rr = rb[r];
    const T ra = rr[a];
    if (ra == T(0)) continue;
    const double dr = hm ? wide(W[r][r]) : 1.0;
    for (Index x = 0; x < b; ++x) {
      const T old = rr[x];
      const T v = old - lx[x] * ra;
      rr[x] = v;
      res2[x] = static_cast<T>(wide(res2[x]) + dr * wide(v * v - old * old) * wide(mask[x]));
    }
  }
}

// Write the accepted column c of the block into the factor, in its order of acceptance. sym: sb is
// the upper triangle of block_ldl.
template <class A_>
void write_column(const Workspace<A_>& w, const std::int32_t* acc, const std::int32_t* cand,
                  Index K0, Index c, Index b, bool hm, bool sym) {
  const Index at = K0 + acc[c] - 1;
  const std::int32_t row = cand[c];
  for (Index r = 0; r < w.cnt[NF]; ++r) {
    w.W[r][w.n1 + at] = hm ? w.zb[r][c] / w.W[r][r] : w.zb[r][c];
  }
  for (Index q = 0; q < K0; ++q) w.RS[q][at] = w.tb[q][c] / w.RS[q][q];
  for (Index x = 0; x < b; ++x) {
    if (acc[x] <= 0 || acc[x] >= acc[c]) continue;
    w.RS[K0 + acc[x] - 1][at] = sym ? w.sb[std::min(x, c)][std::max(x, c)] : w.sb[x][c];
  }
  w.RS[at][at] = w.sb[c][c];
  w.rows[at] = row;
  w.rpos[row] = static_cast<std::int32_t>(at);
  w.dep[row] = DEP_NONE;
  w.cnt[K] = at + 1;
}

// |a_j|^2 over the free variables.
template <class A_>
double row_norm2(const A_& A, Index j, const std::int32_t* perm, Index nF) {
  double total = 0.0;
  data::load_row(A, j);
  for (Index r = 0; r < nF; ++r) {
    const double v = wide(data::loaded(A, j, perm[r]));
    total += v * v;
  }
  data::unload_row(A, j);
  return total;
}

// Whether row j moves with the direction w.d of that length by more than rounding: of its own
// terms, or of the length. (Where the direction is 0, all of it is rounding.)
template <class A_>
bool moves(const Workspace<A_>& w, Index j, double noise, double length) {
  const Index nF = w.cnt[NF];
  const auto moved = data::row_dot_gather_abs(w.A, j, w.perm, w.d, nF);
  const double s = std::abs(wide(moved.s));
  if (s <= noise * wide(moved.size)) return false;
  return s > noise * std::sqrt(row_norm2(w.A, j, w.perm, nF)) * length;
}

// Pivoted Gram-Schmidt of the block's residuals: insert the rows that differ from the others by
// more than rounding and more than sqrt(eps) of their length. acc[c]: the order of acceptance from
// 1, or 0 for a dependent row.
template <class A_>
void block_careful(const Workspace<A_>& w, std::int32_t* acc, const std::int32_t* cand, Index K0,
                   Index b, Index budget, bool pivot, bool hm) {
  using T = typename A_::Entry;
  const auto W = read_only(w.W);
  const Index nF = w.cnt[NF];
  T *znorm2 = w.u, *res2 = w.t;
  block_residual(W, read_only(w.RS), read_only(w.zb), w.tb, w.rb, w.cb, znorm2, res2, K0, b, nF,
                 hm);
  T *s = w.cb.data, *mask = s + w.p, *lx = mask + b;
  T* cleaned = lx + b;  // the pivot after its last projection on every row
  T *least = cleaned + b, *x = w.w;
  const double noise = noise_of(W, nF, hm);
  const double half = kernels::half_digits(kernels::machine_eps<T>());
  double dmax = hm ? 0.0 : 1.0;
  if (hm) {
    for (Index r = 0; r < nF; ++r) dmax = std::max(dmax, wide(W[r][r]));
  }
  for (Index c = 0; c < b; ++c) {
    acc[c] = LEFT;
    cleaned[c] = znorm2[c];
    const double near = kernels::machine_eps<T>() * row_norm2(w.A, cand[c], w.perm, nF) / dmax;
    least[c] = static_cast<T>(std::max(noise * noise * wide(znorm2[c]), near));
    for (Index c2 = 0; c2 < b; ++c2) w.sb[c][c2] = T(0);
  }
  Index accepted = 0;
  while (accepted < budget && K0 + accepted < nF) {
    const Index c = next_pivot(res2, znorm2, acc, b, pivot);
    if (c == b) break;
    const Index kk = K0 + accepted;
    if (res2[c] > least[c] && wide(res2[c]) < half * wide(cleaned[c])) {
      for (Index r = 0; r < nF; ++r) x[r] = w.rb[r][c];
      for (Index q = 0; q < kk; ++q) s[q] = T(0);
      res2[c] = static_cast<T>(clean(w, x, s, kk, hm, wide(least[c])));
      cleaned[c] = res2[c];
      for (Index r = 0; r < nF; ++r) w.rb[r][c] = x[r];
      for (Index q = 0; q < K0; ++q) w.tb[q][c] += s[q];
      for (Index c2 = 0; c2 < b; ++c2) {
        if (acc[c2] <= 0) continue;
        const Index q = K0 + acc[c2] - 1;
        w.sb[c2][c] += s[q] / w.RS[q][q];
      }
    }
    if (!(res2[c] > least[c])) {
      acc[c] = 0;
      continue;
    }
    acc[c] = static_cast<std::int32_t>(++accepted);
    w.sb[c][c] = res2[c];
    write_column(w, acc, cand, K0, c, b, hm, false);
    for (Index c2 = 0; c2 < b; ++c2) mask[c2] = acc[c2] < 0 ? T(1) : T(0);
    block_project(W, w.rb, w.sb, res2, mask, lx, c, b, nF, hm);
  }
}

// Write into w.d a direction that moves no row of the factor: fixed numbers without a pattern,
// projected. Returns its length.
template <class A_>
double still(const Workspace<A_>& w, bool hm) {
  using T = typename A_::Entry;
  const Index nF = w.cnt[NF];
  T* s = w.cb.data;
  for (Index q = 0; q < w.cnt[K]; ++q) s[q] = T(0);
  for (Index r = 0; r < nF; ++r) {
    w.d[r] = static_cast<T>(2.0 * kernels::scattered(w.perm[r]) - 1.0);
  }
  clean(w, w.d, s, w.cnt[K], hm, 0.0);
  if (hm) kernels::trsv_unit(read_only(w.W), nF, w.d);
  return std::sqrt(norm2(read_only(w.W), w.d, nF, false));
}

// ------------------------------------------------------------------------- the rows that enter

enum class Rows {
  kept,       // of the factor before a rebuild, in their order (w.order)
  fresh,      // that became active: largest relative pivot first
  dependent,  // found dependent: the same
};

// Whether a column that block_ldl left over (acc < 0) is not that of a dependent row, now that the
// accepted ones are in the factor.
template <class A_>
bool rest_moves(const Workspace<A_>& w, const std::int32_t* acc, const std::int32_t* cand, Index b,
                double noise, bool hm) {
  if (w.cnt[K] >= w.cnt[NF]) return false;
  const double length = still(w, hm);
  for (Index c = 0; c < b; ++c) {
    if (acc[c] < 0 && moves(w, cand[c], noise, length)) return true;
  }
  return false;
}

// Insert one class of candidate rows, ROW_BLOCK at a time. count: the entries of w.order that
// Rows::kept looks at. Returns the number that joined, at most budget.
template <class A_>
Index add_rows(const Workspace<A_>& w, bool hm, Rows kind, Index budget, Index count = 0) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index nF = w.cnt[NF];
  const Matrix<const T> W = read_only(w.W), RS = read_only(w.RS);
  const Matrix<const T> zb = read_only(w.zb), tb = read_only(w.tb);
  const double noise = noise_of(W, nF, hm);
  std::int32_t *cand = w.block, *acc = w.block + ROW_BLOCK;
  const bool pivot = kind != Rows::kept;
  const Index end = kind == Rows::kept ? count : w.m;
  const Index before = w.cnt[K];
  Index known = 0;  // rows known to be dependent on the face before
  double length = 0.0;
  Index idx = 0;
  while (idx < end && w.cnt[K] - before < budget) {
    const Index K0 = w.cnt[K];
    const Index room = std::max(Index{1}, std::min(ROW_BLOCK, w.p - K0));
    Index b = 0;  // the next block of candidates
    while (idx < end && b < room) {
      const Index j = kind == Rows::kept ? w.order[idx] : idx;
      ++idx;
      if (!row_active(w.ws[n1 + j]) || w.rpos[j] >= 0) continue;
      if (pivot && wants_factor(w.ws[n1 + j], w.dep[j]) != (kind == Rows::fresh)) continue;
      if (nF <= K0) {  // the rows of the factor span every direction
        reject(w.dep[j]);
        continue;
      }
      if (w.dep[j] != DEP_NONE && ++known > 1) {  // a single one costs less by itself
        if (known == 2) length = still(w, hm);
        if (!moves(w, j, noise, length)) {
          reject(w.dep[j]);
          continue;
        }
      }
      cand[b++] = static_cast<std::int32_t>(j);
    }
    if (b == 0) break;
    if (b <= ROW_BLOCK / 2) {
      rows_alone(w, cand, K0, b, nF, hm);
    } else {
      block_y(w.A, W, w.zb, w.perm, cand, b, nF, hm);
      block_s(W, RS, zb, w.tb, K0, b, nF);
    }
    block_schur(W, RS, zb, tb, w.sb, w.u, K0, b, nF, hm);
    const Index left = budget - (K0 - before);
    const bool done = block_ldl(w.sb, w.u, w.t, acc, b, left, pivot);
    for (Index a = 1; a <= b; ++a) {
      for (Index c = 0; c < b; ++c) {
        if (acc[c] == a) write_column(w, acc, cand, K0, c, b, hm, true);
      }
    }
    if (!done && rest_moves(w, acc, cand, b, noise, hm)) {  // the block again, on residuals
      for (Index q = K0; q < w.cnt[K]; ++q) w.rpos[w.rows[q]] = -1;
      w.cnt[K] = K0;
      block_careful(w, acc, cand, K0, b, left, pivot, hm);
    }
    for (Index c = 0; c < b; ++c) {
      if (acc[c] <= 0) reject(w.dep[cand[c]]);
    }
  }
  return w.cnt[K] - before;
}

template <class A_>
void count_updates(const Workspace<A_>& w, Index updates) {
  w.cnt[workspace::UPDATES] += updates;
}

// ------------------------------------------------------------------------- the four operations

// Row j left the factor. If it was released, it takes up its exact activity.
template <class A_>
void left(const Workspace<A_>& w, Index j) {
  using T = typename A_::Entry;
  if (row_active(w.ws[w.n1 + j])) return;
  w.y[j] = static_cast<T>(data::row_dot(w.A, j, w.x, w.n1));
}

// Release every factor row whose code is no longer active. Returns their number.
template <class A_>
Index remove_rows(const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index kk0 = w.cnt[K];
  std::int32_t* keep = w.order;
  Index kk = kk0;
  for (Index q = kk0 - 1; q >= 0; --q) {
    keep[q] = row_active(w.ws[n1 + w.rows[q]]) ? 1 : 0;
    if (keep[q] != 0) continue;
    kernels::dyadic_delete(w.RS, q, kk, w.RS, 0, 0);
    --kk;
  }
  const Index removed = kk0 - kk;
  if (removed == 0) return 0;
  count_updates(w, removed);
  for (Index r = 0; r < w.cnt[NF]; ++r) {
    T* x = w.W[r] + n1;
    Index a = 0;
    for (Index q = 0; q < kk0; ++q) {
      if (keep[q] != 0) x[a++] = x[q];
    }
  }
  std::int32_t a = 0;
  for (Index q = 0; q < kk0; ++q) {
    const std::int32_t j = w.rows[q];
    if (keep[q] != 0) {
      w.rows[a] = j;
      w.rpos[j] = a++;
    } else {
      w.rpos[j] = -1;
      left(w, j);
    }
  }
  w.cnt[K] = kk;
  return removed;
}

// Take g xx' out of the Schur complement; false, and no change, if too few digits are left.
template <class A_>
bool schur_loses(const Workspace<A_>& w, const typename A_::Entry* x, double g) {
  const Index kk = w.cnt[K];
  if (kk == 0 || g == 0.0) return true;
  const double tau2 = kernels::half_digits(kernels::machine_eps<typename A_::Entry>());
  return kernels::dyadic_remove_row(w.RS, kk, x, kk, g, w.u, w.v, tau2) > 0.0;
}

// Variable i becomes active: it leaves the free set.
template <class H_, class A_>
Code fix_var(const H_& H, const Workspace<A_>& w, Index i) {
  using T = typename A_::Entry;
  const Index nF = w.cnt[NF];
  const Index kk = w.cnt[K];
  const Index n1 = w.n1;
  const Index p = 0 <= i && i < n1 ? w.pos[i] : -1;
  if (p < 0) return INVALID;
  T* t = w.t;
  double g = 1.0;
  if (metric::rows(H) > 0) {
    g = kernels::dyadic_delete(w.W, p, nF, w.W, n1, n1 + kk);
    for (Index q = 0; q < kk; ++q) t[q] = w.W[nF - 1][n1 + q];
  } else {
    for (Index q = 0; q < kk; ++q) t[q] = w.W[p][n1 + q];
    for (Index r = p; r < nF - 1; ++r) {
      for (Index q = 0; q < kk; ++q) w.W[r][n1 + q] = w.W[r + 1][n1 + q];
    }
  }
  for (Index r = p; r < nF - 1; ++r) {
    w.perm[r] = w.perm[r + 1];
    w.pos[w.perm[r]] = static_cast<std::int32_t>(r);
  }
  w.pos[i] = -1;
  w.cnt[NF] = nF - 1;
  count_updates(w, 1);
  return schur_loses(w, t, g) ? OK : BREAKDOWN;
}

// Variable i is released: append it to the free set.
template <class H_, class A_>
Code free_var(const H_& H, const Workspace<A_>& w, Index i, double rho) {
  using T = typename A_::Entry;
  const bool hm = metric::rows(H) > 0;
  const Matrix<T> W = w.W;
  const Index nF = w.cnt[NF];
  const Index kk = w.cnt[K];
  const Index n1 = w.n1;
  if (i < 0 || i >= n1 || w.pos[i] >= 0 || nF >= n1 || (hm && i >= metric::rows(H))) {
    return INVALID;
  }
  T* t = w.t;
  T* last = W[nF];
  double g = 1.0;
  if (hm) {
    T* u = w.tmp;  // D times the new column of U
    for (Index r = 0; r < nF; ++r) u[r] = static_cast<T>(metric::entry(H, w.perm[r], i));
    kernels::trsv_unit_t(read_only(W), nF, u);
    const double d0 = wide(metric::entry(H, i, i)) + rho;
    double uu = 0.0;
    for (Index r = 0; r < nF; ++r) uu += wide(u[r] * u[r] / W[r][r]);
    g = metric::join_pivot(H, i, w.perm, nF, read_only(W), u, rho, d0 - uu);
    const double floor = metric::rank_floor(H, kernels::machine_eps<T>());
    if (!(d0 > 0.0 && g > floor * d0)) return BREAKDOWN;
    kernels::gemv_xt(read_only(W), nF, kk, u, t);
    for (Index r = 0; r < nF; ++r) W[r][nF] = u[r] / W[r][r];
    last[nF] = static_cast<T>(g);
    for (Index q = 0; q < kk; ++q) {
      t[q] = static_cast<T>(wide(data::entry(w.A, w.rows[q], i) - t[q]) / g);
    }
  } else {
    for (Index q = 0; q < kk; ++q) t[q] = data::entry(w.A, w.rows[q], i);
  }
  for (Index q = 0; q < kk; ++q) last[n1 + q] = t[q];
  w.perm[nF] = static_cast<std::int32_t>(i);
  w.pos[i] = static_cast<std::int32_t>(nF);
  w.cnt[NF] = nF + 1;
  if (kk > 0) kernels::dyadic_add_row(w.RS, kk, t, kk, g);
  count_updates(w, 1);
  return OK;
}

// Follow the change H + g vv' of the metric (v by variable, g of either sign).
template <class A_>
Code change_metric(const Workspace<A_>& w, const typename A_::Entry* v, double g) {
  using T = typename A_::Entry;
  const Index n1 = w.n1;
  const Index nF = w.cnt[NF];
  const Index kk = w.cnt[K];
  T *row = w.vslack, *rest = w.mu;  // scratch between solves
  for (Index r = 0; r < nF; ++r) row[r] = v[w.perm[r]];
  for (Index r = nF; r < n1 + kk; ++r) row[r] = T(0);
  if (g > 0.0) {
    const double weight = kernels::dyadic_add_row(w.W, nF, row, n1 + kk, g);
    for (Index q = 0; q < kk; ++q) w.t[q] = row[n1 + q];
    return schur_loses(w, w.t, weight) ? OK : BREAKDOWN;
  }
  const double alpha2 = kernels::dyadic_remove_row(w.W, nF, row, n1 + kk, -g, rest, w.w,
                                                   kernels::half_digits(kernels::machine_eps<T>()));
  if (alpha2 == 0.0) return BREAKDOWN;
  for (Index q = 0; q < kk; ++q) w.t[q] = rest[n1 + q];
  if (kk > 0) kernels::dyadic_add_row(w.RS, kk, w.t, kk, -g / alpha2);
  return OK;
}

// ------------------------------------------------------------------------------ the whole face

// Rebuild the factor for the face given by w.ws.
template <class H_, class A_>
Code reset(const H_& H, const Workspace<A_>& w, double rho) {
  const bool hm = metric::rows(H) > 0;
  const Index kept = w.cnt[K];  // the rows of the factor go in first, in their order
  for (Index q = 0; q < kept; ++q) w.order[q] = w.rows[q];
  forget_measured(w);
  for (Index i = 0; i < w.n1; ++i) w.pos[i] = -1;
  for (Index j = 0; j < w.m; ++j) w.rpos[j] = -1;
  std::int32_t nF = 0;
  for (Index i = 0; i < w.n1; ++i) {
    if (w.ws[i] != FREE) continue;
    if (hm && i >= metric::rows(H)) {
      w.cnt[NF] = 0;
      w.cnt[K] = 0;
      return INVALID;
    }
    w.perm[nF] = static_cast<std::int32_t>(i);
    w.pos[i] = nF++;
  }
  w.cnt[NF] = nF;
  w.cnt[K] = 0;
  w.cnt[workspace::EV_FACTORIZATIONS] += 1;
  if (hm && metric::ldl_inplace(H, w.perm, nF, rho, w.W) != 0) return BREAKDOWN;
  const Index all = w.m + 1;
  add_rows(w, hm, Rows::kept, all, kept);
  add_rows(w, hm, Rows::fresh, all);
  add_rows(w, hm, Rows::dependent, all);
  for (Index q = 0; q < kept; ++q) {
    if (w.rpos[w.order[q]] < 0) left(w, w.order[q]);
  }
  w.cnt[workspace::REFACTS] += 1;
  return OK;
}

// Move the factor to the face given by w.ws: by updates, or by reset if they are many or fail.
template <class H_, class A_>
Code transition(const H_& H, const Workspace<A_>& w, double rho) {
  const bool hm = metric::rows(H) > 0;
  const Index n1 = w.n1;
  Index changes = 0;
  for (Index i = 0; i < n1; ++i) {
    if ((w.ws[i] == FREE) != (w.pos[i] >= 0)) ++changes;
  }
  for (Index j = 0; j < w.m; ++j) {
    const std::int8_t code = w.ws[n1 + j];
    if (w.rpos[j] >= 0 ? !row_active(code) : wants_factor(code, w.dep[j])) ++changes;
  }
  if (changes == 0) return OK;
  if (changes > std::max((w.cnt[NF] + w.cnt[K]) / 4, std::int64_t{1})) return reset(H, w, rho);
  Index grown = remove_rows(w);  // and variables freed: each may make a dependent row independent
  for (Index i = 0; i < n1; ++i) {
    if (w.ws[i] != FREE && w.pos[i] >= 0 && fix_var(H, w, i) != OK) {
      return reset(H, w, rho);
    }
  }
  for (Index i = 0; i < n1; ++i) {
    if (w.ws[i] != FREE || w.pos[i] >= 0) continue;
    if (free_var(H, w, i, rho) != OK) return reset(H, w, rho);
    ++grown;
  }
  if (grown > 0) forget_measured(w);
  count_updates(w, add_rows(w, hm, Rows::fresh, w.m + 1));
  if (grown > 0) count_updates(w, add_rows(w, hm, Rows::dependent, grown));
  return OK;
}

// -------------------------------------------------------------------- solves with the factor

// First pass over W: y = U^-T ww, with X'y into lam, and ww = D^-1 y.
template <class T>
void forward(Matrix<const T> W, T* NPPRO_RESTRICT ww, T* NPPRO_RESTRICT lam, Index nF, Index kk,
             bool hm) {
  const Index x0 = W.rows;
  for (Index q = 0; q < kk; ++q) lam[q] = T(0);
  Index i = 0;
  for (; i + 3 < nF; i += 4) {
    if (hm) kernels::substitute_four(W, i, nF, ww);
    kernels::add_four_rows(W[i] + x0, W[i + 1] + x0, W[i + 2] + x0, W[i + 3] + x0,
                           static_cast<const T*>(ww + i), kk, lam);
    if (!hm) continue;
    for (Index r = i; r < i + 4; ++r) ww[r] = ww[r] / W[r][r];
  }
  for (; i < nF; ++i) {
    const T wi = ww[i];
    const T* NPPRO_RESTRICT row = W[i];
    const T* NPPRO_RESTRICT x = row + x0;
    if (hm) {
      for (Index j = i + 1; j < nF; ++j) ww[j] -= row[j] * wi;
    }
    for (Index q = 0; q < kk; ++q) lam[q] += x[q] * wi;
    if (hm) ww[i] = wi / row[i];
  }
}

// Second pass: d = D^-1 y - X lam, and X'D d into t.
template <class T>
void project(Matrix<const T> W, const T* ww, const T* NPPRO_RESTRICT lam, T* d, T* NPPRO_RESTRICT t,
             Index nF, Index kk, bool hm) {
  const Index n1 = W.rows;
  for (Index q = 0; q < kk; ++q) t[q] = T(0);
  Index i = 0;
  for (; i + 3 < nF; i += 4) {  // four independent sums, each in its order
    const T *x0 = W[i] + n1, *x1 = W[i + 1] + n1, *x2 = W[i + 2] + n1, *x3 = W[i + 3] + n1;
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (Index q = 0; q < kk; ++q) {
      const T lq = lam[q];
      s[0] += wide(x0[q] * lq);
      s[1] += wide(x1[q] * lq);
      s[2] += wide(x2[q] * lq);
      s[3] += wide(x3[q] * lq);
    }
    for (Index c = 0; c < 4; ++c) {
      s[c] = wide(ww[i + c]) - s[c];
      d[i + c] = static_cast<T>(s[c]);
      if (hm) s[c] *= wide(W[i + c][i + c]);
    }
    for (Index q = 0; q < kk; ++q) {
      double tq = wide(t[q]) + wide(x0[q]) * s[0];
      tq += wide(x1[q]) * s[1];
      tq += wide(x2[q]) * s[2];
      t[q] = static_cast<T>(tq + wide(x3[q]) * s[3]);
    }
  }
  for (; i < nF; ++i) {
    const T* x = W[i] + n1;
    double s = 0.0;
    for (Index q = 0; q < kk; ++q) s += wide(x[q] * lam[q]);
    double di = wide(ww[i]) - s;
    d[i] = static_cast<T>(di);
    if (hm) di *= wide(W[i][i]);
    for (Index q = 0; q < kk; ++q) t[q] = static_cast<T>(wide(t[q]) + wide(x[q]) * di);
  }
}

// Third pass: d = U^-1 (d - X t).
template <class T>
void backward(Matrix<const T> W, T* d, const T* t, Index nF, Index kk, bool hm) {
  for (Index i = nF - 1; i >= 0; --i) {
    const T* row = W[i];
    const T* x = row + W.rows;
    double xt = 0.0;
    for (Index q = 0; q < kk; ++q) xt += wide(x[q] * t[q]);
    double s = kk > 0 ? wide(d[i]) - xt : wide(d[i]);
    if (hm) {
      for (Index j = i + 1; j < nF; ++j) s -= wide(row[j] * d[j]);
    }
    d[i] = static_cast<T>(s);
  }
}

// The multipliers of the rows in the factor for the gradient -w.w on the free variables, into
// w.lam, and with them w.d and w.dy, from which backward() makes the direction. False: a projection
// did not halve the error of the one before, so the factor does not fit its rows any more.
template <class A_>
bool solve_multipliers(const Workspace<A_>& w, bool hm) {
  using T = typename A_::Entry;
  const Matrix<const T> W = read_only(w.W), RS = read_only(w.RS);
  const Index nF = w.cnt[NF];
  const Index kk = w.cnt[K];
  T *ww = w.w, *lam = w.lam, *t = w.dy;  // dy: scratch of size m >= kk
  forward(W, ww, lam, nF, kk, hm);
  if (kk == 0) {
    for (Index i = 0; i < nF; ++i) w.d[i] = ww[i];
    return true;
  }
  const double eps = kernels::machine_eps<T>();
  const double noise2 = (settings::ROUNDING * eps) * (settings::ROUNDING * eps);
  const double whole = norm2(W, ww, nF, hm);
  double last = kernels::ldl_solve(RS, kk, lam);
  project(W, ww, lam, w.d, t, nF, kk, hm);
  double taken = kernels::ldl_solve(RS, kk, t);  // the second projection
  for (Index q = 0; q < kk; ++q) lam[q] += t[q];
  while (taken < last / GAIN2 && taken * (taken / last) > noise2 * eps * whole &&
         taken * (taken / last) > noise2 * norm2(W, w.d, nF, hm)) {
    project(W, w.d, t, w.d, ww, nF, kk, hm);
    last = taken;
    taken = kernels::ldl_solve(RS, kk, ww);
    for (Index q = 0; q < kk; ++q) {
      t[q] = ww[q];
      lam[q] += t[q];
    }
  }
  if (taken < last / GAIN2) return true;
  // the repetitions stopped to help: at rounding of D^-1 y, or with half of the digits of d right?
  return taken <= std::max(noise2 * whole, kernels::half_digits(eps) * norm2(W, w.d, nF, hm));
}

// Correct w.lam by the free part of g + A'lam (w.tmp), which exact multipliers would not have. The
// old ones are kept in w.u. Overwrites w.d.
template <class H_, class A_>
void correct_multipliers(const H_& H, const Workspace<A_>& w) {
  const Index kk = w.cnt[K];
  for (Index q = 0; q < kk; ++q) w.u[q] = w.lam[q];
  for (Index r = 0; r < w.cnt[NF]; ++r) w.w[r] = -w.tmp[w.perm[r]];
  solve_multipliers(w, metric::rows(H) > 0);
  for (Index q = 0; q < kk; ++q) w.lam[q] += w.u[q];
}

// g + A'lam by variable, into w.tmp.
template <class A_>
void reduced_gradient(const Workspace<A_>& w) {
  for (Index i = 0; i < w.n1; ++i) w.tmp[i] = w.g[i];
  data::add_scaled_rows(w.A, w.rows, static_cast<const typename A_::Entry*>(w.lam), w.cnt[K], w.n1,
                        w.tmp);
}

// The Newton direction on the face from the gradient w.g: w.d, w.hd by position, w.lam, and the
// reduced gradient. False: the factor does not fit its rows; the caller must reset it.
template <class H_, class A_>
bool newton_direction(const H_& H, const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const bool hm = metric::rows(H) > 0;
  const Index nF = w.cnt[NF];
  const Index kk = w.cnt[K];
  T *d = w.d, *hd = w.hd;
  for (Index r = 0; r < nF; ++r) w.w[r] = -w.g[w.perm[r]];
  const bool fits = solve_multipliers(w, hm);
  backward(read_only(w.W), d, static_cast<const T*>(w.dy), nF, kk, hm);
  reduced_gradient(w);
  for (Index r = 0; r < nF; ++r) hd[r] = hm ? T(0) - w.tmp[w.perm[r]] : d[r];
  return fits;
}

// What correction() found: every row is on its bound, the step that puts them there, or no step.
enum Onto : int { ON_ROWS = 0, STEP = 1, MISFIT = 2 };

// Write into w.d the step of least length in H that puts x onto the bounds of its active rows. It
// is repeated for what it leaves, as the projections of solve_multipliers: while its length at
// least halves. MISFIT: it stopped to, so the factor does not fit its rows.
template <class H_, class A_>
Onto correction(const H_& H, const Workspace<A_>& w) {
  using T = typename A_::Entry;
  const Matrix<const T> W = read_only(w.W), RS = read_only(w.RS);
  const Index nF = w.cnt[NF];
  const Index kk = w.cnt[K];
  const double eps = kernels::machine_eps<T>();
  T *miss = w.t, *lam = w.v, *part = w.w, *full = w.dv, *d = w.d;
  bool off = false;
  for (Index q = 0; q < kk; ++q) {
    const Index j = w.rows[q];
    const T b = w.ws[w.n1 + j] == UPPER ? w.ubA[j] : w.lbA[j];
    const auto row = data::row_dot_abs(w.A, j, w.x, w.n1, std::abs(b));
    miss[q] = static_cast<T>(wide(b) - row.s);
    if (wide(std::abs(miss[q])) > eps * wide(row.size)) off = true;
  }
  if (!off) return ON_ROWS;
  for (Index r = 0; r < nF; ++r) d[r] = T(0);
  for (Index i = 0; i < w.n1; ++i) full[i] = T(0);
  for (Index q = 0; q < kk; ++q) lam[q] = miss[q];
  double taken = kernels::ldl_solve(RS, kk, lam);
  const double whole = taken;
  while (true) {
    kernels::gemv_x(W, nF, kk, lam, part);
    if (metric::rows(H) > 0) kernels::trsv_unit(W, nF, part);
    for (Index r = 0; r < nF; ++r) {
      d[r] += part[r];
      full[w.perm[r]] = part[r];
    }
    for (Index q = 0; q < kk; ++q) {
      miss[q] = static_cast<T>(wide(miss[q]) - data::row_dot(w.A, w.rows[q], full, w.n1));
      lam[q] = miss[q];
    }
    const double last = taken;
    taken = kernels::ldl_solve(RS, kk, lam);
    if (!(taken < last / GAIN2)) return MISFIT;
    if (taken <= eps * whole) return STEP;
  }
}

// x += length d, for d by position; the free variables stay in their box. w.y is not updated.
template <class A_>
void shift(const Workspace<A_>& w, double length) {
  using T = typename A_::Entry;
  for (Index r = 0; r < w.cnt[NF]; ++r) {
    const Index i = w.perm[r];
    const T xi = static_cast<T>(wide(w.x[i]) + length * wide(w.d[r]));
    w.x[i] = std::min(std::max(xi, w.lb[i]), w.ub[i]);
  }
}

// Forget the factor: the next transition rebuilds it.
template <class A_>
void invalidate(const Workspace<A_>& w) {
  for (Index i = 0; i < w.n1; ++i) w.pos[i] = -1;
  for (Index j = 0; j < w.m; ++j) w.rpos[j] = -1;
  w.cnt[NF] = 0;
  w.cnt[K] = 0;
}

}  // namespace nppro::face
