"""Linear-algebra kernels of the face factor: speed against the memory bandwidth (ROADMAP M7).

Times the compiled kernels of ``nppro._core.kernels`` at the sizes of the MPC problems and
compares candidate variants that are *not* part of the package:

* dot-product kernels with four independent accumulators, and with ``fastmath``: tests whether
  the strict floating-point order of a dot product is what limits ``gemv_x`` / ``trsv_upper``;
* a right-looking Cholesky that applies the rank-1 updates of 4 or 8 pivot rows at once
  (fewer passes over the trailing triangle), the same operation count and the same rounding error.

Usage::

    python benchmarks/profile_kernels.py
"""

from __future__ import annotations

import math
import time

import numba
import numpy as np

from nppro._core import kernels as k

pc = time.perf_counter


def bench(f, *a, reps=15):
    f(*a)
    ts = []
    for _ in range(reps):
        t0 = pc()
        f(*a)
        ts.append(pc() - t0)
    return float(np.median(ts))


@numba.njit
def gemv_x_u4(W, nF, K, lam, out):
    c0 = W.shape[0]
    for r in range(nF):
        s0 = s1 = s2 = s3 = 0.0
        q = 0
        while q + 3 < K:
            s0 += W[r, c0 + q] * lam[q]
            s1 += W[r, c0 + q + 1] * lam[q + 1]
            s2 += W[r, c0 + q + 2] * lam[q + 2]
            s3 += W[r, c0 + q + 3] * lam[q + 3]
            q += 4
        while q < K:
            s0 += W[r, c0 + q] * lam[q]
            q += 1
        out[r] = (s0 + s1) + (s2 + s3)


@numba.njit
def trsv_upper_u4(M, n, b):
    for i in range(n - 1, -1, -1):
        s0 = s1 = s2 = s3 = 0.0
        j = i + 1
        while j + 3 < n:
            s0 += M[i, j] * b[j]
            s1 += M[i, j + 1] * b[j + 1]
            s2 += M[i, j + 2] * b[j + 2]
            s3 += M[i, j + 3] * b[j + 3]
            j += 4
        while j < n:
            s0 += M[i, j] * b[j]
            j += 1
        b[i] = (float(b[i]) - ((s0 + s1) + (s2 + s3))) / M[i, i]


@numba.njit(fastmath=True)
def gemv_x_fm(W, nF, K, lam, out):
    c0 = W.shape[0]
    for r in range(nF):
        s = 0.0
        for q in range(K):
            s += W[r, c0 + q] * lam[q]
        out[r] = s


@numba.njit(fastmath=True)
def trsv_upper_fm(M, n, b):
    for i in range(n - 1, -1, -1):
        s = float(b[i])
        for j in range(i + 1, n):
            s -= M[i, j] * b[j]
        b[i] = s / M[i, i]


@numba.njit
def chol4(H, perm, nF, rho, W):
    for i in range(nF):
        pi = perm[i]
        for j in range(i, nF):
            W[i, j] = H[pi, perm[j]]
        W[i, i] += rho
        for j in range(i):
            W[i, j] = 0.0
    i0 = 0
    while i0 < nF:
        i1 = min(i0 + 4, nF)
        for i in range(i0, i1):
            for p in range(i0, i):  # pending updates inside the block
                rpi = W[p, i]
                for j in range(i, nF):
                    W[i, j] -= rpi * W[p, j]
            piv = W[i, i]
            d0 = H[perm[i], perm[i]] + rho
            if not (d0 > 0.0 and piv > 1e-15 * d0):
                return i + 1
            rii = math.sqrt(piv)
            W[i, i] = rii
            for j in range(i + 1, nF):
                W[i, j] /= rii
        if i1 - i0 == 4:
            for kk in range(i1, nF):
                a0 = W[i0, kk]
                a1 = W[i0 + 1, kk]
                a2 = W[i0 + 2, kk]
                a3 = W[i0 + 3, kk]
                for j in range(kk, nF):
                    W[kk, j] -= (
                        a0 * W[i0, j] + a1 * W[i0 + 1, j] + a2 * W[i0 + 2, j] + a3 * W[i0 + 3, j]
                    )
        else:
            for kk in range(i1, nF):
                for p in range(i0, i1):
                    a = W[p, kk]
                    for j in range(kk, nF):
                        W[kk, j] -= a * W[p, j]
        i0 = i1
    return 0


@numba.njit
def chol8(H, perm, nF, rho, W):
    for i in range(nF):
        pi = perm[i]
        for j in range(i, nF):
            W[i, j] = H[pi, perm[j]]
        W[i, i] += rho
        for j in range(i):
            W[i, j] = 0.0
    i0 = 0
    while i0 < nF:
        i1 = min(i0 + 8, nF)
        for i in range(i0, i1):
            for p in range(i0, i):
                rpi = W[p, i]
                for j in range(i, nF):
                    W[i, j] -= rpi * W[p, j]
            piv = W[i, i]
            d0 = H[perm[i], perm[i]] + rho
            if not (d0 > 0.0 and piv > 1e-15 * d0):
                return i + 1
            rii = math.sqrt(piv)
            W[i, i] = rii
            for j in range(i + 1, nF):
                W[i, j] /= rii
        if i1 - i0 == 8:
            for kk in range(i1, nF):
                a0 = W[i0, kk]
                a1 = W[i0 + 1, kk]
                a2 = W[i0 + 2, kk]
                a3 = W[i0 + 3, kk]
                a4 = W[i0 + 4, kk]
                a5 = W[i0 + 5, kk]
                a6 = W[i0 + 6, kk]
                a7 = W[i0 + 7, kk]
                for j in range(kk, nF):
                    W[kk, j] -= (
                        a0 * W[i0, j]
                        + a1 * W[i0 + 1, j]
                        + a2 * W[i0 + 2, j]
                        + a3 * W[i0 + 3, j]
                        + a4 * W[i0 + 4, j]
                        + a5 * W[i0 + 5, j]
                        + a6 * W[i0 + 6, j]
                        + a7 * W[i0 + 7, j]
                    )
        else:
            for kk in range(i1, nF):
                for p in range(i0, i1):
                    a = W[p, kk]
                    for j in range(kk, nF):
                        W[kk, j] -= a * W[p, j]
        i0 = i1
    return 0


def kernels(nF: int, K: int) -> None:
    rng = np.random.default_rng(0)
    n1 = nF + 1
    W = rng.standard_normal((n1, n1 + K))
    for i in range(nF):
        W[i, i] = 5 + abs(W[i, i])
    lam = rng.standard_normal(K)
    out = np.zeros(nF)
    b = rng.standard_normal(nF)
    print(f"\n-- face factor with nF={nF}, K={K}")

    def rep(name, t, flops):
        print(f"   {name:<24}{t * 1e6:10.1f} us  {flops / t / 1e9:6.2f} GFlop/s")

    rep("gemv_x (dot, strict)", bench(k.gemv_x, W, nF, K, lam, out), 2 * nF * K)
    rep("gemv_x 4 accumulators", bench(gemv_x_u4, W, nF, K, lam, out), 2 * nF * K)
    rep("gemv_x fastmath", bench(gemv_x_fm, W, nF, K, lam, out), 2 * nF * K)
    rep("gemv_xt (axpy)", bench(k.gemv_xt, W, nF, K, b, np.zeros(K)), 2 * nF * K)
    rep("trsv_upper (dot)", bench(k.trsv_upper, W, nF, b.copy()), nF * nF)
    rep("trsv_upper 4 accumulators", bench(trsv_upper_u4, W, nF, b.copy()), nF * nF)
    rep("trsv_upper fastmath", bench(trsv_upper_fm, W, nF, b.copy()), nF * nF)
    rep("trsv_upper_t (axpy)", bench(k.trsv_upper_t, W, nF, b.copy()), nF * nF)


def cholesky(nF: int) -> None:
    rng = np.random.default_rng(0)
    n1 = nF + 1
    X = rng.standard_normal((n1, n1))
    H = X @ X.T / n1 + np.eye(n1)
    perm = rng.permutation(n1).astype(np.int64)
    ref = np.linalg.cholesky(H[np.ix_(perm[:nF], perm[:nF])] + 1e-3 * np.eye(nF)).T
    print(f"\n-- Cholesky of H[F,F] + rho I, nF={nF}")
    for name, f in (
        ("current", k.chol_inplace),
        ("rank-4 blocks", chol4),
        ("rank-8 blocks", chol8),
    ):
        W = np.zeros((n1, n1 + 8))
        t = bench(f, H, perm, nF, 1e-3, W, reps=7)
        err = np.abs(np.triu(W[:nF, :nF]) - ref).max()
        rate = nF**3 / 3 / t / 1e9
        print(f"   {name:<24}{t * 1e3:9.2f} ms  {rate:6.2f} GFlop/s  max|R-Rref| {err:.1e}")


if __name__ == "__main__":
    for size, rows in [(290, 215), (570, 400)]:
        kernels(size, rows)
    for size in (290, 570, 1000):
        cholesky(size)
