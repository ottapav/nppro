# ruff: noqa: D103, B023, E501  (experiment script: the lambdas run inside their iteration)
"""Time the numba kernels of nppro against their Rust ports (ROADMAP M10).

Build first: ``cargo build --release`` in this directory. Both versions do the same
arithmetic, so the results must agree bitwise; the script checks that.

    python experiments/rust_kernels/compare.py
"""

from __future__ import annotations

import ctypes
import time
from pathlib import Path

import numba
import numpy as np

from nppro._core import kernels

HERE = Path(__file__).resolve().parent
lib = ctypes.CDLL(str(HERE / "target/release/libnppro_kernels_bench.so"))
P = ctypes.c_void_p
U = ctypes.c_size_t
lib.bench_chol.argtypes = [P, U, ctypes.c_double, P, U, U]
lib.bench_chol.restype = U
lib.bench_delete.argtypes = [P, P, U, U, U, U, U, U, U]
lib.bench_gemv_x.argtypes = [P, U, U, U, U, P, P, U]
lib.bench_trsv_t.argtypes = [P, U, U, P, P, U]


def ptr(a: np.ndarray) -> int:
    return a.ctypes.data


@numba.njit(cache=False)
def nb_chol(H, perm, n, rho, W, reps):
    r = 0
    for _ in range(reps):
        r = kernels.chol_inplace(H, perm, n, rho, W)
    return r


@numba.njit(cache=False)
def nb_delete(src, W, p, n, xc0, xc1, reps):
    for _ in range(reps):
        W[:, :] = src
        kernels.delete_col_triu(W, p, n)
        kernels.givens_sweep(W, p, n - 1, n - 1, W, xc0, xc1)


@numba.njit(cache=False)
def nb_gemv_x(W, nF, K, lam, out, reps):
    for _ in range(reps):
        kernels.gemv_x(W, nF, K, lam, out)


@numba.njit(cache=False)
def nb_trsv_t(M, n, b0, b, reps):
    for _ in range(reps):
        b[:n] = b0
        kernels.trsv_upper_t(M, n, b)


def best(f, reps: int) -> float:
    f(1)
    t = []
    for _ in range(5):
        t0 = time.perf_counter()
        f(reps)
        t.append((time.perf_counter() - t0) / reps)
    return min(t) * 1e6


def main() -> None:
    rng = np.random.default_rng(0)
    print(f"{'kernel':<22}{'n':>6}{'numba us':>12}{'rust us':>12}{'rust/numba':>12}  bitwise")
    for n in (50, 200, 600, 1200):
        K = n // 2
        n1 = n
        ld = n1 + K
        B = rng.standard_normal((n, n))
        H = B @ B.T + n * np.eye(n)
        perm = np.arange(n, dtype=np.int32)
        reps = max(2, int(2e8 / n**3))
        W1 = np.zeros((n1, ld))
        W2 = np.zeros((n1, ld))
        t_nb = best(lambda r: nb_chol(H, perm, n, 0.0, W1, r), reps)
        t_rs = best(lambda r: lib.bench_chol(ptr(H), n, 0.0, ptr(W2), ld, r), reps)
        same = np.array_equal(W1[:, :n], W2[:, :n])
        print(f"{'chol_inplace':<22}{n:>6}{t_nb:>12.1f}{t_rs:>12.1f}{t_rs / t_nb:>12.2f}  {same}")

        src = W1.copy()
        src[:, n1:] = rng.standard_normal((n1, K))
        reps = max(2, int(5e7 / (n * ld)))
        Wa = np.zeros_like(src)
        Wb = np.zeros_like(src)
        t_nb = best(lambda r: nb_delete(src, Wa, 0, n, n1, n1 + K, r), reps)
        t_rs = best(
            lambda r: lib.bench_delete(ptr(src), ptr(Wb), n1, ld, 0, n, n1, n1 + K, r), reps
        )
        same = np.array_equal(Wa, Wb)
        print(
            f"{'delete+givens_sweep':<22}{n:>6}{t_nb:>12.1f}{t_rs:>12.1f}{t_rs / t_nb:>12.2f}  {same}"
        )

        lam = rng.standard_normal(K)
        o1 = np.zeros(n1)
        o2 = np.zeros(n1)
        reps = max(10, int(1e8 / (n * K)))
        t_nb = best(lambda r: nb_gemv_x(src, n1, K, lam, o1, r), reps)
        t_rs = best(lambda r: lib.bench_gemv_x(ptr(src), ld, n1, n1, K, ptr(lam), ptr(o2), r), reps)
        same = np.array_equal(o1, o2)
        print(f"{'gemv_x':<22}{n:>6}{t_nb:>12.1f}{t_rs:>12.1f}{t_rs / t_nb:>12.2f}  {same}")

        b0 = rng.standard_normal(n)
        b1 = np.zeros(n)
        b2 = np.zeros(n)
        reps = max(10, int(1e8 / n**2))
        t_nb = best(lambda r: nb_trsv_t(W1, n, b0, b1, r), reps)
        t_rs = best(lambda r: lib.bench_trsv_t(ptr(W1), ld, n, ptr(b0), ptr(b2), r), reps)
        same = np.array_equal(b1, b2)
        print(f"{'trsv_upper_t':<22}{n:>6}{t_nb:>12.1f}{t_rs:>12.1f}{t_rs / t_nb:>12.2f}  {same}")


if __name__ == "__main__":
    main()
