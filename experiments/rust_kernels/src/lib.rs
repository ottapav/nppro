//! Rust ports of the factor kernels of `nppro._core.kernels`, with the same arithmetic
//! (same products, same summation order, no FMA contraction), to compare against numba
//! (ROADMAP M10). Row-major `W` with row stride `ld`. Each entry point repeats the
//! kernel `reps` times so the call overhead from Python is negligible.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

const CHOL_BLOCK: usize = 8;

#[inline(always)]
unsafe fn at(w: *mut f64, ld: usize, i: usize, j: usize) -> *mut f64 {
    w.add(i * ld + j)
}

/// Blocked right-looking Cholesky of H + rho I (identity permutation), as kernels.chol_inplace.
unsafe fn chol(h: *const f64, n: usize, rho: f64, w: *mut f64, ld: usize) -> usize {
    let eps = f64::EPSILON;
    for i in 0..n {
        for j in i..n {
            *at(w, ld, i, j) = *h.add(i * n + j);
        }
        *at(w, ld, i, i) += rho;
        for j in 0..i {
            *at(w, ld, i, j) = 0.0;
        }
    }
    let mut i0 = 0;
    while i0 < n {
        let i1 = (i0 + CHOL_BLOCK).min(n);
        for i in i0..i1 {
            let rowi = std::slice::from_raw_parts_mut(w.add(i * ld), n);
            for q in i0..i {
                let rowq = std::slice::from_raw_parts(w.add(q * ld), n);
                let rqi = rowq[i];
                for j in i..n {
                    rowi[j] -= rqi * rowq[j];
                }
            }
            let d0 = *h.add(i * n + i) + rho;
            let piv = rowi[i];
            if !(d0 > 0.0 && piv > eps * d0) {
                return i + 1;
            }
            let rii = piv.sqrt();
            rowi[i] = rii;
            let inv = 1.0 / rii;
            for j in i + 1..n {
                rowi[j] *= inv;
            }
        }
        let nb = i1 - i0;
        for kk in i1..n {
            let rowk = std::slice::from_raw_parts_mut(w.add(kk * ld), n);
            if nb == CHOL_BLOCK {
                let r: [&[f64]; 8] =
                    std::array::from_fn(|t| std::slice::from_raw_parts(w.add((i0 + t) * ld), n));
                let a: [f64; 8] = std::array::from_fn(|t| r[t][kk]);
                for j in kk..n {
                    rowk[j] -= a[0] * r[0][j] + a[1] * r[1][j] + a[2] * r[2][j] + a[3] * r[3][j]
                        + a[4] * r[4][j] + a[5] * r[5][j] + a[6] * r[6][j] + a[7] * r[7][j];
                }
            } else {
                for q in i0..i1 {
                    let rowq = std::slice::from_raw_parts(w.add(q * ld), n);
                    let a = rowq[kk];
                    for j in kk..n {
                        rowk[j] -= a * rowq[j];
                    }
                }
            }
        }
        i0 = i1;
    }
    0
}

/// Delete column p of the upper triangle M[:n,:n] and restore it with Givens rotations,
/// as kernels.delete_col_triu + kernels.givens_sweep (with X = the right-hand block).
unsafe fn delete_and_sweep(m: *mut f64, ld: usize, p: usize, n: usize, xc0: usize, xc1: usize) {
    for i in 0..n {
        let j0 = if p + 1 > i { p } else { i - 1 };
        for j in j0..n - 1 {
            *at(m, ld, i, j) = *at(m, ld, i, j + 1);
        }
    }
    let ncols = n - 1;
    for r in p..n - 1 {
        let a = *at(m, ld, r, r);
        let b = *at(m, ld, r + 1, r);
        let h = a.hypot(b);
        if h == 0.0 {
            continue;
        }
        let c = a / h;
        let s = b / h;
        let (top, bot) = (m.add(r * ld), m.add((r + 1) * ld));
        let top = std::slice::from_raw_parts_mut(top, ld);
        let bot = std::slice::from_raw_parts_mut(bot, ld);
        for j in r..ncols {
            let t = c * top[j] + s * bot[j];
            bot[j] = c * bot[j] - s * top[j];
            top[j] = t;
        }
        bot[r] = 0.0;
        for j in xc0..xc1 {
            let t = c * top[j] + s * bot[j];
            bot[j] = c * bot[j] - s * top[j];
            top[j] = t;
        }
    }
}

/// out[:nf] = X lam[:k] (four rows at a time), as kernels.gemv_x.
unsafe fn gemv_x(w: *const f64, ld: usize, c0: usize, nf: usize, k: usize, lam: *const f64, out: *mut f64) {
    let lam = std::slice::from_raw_parts(lam, k);
    let row = |r: usize| std::slice::from_raw_parts(w.add(r * ld + c0), k);
    let mut r = 0;
    while r + 3 < nf {
        let (x0, x1, x2, x3) = (row(r), row(r + 1), row(r + 2), row(r + 3));
        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        for q in 0..k {
            let lq = lam[q];
            s0 += x0[q] * lq;
            s1 += x1[q] * lq;
            s2 += x2[q] * lq;
            s3 += x3[q] * lq;
        }
        *out.add(r) = s0;
        *out.add(r + 1) = s1;
        *out.add(r + 2) = s2;
        *out.add(r + 3) = s3;
        r += 4;
    }
    for r2 in r..nf {
        let x = row(r2);
        let mut s = 0.0;
        for q in 0..k {
            s += x[q] * lam[q];
        }
        *out.add(r2) = s;
    }
}

/// Solve M[:n,:n]^T x = b in place (row axpy form), as kernels.trsv_upper_t.
unsafe fn trsv_upper_t(m: *const f64, ld: usize, n: usize, b: *mut f64) {
    let b = std::slice::from_raw_parts_mut(b, n);
    for i in 0..n {
        let row = std::slice::from_raw_parts(m.add(i * ld), n);
        let bi = b[i] / row[i];
        b[i] = bi;
        for j in i + 1..n {
            b[j] -= row[j] * bi;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn bench_chol(h: *const f64, n: usize, rho: f64, w: *mut f64, ld: usize, reps: usize) -> usize {
    let mut r = 0;
    for _ in 0..reps {
        r = chol(h, n, rho, w, ld);
    }
    r
}

#[no_mangle]
pub unsafe extern "C" fn bench_delete(src: *const f64, w: *mut f64, rows: usize, ld: usize, p: usize, n: usize, xc0: usize, xc1: usize, reps: usize) {
    for _ in 0..reps {
        std::ptr::copy_nonoverlapping(src, w, rows * ld);
        delete_and_sweep(w, ld, p, n, xc0, xc1);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bench_gemv_x(w: *const f64, ld: usize, c0: usize, nf: usize, k: usize, lam: *const f64, out: *mut f64, reps: usize) {
    for _ in 0..reps {
        gemv_x(w, ld, c0, nf, k, lam, out);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bench_trsv_t(m: *const f64, ld: usize, n: usize, b0: *const f64, b: *mut f64, reps: usize) {
    for _ in 0..reps {
        std::ptr::copy_nonoverlapping(b0, b, n);
        trsv_upper_t(m, ld, n, b);
    }
}
