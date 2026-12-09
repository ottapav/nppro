"""Dyadic (UᵀDU, square-root free) versus Cholesky + Givens: accuracy of a maintained face factor.

A face factor of ``H[F, F]`` is kept through a random sequence of variable fixes (delete a
column, re-triangularize) and frees (append a column), as the active-set engine does. After
every operation we measure, relative to ``‖H_F‖``:

* the reconstruction error ``‖UᵀDU − H_F‖`` (dyadic) or ``‖RᵀR − H_F‖`` (Cholesky), and
* the error of the solve ``H_F x = b`` against an exact (float128-free, float64 refined)
  reference.

Usage: python experiments/dyadic/stability.py
"""

from __future__ import annotations

import numpy as np


def spd(n: int, cond: float, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = np.logspace(0, -np.log10(cond), n)
    return (q * ev) @ q.T


# ---------------------------------------------------------------- Cholesky + Givens
def chol(H, dt):
    R = np.linalg.cholesky(H.astype(np.float64)).T.astype(dt)  # reference-quality start
    return R


def chol_from_scratch(H, dt):
    n = H.shape[0]
    R = np.zeros((n, n), dt)
    A = H.astype(dt)
    for j in range(n):
        s = A[j, j] - R[:j, j] @ R[:j, j]
        if s <= 0:
            return None
        R[j, j] = np.sqrt(s)
        R[j, j + 1 :] = (A[j, j + 1 :] - R[:j, j] @ R[:j, j + 1 :]) / R[j, j]
    return R


def chol_delete(R, p):
    R = np.delete(R, p, axis=1)
    n = R.shape[1]
    for i in range(p, n):
        a, b = R[i, i], R[i + 1, i]
        r = np.hypot(a, b)
        if r == 0:
            continue
        c, s = a / r, b / r
        ri, rj = R[i, i:].copy(), R[i + 1, i:].copy()
        R[i, i:] = c * ri + s * rj
        R[i + 1, i:] = -s * ri + c * rj
        R[i + 1, i] = 0
    return R[:n]


def chol_append(R, h, t):
    dt = R.dtype
    n = R.shape[0]
    u = np.linalg.solve(R.T, h.astype(dt)) if n else np.zeros(0, dt)
    v2 = t - u @ u
    if v2 <= 0:
        return None
    out = np.zeros((n + 1, n + 1), dt)
    out[:n, :n] = R
    out[:n, n] = u
    out[n, n] = np.sqrt(v2)
    return out


def chol_solve(R, b):
    return np.linalg.solve(R, np.linalg.solve(R.T, b))


# ---------------------------------------------------------------- dyadic UᵀDU
def utdu_from_scratch(H, dt):
    n = H.shape[0]
    U = np.eye(n, dtype=dt)
    D = np.zeros(n, dt)
    A = H.astype(dt)
    for j in range(n):
        D[j] = A[j, j] - (U[:j, j] * D[:j]) @ U[:j, j]
        if D[j] <= 0:
            return None
        U[j, j + 1 :] = (A[j, j + 1 :] - (U[:j, j] * D[:j]) @ U[:j, j + 1 :]) / D[j]
    return U, D


def dyadic_rotation(xi, gi, xj, gj, k0):
    """Paper App. A, Alg. 4 (no recursion): rows xi (any leading), xj (leading 1) at k0."""
    a = xi[k0]
    hi = gi * a * a + gj
    hj = gi * gj / hi
    nu = a * gi
    yj = xi - xj * a
    yi = (gj * xj + nu * xi) / hi
    yi[k0] = 1  # exact by construction
    yj[k0] = 0
    return yi, hi, yj, hj


def utdu_delete(U, D, p):
    U = np.delete(U, p, axis=1)
    D = D.copy()
    n = U.shape[1]
    U = U.copy()
    for i in range(p, n):
        yi, hi, yj, hj = dyadic_rotation(U[i], D[i], U[i + 1], D[i + 1], i)
        U[i], D[i], U[i + 1], D[i + 1] = yi, hi, yj, hj
    return U[:n], D[:n]


def utdu_append(U, D, h, t):
    dt = U.dtype
    n = U.shape[0]
    w = np.linalg.solve(U.T, h.astype(dt)) if n else np.zeros(0, dt)  # w = D u
    u = w / D
    k = t - u @ w
    if k <= 0:
        return None
    U2 = np.eye(n + 1, dtype=dt)
    U2[:n, :n] = U
    U2[:n, n] = u
    return U2, np.r_[D, k].astype(dt)


def utdu_solve(U, D, b):
    return np.linalg.solve(U, np.linalg.solve(U.T, b) / D)


# ---------------------------------------------------------------- experiment
def run(n, cond, dt, ops, seed):
    rng = np.random.default_rng(seed)
    H = spd(n, cond, rng)
    Hd = H.astype(dt).astype(np.float64)  # the data both methods see
    F = list(range(n))
    out = list(set(range(n)) - set(F))
    R = chol_from_scratch(H, dt)
    UD = utdu_from_scratch(H, dt)
    if R is None or UD is None:
        return None
    U, D = UD
    worst = {"chol_rec": 0.0, "dyad_rec": 0.0, "chol_sol": 0.0, "dyad_sol": 0.0}
    for _ in range(ops):
        if (len(F) > n // 2 and rng.random() < 0.5) or not out:
            p = int(rng.integers(len(F)))
            out.append(F.pop(p))
            R = chol_delete(R, p)
            U, D = utdu_delete(U, D, p)
        else:
            i = out.pop(int(rng.integers(len(out))))
            h = H[np.ix_(F, [i])].ravel()
            R2 = chol_append(R, h, dt(H[i, i]))
            UD2 = utdu_append(U, D, h, dt(H[i, i]))
            if R2 is None or UD2 is None:
                out.append(i)
                continue
            R, (U, D) = R2, UD2
            F.append(i)
        HF = Hd[np.ix_(F, F)]
        nrm = np.linalg.norm(HF)
        Rr = R.astype(np.float64)
        Ur, Dr = U.astype(np.float64), D.astype(np.float64)
        worst["chol_rec"] = max(worst["chol_rec"], np.linalg.norm(Rr.T @ Rr - HF) / nrm)
        worst["dyad_rec"] = max(worst["dyad_rec"], np.linalg.norm((Ur.T * Dr) @ Ur - HF) / nrm)
        b = rng.standard_normal(len(F))
        xe = np.linalg.solve(HF, b)
        xe += np.linalg.solve(HF, b - HF @ xe)  # one step of refinement in float64
        ne = np.linalg.norm(xe)
        xc = chol_solve(R, b.astype(dt)).astype(np.float64)
        xd = utdu_solve(U, D, b.astype(dt)).astype(np.float64)
        worst["chol_sol"] = max(worst["chol_sol"], np.linalg.norm(xc - xe) / ne)
        worst["dyad_sol"] = max(worst["dyad_sol"], np.linalg.norm(xd - xe) / ne)
    return worst


def main():
    print(f"{'dtype':8s} {'cond':>7s} | {'recon chol':>10s} {'recon dyad':>10s} | {'solve chol':>10s} {'solve dyad':>10s}   (worst over 300 ops, median of 5 seeds)")
    for dt in (np.float64, np.float32):
        conds = (1e2, 1e6, 1e10, 1e14) if dt is np.float64 else (1e2, 1e4, 1e6)
        for cond in conds:
            res = [run(60, cond, dt, 300, s) for s in range(5)]
            res = [r for r in res if r is not None]
            if not res:
                print(f"{dt.__name__:8s} {cond:7.0e} | factorization failed")
                continue
            med = {k: float(np.median([r[k] for r in res])) for k in res[0]}
            print(f"{dt.__name__:8s} {cond:7.0e} | {med['chol_rec']:10.2e} {med['dyad_rec']:10.2e} | "
                  f"{med['chol_sol']:10.2e} {med['dyad_sol']:10.2e}   ({len(res)} runs)")


if __name__ == "__main__":
    main()
