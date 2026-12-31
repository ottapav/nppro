"""Face factor vs the dense reference: operation by operation (ROADMAP §7.4, §9)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from nppro.core import face, wset
from nppro.core.workspace import (
    DEP_NONE,
    FIXED,
    FREE,
    LOWER,
    NF,
    UPPER,
    K,
    Workspace,
)
from reference import REJECTED, ReferenceFace

TOL: dict[Any, float] = {np.float64: 1e-7, np.float32: 3e-2}


def random_psd_inverse_pair(rng: np.random.Generator, n: int, cond: float) -> np.ndarray:
    """SPD matrix with eigenvalues log-uniform in ``[1, cond]``."""
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = np.exp(rng.uniform(0.0, np.log(cond), n))
    return np.asarray((q * ev) @ q.T)


def random_rows(rng: np.random.Generator, m: int, n1: int, p_dep: float) -> np.ndarray:
    """Random constraint matrix; some rows are exact combinations of earlier rows."""
    a = rng.standard_normal((m, n1))
    for j in range(1, m):
        if rng.random() < p_dep:
            c = rng.standard_normal(j)
            a[j] = c @ a[:j] if rng.random() < 0.5 else a[rng.integers(j)] * rng.uniform(-2, 2)
    return a


@dataclass
class Harness:
    """The compiled face on a workspace, with ``ws`` kept in step with the factor."""

    w: Workspace
    H: np.ndarray
    A: np.ndarray
    rho: float
    hmetric: bool

    @classmethod
    def build(
        cls,
        H: np.ndarray | None,
        A: np.ndarray,
        dtype: Any[np.float64] | type[np.float32],
        rho: float = 0.0,
    ) -> Harness:
        m, n1 = A.shape
        w = Workspace.allocate(n1 - 1, m, dtype)
        w.A_dense[:] = A
        hm = H is not None
        h = np.zeros((0, 0), dtype=dtype) if H is None else np.asarray(H, dtype=dtype)
        if hm:
            w.ws[n1 - 1] = FIXED  # κ never free with the H metric
        return cls(w, h, w.A_dense, rho, hm)

    # ---- operations (ws follows the factor)
    def reset(self) -> int:
        return int(face.reset(self.H, self.A, self.w, self.rho))

    def fix(self, i: int) -> int:
        self.w.ws[i] = LOWER
        return int(face.fix_var(self.H, self.w, i))

    def free(self, i: int) -> int:
        self.w.ws[i] = FREE
        return int(face.free_var(self.H, self.A, self.w, i, self.rho))

    def add(self, j: int) -> int:
        n1 = self.w.W.shape[0]
        wset.set_code(self.w, n1 + j, wset.TO_UPPER)  # a candidate; dependent = outside the factor
        # the rows already outside the factor are DEP_FLOOR (not candidates): only j joins
        hm = self.H.shape[0] > 0
        face._add_rows(self.A, self.w, hm, face.ROWS_NEW, 1, face.NO_COUNT)
        if self.w.rpos[j] < 0:
            return REJECTED
        face._count(self.w)
        return face.OK

    def remove(self, j: int) -> int:
        if self.w.rpos[j] < 0:
            return face.INVALID
        self.w.ws[self.w.W.shape[0] + j] = FREE
        face.remove_rows(self.w)
        return face.OK

    def transition(self) -> int:
        return int(face.transition(self.H, self.A, self.w, self.rho))

    def solve(self, g: np.ndarray) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
        w = self.w
        w.g[:] = g
        face.newton_direction(self.H, self.A, w)
        nf, kk = int(w.cnt[NF]), int(w.cnt[K])
        return (
            {int(w.perm[r]): float(w.d[r]) for r in range(nf)},
            {int(w.perm[r]): float(w.hd[r]) for r in range(nf)},
            {int(w.rows[q]): float(w.lam[q]) for q in range(kk)},
        )

    # ---- views of the factor and of ws
    def free_set(self) -> set[int]:
        return {int(self.w.perm[r]) for r in range(int(self.w.cnt[NF]))}

    def row_set(self) -> set[int]:
        return {int(self.w.rows[q]) for q in range(int(self.w.cnt[K]))}

    def ws_free(self) -> set[int]:
        n1 = self.w.W.shape[0]
        return {i for i in range(n1) if self.w.ws[i] == FREE}

    def dependent(self, j: int) -> bool:
        """Row ``j`` is active but outside the factor."""
        n1 = self.w.W.shape[0]
        return self.w.ws[n1 + j] in (LOWER, UPPER, FIXED) and self.w.rpos[j] < 0

    def ws_rows(self) -> set[int]:
        """Active rows that want the factor (not found dependent)."""
        m = self.A.shape[0]
        return {
            j
            for j in range(m)
            if face.wants_factor(self.w.ws[self.w.W.shape[0] + j], self.w.dep[j])
        }

    def factor_order(self) -> list[int]:
        """The active rows in the order the factor holds them, then the dependent ones."""
        kk = int(self.w.cnt[K])
        rows = [int(self.w.rows[q]) for q in range(kk)]
        return rows + sorted(j for j in range(self.A.shape[0]) if self.dependent(j))

    def activate(self, j: int) -> None:
        """Make row ``j`` active at its upper bound, as ``wset.set_code`` does."""
        self.w.ws[self.w.W.shape[0] + j] = UPPER
        self.w.dep[j] = DEP_NONE


def assert_close(a: dict[int, float], b: dict[int, float], tol: float, what: str) -> None:
    assert a.keys() == b.keys(), f"{what}: keys differ"
    scale = 1.0 + max((abs(v) for v in b.values()), default=0.0)
    for key, val in b.items():
        assert abs(a[key] - val) <= tol * scale, f"{what}[{key}]: {a[key]} vs {val}"


def compare_solve(h: Harness, ref: ReferenceFace, g: np.ndarray, tol: float) -> None:
    d, hd, lam = h.solve(g)
    rd, rhd, rlam = ref.solve(g)
    assert_close(d, rd, tol, "d")
    assert_close(hd, rhd, tol, "hd")
    assert_close(lam, rlam, tol, "lam")


# =========================================================================== deterministic tests
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("hmetric", [True, False])
def test_reset_and_solve_match_reference(dtype: Any, hmetric: bool) -> None:
    rng = np.random.default_rng(7)
    n, m = 6, 4
    H = random_psd_inverse_pair(rng, n, 50.0) if hmetric else None
    A = random_rows(rng, m, n + 1, 0.0)
    h = Harness.build(H, A, dtype)
    h.w.ws[[1, 3]] = LOWER
    h.w.ws[7 + 0] = UPPER
    h.w.ws[7 + 2] = UPPER
    assert h.reset() == face.OK
    ref = ReferenceFace(H, A, 0.0)
    ref.reset(sorted(h.ws_free()), sorted(h.ws_rows()))
    assert h.free_set() == set(ref.free)
    assert h.row_set() == set(ref.rows)
    compare_solve(h, ref, rng.standard_normal(n + 1), TOL[dtype])


def test_direction_satisfies_the_face_equations() -> None:
    """Independent of the reference: Ā d = 0 and hd = (H+ρI)[F,F] d = −g_F − Āᵀλ."""
    rng = np.random.default_rng(3)
    n, m = 7, 3
    H = random_psd_inverse_pair(rng, n, 100.0)
    A = random_rows(rng, m, n + 1, 0.0)
    h = Harness.build(H, A, np.float64, rho=0.5)
    h.w.ws[[0, 4]] = LOWER
    h.w.ws[8:11] = UPPER
    assert h.reset() == face.OK
    g = rng.standard_normal(n + 1)
    d, hd, lam = h.solve(g)
    free = sorted(d)
    dv = np.array([d[i] for i in free])
    hdv = np.array([hd[i] for i in free])
    hbar = H[np.ix_(free, free)] + 0.5 * np.eye(len(free))
    ab = A[np.ix_(sorted(lam), free)]
    lamv = np.array([lam[j] for j in sorted(lam)])
    np.testing.assert_allclose(ab @ dv, 0.0, atol=1e-10)
    np.testing.assert_allclose(hbar @ dv, hdv, atol=1e-9)
    np.testing.assert_allclose(hdv, -g[free] - ab.T @ lamv, atol=1e-9)


def test_dependent_row_is_flagged_and_leaves_factor_unchanged() -> None:
    rng = np.random.default_rng(5)
    n = 5
    H = random_psd_inverse_pair(rng, n, 10.0)
    A = rng.standard_normal((3, n + 1))
    A[2] = 2.0 * A[0] - A[1]
    h = Harness.build(H, A, np.float64)
    assert h.reset() == face.OK
    assert h.add(0) == face.OK
    assert h.add(1) == face.OK
    before = h.w.RS[:2, :2].copy()
    assert h.add(2) == REJECTED
    assert int(h.w.cnt[K]) == 2
    np.testing.assert_array_equal(h.w.RS[:2, :2], before)
    assert h.dependent(2)


def test_fix_var_breakdown_when_rows_become_dependent() -> None:
    # two rows that coincide on the free set once variable 2 is fixed
    n = 3
    H = np.eye(n)
    A = np.array([[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 5.0, 0.0]])
    h = Harness.build(H, A, np.float64)
    assert h.reset() == face.OK
    assert h.add(0) == face.OK
    assert h.add(1) == face.OK
    assert h.fix(2) == face.BREAKDOWN
    assert h.reset() == face.OK
    assert int(h.w.cnt[K]) == 1  # the second row is now dependent
    assert h.dependent(1)


def test_free_var_rejects_non_pd_pivot() -> None:
    H = np.array([[1.0, 1.0], [1.0, 1.0]])  # singular
    A = np.zeros((0, 3))
    h = Harness.build(H, A, np.float64)
    h.w.ws[0] = LOWER
    h.w.ws[1] = LOWER
    assert h.reset() == face.OK
    assert h.free(0) == face.OK
    assert h.free(1) == face.BREAKDOWN


def test_reset_rejects_free_kappa_with_h_metric() -> None:
    H = np.eye(2)
    h = Harness.build(H, np.zeros((0, 3)), np.float64)
    h.w.ws[2] = FREE
    assert h.reset() == face.INVALID


@pytest.mark.parametrize("hmetric", [True, False])
def test_transition_equals_reset_on_the_target_face(hmetric: bool) -> None:
    rng = np.random.default_rng(11)
    n, m = 8, 5
    H = random_psd_inverse_pair(rng, n, 20.0) if hmetric else None
    A = random_rows(rng, m, n + 1, 0.2)
    h = Harness.build(H, A, np.float64)
    h.w.ws[[2, 5]] = LOWER
    h.w.ws[n + 1 + np.array([0, 3])] = UPPER
    assert h.reset() == face.OK
    for _ in range(20):
        ws = h.w.ws
        # random target: flip a few entries (keep κ fixed with the H metric)
        for _i in range(rng.integers(1, 4)):
            i = int(rng.integers(0, n + (0 if hmetric else 1)))
            ws[i] = FREE if ws[i] != FREE else LOWER
        for _j in range(rng.integers(0, 3)):
            j = n + 1 + int(rng.integers(0, m))
            if ws[j] in (LOWER, UPPER, FIXED):
                ws[j] = FREE
            else:
                h.activate(j - n - 1)
        assert h.transition() == face.OK
        # a second harness resets from scratch on the same ws
        other = Harness.build(H, A, np.float64)
        other.w.ws[:] = h.w.ws
        assert other.reset() == face.OK
        g = rng.standard_normal(n + 1)
        assert h.free_set() == other.free_set()
        # the same active rows; which of them are DEPENDENT may differ (another basis of
        # the same span), and then only λ differs
        active = h.w.ws[n + 1 :] != FREE
        assert np.array_equal(active, other.w.ws[n + 1 :] != FREE)
        d1, hd1, lam1 = h.solve(g)
        d2, hd2, lam2 = other.solve(g)
        assert_close(d1, d2, 1e-8, "d")
        assert_close(hd1, hd2, 1e-8, "hd")
        if h.row_set() == other.row_set():
            assert_close(lam1, lam2, 1e-8, "lam")


# =========================================================================== state machine
class FaceMachine(RuleBasedStateMachine):
    """Random sequences of the five operations; ``solve`` must equal the reference."""

    @initialize(
        seed=st.integers(0, 2**32 - 1),
        n=st.integers(2, 9),
        m=st.integers(0, 7),
        hmetric=st.booleans(),
        f32=st.booleans(),
        log_cond=st.floats(0.0, 3.0),
        rho=st.sampled_from([0.0, 0.0, 0.3]),
    )
    def setup(
        self, seed: int, n: int, m: int, hmetric: bool, f32: bool, log_cond: float, rho: float
    ) -> None:
        rng = np.random.default_rng(seed)
        self.dtype = np.float32 if f32 else np.float64
        self.tol = TOL[self.dtype]
        self.n1 = n + 1
        self.m = m
        H = random_psd_inverse_pair(rng, n, 10.0**log_cond) if hmetric else None
        A = random_rows(rng, m, n + 1, 0.3)
        self.rng = rng
        self.h = Harness.build(H, A, self.dtype, rho=rho)
        # the reference sees the same (rounded) data
        self.ref = ReferenceFace(
            None if H is None else self.h.H.astype(np.float64),
            self.h.A.astype(np.float64),
            rho if hmetric else 0.0,
            gray=(1e-14, 0.1 if f32 else 1e-3),
        )
        assert self.h.reset() == face.OK
        self.sync_ref()

    def sync_ref(self) -> None:
        """Rebuild the reference from the (just reset) working set."""
        self.ref.ambiguous = False
        # the factor chooses rows by pivoting; the reference takes them in the factor's order
        dep = self.ref.reset(sorted(self.h.ws_free()), self.h.factor_order())
        assume(not self.ref.ambiguous)
        flagged = {j for j in range(self.m) if self.h.dependent(j)}
        assert set(dep) <= flagged  # rows already marked stay marked

    def recover(self, code: int) -> None:
        if code == face.BREAKDOWN:
            # an update broke down: both sides rebuild from the working set
            assert self.h.reset() == face.OK
            self.sync_ref()

    @rule(data=st.data())
    def fix_var(self, data: st.DataObject) -> None:
        cands = sorted(self.h.free_set())
        if not cands:
            return
        i = data.draw(st.sampled_from(cands))
        code = self.h.fix(i)
        self.ref.ambiguous = False
        rcode = self.ref.fix_var(i)
        assume(not self.ref.ambiguous)
        assert code == rcode
        self.recover(code)

    @rule(data=st.data())
    def free_var(self, data: st.DataObject) -> None:
        top = self.n1 if not self.h.hmetric else self.n1 - 1
        cands = [i for i in range(top) if i not in self.h.free_set()]
        if not cands:
            return
        i = data.draw(st.sampled_from(cands))
        code = self.h.free(i)
        assert code == face.OK == self.ref.free_var(i)
        # dependent rows may become independent after growing the face; this machine checks
        # the single-row operations, so it releases them (the engine re-tests them instead)
        n1 = self.n1
        for j in range(self.m):
            if self.h.dependent(j):
                self.h.w.ws[n1 + j] = FREE

    @rule(data=st.data())
    def add_row(self, data: st.DataObject) -> None:
        cands = [j for j in range(self.m) if self.h.w.ws[self.n1 + j] == FREE]
        if not cands:
            return
        j = data.draw(st.sampled_from(cands))
        code = self.h.add(j)
        self.ref.ambiguous = False
        rcode = self.ref.add_row(j)
        assume(not self.ref.ambiguous)
        assert code == rcode

    @rule(data=st.data())
    def remove_row(self, data: st.DataObject) -> None:
        cands = sorted(self.h.row_set())
        if not cands:
            return
        j = data.draw(st.sampled_from(cands))
        assert self.h.remove(j) == face.OK == self.ref.remove_row(j)

    @rule()
    def refactor(self) -> None:
        assert self.h.reset() == face.OK
        self.sync_ref()

    @invariant()
    def factor_matches_reference(self) -> None:
        if not hasattr(self, "h"):
            return
        assert self.h.free_set() == set(self.ref.free) == self.h.ws_free()
        assert self.h.row_set() == set(self.ref.rows) == self.h.ws_rows()
        g = self.rng.standard_normal(self.n1).astype(self.dtype)
        compare_solve(self.h, self.ref, g, self.tol)


FaceMachine.TestCase.settings = settings(
    max_examples=60,
    stateful_step_count=30,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
TestFaceMachine = FaceMachine.TestCase


def test_a_dependent_row_rejoins_the_factor_when_the_face_grows() -> None:
    # with variable 2 fixed the two rows coincide on the free set; freeing it separates them
    n = 3
    A = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
    h = Harness.build(np.eye(n), A, np.float64)
    n1 = n + 1
    h.w.ws[:n1] = [FREE, FREE, LOWER, FIXED]
    h.w.ws[n1:] = [UPPER, UPPER]
    h.w.y[:] = [1.0, 1.0]
    h.w.ubA[:] = [1.0, 1.0]
    h.w.lbA[:] = [-np.inf, 0.0]
    assert h.reset() == face.OK
    assert h.row_set() == {0}
    assert h.dependent(1)  # active, but in the span of row 0
    h.w.ws[2] = FREE
    assert h.transition() == face.OK
    assert h.row_set() == {0, 1}
    assert h.w.ws[n1 + 1] == UPPER  # back with the code of the bound it sits at


def test_the_correction_moves_x_back_onto_the_active_rows() -> None:
    rng = np.random.default_rng(3)
    n, m = 6, 3
    for hmetric in (True, False):
        H = random_psd_inverse_pair(rng, n, 10.0) if hmetric else None
        A = np.hstack([rng.standard_normal((m, n)), np.zeros((m, 1))])
        h = Harness.build(H, A, np.float64)
        n1 = n + 1
        w = h.w
        w.lb[:n1] = -10.0
        w.ub[:n1] = 10.0
        w.lb[n] = w.ub[n] = 0.0
        w.ws[:n] = FREE
        w.ws[n1:] = FIXED
        w.x[:n] = rng.standard_normal(n)
        w.lbA[:] = w.ubA[:] = A @ w.x + 1e-7 * rng.standard_normal(m)  # off by 1e-7
        assert h.reset() == face.OK
        assert face.correction(h.H, A, w)
        face.shift(w, 1.0)
        np.testing.assert_allclose(A @ w.x, w.lbA, atol=1e-14)
        assert not face.correction(h.H, A, w)  # on the bounds now: nothing to do


def _near_dependent(seed: int, distance: float) -> tuple[Harness, np.ndarray]:
    """A face with a semidefinite ``H`` (``ρ`` = 1e-6) and pairs of rows at ``distance``."""
    rng = np.random.default_rng(seed)
    n, k = 20, 6
    half = rng.standard_normal((n // 3, n))
    A = np.zeros((2 * k, n + 1))
    A[:k, :n] = rng.standard_normal((k, n))
    A[k:, :n] = A[:k, :n] + distance * rng.standard_normal((k, n))
    h = Harness.build(half.T @ half + 1e-6 * np.eye(n), A, np.float64)
    w = h.w
    w.lb[:n], w.ub[:n] = -1e3, 1e3
    w.lb[n] = w.ub[n] = 0.0
    w.ws[:n] = FREE
    w.ws[n + 1 :] = FIXED
    w.x[:n] = rng.standard_normal(n)
    w.lbA[:] = w.ubA[:] = A @ w.x + 1e-9 * rng.standard_normal(2 * k)
    assert h.reset() == face.OK
    assert w.cnt[K] == 2 * k
    return h, A


def test_the_correction_is_exact_between_nearly_dependent_rows() -> None:
    """One solve moves the rows by ``eps·κ²`` of a correction that is much longer than the miss."""
    for seed in range(20):
        h, A = _near_dependent(seed, 1e-7)
        w = h.w
        before = np.abs(A @ w.x - w.lbA).max()
        assert face.correction(h.H, A, w)
        face.shift(w, 1.0)
        assert np.abs(A @ w.x - w.lbA).max() < 1e-4 * before


def test_a_direction_that_is_noise_is_not_taken() -> None:
    """The factor says so whenever its direction moves the rows it is to leave alone."""
    refused = 0
    for seed in range(20):
        h, A = _near_dependent(seed, 1e-7)
        w = h.w
        rng = np.random.default_rng(seed)
        w.g[:] = np.append(rng.standard_normal(w.x.shape[0] - 1), 0.0)
        kk = w.cnt[K]
        w.RS[:kk, :kk] *= 1.0 + 1e-8 * rng.standard_normal((kk, kk))  # the triangle has drifted
        fits = face.newton_direction(h.H, A, w)
        d = np.zeros(w.x.shape[0])
        d[w.perm[: w.cnt[NF]]] = w.d[: w.cnt[NF]]
        refused += not fits
        assert not fits or np.abs(A @ d).max() < 1e-3 * np.abs(d).max()
    assert refused


# =========================================================================== canonical row choice
def _clone(h: Harness) -> Harness:
    """A harness on a copy of the workspace (same factor, same working set)."""
    w = h.w.copy()
    return Harness(w, h.H, w.A_dense, h.rho, h.hmetric)


def _dependent(h: Harness) -> set[int]:
    return {j for j in range(h.A.shape[0]) if h.dependent(j)}


@pytest.mark.parametrize("path", ["reset", "transition"])
def test_rows_of_a_nearly_dependent_set_are_chosen_by_conditioning(path: str) -> None:
    # r0 = r1 + 1e-3·r2: in index order r0 and r1 would form the factor (relative pivot 1e-6,
    # condition 1e3); rank-revealing insertion keeps r0 and r2 and leaves
    # r1, the combination with the small coefficient, DEPENDENT
    A = np.array([[1.0, 1e-3, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    h = Harness.build(None, A, np.float64)
    n1 = 4
    if path == "transition":
        assert h.reset() == face.OK  # empty face of rows
    h.w.ws[n1 : n1 + 3] = UPPER
    assert (h.reset() if path == "reset" else h.transition()) == face.OK
    assert h.row_set() == {0, 2}
    assert _dependent(h) == {1}


@pytest.mark.parametrize("hmetric", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_a_rebuild_keeps_the_rows_the_updates_chose(hmetric: bool, seed: int) -> None:
    # the canonical choice: after any sequence of transitions, rebuilding the factor of the
    # same face gives the same factor rows and the same DEPENDENT rows
    rng = np.random.default_rng(100 + seed)
    n, m = 9, 8
    H = random_psd_inverse_pair(rng, n, 50.0) if hmetric else None
    A = random_rows(rng, m, n + 1, 0.4)
    A[3] = A[1] + 1e-3 * A[2]  # a nearly dependent triple
    h = Harness.build(H, A, np.float64)
    h.w.ws[[0, 4]] = LOWER
    assert h.reset() == face.OK
    for _ in range(25):
        ws = h.w.ws
        for _i in range(rng.integers(0, 3)):
            i = int(rng.integers(0, n + (0 if hmetric else 1)))
            ws[i] = FREE if ws[i] != FREE else LOWER
        for _j in range(rng.integers(1, 4)):
            j = n + 1 + int(rng.integers(0, m))
            if ws[j] in (LOWER, UPPER, FIXED):
                ws[j] = FREE
            else:
                h.activate(j - n - 1)
        assert h.transition() == face.OK
        rebuilt = _clone(h)
        assert rebuilt.reset() == face.OK
        assert rebuilt.free_set() == h.free_set()
        assert rebuilt.row_set() == h.row_set()
        assert _dependent(rebuilt) == _dependent(h)


@pytest.mark.parametrize("hmetric", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_rows_inserted_as_a_block_or_one_at_a_time_agree(hmetric: bool, seed: int) -> None:
    # ROADMAP §11.1 item 4: ``_add_rows`` inserts a block (rebuild) or a single row
    # (``transition``); both give the same factor rows and the same directions
    rng = np.random.default_rng(300 + seed)
    n, m = 10, 6
    H = random_psd_inverse_pair(rng, n, 30.0) if hmetric else None
    A = random_rows(rng, m, n + 1, 0.0)
    g = rng.standard_normal(n + 1)
    g[n] = 0.0

    block = Harness.build(H, A, np.float64)
    block.w.ws[[0, 3]] = LOWER
    for j in range(m):
        block.activate(j)
    assert block.reset() == face.OK

    single = Harness.build(H, A, np.float64)
    single.w.ws[[0, 3]] = LOWER
    assert single.reset() == face.OK
    for j in range(m):
        single.activate(j)
        assert single.add(j) == face.OK

    assert single.free_set() == block.free_set()
    assert single.row_set() == block.row_set()
    a, b = block.solve(g), single.solve(g)
    for u, v, what in zip(a, b, ("d", "Hd", "lambda"), strict=True):
        assert_close(v, u, TOL[np.float64], what)


# =========================================================================== projections on demand
def _two_near_rows(delta: float, hmetric: bool = True) -> tuple[Harness, np.ndarray]:
    """A face with three active rows, two of which are ``delta`` apart, and a gradient."""
    rng = np.random.default_rng(8)
    n = 12
    A = np.hstack([rng.standard_normal((3, n)), np.zeros((3, 1))])
    A[1, :n] = A[0, :n] + delta * rng.standard_normal(n)
    h = Harness.build(random_psd_inverse_pair(rng, n, 30.0) if hmetric else None, A, np.float64)
    h.w.ws[n + 1 :] = UPPER
    h.w.ws[n] = FIXED
    return h, rng.standard_normal(n + 1)


@pytest.mark.parametrize("hmetric", [True, False])
@pytest.mark.parametrize("delta", [1e-2, 1e-4, 1e-6, 1e-7])
def test_the_direction_moves_no_row_however_near_the_rows_are(delta: float, hmetric: bool) -> None:
    """Two projections leave ``eps·κ²``, 1e-2 for rows that are 1e-7 apart."""
    h, g = _two_near_rows(delta, hmetric)
    assert h.reset() == face.OK
    assert h.row_set() == {0, 1, 2}
    d, _, _ = h.solve(g)
    step = np.array([d.get(i, 0.0) for i in range(h.A.shape[1])])
    moved = abs(h.A @ step) / (abs(h.A) @ abs(step))
    assert moved.max() <= 4 * np.finfo(np.float64).eps * 30.0


def test_rows_nearer_than_half_of_the_digits_count_as_one() -> None:
    h, _ = _two_near_rows(1e-10)
    assert h.reset() == face.OK
    assert h.row_set() in ({0, 2}, {1, 2})


@pytest.mark.parametrize("spoiled", ["U_S", "X"])
def test_a_factor_that_does_not_fit_is_noticed(spoiled: str) -> None:
    """The second projection takes away the error of the first, unless the factor is wrong."""
    h, g = _two_near_rows(1e-2)
    assert h.reset() == face.OK
    w, n1 = h.w, h.A.shape[1]
    w.g[:] = g
    assert face.newton_direction(h.H, h.A, w)
    expected = w.d.copy()
    if spoiled == "X":
        w.W[: int(w.cnt[NF]), n1] *= 3.0
    else:
        w.RS[0, 0] *= 0.1
    assert not face.newton_direction(h.H, h.A, w)
    assert h.reset() == face.OK
    assert face.newton_direction(h.H, h.A, w)
    np.testing.assert_allclose(w.d, expected, atol=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_a_dependent_row_is_known_by_one_direction(seed: int) -> None:
    """A row in the span of the others does not move with a direction that they do not hinder."""
    rng = np.random.default_rng(seed)
    n, m = 14, 9
    A = np.hstack([rng.standard_normal((m, n)), np.zeros((m, 1))])
    mixed = rng.standard_normal((3, m - 3))
    A[-3:] = mixed @ A[:-3]  # in the span of the others ...
    A[-1, 0] += 1e-5  # ... but for one variable, which is fixed at first
    h = Harness.build(random_psd_inverse_pair(rng, n, 30.0), A, np.float64)
    h.w.ws[n + 1 :] = UPPER
    h.w.ws[0] = LOWER
    assert h.reset() == face.OK
    assert len(h.row_set()) == m - 3
    h.w.ws[1] = LOWER  # the face shrinks: nothing to find
    assert h.transition() == face.OK
    assert len(h.row_set()) == m - 3
    h.w.ws[0] = FREE
    assert h.transition() == face.OK
    assert len(h.row_set()) == m - 2


def test_a_direction_along_one_variable_moves_no_row_without_it() -> None:
    """All that such a row does there is rounding, however large it is among the row's own terms."""
    rng = np.random.default_rng(4)
    n, m = 9, 14
    A = np.zeros((m, n + 1))
    A[:, 1:n] = rng.standard_normal((m, n - 1))  # the first variable is in no row
    h = Harness.build(None, A, np.float64)
    h.w.ws[n + 1 :] = UPPER
    h.w.ws[n] = FIXED
    assert h.reset() == face.OK
    assert len(h.row_set()) == n - 1  # one direction is left
    length = face._still(h.w, False)
    d = np.zeros(n + 1)
    d[h.w.perm[:n]] = h.w.d[:n]
    assert abs(d[0]) == pytest.approx(length)
    noise = 16 * np.finfo(np.float64).eps
    for j in range(m):
        assert not face._moves(h.A, j, h.w.perm, h.w.d, n, noise, length)
    A[3, 0] = 1e-6
    assert face._moves(A, 3, h.w.perm, h.w.d, n, noise, length)
