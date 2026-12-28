"""Edge cases of the public API: empty problems, sparse input, threads."""

from __future__ import annotations

import copy
import pickle
import threading
import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
import scipy.sparse as sp

import nppro
from inside import PARTS, compiled_only
from nppro import Problem, Solver, SparseInputWarning, Status
from nppro.convex.problem import SPARSE_MAX_ELEMENTS, SPARSE_WARN_ELEMENTS
from nppro.core import refinement
from nppro.testing import random_qp


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_problem_without_variables_is_optimal(dtype: type[np.floating]) -> None:
    for H in (None, np.zeros((0, 0))):
        p = Problem(H, [], dtype=dtype)
        r = Solver(p).solve()
        assert r.status is Status.OPTIMAL and r.x.shape == (0,) and r.objective == 0.0
        assert nppro.kkt_residuals(p, r.x, r.lam_x, r.lam_A).max == 0.0


def test_empty_rows_without_variables_decide_feasibility() -> None:
    A = np.zeros((2, 0))
    ok = Problem(None, [], A=A, lbA=[-1.0, -np.inf], ubA=[1.0, 0.0])
    assert Solver(ok).solve().status is Status.OPTIMAL
    bad = Problem(None, [], A=A, lbA=[1.0, -1.0], ubA=[2.0, 1.0])
    r = Solver(bad).solve()
    assert r.status is Status.INFEASIBLE
    assert nppro.certificate_residuals(bad, r).is_valid()
    assert nppro.solve_qp(np.zeros((0, 0)), [], A=A, lbA=[1.0, 0.0], presolve=True).status is (
        Status.INFEASIBLE
    )


class FakeSparse:
    """What the solver needs of a scipy.sparse matrix: ``shape`` and ``toarray()``."""

    def __init__(self, shape: tuple[int, int]) -> None:
        self.shape = shape
        self.converted = False

    def toarray(self) -> np.ndarray:
        self.converted = True
        return np.zeros(self.shape)


def fake_sparse(shape: tuple[int, int]) -> Any:
    return FakeSparse(shape)


def test_a_small_sparse_matrix_is_converted_silently() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Problem(None, np.ones(3), A=fake_sparse((2, 3)), ubA=[1.0, 1.0])


def test_a_large_sparse_matrix_warns() -> None:
    side = int(SPARSE_WARN_ELEMENTS**0.5) + 10
    with pytest.warns(SparseInputWarning, match="dense"):
        Problem(None, np.ones(side), A=fake_sparse((side, side)), ubA=np.ones(side))


def test_an_unmanageable_sparse_matrix_is_refused_before_it_is_allocated() -> None:
    side = int(SPARSE_MAX_ELEMENTS**0.5) + 10
    fake = FakeSparse((side, side))
    with pytest.raises(ValueError, match="not supported yet"):
        Problem(None, np.ones(side), A=cast(Any, fake))
    assert not fake.converted


def test_a_huge_scipy_matrix_is_kept_sparse_until_something_needs_it_dense() -> None:
    side = int(SPARSE_MAX_ELEMENTS**0.5) + 10
    p = Problem(None, np.ones(side), A=sp.csr_array((side, side)), ubA=np.ones(side))
    assert isinstance(p.A, nppro.CsrMatrix) and p.A.nnz == 0
    with pytest.raises(ValueError, match="presolve"):
        nppro.presolve(p)


@pytest.mark.skipif(not PARTS, reason="an option of numba")
def test_compiled_entry_points_release_the_gil() -> None:
    assert refinement.minimize_refined.targetoptions.get("nogil") is True  # type: ignore[attr-defined]


@compiled_only  # threads that never run at the same time test nothing
def test_solvers_in_threads_give_the_same_answers_as_in_sequence() -> None:
    problems = [random_qp(40, 25, seed=s)[0] for s in range(8)]
    expected = [Solver(p).solve().copy() for p in problems]
    got: list[nppro.Result | None] = [None] * len(problems)

    def work(i: int) -> None:
        solver = Solver(problems[i])
        for _ in range(5):
            r = solver.solve()
        got[i] = r.copy()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(problems))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for want, have in zip(expected, got, strict=True):
        assert have is not None and have.status is want.status
        np.testing.assert_array_equal(have.x, want.x)


def _solved() -> Solver:
    solver = Solver(Problem(np.eye(2), [1.0, 1.0], np.eye(2), -1.0, 1.0, -2.0, 2.0))
    solver.solve()
    return solver


_Z = np.array([1j, 0j])
_M = np.eye(2) * (1 + 1j)


@pytest.mark.parametrize(
    "call",
    [
        lambda: nppro.solve_qp(_M, [1.0, 1.0]),
        lambda: nppro.solve_qp(sp.csr_matrix(_M), [1.0, 1.0]),
        lambda: nppro.solve_qp(np.eye(2), [1.0, 1.0], sp.csr_matrix(_M), 0.0),
        lambda: nppro.solve_qp(np.eye(2), [1.0, 1.0], _M, 0.0),
        lambda: nppro.solve_lp(_Z, lb=0.0, ub=1.0),
        lambda: nppro.solve_ls(sp.csr_matrix(_M), [1.0, 1.0]),
        lambda: nppro.solve_ls(np.eye(2), _Z),
        lambda: nppro.solve_svm(_M, [1.0, -1.0]),
        lambda: nppro.CsrMatrix.from_coo(np.array([0]), np.array([0]), np.array([1j]), (1, 1)),
        lambda: _solved().update(f=_Z),
        lambda: _solved().update(H=_M),
        lambda: _solved().update(A=_M),
        lambda: _solved().update(wx=1j),
        lambda: _solved().set_bounds([0], lb=[1j]),
        lambda: _solved().solve(_Z),
        lambda: _solved().update_hessian(_Z, 1.0),
        lambda: _solved().derivative(f=_Z),
        lambda: _solved().gradient(_Z),
    ],
)
def test_complex_data_are_rejected_not_cut_to_the_real_part(call: Any) -> None:
    with pytest.raises(ValueError, match="must be real"):
        call()


def _pickled(solver: Solver) -> Solver:
    twin: Solver = pickle.loads(pickle.dumps(solver))
    return twin


@pytest.mark.parametrize("duplicate", [copy.deepcopy, _pickled])
@pytest.mark.parametrize("kind", ["dense", "sparse", "ls", "soft", "penalized", "presolved"])
def test_a_copied_solver_solves_like_the_original(duplicate: Any, kind: str) -> None:
    rng = np.random.default_rng(1)
    C, d, A = rng.standard_normal((9, 6)), rng.standard_normal(9), rng.standard_normal((4, 6))
    H, f = C.T @ C, rng.standard_normal(6)
    box: Any = {"lb": -1.0, "ub": 1.0, "ubA": 0.5}
    makers: dict[str, Callable[[], Any]] = {
        "dense": lambda: Problem(H, f, A, **box),
        "sparse": lambda: Problem(sp.csr_matrix(H), f, sp.csr_matrix(A), **box),
        "ls": lambda: Problem(None, f, A, C=C, d=d, **box),
        "soft": lambda: Problem(None, f, A, C=C, lbC=d - 0.2, ubC=d + 0.2, **box),
        "penalized": lambda: Problem(H, f, A, wx=0.3, wA=0.7, **box),
        "presolved": lambda: nppro.presolve(Problem(H, f, A, **box)),
    }
    original = Solver(makers[kind]())
    original.solve()
    twin = duplicate(original)
    for solver in (original, twin):
        solver.update(f=-3 * f)
    expected, result = original.solve(), twin.solve()
    assert result.status is expected.status is Status.OPTIMAL, result.message
    np.testing.assert_array_equal(result.x, expected.x)
    np.testing.assert_array_equal(result.lam_A, expected.lam_A)
    np.testing.assert_array_equal(result.working_set, expected.working_set)
