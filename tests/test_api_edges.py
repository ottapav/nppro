"""Edge cases of the public API: empty problems, sparse input, threads."""

from __future__ import annotations

import os
import threading
import warnings
from typing import Any, cast

import numpy as np
import pytest
import scipy.sparse as sp

import nppro
from nppro import Problem, Solver, SparseInputWarning, Status
from nppro._core import driver
from nppro.problem import SPARSE_MAX_ELEMENTS, SPARSE_WARN_ELEMENTS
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


@pytest.mark.skipif(os.environ.get("NUMBA_DISABLE_JIT") == "1", reason="not compiled")
def test_compiled_entry_points_release_the_gil() -> None:
    assert driver.minimize_with_restart.targetoptions.get("nogil") is True  # type: ignore[attr-defined]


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
