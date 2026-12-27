"""The data access, the metric, the pairs and the row factor of the C++ port against the reference.

Random arguments for every function, storage and precision: the result and every array, scratch
included, must have the same bits (class A). How to run it: ``cpp_core.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cpp_core import (
    LIBRARIES,
    Draw,
    call,
    check,
    library,
    matrices,
    metrics,
    require_build,
    symmetric,
)
from nppro.core import data, metric, pairs, rows
from nppro.core.arrays import DType
from nppro.core.metric import Factor
from nppro.core.settings import FIT_LEAF

require_build()

ROUNDS = 40
#: Public functions that no call below names, and why.
ELSEWHERE = {
    "data": {
        "from_rows", "fork",  # setup, in Python
        "values",  # test_the_arrays_that_are_returned
        "csr_row_end", "csr_entry", "csr_load", "csr_unload", "csr_mul", "csr_mul_t_add",
    },  # the versions for CSR of accessors that are compared
    "metric": {
        "fork", "triangle", "set_target",  # setup, in Python
        "entries",  # returns its argument
        "fit_target",  # test_the_arrays_that_are_returned
    },
    "pairs": {"splitter", "two_sum", "two_product"},  # part of every other function
    "rows": {
        "readonly_rows",  # setup, in Python
        "rotate_in", "rotate_in_tree", "merge", "rotate_out",  # parts of add and remove
    },
}  # fmt: skip

type Call = tuple[Any, str, tuple[Any, ...]]


def _data_calls(draw: Draw) -> Iterator[Call]:
    for A, m, n in matrices(draw):
        j, i, ncols = draw.size(0, m), draw.size(0, n), draw.size(0, n + 1)
        nF = draw.size(0, n + 1)
        perm, listed = draw.perm(n), draw.perm(m)
        yield data, "row_begin", (A, j)
        yield data, "row_end", (A, j, ncols)
        for p in range(data.row_begin(A, j), data.row_end(A, j, n)):
            yield data, "row_col", (A, j, p)
            yield data, "row_val", (A, j, p)
            yield data, "place", (A, j, p)
        yield data, "col_begin", (A, i)
        yield data, "col_end", (A, i)
        for p in range(data.col_begin(A, i), data.col_end(A, i)):
            yield data, "col_row", (A, i, p)
            yield data, "col_val", (A, i, p)
        yield data, "entry", (A, j, i)
        yield data, "load_row", (A, j)
        yield data, "loaded", (A, j, i)
        yield data, "unload_row", (A, j)
        yield data, "kappa", (A, j)
        yield data, "mul", (A, draw(n), ncols, draw(m))
        yield data, "mul_t_add", (A, draw(m), ncols, draw(n))
        yield data, "row_dot", (A, j, draw(n), ncols)
        yield data, "row_dot_abs0", (A, j, draw(n), ncols)
        yield data, "row_norm1", (A, j, ncols)
        yield data, "row_dot_gather_abs", (A, j, perm, draw(n), nF)
        yield data, "row_gather", (A, j, perm, nF, draw(n))
        yield data, "row_dot_gather", (A, j, perm, draw(n), nF)
        yield data, "column", (A, i, draw(m))
        yield data, "column_abs_dot", (A, i, listed, draw(m), draw.size(0, m + 1))
        yield data, "max_abs", (A,)
        for number in draw.scalars():
            yield data, "set_kappa", (A, j, number)
            yield data, "row_dot_abs", (A, j, draw(n), ncols, abs(number))
            yield data, "row_gather_axpy", (A, j, perm, number, draw(n), nF)
        a, b = draw(pairs.LANES), draw(pairs.LANES)
        yield pairs, "add", (draw(n), ncols, draw(n), draw(n))
        yield pairs, "add_scaled", (draw(n), draw.scalars()[1], ncols, draw(n), draw(n))
        yield pairs, "mul_t_add", (A, draw(m), ncols, draw(n), draw(n))
        yield pairs, "row_dot", (A, j, draw(n), ncols, a, b)
        yield pairs, "mul", (A, draw(n), ncols, draw(m), draw(m), a, b)


def _metric_calls(draw: Draw) -> Iterator[Call]:
    eps = float(np.finfo(draw.dtype).eps)
    for H, n in metrics(draw):
        i, j, nF = draw.size(0, n), draw.size(0, n), draw.size(1, n + 1)
        perm, rho = draw.perm(n), float(draw.rng.choice([0.0, 1e-6, 0.5]))
        for name in ("rows", "max_abs", "extra_terms", "refines_by_step", "offset_norm"):
            yield metric, name, (H,)
        yield metric, "entry", (H, i, j)
        yield metric, "rank_floor", (H, eps)
        yield metric, "gradient_term", (H, draw(n), draw(n))
        a, b = draw(pairs.LANES), draw(pairs.LANES)
        yield metric, "add_term", (H, draw(n), draw(n), draw(n), a, b)
        yield metric, "fit_norm", (H, draw(n))
        yield metric, "fit_cost", (H, draw(n))
        yield metric, "mul_add", (H, draw(n), draw(n))
        yield metric, "prepare_dot", (H, draw(n))
        yield metric, "prepare_gather", (H, perm, draw(n), nF)
        yield metric, "prepare_abs", (H, draw(n))
        for number in draw.scalars():
            yield metric, "row_dot", (H, i, draw(n), number)
            yield metric, "row_gather_dot", (H, i, perm, draw(n), nF, number)
            yield metric, "row_abs_dot", (H, i, draw(n), abs(number))
            yield metric, "row_norm1", (H, i, abs(number))
            yield metric, "column_axpy", (H, j, number, draw(n))
        W = draw(n + 1, n + 4)
        yield metric, "gather", (H, perm, nF, rho, W)
        yield metric, "ldl_inplace", (H, perm, nF, rho, W)
        yield metric, "definiteness", (H, perm, -1e-3, 1e-3, W)
        ready = W.copy()
        metric.gather(H, perm, nF, rho, ready)
        yield metric, "eliminate", (H, perm, nF, rho, ready)
        k = nF - 1  # variable perm[k] joins the k others
        factor = W.copy()
        if metric.ldl_inplace(H, perm, k, 0.5, factor) == 0:
            args = (H, int(perm[k]), perm, k, factor, draw(n), 0.5, float(draw(1)[0]))
            yield metric, "join_pivot", args
        if isinstance(H, Factor):
            yield metric, "describe", (H,)
            yield metric, "describe_target", (H,)
            if H.tri:
                wide = draw.rng.standard_normal((n + 1, n + 1))
                yield metric, "load_triangle", (H, wide)
    n = draw.size(1, 20)
    indefinite = -symmetric(draw, n, n)
    yield metric, "definiteness", (indefinite, draw.perm(n), -1e-3, 1e-3, draw(n, n))
    empty = np.zeros((0, 0), dtype=draw.dtype)  # a linear program: H = 0
    n = draw.size(1, 20)
    yield metric, "rows", (empty,)
    yield metric, "max_abs", (empty,)
    yield metric, "ldl_inplace", (empty, draw.perm(n), n, 0.5, draw(n, n))
    yield metric, "ldl_inplace", (empty, draw.perm(n), n, 0.0, draw(n, n))


def _row_calls(draw: Draw) -> Iterator[Call]:
    """The row factor, always in double precision: a few rows, and enough of them for a tree."""
    n = draw.size(1, 12)
    for count in (draw.size(1, 9), draw.size(1, 9 * FIT_LEAF * (n + 1))):
        size = 10.0 ** (draw.rng.uniform(0, 7, (count, 1)) * (draw.rng.random((count, 1)) < 0.2))
        C = rows.readonly_rows(draw.rng.standard_normal((count, n)) * size)
        d = draw.rng.standard_normal(count)
        some = draw.rng.permutation(count).astype(np.int64)
        R = rows.RowFactor.allocate(np.exp2(draw.rng.integers(-3, 4, n)), 0.7)
        tree = rows.Tree.allocate(count, n)
        tree.stack[:] = 0.0  # it is allocated without a value
        yield rows, "add", (R, C, d, some, tree)
        rows.add(R, C, d, some, tree)
        yield rows, "forget", (R, 0.9)
        yield rows, "clear", (R,)
        yield rows, "remove", (R, C, d, some[: draw.size(1, 4)])  # fails if a row holds much


def _calls(rng: np.random.Generator, dtype: DType) -> Iterator[Call]:
    draw = Draw(rng, dtype)
    yield from _data_calls(draw)
    yield from _metric_calls(draw)
    yield from _row_calls(draw)


def test_every_function_is_compared() -> None:
    named: dict[str, set[str]] = {}
    for module, name, _ in _calls(np.random.default_rng(0), np.float64):
        named.setdefault(module.__name__.rsplit(".", 1)[1], set()).add(name)
    for module in (data, metric, pairs, rows):
        short = module.__name__.rsplit(".", 1)[1]
        public = {
            name
            for name, f in vars(module).items()
            if callable(f) and not isinstance(f, type) and not name.startswith("_")
            if getattr(f, "__module__", None) == module.__name__
        }
        assert public - ELSEWHERE[short] == named[short], short


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("path", LIBRARIES, ids=lambda p: p.stem.rsplit("_", 1)[1])
def test_the_port_gives_the_bits_of_the_reference(path: Path, dtype: DType) -> None:
    lib = library(path)
    rng = np.random.default_rng(11)
    for _ in range(ROUNDS):
        for module, name, args in _calls(rng, dtype):
            check(lib, module, name, args)


@pytest.mark.parametrize("path", LIBRARIES, ids=lambda p: p.stem.rsplit("_", 1)[1])
def test_the_arrays_that_are_returned(path: Path) -> None:
    lib = library(path)
    draw = Draw(np.random.default_rng(5), np.float64)
    for A, _, _ in matrices(draw):
        stored = data.values(A)
        assert [call(lib, "data.values", (A, k))[0] for k in range(stored.size)] == list(stored)
    for H, _ in metrics(draw):
        target = metric.fit_target(H)
        size, first = call(lib, "metric.fit_target", (H,))
        assert size == target.size
        assert target.size == 0 or first == target[0]
