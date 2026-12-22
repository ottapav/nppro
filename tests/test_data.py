"""Data-access layers for ``A`` and the metric ``H`` (ROADMAP §11.1, §12.2; MASTER_PLAN E0)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TypeGuard

import numpy as np
import pytest

from nppro._core import data, face
from nppro._core.workspace import LOWER
from test_face import (
    TOL,
    Harness,
    assert_close,
    random_psd_inverse_pair,
    random_rows,
)

CORE = Path(__file__).resolve().parent.parent / "src" / "nppro" / "_core"

DATA_NAMES = {"A"}  # the name the core gives the constraint matrix (also ``w.A``)


def _is_data_read(node: ast.AST) -> TypeGuard[ast.expr]:
    """A subscript or attribute of ``A`` / ``w.A``, or a kernel call that takes it."""

    def is_a(v: ast.AST) -> bool:
        return (isinstance(v, ast.Name) and v.id in DATA_NAMES) or (
            isinstance(v, ast.Attribute) and v.attr in DATA_NAMES
        )

    if isinstance(node, ast.Subscript):
        return is_a(node.value)
    if isinstance(node, ast.Attribute):
        return is_a(node.value) and node.attr not in {"shape", "dtype"}
    return (
        isinstance(node, ast.Call)
        and not ast.unparse(node.func).startswith(("data.", "metric."))
        and any(is_a(a) for a in node.args)
        and ast.unparse(node.func).split(".")[-1] in _KERNEL_NAMES
    )


_KERNEL_NAMES = {
    name
    for name in dir(__import__("nppro._core.kernels", fromlist=["x"]))
    if not name.startswith("_")
}


def test_the_core_reads_the_matrix_only_through_data() -> None:
    """Every read of ``A`` in the core goes through ``data`` (so a sparse storage of ``A``
    replaces one module, MASTER_PLAN E3): no subscript, no attribute but shape and dtype, no
    kernel that takes it."""
    found = {}
    for p in sorted(CORE.glob("*.py")):
        if p.name in {"data.py", "kernels.py"}:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        reads = [f"{n.lineno}: {ast.unparse(n)}" for n in ast.walk(tree) if _is_data_read(n)]
        if reads:
            found[p.name] = reads
    assert not found, found


METRIC_NAMES = {"H", "H0"}  # the names the core gives the quadratic term


def _is_metric_read(node: ast.AST) -> TypeGuard[ast.expr]:
    """A subscript or attribute of ``H``, or a kernel call that takes ``H``."""
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        return isinstance(node.value, ast.Name) and node.value.id in METRIC_NAMES
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func).startswith(("k.", "kernels.", "data."))
        and any(isinstance(a, ast.Name) and a.id in METRIC_NAMES for a in node.args)
    )


def _metric_reads(path: Path) -> list[str]:
    """Return the reads of ``H`` outside :mod:`nppro._core.metric`, as ``line: code``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [f"{n.lineno}: {ast.unparse(n)}" for n in ast.walk(tree) if _is_metric_read(n)]


def test_the_core_reads_the_metric_only_through_its_layer() -> None:
    """Every read of ``H`` in the core goes through ``metric`` (so another storage of the
    metric, such as a factor ``C`` with ``H = CᵀC``, replaces one module)."""
    found = {
        p.name: reads
        for p in sorted(CORE.glob("*.py"))
        # scaling.py equilibrates the plain matrices H and A (never a metric.Factor) and
        # reads both by rows through ``data``
        if p.name not in {"metric.py", "scaling.py"} and (reads := _metric_reads(p))
    }
    assert not found, found


@pytest.mark.parametrize("seed", range(5))
def test_row_kernels_sum_in_index_order(seed: int) -> None:
    # the kernels are the loops they replaced: the same terms in the same order, bitwise
    rng = np.random.default_rng(seed)
    m, nc = 7, 12
    A = rng.standard_normal((m, nc)) * np.exp(rng.uniform(-8, 8, (m, nc)))
    x = rng.standard_normal(nc)
    perm = rng.permutation(nc)[:9].astype(np.int32)
    v = rng.standard_normal(9)
    for j in range(m):
        s = 0.0
        for i in range(nc):
            s += A[j, i] * x[i]
        assert data.row_dot(A, j, x, nc) == s
        sz = 0.5
        s2 = 0.0
        for i in range(nc):
            t = A[j, i] * x[i]
            s2 += t
            sz += abs(t)
        assert data.row_dot_abs(A, j, x, nc, 0.5) == (s2, sz)
        g, ga = 0.0, 0.0
        for r in range(9):
            t = A[j, perm[r]] * v[r]
            g += t
            ga += abs(t)
        assert data.row_dot_gather_abs(A, j, perm, v, 9) == (g, ga)
        out = np.zeros(9)
        data.row_gather(A, j, perm, 9, out)
        assert np.array_equal(out, A[j, perm[:9]])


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
