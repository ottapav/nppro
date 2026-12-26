"""Translation-readiness lint over ``nppro._core`` (MASTER_PLAN rule R9, ROADMAP §11.2).

The compiled core is written so that a C++ port is a mechanical translation. These checks
look at the source of every ``@jit`` function and enforce the rules that can be checked
cheaply on the syntax tree; the others are in review:

* numpy calls come from a short whitelist (scalar math, dtype constructors, allocation only in
  the two setup/debug modules);
* no library reductions or products (``.sum()``, ``.dot()``, ``@`` ...): a sum has an
  explicit loop with a fixed evaluation order, which a port can reproduce bitwise;
* no recursion;
* no bare ``float(...)``: numba leaves a ``float32`` as it is, C++ and Python would not. A sum
  that starts at a literal is a double, one that starts at an array entry has the type of the
  array; ``np.float64(...)`` widens where that is meant.

The whitelist may only grow with a reason: a new numpy call in the core is a new thing the C++
port must reproduce.
"""

from __future__ import annotations

import ast
from pathlib import Path

import nppro

CORE = Path(nppro.__file__).parent / "_core"

# scalar math and dtype constructors; their C++ counterparts are <cmath> and static_cast
NUMPY_CALLS = {"bool_", "int64", "int32", "float64", "float32", "sqrt", "log2", "round"}
# allocation: only where setup or debugging code allocates (never inside a solve)
ALLOCATING = {"zeros", "full"}
ALLOCATING_MODULES = {"scaling.py", "invariants.py"}
# array methods that hide a reduction or a product of unspecified order
BANNED_METHODS = {
    "sum", "dot", "mean", "prod", "cumsum", "cumprod", "argmax", "argmin", "sort", "argsort",
    "matmul", "var", "std", "trace", "tolist",
}  # fmt: skip


def _jitted(tree: ast.AST) -> list[ast.FunctionDef]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decorators = [ast.unparse(d) for d in node.decorator_list]
            if any(d == "jit" or d.startswith("jit(") or "njit" in d for d in decorators):
                out.append(node)
    return out


def _check(fn: ast.FunctionDef, filename: str) -> list[str]:
    found: list[str] = []
    where = f"{filename}:{fn.name}"
    for node in ast.walk(fn):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            found.append(f"{where}: matrix product operator")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == fn.name
        ):
            found.append(f"{where}: recursion")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "float"
            and not (isinstance(node.args[0], ast.Constant) and node.args[0].value == "inf")
        ):
            found.append(f"{where}: float()")
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        f = node.func
        if isinstance(f.value, ast.Name) and f.value.id == "np":
            allowed = NUMPY_CALLS | (ALLOCATING if filename in ALLOCATING_MODULES else set())
            if f.attr not in allowed:
                found.append(f"{where}: np.{f.attr}")
        elif f.attr in BANNED_METHODS:
            found.append(f"{where}: .{f.attr}()")
    return found


def _violations() -> list[str]:
    found: list[str] = []
    for path in sorted(CORE.glob("*.py")):
        if path.name == "_jit.py":  # the decorator itself
            continue
        for fn in _jitted(ast.parse(path.read_text(encoding="utf-8"))):
            found += _check(fn, path.name)
    return found


def test_core_is_written_for_translation() -> None:
    assert _violations() == []


def test_the_lint_sees_the_functions() -> None:
    # guard against a lint that passes because it finds nothing
    total = sum(len(_jitted(ast.parse(p.read_text(encoding="utf-8")))) for p in CORE.glob("*.py"))
    assert total > 100


def test_the_lint_detects_violations() -> None:
    source = (
        "@jit\ndef f(a, b):\n    s = a.sum()\n    t = np.dot(a, b)\n    u = np.zeros(3)\n"
        "    return f(a @ b) + float(a[0])\n"
    )
    (fn,) = _jitted(ast.parse(source))
    found = _check(fn, "face.py")
    assert len(found) == 6
    assert any("np.zeros" in v for v in found)
    in_scaling = _check(fn, "scaling.py")  # allocation is allowed in the setup modules
    assert len(in_scaling) == 5
    assert not any("np.zeros" in v for v in in_scaling)
