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


# An inlined helper that takes the workspace may be called in a loop of these modules, which turn
# once per iteration of the engine or less; elsewhere only this one, once per activated constraint.
OUTER_LOOPS = {"engine.py", "prox.py", "driver.py", "refinement.py"}
WORKSPACE_IN_LOOPS = {"_snap_active"}


def test_no_inlined_helper_copies_the_workspace_in_a_loop() -> None:
    """numba copies a struct argument at an inlined call, about 60 reference counts.

    In the ratio test, one call per constraint, that doubled the time of a solve.
    """
    trees = {p.name: ast.parse(p.read_text(encoding="utf-8")) for p in CORE.glob("*.py")}
    takes_workspace = {
        fn.name
        for tree in trees.values()
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef)
        and any(ast.unparse(d) == "jit_inline" for d in fn.decorator_list)
        and any(a.annotation and ast.unparse(a.annotation) == "Workspace" for a in fn.args.args)
    }
    assert "_snap_active" in takes_workspace  # the check sees something
    found = set()
    for name, tree in trees.items():
        loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))]
        for loop in loops if name not in OUTER_LOOPS else ():
            for call in (c for line in loop.body for c in ast.walk(line)):
                if isinstance(call, ast.Call):
                    callee = ast.unparse(call.func).rsplit(".", 1)[-1]
                    if callee in takes_workspace - WORKSPACE_IN_LOOPS:
                        found.add((name, loop.lineno, callee))
    assert not found
