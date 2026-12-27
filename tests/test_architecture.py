"""Layering of the package, checked on the import graph.

Lowest first: the compiled core (``nppro._core`` and ``nppro._typing``), the convex solver (the
modules of ``nppro``) and ``nppro.discrete``, a prototype on top of it. Imports point downward only.
"""

from __future__ import annotations

import ast
from pathlib import Path

import nppro

SRC = Path(nppro.__file__).parent


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _modules() -> set[str]:
    return {_module_name(p) for p in SRC.rglob("*.py")}


def _imports(path: Path, known: set[str]) -> set[str]:
    """Return the ``nppro`` modules imported by a source file (absolute names)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] != "nppro":
                continue
            found.add(node.module)
            # `from nppro._core import engine` imports the module nppro._core.engine
            found.update(f"{node.module}.{a.name}" for a in node.names
                         if f"{node.module}.{a.name}" in known)  # fmt: skip
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.split(".")[0] == "nppro")
    return found


def _graph() -> dict[str, set[str]]:
    known = _modules()
    return {_module_name(p): _imports(p, known) for p in sorted(SRC.rglob("*.py"))}


def _layer(module: str) -> int:
    """0 core, 1 convex, 2 discrete."""
    if module.startswith(("nppro._core", "nppro._typing")):
        return 0
    return 2 if module.startswith("nppro.discrete") else 1


def test_imports_point_downward() -> None:
    bad = [
        (module, target)
        for module, imports in _graph().items()
        for target in imports
        if target.startswith("nppro.") and _layer(target) > _layer(module)
    ]
    assert not bad, bad


# floating-point constants that are no thresholds: mathematics, codes, sizes and test tools
NOT_SETTINGS = {"INF", "_GOLDEN", "BIG_INT", "MOVING", "_SYMMETRY_RTOL", "NO_RESULT"}


def _has_float(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Constant) and isinstance(n.value, float) for n in ast.walk(node))


def test_thresholds_live_in_settings() -> None:
    # one place for every tuned number: no other module of the solver defines a float constant
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        module = _module_name(path)
        if module == "nppro.testing" or _layer(module) == 2 or path.stem == "settings":
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            targets = [node.target] if isinstance(node, ast.AnnAssign) else (
                node.targets if isinstance(node, ast.Assign) else []
            )  # fmt: skip
            names = {t.id for t in targets if isinstance(t, ast.Name)} - NOT_SETTINGS
            value = getattr(node, "value", None)
            if names and value is not None and _has_float(value):
                bad.append((module, names))
    assert not bad, bad
