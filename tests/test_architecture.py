"""Layering of the ecosystem (MASTER_PLAN §3.3, rules R1 and R2), checked on the import graph.

Layers, lowest first: ``core`` (``nppro._core``, ``nppro._typing`` and the façade
``nppro.core``), ``convex`` (everything else of today's package, façade ``nppro.convex``),
``discrete`` (``nppro.discrete``, not written yet). Imports point downward only.

The two allow-lists below describe the code as it is. They may only shrink: when ``_core``
becomes ``core`` (MASTER_PLAN §3.4) the legacy importers disappear from them.
"""

from __future__ import annotations

import ast
from pathlib import Path

import nppro

SRC = Path(nppro.__file__).parent

# modules of today's package that are shared types of the core layer (to move into it later)
SHARED_TYPES = {
    "nppro.problem", "nppro.result", "nppro.kkt", "nppro.certificates", "nppro.sparse",
    "nppro._typing",
}  # fmt: skip

# R2, legacy: modules above the core that import its private modules (`nppro._core.*`).
# The contract of nppro.core replaces these imports; the set must shrink, never grow.
LEGACY_PRIVATE_IMPORTERS = {"nppro.api", "nppro.presolve", "nppro._interrupt", "nppro.core"}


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
    if module.startswith("nppro._core") or module == "nppro.core" or module in SHARED_TYPES:
        return 0
    if module.startswith("nppro.discrete"):
        return 2
    return 1


def test_core_imports_only_core() -> None:
    # R1: the implementation under nppro._core imports only itself and nppro._typing; the
    # façade nppro.core and the shared types may also import the shared types
    bad = []
    for module, imports in _graph().items():
        if _layer(module) != 0:
            continue
        internal = module.startswith("nppro._core")
        for target in imports:
            if not target.startswith("nppro."):
                continue
            ok = target.startswith("nppro._core") or target == "nppro._typing"
            if not internal:
                ok = ok or target == "nppro.core" or target in SHARED_TYPES
            if not ok:
                bad.append((module, target))
    assert not bad, bad


def test_imports_point_downward() -> None:
    # R1: a module imports only from its own layer or a lower one
    bad = [
        (module, target)
        for module, imports in _graph().items()
        for target in imports
        if target.startswith("nppro.") and _layer(target) > _layer(module)
    ]
    assert not bad, bad


def test_convex_does_not_import_discrete() -> None:
    graph = _graph()
    for module, imports in graph.items():
        if not module.startswith("nppro.discrete"):
            assert not any(t.startswith("nppro.discrete") for t in imports), module


def test_private_core_modules_have_only_the_legacy_importers() -> None:
    # R2: outside the core, only the listed legacy modules touch nppro._core. The list is
    # exact, so removing an importer (good) requires editing it, and adding one (bad) fails.
    importers = {
        module
        for module, imports in _graph().items()
        if _layer(module) != 0 and any(t.startswith("nppro._core") for t in imports)
    }
    importers |= {
        m for m, imports in _graph().items()
        if m == "nppro.core" and any(t.startswith("nppro._core") for t in imports)
    }  # fmt: skip
    assert importers == LEGACY_PRIVATE_IMPORTERS, importers ^ LEGACY_PRIVATE_IMPORTERS


def test_facades_expose_the_same_objects_as_the_top_level() -> None:
    import nppro.convex as convex
    import nppro.core as core

    for name in ("Solver", "solve_qp", "solve_lp", "Options", "presolve", "Problem", "Result"):
        assert getattr(convex, name) is getattr(nppro, name), name
    for name in ("Problem", "Result", "Status", "kkt_residuals", "certificate_residuals"):
        assert getattr(core, name) is getattr(nppro, name), name
    assert core.engine.iterate is nppro._core.engine.iterate
    assert core.CORE_API_LEVEL == 0


def test_facade_all_names_exist() -> None:
    import nppro.convex as convex
    import nppro.core as core

    for module in (core, convex):
        assert all(hasattr(module, name) for name in module.__all__), module.__name__


# floating-point constants that are no thresholds: mathematics, codes, sizes and test tools
NOT_SETTINGS = {"INF", "_GOLDEN", "BIG_INT", "MOVING", "_SYMMETRY_RTOL", "NO_RESULT"}


def _has_float(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Constant) and isinstance(n.value, float) for n in ast.walk(node))


def test_thresholds_live_in_settings() -> None:
    # one place for every tuned number: no other module of the solver defines a float constant
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        module = _module_name(path)
        if module.startswith(("nppro.testing", "nppro.discrete")) or path.stem == "settings":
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
