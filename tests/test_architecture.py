"""Layering of the package: ``core`` < ``convex`` < ``discrete`` and ``nonlinear``, each a folder.

``nppro`` itself and ``nppro.testing`` are on top. Imports point downward only, leave
the private modules of another layer alone, and a layer runs when the ones above it are not there.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import nppro
from nppro.core import settings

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
            # `from nppro.core import engine` imports the module nppro.core.engine
            found.update(f"{node.module}.{a.name}" for a in node.names
                         if f"{node.module}.{a.name}" in known)  # fmt: skip
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.split(".")[0] == "nppro")
    return found


def _graph() -> dict[str, set[str]]:
    known = _modules()
    return {_module_name(p): _imports(p, known) for p in sorted(SRC.rglob("*.py"))}


#: The folders and what each stands on; the last two stand side by side
LAYERS = {
    "core": (), "convex": ("core",),
    "discrete": ("core", "convex"), "nonlinear": ("core", "convex"),
}  # fmt: skip


def _layer(module: str) -> int:
    """0 core, 1 convex, 2 what stands on it, 3 on top: ``nppro``, ``nppro.testing``."""
    part = (*module.split("."), "")[1]
    return len(LAYERS[part]) if part in LAYERS else 3


def _foreign_imports() -> list[tuple[str, str]]:
    """``(module, imported module)`` across folders."""
    return [
        (module, target)
        for module, imports in _graph().items()
        for target in imports
        if module.split(".")[1:2] != target.split(".")[1:2]
    ]


def test_imports_point_downward() -> None:
    bad = [(m, t) for m, t in _foreign_imports() if _layer(t) >= _layer(m)]
    assert not bad, bad


def test_layers_use_no_private_module_of_another() -> None:
    bad = [
        (module, target)
        for module, target in _foreign_imports()
        if any(part.startswith("_") for part in target.split(".")[2:])
    ]
    assert not bad, bad


@pytest.mark.parametrize("top", LAYERS)
def test_a_layer_runs_without_the_layers_above(top: str, tmp_path: Path) -> None:
    # a package with this layer and the ones below, and an empty __init__: every module imports
    package = tmp_path / "nppro"
    for layer in (*LAYERS[top], top):
        shutil.copytree(SRC / layer, package / layer, ignore=shutil.ignore_patterns("__pycache__"))
    (package / "__init__.py").touch()
    names = [_module_name(p) for p in sorted((SRC / top).rglob("*.py"))]
    # an editable install has a finder that would take the package from src instead
    code = "import importlib, sys\n"
    code += "sys.meta_path = [f for f in sys.meta_path if 'editable' not in type(f).__module__]\n"
    code += f"for name in {names}: importlib.import_module(name)\n"
    code += "import nppro; print(nppro.__file__)"
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "NPPRO_BACKEND": "numba"}  # the sources alone
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env, cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.strip()).parent.samefile(package)


# floating-point constants that are no thresholds: mathematics, codes, sizes and test tools
NOT_SETTINGS = {"_GOLDEN", "BIG_INT", "MOVING", "_SYMMETRY_RTOL", "NO_RESULT"}


def _has_float(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Constant) and isinstance(n.value, float) for n in ast.walk(node))


def test_the_number_of_settings_only_falls() -> None:
    """MASTER_PLAN §0.2, rule 2. Fewer: lower the number here. More: remove one first."""
    names = [name for name in vars(settings) if name.isupper()]
    assert len(names) == 50, sorted(names)


def test_thresholds_live_in_settings() -> None:
    # one place for every tuned number: no other module of the solver defines a float constant
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        module = _module_name(path)
        if _layer(module) >= 2 or path.stem == "settings":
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
