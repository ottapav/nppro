"""The documentation stays in step with the repository.

* The *Package layout* block of the README is generated from the module docstrings
  (``tools/readme_layout.py``) and must match the source tree.
* Every repository path that the README and ``docs/`` mention must exist (a glob must match),
  so a renamed or removed file cannot leave a reference behind. ROADMAP, MASTER_PLAN and the
  CHANGELOG are records of plans and history and are not checked.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "readme_layout.py"
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]

# Paths that the documents name as work to come, with the document that plans them.
PLANNED = {
    "experiments/dual_form",  # docs/decisions/E1-node-solve.md: the S1 prototype
}

# A repository path: a top-level directory and what follows, or a module of the package.
_PATH = re.compile(
    r"(?<![\w/.-])("
    r"(?:src|benchmarks|tests|docs|experiments|tools|\.github)/[\w./*-]*[\w/*]"
    r"|_core/\w+\.py|nppro/[\w/]+\.py"
    r")"
)

pytestmark = pytest.mark.skipif(not TOOL.exists(), reason="tools/ is not in this distribution")


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("readme_layout", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_package_layout_in_the_readme_matches_the_source_tree() -> None:
    tool = _tool()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert tool.current(readme) == tool.layout(), f"stale layout: run python {tool.FIX}"


def test_every_module_has_a_docstring_with_a_summary_line() -> None:
    tool = _tool()
    for path in sorted((ROOT / "src" / "nppro").rglob("*.py")):
        assert tool.summary(path), path


def _exists(reference: str) -> bool:
    candidates = [reference]
    if reference.startswith("_core/"):
        candidates.append(f"src/nppro/{reference}")
    if reference.startswith("nppro/"):
        candidates.append(f"src/{reference}")
    for c in candidates:
        if "*" in c:
            if any(ROOT.glob(c)):
                return True
        elif (ROOT / c).exists():
            return True
    return False


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_the_paths_a_document_names_exist(doc: Path) -> None:
    text = doc.read_text(encoding="utf-8")
    missing = sorted(
        {r for r in _PATH.findall(text) if r.rstrip("/") not in PLANNED and not _exists(r)}
    )
    assert not missing, f"{doc.relative_to(ROOT)} names paths that do not exist: {missing}"
