"""The documentation stays in step with the repository.

* The *Package layout* block of ``docs/development.md`` is generated from the module docstrings
  (``tools/package_layout.py``) and must match the source tree.
* Every repository path that the README and ``docs/`` mention must exist (a glob must match),
  and every relative link must lead to a file, and to a heading of it if it names one,
  so a renamed or removed file cannot leave a reference behind. MASTER_PLAN, the CHANGELOG and
  docs/history.md are records of plans and history and are not checked.
* The figures of ``docs/shared-core.md`` are drawn by ``tools/shared_core.py``, which looks for
  functions of the core by name: they must exist.
* ``cpp/src/settings.hpp`` is generated from ``core/settings.py`` (``tools/cpp_settings.py``).
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / "docs" / "history.md"
DOCS = [ROOT / "README.md", ROOT / "ROADMAP.md", *sorted((ROOT / "docs").rglob("*.md"))]
DOCS.remove(HISTORY)

# A repository path: a top-level directory and what follows, or a module of the package.
_PATH = re.compile(
    r"(?<![\w/.-])("
    r"(?:src|benchmarks|tests|docs|experiments|tools|\.github)/[\w./*-]*[\w/*]"
    r"|core/\w+\.py|nppro/[\w/]+\.py"
    r")"
)

pytestmark = pytest.mark.skipif(
    not (ROOT / "tools").exists(), reason="tools/ is not in this distribution"
)


def _tool(name: str = "package_layout") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_package_layout_matches_the_source_tree() -> None:
    tool = _tool()
    page = tool.PAGE.read_text(encoding="utf-8")
    assert tool.current(page) == tool.layout(), f"stale layout: run python {tool.FIX}"


def test_every_module_has_a_docstring_with_a_summary_line() -> None:
    tool = _tool()
    for path in sorted((ROOT / "src" / "nppro").rglob("*.py")):
        assert tool.summary(path), path


def test_the_settings_of_the_port_are_those_of_the_reference() -> None:
    tool = _tool("cpp_settings")
    assert tool.HEADER.read_text(encoding="utf-8") == tool.header(), f"run python {tool.FIX}"


def test_the_functions_that_mark_a_building_block_exist() -> None:
    tool = _tool("shared_core")
    marks = {name for names in tool.BLOCKS.values() for name in names}
    assert marks <= set(tool._functions())


def _exists(reference: str) -> bool:
    candidates = [reference]
    if reference.startswith("core/"):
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
    missing = sorted({r for r in _PATH.findall(text) if not _exists(r)})
    assert not missing, f"{doc.relative_to(ROOT)} names paths that do not exist: {missing}"


def _anchors(page: Path) -> set[str]:
    """Return the anchors GitHub gives the headings of ``page``."""
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.DOTALL)
    titles = re.findall(r"^#+ (.+)$", text, flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", t.lower()).strip().replace(" ", "-") for t in titles}


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_the_links_of_a_document_lead_somewhere(doc: Path) -> None:
    text = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.DOTALL)
    broken = []
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", link):
            continue
        name, _, anchor = link.partition("#")
        target = (doc.parent / name).resolve() if name else doc
        if not target.exists() or (anchor and anchor not in _anchors(target)):
            broken.append(link)
    assert not broken, f"{doc.relative_to(ROOT)}: broken links {broken}"
