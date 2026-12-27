"""Generate the *Package layout* block of docs/development.md from the source tree.

Every module and package under ``src/nppro`` is listed with the first line of its docstring,
so the layout cannot fall behind the code: ``tests/test_docs.py`` fails when the block in
that page differs from what this script writes. After adding, renaming or removing a module, or
changing the first line of its docstring, run::

    python tools/package_layout.py --update

A package is described by the docstring of its ``__init__.py``. Cross references such as
``(ROADMAP §6.4)`` and reST markup are left out of the page; the docstrings keep them.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "nppro"
PAGE = ROOT / "docs" / "development.md"
START = "<!-- layout:start -->"
END = "<!-- layout:end -->"
FIX = "tools/package_layout.py --update"

_REFERENCE = re.compile(r"\s*\((?:ROADMAP|docs|MASTER_PLAN|E\d|D\d+|M\d+)[^()]*\)")
_ROLE = re.compile(r":[a-z]+:`(~?)([\w.]+)`")


def summary(path: Path) -> str:
    """Return the first line of the docstring of ``path``: no references, markup, final period."""
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
    if not doc:
        raise ValueError(f"{path.relative_to(ROOT)} has no docstring: the layout needs one")
    line = doc.splitlines()[0].strip()
    line = _REFERENCE.sub("", line)
    line = _ROLE.sub(lambda m: m[2].rsplit(".", 1)[-1] if m[1] else m[2], line)
    line = line.replace("``", "")
    return line.rstrip(".").rstrip()


def _key(path: Path) -> tuple[str, str]:
    return (path.name.lstrip("_").lower(), path.name)


def _entries(directory: Path, depth: int) -> list[tuple[str, str]]:
    """``(indented name, summary)`` of the modules, then the subpackages, of ``directory``."""
    files = sorted((p for p in directory.glob("*.py") if p.name != "__init__.py"), key=_key)
    packages = sorted(
        (p for p in directory.iterdir() if p.is_dir() and (p / "__init__.py").exists()),
        key=_key,
    )
    indent = "  " * depth
    out = [(indent + p.name, summary(p)) for p in files]
    for p in packages:
        out.append((f"{indent}{p.name}/", summary(p / "__init__.py")))
        out.extend(_entries(p, depth + 1))
    return out


def layout() -> str:
    """Return the block, fenced, as it stands between the markers of the page."""
    rows = [("src/nppro/", summary(PACKAGE / "__init__.py")), *_entries(PACKAGE, 1)]
    width = max(len(name) for name, _ in rows) + 2
    body = "\n".join(f"{name.ljust(width)}{text}".rstrip() for name, text in rows)
    return f"```\n{body}\n```"


def current(page: str) -> str:
    """Return the block between the markers of ``page``."""
    if START not in page or END not in page:
        raise ValueError(f"docs/development.md lacks the markers {START} … {END}")
    return page.split(START, 1)[1].split(END, 1)[0].strip("\n")


def update(page: str) -> str:
    """Return ``page`` with the block between the markers regenerated."""
    head, rest = page.split(START, 1)
    tail = rest.split(END, 1)[1]
    return f"{head}{START}\n{layout()}\n{END}{tail}"


def main() -> None:
    """Check the block, or rewrite it with ``--update``."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--update", action="store_true", help="rewrite the block in docs/development.md"
    )
    args = ap.parse_args()
    text = PAGE.read_text(encoding="utf-8")
    if args.update:
        new = update(text)
        if new != text:
            PAGE.write_text(new, encoding="utf-8")
        print("docs/development.md", "updated" if new != text else "unchanged")
    elif current(text) != layout():
        sys.exit(f"docs/development.md: the package layout is stale; run python {FIX}")
    else:
        print("docs/development.md: the package layout is current")


if __name__ == "__main__":
    main()
