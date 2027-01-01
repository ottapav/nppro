"""The examples of the documentation run, and give the results they state.

* The docstrings of the package, as doctests.
* The Python blocks of README.md and the user guide. They leave the data out; ``_names`` has them.
* The calls in the tables of both pages (``solve_ls(C, d, wC=1.5)``). An ellipsis stands for
  anything: here for ``None``, the default.
* The C program of ``docs/c-interface.md`` and the one at the top of ``nppro.h``, compiled and
  linked with the C library of each build in ``NPPRO_CPP_BUILD``.
"""

from __future__ import annotations

import ast
import doctest
import importlib
import pkgutil
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import nppro
from cpp_core import EACH_NPPRO

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
GUIDE = ROOT / "docs" / "user-guide.md"
C_PAGE = ROOT / "docs" / "c-interface.md"
HEADER = ROOT / "cpp" / "include" / "nppro.h"

pytestmark = pytest.mark.skipif(
    not (ROOT / "tools").exists(), reason="the documents are not in this distribution"
)


def _modules() -> list[str]:
    found = pkgutil.walk_packages(nppro.__path__, "nppro.")
    return ["nppro", *sorted(m.name for m in found if "_cpp" not in m.name)]


def test_the_examples_of_the_docstrings() -> None:
    results = [doctest.testmod(importlib.import_module(name)) for name in _modules()]
    assert sum(r.failed for r in results) == 0
    assert sum(r.attempted for r in results) > 50  # they were found


def _blocks(page: Path, language: str) -> list[Any]:
    """Return the code blocks of a page, each with the number of its line as test id."""
    text = page.read_text(encoding="utf-8") if page.exists() else ""
    return [
        pytest.param(page, m[1], id=f"{page.name}-{text[: m.start()].count(chr(10)) + 1}")
        for m in re.finditer(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)
    ]


def _names() -> dict[str, Any]:
    """Return what the examples use without a definition: a small problem of each kind."""
    rng = np.random.default_rng(0)
    n, m, k = 6, 4, 3
    root, A, C = rng.normal(size=(n, n)), rng.normal(size=(m, n)), rng.normal(size=(20, n))
    H, s, d = root @ root.T + np.eye(n), rng.normal(size=n), C @ np.ones(n)
    t = np.linspace(0.0, 3.0, 40)
    names = {name: getattr(nppro, name) for name in nppro.__all__}
    names |= {"np": np, "n": n, "m": m, "k": k, "H": H, "f": rng.normal(size=n), "A": A, "C": C,
              "d": d, "lbA": -np.ones(m), "ubA": np.ones(m), "l": -1.0, "u": 1.0,
              "x0": np.zeros(n), "G": rng.normal(size=(k, n)), "g": np.ones(k), "sigma": 0.1,
              "new_f": rng.normal(size=n), "new_lbA": np.full(m, -2.0), "new_H": H + np.eye(n),
              "new_A": 1.1 * A, "s": s, "C0": C[:10], "d0": d[:10], "stream": [(C[0], d[0])],
              "outputs": [0, 2], "x_wanted": np.ones(n), "df": rng.normal(size=n)}  # fmt: skip
    names["problem"] = nppro.Problem(H, names["f"], A, lbA=-np.ones(m), ubA=np.ones(m))
    names |= {
        "lb": -9.0,
        "ub": 9.0,
        "w": 1.0,
        "mu": 1.0,
        "μ": 1.0,
        "rho": 0.5,
        "X": C,
        "V": np.ones(n),
    }
    names |= {"v": np.ones(n), "c": C[0], "options": nppro.Options()}
    names["presolved"] = nppro.presolve(names["problem"])
    names["y"] = (H + np.eye(n)) @ s  # the change of a gradient, for BFGS
    names["t"], names["data"] = t, 2.0 * np.exp(-1.3 * t) + 0.5
    names["residual"] = lambda b: b[0] * np.exp(-b[1] * t) + b[2] - names["data"]
    names["jacobian"] = None
    return names


def _stated(comment: str) -> list[list[float]]:
    """Return the vectors that a comment states: ``# OPTIMAL, [0.5, 0.5], [1.5]``."""
    return [ast.literal_eval(v) for v in re.findall(r"\[[-\d., ]+\]", comment)]


@pytest.mark.parametrize(("page", "code"), [*_blocks(README, "python"), *_blocks(GUIDE, "python")])
def test_a_python_block_runs(page: Path, code: str) -> None:
    names = _names()
    if page == README:  # complete programs; the second goes on from the first
        names = {"np": np}
    if "def residual" in code:
        code = code.replace("t, y = ...", "t, y = t, data")
    lines = code.splitlines(keepends=True)
    for node in ast.parse(code).body:
        source = "".join(lines[node.lineno - 1 : node.end_lineno])
        if not isinstance(node, ast.Expr):
            exec(compile(source, page.name, "exec"), names)
            continue
        value = eval(compile(ast.Expression(node.value), page.name, "eval"), names)
        stated = _stated(source.partition("#")[2])
        arrays = [a for a in (value if isinstance(value, tuple) else (value,))
                  if isinstance(a, np.ndarray)]  # fmt: skip
        if stated:
            assert [a.tolist() for a in arrays] == [pytest.approx(v) for v in stated]


def _calls(page: Path) -> list[Any]:
    """Return the calls in the first two columns of the tables of a page."""
    out: dict[str, Any] = {}
    text = page.read_text(encoding="utf-8") if page.exists() else ""
    for line in re.findall(r"^\|.*$", text, flags=re.MULTILINE):
        for code in re.findall(
            r"`((?:solve_\w+|solver\.\w+|presolve|Problem|Solver)\(.*?\))`", line
        ):
            out.setdefault(code, pytest.param(code, id=code))
    return list(out.values())


@pytest.mark.parametrize("code", [*_calls(README), *_calls(GUIDE)])
def test_a_call_in_a_table_runs(code: str) -> None:
    names = _names()
    if "loss" in code or "svm" in code or "y[:, None]" in code:
        names["y"] = np.where(np.arange(20) % 2 == 0, 1.0, -1.0)
    elif "add_rows(c, y" in code:
        names["y"] = 1.0
    if "solver" in code:
        fit = "rows" in code
        problem = nppro.Problem(None, np.zeros(6), C=names["C"], d=names["d"])
        names["solver"] = nppro.Solver(problem if fit else names["problem"])
        names["solver"].solve()
        names["g"] = 1.0  # update_hessian(V, g)
    if "nls" in code:
        names["x0"], names["A"] = [1.0, 1.0, 0.0], None
    if "remove_rows" in code:  # rows that are in the fit, and can leave it
        names["C"], names["d"] = names["C"][:2], names["d"][:2]
    code = code.replace("dtype=…", "dtype=np.float64")
    value = eval(re.sub(r", …|…", lambda m: "" if m[0] != "…" else "None", code), names)
    if isinstance(value, nppro.Result):
        assert value.ok or "lp(f" in code  # (an LP with these few bounds has no solution)


def _page_program() -> tuple[str, str]:
    """Return the first C block of the page, a complete program, and the output it states."""
    code = _blocks(C_PAGE, "c")[0].values[1]
    stated = re.search(r"/\* ([-\d. ]+) \*/", code)
    assert stated is not None
    return code, stated[1]


def _header_program() -> tuple[str, str]:
    """Return the example at the top of the header, made a program, and its solution."""
    text = HEADER.read_text(encoding="utf-8")
    body = text[text.index("nppro_problem p =") : text.index("free(memory);")]
    body = re.sub(r"(?<=;)\s+(first solve|from the last solution)", "", body)
    return (
        f"""#include <nppro.h>
#include <stdio.h>
#include <stdlib.h>
int main(void) {{
  const double H[] = {{2, 0, 0, 2}}, f[] = {{-2, -5}}, ub[] = {{1, 1}}, f_new[] = {{-1, -3}};
  {body.replace("...", "return 1;")}
  printf("%g %g", r.x[0], r.x[1]);
  free(memory);
  return 0;
}}""",
        "0.5 1",
    )


@EACH_NPPRO
@pytest.mark.parametrize("example", [_page_program, _header_program])
def test_a_c_example_compiles_and_runs(
    path: Path, example: Callable[[], tuple[str, str]], tmp_path: Path
) -> None:
    code, output = example()
    source, binary = tmp_path / "example.c", tmp_path / "example"
    source.write_text(code, encoding="utf-8")
    link = [str(path), f"-Wl,-rpath,{path.parent}", "-lm"]
    flags = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(HEADER.parent)]
    subprocess.run(["cc", *flags, str(source), *link, "-o", str(binary)], check=True)
    done = subprocess.run([binary], check=True, capture_output=True, text=True)
    assert done.stdout.split() == output.split()
