"""Measure what the problems share in the core, and draw the figures of docs/shared-core.md.

Random problems of every class are solved with the JIT off, and the statements of ``nppro.core``
that ran are recorded. That gives the filled dots of the figure (a problem runs a building block if
one of its marker functions ran) and the share of its statements that a QP runs too. Run it after
a change of the core that moves work between modules (about a minute)::

    python tools/shared_core.py            # print the table
    python tools/shared_core.py --update   # and write the figures and the table of the page
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "src" / "nppro" / "core"
PAGE = ROOT / "docs" / "shared-core.md"
ASSETS = ROOT / "docs" / "assets"
START, END = "<!-- shares:start -->", "<!-- shares:end -->"
SEEDS = 300

#: The problems of the figure, today's solver.
PROBLEMS = {
    "qp": "QP",
    "semidefinite": "QP, semidefinite H",
    "lp": "LP",
    "fit": "Least squares",
    "recursive": "Rows added and removed",
    "nonlinear": "Nonlinear least squares",
    "soft": "Soft fit, squared-hinge SVM",
    "penalty": "Penalties, hinge SVM",
    "derivative": "Derivatives",
}
#: The building blocks, two lines each, with the functions that show their use.
BLOCKS = {
    ("Dyadic", "rotations"): ["kernels._rotation", "kernels.dyadic_remove_row"],
    ("Face factor", "[U | X]"): ["face._forward"],
    ("Active-set", "engine"): ["engine.iterate"],
    ("Checked", "exit"): ["measure.residuals"],
    ("Prediction", "pass"): ["predict._minimize_pass"],
    ("Projected", "path"): ["path.search"],
    ("Proximal", "passes"): ["prox._ray"],
    ("Row factor", "of C"): ["rows.rotate_in"],
    ("Loop of", "warm runs"): ["penalty.cross", "soft.activate", "prox._ray"],
}
EVERY = 4  # the first blocks, which every problem runs
ABOVE = {"nonlinear": {8}}  # its loop of warm runs is above the core, in nppro.nonlinear
#: What is within reach: number and name, the blocks it would use as they are, what was seen.
NEXT = [
    ("2", "Huber fit", {0, 4}, "0.5 ms, not 25"),
    ("3", "Mixed-integer QP", {0, 1, 2, 3, 4, 5, 6, 8}, "prototype"),
]
MORE = ("1", "soft", 4)  # a block that could do more for a problem of today


# ------------------------------------------------------------------------------ measuring
def _problems(key: str) -> Iterator[Callable[[], object]]:
    """Yield the solves of a class; what runs before a yield is not recorded."""
    import numpy as np

    from nppro import Options, Problem, Solver, solve_nls, solve_svm
    from nppro.testing import random_lp, random_psd_qp, random_qp

    def twice(p: Problem, o: Options, **change: Any) -> Callable[[], object]:
        def solve() -> object:
            s = Solver(p, o)
            s.solve()
            return s.update(**change).solve()

        return solve

    for seed in range(SEEDS):
        r = np.random.default_rng(seed)
        n, m = int(r.integers(3, 14)), int(r.integers(1, 12))
        mc = n // 2 if seed % 5 == 0 and key == "fit" else int(r.integers(n + 1, 40))
        o = Options(predict=seed % 2 == 0)
        C, d = r.standard_normal((mc, n)), 2.0 * r.standard_normal(mc)
        A, f, zero = r.standard_normal((m, n)), r.standard_normal(n), np.zeros(n)
        hard: dict[str, Any] = {
            "A": A, "lbA": -0.4 - r.random(m), "ubA": 0.1 + r.random(m), "lb": -0.5, "ub": 0.7,
        }  # fmt: skip
        if key == "qp":
            p = random_qp(n, m, seed=seed)[0]
            yield twice(p, o, f=0.5 * p.f)
        elif key == "semidefinite":
            p = random_psd_qp(n, m, rank=max(1, n // 2), seed=seed)[0]
            yield twice(p, o, f=0.5 * p.f)
        elif key == "lp":
            p = random_lp(n, m, seed=seed)[0]
            yield twice(p, o, f=p.f + 0.1 * f)
        elif key == "fit":
            yield twice(Problem(None, zero, C=C, d=d, **hard), o, d=d + 0.1)
        elif key == "recursive":
            s = Solver(Problem(None, zero, C=C, d=d, **hard), o)
            s.solve()
            yield lambda s=s, C=C, d=d: s.add_rows(C[:3] + 0.1, d[:3]).solve()  # type: ignore[misc]
            if mc > n + 1:
                yield lambda s=s, C=C, d=d: s.remove_rows(C[:1], d[:1]).solve()  # type: ignore[misc]
        elif key == "nonlinear" and seed % 3 == 0:  # (a fit every third time: they take longer)
            yield lambda C=C, d=d, f=f, hard=hard: solve_nls(  # type: ignore[misc]
                lambda x: C @ x + 0.5 * np.sin(C @ x) - d, f,
                lambda x: (1.0 + 0.5 * np.cos(C @ x))[:, None] * C, **hard,
            )  # fmt: skip
        elif key == "soft":
            p = Problem(None, f, C=C, lbC=d - 0.3, ubC=d + 0.3, **(hard if seed % 3 else {}))
            yield twice(p, o, f=0.5 * f)
            yield lambda C=C: solve_svm(C, np.where(C[:, 0] > 0.2, 1, -1), 0.3)  # type: ignore[misc]
        elif key == "penalty":
            wx = 0.7 if seed % 4 == 0 else None
            p = Problem(C.T @ C / mc, 3.0 * f, **hard, wA=2.0 * r.random(m), wx=wx)
            yield twice(p, o, f=6.0 * f)
            yield Solver(Problem(None, zero, C, lbA=d, ubA=d, wA=1.0), o).solve
        elif key == "derivative":
            s = Solver(random_qp(n, m, seed=seed)[0], o)
            s.solve()
            yield lambda s=s, f=f: (s.gradient(f), s.derivative(f=f))  # type: ignore[misc]
            if mc >= 2 * n:  # enough rows outside for a unique solution
                s = Solver(Problem(None, f, C=C, lbC=d - 0.1, ubC=d + 0.1, **hard), o)
                s.solve()
                yield lambda s=s, f=f: s.gradient(f)  # type: ignore[misc]


def _record(key: str) -> None:
    """Print the statements of the core that the problems of a class ran, by module."""
    import coverage

    cov = coverage.Coverage(data_file=None, include=[f"{CORE}/*.py"], config_file=False)
    for solve in _problems(key):
        cov.start()
        solve()
        cov.stop()
    ran = {}
    for name in cov.get_data().measured_files():
        _, statements, _, missing, _ = cov.analysis2(name)
        ran[Path(name).stem] = sorted(set(statements) - set(missing))
    print(json.dumps(ran))


def measure() -> dict[str, set[tuple[str, int]]]:
    """Return the statements (module, line) that each class of problems runs."""
    env = dict(os.environ, NUMBA_DISABLE_JIT="1", PYTHONPATH=str(ROOT / "src"))
    out = {}
    for key in PROBLEMS:
        run = subprocess.run(
            [sys.executable, __file__, "--record", key], env=env, capture_output=True, text=True,
            check=True,
        )  # fmt: skip
        out[key] = {(module, k) for module, lines in json.loads(run.stdout).items() for k in lines}
    return out


def _functions() -> dict[str, range]:
    """Return the lines of the body of every function of the core."""
    out = {}
    for path in CORE.glob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef):
                out[f"{path.stem}.{node.name}"] = range(node.lineno + 1, (node.end_lineno or 0) + 1)
    return out


def used(ran: dict[str, set[tuple[str, int]]]) -> dict[str, set[int]]:
    """Return the building blocks (by position) that each class of problems runs."""
    functions = _functions()

    def runs(lines: set[tuple[str, int]], name: str) -> bool:
        return any((name.split(".")[0], k) in lines for k in functions[name])

    return {
        key: ABOVE.get(key, set())
        | {b for b, names in enumerate(BLOCKS.values()) if any(runs(s, f) for f in names)}
        for key, s in ran.items()
    }


def shares(ran: dict[str, set[tuple[str, int]]]) -> dict[str, float]:
    """Return the share of the statements of each class that a QP runs too."""
    return {key: len(s & ran["qp"]) / len(s) for key, s in ran.items()}


def table(ran: dict[str, set[tuple[str, int]]]) -> str:
    """Return the table of the page: how much each class runs, and where the rest of it is."""
    rows = [
        "| Problem | Statements it runs | A QP runs them too | Where the others are |",
        "|---|---|---|---|",
    ]
    for key, share in shares(ran).items():
        others: dict[str, int] = {}
        for module, _ in ran[key] - ran["qp"]:
            others[module] = others.get(module, 0) + 1
        most = sorted(others.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        where = ", ".join(f"`{module}` {count}" for module, count in most) or "–"
        rows.append(f"| {PROBLEMS[key]} | {len(ran[key])} | {share:.0%} | {where} |")
    solves = [ran[k] for k in PROBLEMS if k != "derivative"]
    common = len(set.intersection(*solves))
    rows.append(f"\n{common} statements run in every one of these solves (all rows but the last).")
    return "\n".join(rows)


# ------------------------------------------------------------------------------- drawing
LIGHT = {
    "ink": "#1c1c1c", "muted": "#59636e", "line": "#d1d9e0", "panel": "#f6f8fa",
    "now": "#0969da", "now_bg": "#ddf4ff", "next": "#1a7f37", "next_bg": "#dafbe1",
}  # fmt: skip
DARK = {
    "ink": "#f0f6fc", "muted": "#9198a1", "line": "#3d444d", "panel": "#151b23",
    "now": "#4493f8", "now_bg": "#121d2f", "next": "#3fb950", "next_bg": "#12261e",
}  # fmt: skip
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


class Drawing:
    """An SVG of 640 px width in one of the two color schemes."""

    def __init__(self, height: int, title: str, label: str, colors: dict[str, str]) -> None:
        self.c = colors
        self.height, self.title, self.label = height, title, label
        self.parts: list[str] = []

    def text(self, x: float, y: float, s: str, size: float = 13, ink: str = "ink",
             anchor: str = "start", weight: int = 400, turn: bool = False) -> None:  # fmt: skip
        """Write ``s`` at the baseline ``(x, y)``; ``turn``: upwards."""
        at = f'transform="translate({x:g} {y:g}) rotate(-90)"' if turn else f'x="{x:g}" y="{y:g}"'
        self.parts.append(
            f'<text {at} text-anchor="{anchor}" font-family="{SANS}" font-size="{size:g}" '
            f'font-weight="{weight}" fill="{self.c[ink]}">{s}</text>'
        )

    def box(self, x: float, y: float, w: float, h: float, fill: str, line: str = "none",
            radius: float = 8, dash: str = "") -> None:  # fmt: skip
        """Draw a rounded rectangle."""
        stroke = "none" if line == "none" else self.c[line]
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        color = "none" if fill == "none" else self.c[fill]
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{radius:g}" '
            f'fill="{color}" stroke="{stroke}" stroke-width="1.5"{extra}/>'
        )

    def circle(self, x: float, y: float, r: float, fill: str, line: str, dash: str = "") -> None:
        """Draw a circle."""
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        color = "none" if fill == "none" else self.c[fill]
        self.parts.append(
            f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{color}" stroke="{self.c[line]}" '
            f'stroke-width="2"{extra}/>'
        )

    def path(self, d: str, line: str, width: float = 1.5, dash: str = "") -> None:
        """Draw a line."""
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{self.c[line]}" stroke-width="{width:g}"{extra}/>'
        )

    def number(self, x: float, y: float, s: str) -> None:
        """Draw the number of an idea, as in the table of the page."""
        self.circle(x, y, 8.5, "next_bg", "next")
        self.text(x, y + 4, s, 11.5, "ink", "middle", 600)

    def svg(self) -> str:
        """Return the file."""
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 {self.height}" width="640" '
            f'height="{self.height}" role="img" aria-label="{self.label}">\n'
            f"<title>{self.title}</title>\n" + "\n".join(self.parts) + "\n</svg>\n"
        )


def matrix(dots: dict[str, set[int]], share: dict[str, float], colors: dict[str, str]) -> str:
    """Draw the problems against the building blocks."""
    x0, dx, top, dy, bar = 232, 33, 122, 29, 536
    n = len(PROBLEMS)
    below = top + n * dy + 34
    height = below + len(NEXT) * dy + 42
    g = Drawing(
        height, "What the problems share",
        "Problems of NPPro against the building blocks of its core. Dyadic rotations, the face "
        "factor, the engine and the checked exit serve every problem; prediction, projected path, "
        "proximal passes, row factor and warm runs serve several. Below: what is within reach.",
        colors,
    )  # fmt: skip
    wide, full = len(BLOCKS) * dx, n * dy
    g.box(x0 - 3, 4, EVERY * dx + 2, below + len(NEXT) * dy + 2, "now_bg")
    g.text(x0 + EVERY * dx / 2 - 2, 20, "every solve", 12, "now", "middle", 600)
    g.text(x0 + (EVERY + len(BLOCKS)) * dx / 2, 20, "where it helps", 12, "muted", "middle", 600)
    for b, (first, second) in enumerate(BLOCKS):
        x = x0 + b * dx + dx / 2
        g.text(x - 3, top - 8, first, 12, "ink", turn=True)
        g.text(x + 10, top - 8, second, 12, "ink", turn=True)
    g.text(bar, top - 22, "of its code,", 12, "muted")
    g.text(bar, top - 8, "a QP runs too", 12, "muted")
    g.text(8, top - 8, "Today", 14, "ink", weight=600)
    for k, (key, name) in enumerate(PROBLEMS.items()):
        y = top + k * dy
        g.path(f"M8 {y}H632", "line", 1)
        g.text(8, y + 19, name, 13)
        for b in sorted(dots[key]):
            g.circle(x0 + b * dx + dx / 2, y + dy / 2, 6, "now", "now")
        g.box(bar, y + 9, 56 * share[key], 11, "now", radius=2)
        g.text(632, y + 19, f"{share[key]:.0%}", 12, "ink", "end")
        if key == MORE[1]:
            g.circle(x0 + MORE[2] * dx + dx / 2, y + dy / 2, 11, "none", "next", "3 2.5")
            g.number(x0 - 16, y + dy / 2, MORE[0])
    g.path(f"M8 {top + full}H632", "line", 1)
    g.text(8, below - 9, "Within reach", 14, "next", weight=600)
    for k, (number, name, blocks, seen) in enumerate(NEXT):
        y = below + k * dy
        g.path(f"M8 {y}H632", "line", 1)
        g.text(8, y + 19, name, 13)
        g.number(x0 - 16, y + dy / 2, number)
        for b in sorted(blocks):
            g.circle(x0 + b * dx + dx / 2, y + dy / 2, 6, "none", "next")
        g.text(x0 + wide + 7, y + 19, seen, 12, "muted")
    y = below + len(NEXT) * dy
    g.path(f"M8 {y}H632", "line", 1)
    y += 26
    for x, fill, line, s in (
        (16, "now", "now", "runs it today (measured)"),
        (206, "none", "next", "would use it as it is"),
    ):
        g.circle(x, y - 4, 6, fill, line)
        g.text(x + 14, y, s, 12, "muted")
    g.circle(372, y - 4, 6, "now", "now")
    g.circle(372, y - 4, 11, "none", "next", "3 2.5")
    g.text(390, y, "could do more here", 12, "muted")
    g.number(526, y - 4, "1")
    g.text(540, y, "see the table", 12, "muted")
    return g.svg()


def rows_figure(colors: dict[str, str]) -> str:
    """Draw the four costs of a row: stiffness against limit."""
    g = Drawing(
        356, "One cost for every row",
        "Cost of a row by its distance to its range, two by two. Stiffness grows, no limit: a hard "
        "row. Stiffness grows, force limited to w: a penalized row. Stiffness 1, no limit: a soft "
        "row. Stiffness 1, force limited to w: the Huber cost, not offered yet.",
        colors,
    )  # fmt: skip
    g.text(233, 18, "force without limit", 13, "muted", "middle", 600)
    g.text(509, 18, "force at most w", 13, "muted", "middle", 600)
    g.text(20, 108, "stiffness σ", 13, "muted", "middle", 600, turn=True)
    g.text(38, 108, "grows", 13, "muted", "middle", turn=True)
    g.text(56, 108, "pass by pass", 13, "muted", "middle", turn=True)
    g.text(29, 272, "stiffness", 13, "muted", "middle", 600, turn=True)
    g.text(47, 272, "σ = 1", 13, "muted", "middle", turn=True)
    cells = [
        (100, 28, "Hard row", "lbA, ubA", "enforced", "hard"),
        (376, 28, "Penalized row", "wA", "w·dist", "priced"),
        (100, 192, "Soft row of a fit", "lbC, ubC", "½·dist²", "soft"),
        (376, 192, "Huber row", "not offered yet", "½·dist², then w·dist", "huber"),
    ]
    for x, y, name, data, cost, kind in cells:
        new = kind == "huber"
        g.box(x, y, 256, 152, "none" if new else "panel", "next" if new else "line", 10,
              "6 5" if new else "")  # fmt: skip
        g.text(x + 14, y + 24, name, 15, "ink", weight=600)
        g.text(x + 14, y + 42, data, 12, "next" if new else "muted")
        g.text(x + 242, y + 24, cost, 12, "muted", "end")
        base, mid, half, scale = y + 134, x + 128, 34.0, 1.0
        g.path(f"M{x + 14} {base}H{x + 242}", "line", 1)
        for side in (-1, 1):
            g.path(f"M{mid + side * half:g} {base - 5}V{base + 5}", "muted", 1)

        def height(t: float, kind: str = kind) -> float:
            """Cost at the distance ``t`` (px) to the range."""
            if kind == "hard":
                return 14.0 * t
            if kind == "priced":
                return 1.0 * t
            bend = 32.0 if kind == "huber" else 1e9
            return 0.0145 * t * t if t < bend else 0.0145 * bend * (2.0 * t - bend)

        color = "next" if new else "now"
        for side in (-1, 1):
            points = [f"M{mid} {base}", f"L{mid + side * half:g} {base}"]
            t = 0.0
            while t <= 78.0 and height(t) <= 82.0:
                points.append(f"L{mid + side * (half + t):.1f} {base - scale * height(t):.1f}")
                t += 0.5 if kind == "hard" else 3.0
            g.path("".join(points), color, 2.5, "6 4" if new else "")
    return g.svg()


def main() -> int:
    """Measure, print, and with ``--update`` write the figures and the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="write the figures and the page")
    parser.add_argument("--record", metavar="CLASS", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.record:
        _record(args.record)
        return 0
    ran = measure()
    dots, share = used(ran), shares(ran)
    print(table(ran))
    for key, blocks in dots.items():
        print(f"{PROBLEMS[key]:30s}", *("●" if b in blocks else "·" for b in range(len(BLOCKS))))
    if args.update:
        for suffix, colors in (("", LIGHT), ("-dark", DARK)):
            files = {"shared_core": matrix(dots, share, colors), "row_costs": rows_figure(colors)}
            for name, svg in files.items():
                (ASSETS / f"nppro_{name}{suffix}.svg").write_text(svg, encoding="utf-8")
        page = PAGE.read_text(encoding="utf-8")
        head, rest = page.split(START, 1)
        tail = rest.split(END, 1)[1]
        PAGE.write_text(f"{head}{START}\n{table(ran)}\n{END}{tail}", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
