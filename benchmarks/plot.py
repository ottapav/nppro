"""Plot the solve time of the Maros–Mészáros problems at high accuracy (README figure, CI).

Reads ``maros_meszaros_dense_1e-9.json`` of ``benchmarks/testsets.py`` (absolute tolerances
1e-9, setup and solve timed together) and writes a light and a dark SVG: time against size
``n + m``, one mark per problem. A problem solved at 1e-9 is a filled circle; one that is not
(another status, such as ``SUBOPTIMAL``, or a measure above 1e-9) is a cross at the
time it took. The three slowest
problems are named.

When ``compare_maros_meszaros_dense_1e-9.json`` of ``benchmarks/compare.py`` is there too, it
also writes the performance profile of nppro, OSQP, DAQP and quadprog on the same problems
(``maros_meszaros_profile.svg`` and its dark twin): for each solver, the fraction of the
problems it solves within a factor τ of the fastest solver's time on that problem.

Usage::

    python benchmarks/plot.py RESULTS [--out docs/assets]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from report import solved

LEVEL = 1e-9
_KEYS = ("bg", "ink", "ink2", "grid", "mark", "bad")
THEMES = {  # the validated default palette: surface, inks, hairline, series 1, critical
    "": dict(
        zip(_KEYS, ("#ffffff", "#191919", "#666666", "#e7e7e7", "#257de0", "#dc3c3d"), strict=True)
    ),
    "-dark": dict(
        zip(_KEYS, ("#191919", "#efefef", "#9c9c9c", "#303030", "#338ced", "#dc3c3d"), strict=True)
    ),
}

COMPARE = "compare_maros_meszaros_dense_1e-9.json"
# solver: label, line style (identity is not colour alone), colour per theme (categorical slots)
SERIES = {
    "nppro": ("NPPro", "-", {"": "#257de0", "-dark": "#338ced"}),
    "osqp": ("OSQP", (0, (5, 2)), {"": "#f47230", "-dark": "#e76624"}),
    "daqp": ("DAQP", (0, (6, 2, 1.5, 2)), {"": "#00b894", "-dark": "#00a888"}),
    "quadprog": ("quadprog", (0, (1.5, 1.5)), {"": "#f2a600", "-dark": "#d28e05"}),
}


def draw(rows: list[dict[str, object]], theme: dict[str, str], path: Path) -> None:
    """Write one SVG of the problems ``rows`` in the colours of ``theme``."""
    plt.rcParams.update(
        {"font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "nppro"}
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.9), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    ok = [r for r in rows if solved(r, LEVEL)]
    bad = [r for r in rows if not solved(r, LEVEL)]

    def xy(rs: list[dict[str, object]]) -> tuple[list[float], list[float]]:
        return [r["n"] + r["m"] for r in rs], [1e3 * r["time"] for r in rs]  # type: ignore[operator]

    ax.scatter(*xy(ok), s=22, color=theme["mark"], edgecolors=theme["bg"], linewidths=0.8, zorder=3,
               label=f"solved at 1e-9 ({len(ok)})")  # fmt: skip
    ax.scatter(*xy(bad), s=34, marker="x", color=theme["bad"], linewidths=1.6, zorder=3,
               label=f"not solved at 1e-9 ({len(bad)})")  # fmt: skip
    named = sorted(rows, key=lambda r: -r["time"])[:3]  # type: ignore[operator]
    for r in named:
        ax.annotate(str(r["name"]), (r["n"] + r["m"], 1e3 * r["time"]), xytext=(5, 4),  # type: ignore[operator]
                    textcoords="offset points", fontsize=7.5, color=theme["ink2"])  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("problem size  n + m", color=theme["ink2"], fontsize=9)
    ax.set_ylabel("setup + solve time  (ms)", color=theme["ink2"], fontsize=9)
    ax.grid(color=theme["grid"], linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["grid"])
    ax.tick_params(colors=theme["ink2"], labelsize=8, length=0)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    for t in leg.get_texts():
        t.set_color(theme["ink"])
    ax.set_title("Maros–Mészáros (dense subset), absolute tolerance 1e-9", loc="left",
                 fontsize=10, color=theme["ink"])  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=theme["bg"])
    plt.close(fig)


def profile(data: dict[str, object], suffix: str, path: Path) -> None:
    """Write the performance profile of ``compare.py``'s ``data`` in the theme ``suffix``."""
    theme = THEMES[suffix]
    plt.rcParams.update(
        {"font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "nppro"}
    )
    rows: list[dict[str, dict[str, float]]] = data["rows"]  # type: ignore[assignment]
    names = [s for s in data["solvers"] if s in SERIES]  # type: ignore[attr-defined]
    level = float(data["tol"])  # type: ignore[arg-type]
    t = np.array([[r[s]["time"] if solved(r[s], level) else np.inf for s in names] for r in rows])
    best = t.min(axis=1)
    ratio = t[np.isfinite(best)] / best[np.isfinite(best)][:, None]
    total = len(rows)
    top = float(ratio[np.isfinite(ratio)].max(initial=10.0))
    xmax = 10.0 ** max(1, int(np.ceil(np.log10(top) + 0.05)))

    fig, ax = plt.subplots(figsize=(7.2, 3.9), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    ends = []
    for j, s in enumerate(names):
        label, style, colour = SERIES[s]
        r = np.sort(ratio[:, j][np.isfinite(ratio[:, j])])
        x = np.concatenate(([1.0], r, [xmax]))
        y = np.concatenate(([0.0], np.arange(1, r.size + 1), [r.size])) / total
        ax.step(x, y, where="post", color=colour[suffix], linestyle=style, linewidth=2,
                solid_capstyle="butt", zorder=3)  # fmt: skip
        ends.append([r.size / total, f"{label}  {r.size}/{total}"])
    ends.sort(key=lambda e: e[0])  # labels at the line ends, pushed apart where they would touch
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.065)
    for y, text in ends:
        ax.annotate(text, (1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=theme["ink"],
                    annotation_clip=False)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlim(1.0, xmax)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("time relative to the fastest solver on the problem  (τ)",
                  color=theme["ink2"], fontsize=9)  # fmt: skip
    ax.set_ylabel("fraction of problems solved within τ", color=theme["ink2"], fontsize=9)
    ax.grid(color=theme["grid"], linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["grid"])
    ax.tick_params(colors=theme["ink2"], labelsize=8, length=0)
    tol = f"{level:.0e}".replace("e-0", "e-")
    ax.set_title(f"Maros–Mészáros (dense subset), absolute tolerance {tol}", loc="left",
                 fontsize=10, color=theme["ink"])  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=theme["bg"])
    plt.close(fig)


def main() -> None:
    """Write ``maros_meszaros_time.svg`` and ``maros_meszaros_time-dark.svg`` (and the profile)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent.parent / "docs" / "assets"
    )
    args = ap.parse_args()
    rows = json.loads((args.results / "maros_meszaros_dense_1e-9.json").read_text())["rows"]
    args.out.mkdir(parents=True, exist_ok=True)
    for suffix, theme in THEMES.items():
        draw(rows, theme, args.out / f"maros_meszaros_time{suffix}.svg")
    compare = args.results / COMPARE
    if compare.exists():
        data = json.loads(compare.read_text())
        for suffix in THEMES:
            profile(data, suffix, args.out / f"maros_meszaros_profile{suffix}.svg")


if __name__ == "__main__":
    main()
