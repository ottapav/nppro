"""Plot the solve time of the Maros–Mészáros problems (README and benchmark figures, CI).

Reads ``maros_meszaros_dense_1e-9.json`` and ``..._1e-6.json`` of ``benchmarks/testsets.py``
(absolute tolerances of that size, setup and solve timed together) and writes for each a light
and a dark SVG: time against size ``n + m``, one mark per problem. A problem solved at the level
is a filled circle; one that is not (another status, such as ``SUBOPTIMAL``, or a measure above
the level) is a cross at the time it took. The three slowest problems are named. The files are
``maros_meszaros_time`` (1e-9) and ``maros_meszaros_time_1e-6``.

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

#: The accuracy levels drawn, and what each adds to the names of its files. The first one is
#: that of the README.
LEVELS = {"1e-9": "", "1e-6": "_1e-6"}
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
LABEL = {
    "nppro": "NPPro", "clarabel": "Clarabel", "highs": "HiGHS", "jaxopt_osqp": "jaxopt OSQP",
    "proxqp": "ProxQP", "qpalm": "QPALM", "osqp": "OSQP", "daqp": "DAQP", "piqp": "PIQP",
    "scs": "SCS", "sip": "SIP", "ecos": "ECOS", "kvxopt": "KVXOPT", "cvxopt": "CVXOPT",
    "qpax": "qpax", "quadprog": "quadprog",
}  # fmt: skip
# the five strongest other solvers get a colour (categorical slots 2-6) and a line style, so that
# identity is not colour alone; NPPro takes slot 1, the rest is grey
COLOURS = {
    "": ("#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"),
    "-dark": ("#e76624", "#00a888", "#d28e05", "#e8689b", "#1aa032"),
}
REST = {"": "#b4b4b4", "-dark": "#6e6e6e"}  # the solvers left in grey
STYLES = [
    (0, (5, 2)), (0, (6, 2, 1.5, 2)), (0, (1.5, 1.5)), (0, (3, 1.5, 1, 1.5, 1, 1.5)), (0, (8, 2.5)),
]  # fmt: skip


def draw(rows: list[dict[str, object]], level: str, theme: dict[str, str], path: Path) -> None:
    """Write one SVG of the problems ``rows``, solved at ``level``, in the colours of ``theme``."""
    plt.rcParams.update(
        {"font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "nppro"}
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.9), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    ok = [r for r in rows if solved(r, float(level))]
    bad = [r for r in rows if not solved(r, float(level))]

    def xy(rs: list[dict[str, object]]) -> tuple[list[float], list[float]]:
        return [r["n"] + r["m"] for r in rs], [1e3 * r["time"] for r in rs]  # type: ignore[operator]

    ax.scatter(*xy(ok), s=22, color=theme["mark"], edgecolors=theme["bg"], linewidths=0.8, zorder=3,
               label=f"solved at {level} ({len(ok)})")  # fmt: skip
    ax.scatter(*xy(bad), s=34, marker="x", color=theme["bad"], linewidths=1.6, zorder=3,
               label=f"not solved at {level} ({len(bad)})")  # fmt: skip
    named = sorted(rows, key=lambda r: -r["time"])[:3]  # type: ignore[operator]
    for k, r in enumerate(named):  # to the left and one below the other: they lie close
        at = (r["n"] + r["m"], 1e3 * r["time"])  # type: ignore[operator]
        ax.annotate(str(r["name"]), at, xytext=(-6, 2 - 8 * k), textcoords="offset points",
                    ha="right", fontsize=7.5, color=theme["ink2"])  # fmt: skip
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
    ax.set_title(f"Maros–Mészáros (dense subset), absolute tolerance {level}", loc="left",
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
    names: list[str] = list(data["solvers"])  # type: ignore[call-overload]
    level = float(data["tol"])  # type: ignore[arg-type]
    total = len(rows)
    t = np.array([[r[s]["time"] if solved(r[s], level) else np.inf for s in names] for r in rows])
    count = np.isfinite(t).sum(axis=0)
    best = t.min(axis=1)
    ratio = t[np.isfinite(best)] / best[np.isfinite(best)][:, None]
    ratio = np.where(np.isfinite(ratio), ratio, np.inf)
    top = float(ratio[np.isfinite(ratio)].max(initial=10.0))
    xmax = 10.0 ** max(1, int(np.ceil(np.log10(top) + 0.05)))
    me = names.index("nppro")
    # the strongest others by problems solved, then by the time on all problems
    shgeom = np.exp(np.log(np.where(np.isfinite(t), t, 60.0) + 10.0).mean(axis=0))
    others = sorted((j for j in range(len(names)) if j != me), key=lambda j: (-count[j], shgeom[j]))
    shown = others[: len(COLOURS[suffix])]

    def curve(j: int) -> tuple[np.ndarray, np.ndarray]:
        r = np.sort(ratio[:, j][np.isfinite(ratio[:, j])])
        x = np.concatenate(([1.0], r, [xmax]))
        return x, np.concatenate(([0.0], np.arange(1, r.size + 1), [r.size])) / total

    fig, ax = plt.subplots(figsize=(8.4, 4.3), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    for j in others[len(shown) :]:
        ax.step(*curve(j), where="post", color=REST[suffix],
                linewidth=1.0, zorder=2)  # fmt: skip
    ax.step(*curve(me), where="post", color=theme["mark"], linewidth=2.4, zorder=4,
            label=f"NPPro  {count[me]}")  # fmt: skip
    for k, j in enumerate(shown):
        label = LABEL.get(names[j], names[j])
        ax.step(*curve(j), where="post", color=COLOURS[suffix][k], linestyle=STYLES[k],
                linewidth=2, zorder=3, label=f"{label}  {count[j]}")  # fmt: skip
    rest = len(others) - len(shown)
    ax.plot([], [], color=REST[suffix], linewidth=1.0,
            label=f"the other {rest}")  # fmt: skip
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8.5,
                       title=f"solver, solved of {total}", title_fontsize=8.5, alignment="left",
                       handlelength=3)  # fmt: skip
    legend.get_title().set_color(theme["ink2"])
    for text in legend.get_texts():
        text.set_color(theme["ink"])
    ax.set_xscale("log")
    ax.set_xlim(1.0, xmax)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("time relative to the fastest solver on the problem  (τ)",
                  color=theme["ink2"], fontsize=9)  # fmt: skip
    ax.set_ylabel(f"fraction of the {total} problems solved within τ", color=theme["ink2"],
                  fontsize=9)  # fmt: skip
    ax.grid(color=theme["grid"], linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["grid"])
    ax.tick_params(colors=theme["ink2"], labelsize=8, length=0)
    tol = f"{level:.0e}".replace("e-0", "e-")
    ax.set_title(f"Maros–Mészáros (dense subset), absolute tolerance {tol}: performance profile",
                 loc="left", fontsize=10, color=theme["ink"])  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=theme["bg"])
    plt.close(fig)


def main() -> None:
    """Write the time figures of both levels, light and dark (and the profile)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent.parent / "docs" / "assets"
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for level, name in LEVELS.items():
        path = args.results / f"maros_meszaros_dense_{level}.json"
        rows = json.loads(path.read_text())["rows"]
        for suffix, theme in THEMES.items():
            draw(rows, level, theme, args.out / f"maros_meszaros_time{name}{suffix}.svg")
    compare = args.results / COMPARE
    if compare.exists():
        data = json.loads(compare.read_text())
        for suffix in THEMES:
            profile(data, suffix, args.out / f"maros_meszaros_profile{suffix}.svg")


if __name__ == "__main__":
    main()
