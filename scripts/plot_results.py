"""Plot spatial query benchmark scaling curves (light & dark PNGs).

    python scripts/plot_results.py

Reads results/timings.csv and writes results/benchmark.png and
results/benchmark-dark.png. Requires matplotlib (see requirements-dev.txt).
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

RESULTS = Path(__file__).resolve().parent.parent / "results"
DPI = 200

THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "brute": "#d9534f",
        "kd": "#256abf",
        "grid_idx": "#1b9e77",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "brute": "#ef6b67",
        "kd": "#6da7ec",
        "grid_idx": "#3cc99e",
    },
}


def pick_font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "Helvetica Neue", "Inter", "Arial", "Liberation Sans"):
        if name in available:
            return name
    return "DejaVu Sans"


def style_axes(ax, t):
    ax.set_facecolor(t["surface"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=t["muted"], labelcolor=t["ink2"], length=0, labelsize=9)
    ax.yaxis.grid(True, color=t["grid"], lw=1)
    ax.set_axisbelow(True)


def plot(df: pd.DataFrame, theme: str, out_path: Path):
    t = THEMES[theme]
    plt.rcParams["font.family"] = pick_font()

    fig, (ax_knn, ax_range) = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=DPI)
    fig.patch.set_facecolor(t["surface"])
    fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.16, wspace=0.25)

    ns = sorted(df["N"].unique())
    x = list(range(len(ns)))
    x_labels = [f"{n // 1000}K" if n < 200000 else "201.6K" for n in ns]

    def series_for(query_type: str, param_val: float):
        sub = df[(df["query"] == query_type) & (df["value"] == param_val)]
        brute = [sub[(sub["N"] == n) & (sub["method"] == "brute")]["avg_ms"].iloc[0] for n in ns]
        kd = [sub[(sub["N"] == n) & (sub["method"] == "kd")]["avg_ms"].iloc[0] for n in ns]
        grid_best = [
            sub[(sub["N"] == n) & (sub["method"] == "grid")]["avg_ms"].min()
            for n in ns
        ]
        return brute, kd, grid_best

    panels = [
        (ax_knn, "knn", 10.0, "10-NN query time vs. dataset size", "Avg ms per query (log scale, lower is better)"),
        (ax_range, "range", 0.05, "Range query (r = 0.05°) vs. dataset size", "Avg ms per query (log scale, lower is better)"),
    ]

    for ax, qtype, pval, title, subtitle in panels:
        style_axes(ax, t)
        brute, kd, grid_best = series_for(qtype, pval)

        for values, color, label, marker in (
            (brute, t["brute"], "Brute force", "o"),
            (kd, t["kd"], "KD-Tree", "s"),
            (grid_best, t["grid_idx"], "Grid (best cell)", "^"),
        ):
            ax.plot(
                x, values, marker=marker, ms=6.5, lw=2.2, color=color,
                label=label, markeredgecolor=t["surface"], markeredgewidth=1.4,
            )

        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_ylim(0.02, 3000)
        ax.set_xticks(x, x_labels)
        ax.set_xlabel("Dataset size (POIs)", fontsize=9, color=t["ink2"], labelpad=6)
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold", color=t["ink"], pad=22)
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=8.5, color=t["ink2"], va="bottom")

        # Annotate final N=201.6K values
        for val, color, dy in (
            (brute[-1], t["brute"], 6),
            (kd[-1], t["kd"], 7 if kd[-1] >= grid_best[-1] else -13),
            (grid_best[-1], t["grid_idx"], -13 if kd[-1] >= grid_best[-1] else 7),
        ):
            ax.annotate(
                f"{val:.2f} ms" if val < 10 else f"{val:.0f} ms",
                (x[-1], val), xytext=(-4, dy), textcoords="offset points",
                ha="right", va="center", fontsize=8.5, fontweight="semibold", color=color,
            )

    ax_knn.set_ylabel("Latency (ms)", fontsize=9, color=t["ink2"])
    handles, labels = ax_knn.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.99),
        ncol=3, frameon=False, fontsize=9, labelcolor=t["ink2"],
    )

    fig.savefig(out_path, dpi=DPI, facecolor=t["surface"])
    plt.close(fig)


def main():
    df = pd.read_csv(RESULTS / "timings.csv")
    plot(df, "light", RESULTS / "benchmark.png")
    plot(df, "dark", RESULTS / "benchmark-dark.png")
    print(f"Wrote {RESULTS / 'benchmark.png'} and {RESULTS / 'benchmark-dark.png'}")


if __name__ == "__main__":
    main()
