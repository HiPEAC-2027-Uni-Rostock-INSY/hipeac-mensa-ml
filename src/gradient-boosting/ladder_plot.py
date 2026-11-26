#!/usr/bin/env python3
"""IEEE-style bar chart of the iteration ladder (full text width).

Derived layer: pure function of the recorded ladder table
`data/results/iteration-ladder/ladder-summary.csv` (one row per executed
ladder row; numbers copied from `src/gradient-boosting/README.md` and the
per-iteration specs — no model, no feature table, no training). Light enough
to run anywhere (same class as `viz.py`); `docs/iteration-ladder.md`
explains what each row means.

Chart: one bar per iteration on a **zero-based** axis, so no truncated-axis
exaggeration. The bar is the test MAE relative to the naive foundation
(`iter1`, 16.295) in percent — negative = fewer portions of error. Bars are
coloured by the training config (v1/v2); the absolute test MAE is printed at
each bar end, and rows whose own added group was not significant against its
recorded base are marked `n.s.`.

IEEE conventions (double-column text width, 7.16 in):
  * Times-metric serif (Liberation Serif as the Times New Roman substitute;
    fallback chain in `font.serif`),
  * 7-8 pt type, inward ticks on all four spines, full box,
  * no chart junk: faint horizontal rules only, no legend frame,
  * vector output (PDF for LaTeX, SVG for slides) plus a 400 dpi PNG; SVG
    glyphs are emitted as paths so the figure renders identically without
    the serif font installed,
  * no in-figure title — the IEEE caption is typeset in the document.

Usage (from the repo root):
    .venv/bin/python src/gradient-boosting/ladder_plot.py
    .venv/bin/python src/gradient-boosting/ladder_plot.py \
        --summary data/results/iteration-ladder/ladder-summary.csv \
        --out-dir data/results/iteration-ladder

Outputs: `<out-dir>/fig-ladder-gains.{pdf,png,svg}`.
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY = (REPO_ROOT / "data/results/iteration-ladder"
                   / "ladder-summary.csv")
DEFAULT_OUT = REPO_ROOT / "data/results/iteration-ladder"
STEM = "fig-ladder-gains"

# Okabe-Ito colour-blind-safe palette (+ neutral gray for the v1 fits)
C_V2, C_V1 = "#0072B2", "#8C8C8C"

# IEEE double column: 7.16 in of text width.
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Times",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.top": True,
    "ytick.right": True,
    "axes.grid": False,
    "legend.frameon": False,
    "figure.dpi": 400,
    "savefig.dpi": 400,
    # keep the canvas as laid out: the figure must be exactly 7.16 in
    # (IEEE full text width) after saving, not tight-cropped.
    "savefig.bbox": "standard",
    "pdf.fonttype": 42,       # embed TrueType (IEEE/EDAS-safe)
    "ps.fonttype": 42,
    "svg.fonttype": "path",   # portable: no font dependency on the viewer
})


def load(summary_path):
    df = pd.read_csv(summary_path, keep_default_na=False, na_values=[""])
    df = df.sort_values("order").reset_index(drop=True)
    ref = float(df.loc[df["panel_label"] == "1", "test_mae"].iloc[0])
    df["rel_pct"] = (df["test_mae"] / ref - 1.0) * 100.0
    return df, ref


def plot(ax, df, ref):
    x = np.arange(len(df))
    colours = [C_V2 if c == "v2" else C_V1 for c in df["config"]]

    # config regions (light band + boundary), drawn below the bars
    first_v2 = float(np.flatnonzero(df["config"].to_numpy() == "v2")[0])
    if first_v2 > 0:
        ax.axvspan(x[0] - 0.5, first_v2 - 0.5, color="0.5", alpha=0.045,
                   lw=0, zorder=0)
    ax.axvspan(first_v2 - 0.5, x[-1] + 0.5, color=C_V2, alpha=0.045, lw=0,
               zorder=0)
    ax.axvline(first_v2 - 0.5, color="0.45", lw=0.7, ls=(0, (3, 2)),
               zorder=1)

    ax.bar(x, df["rel_pct"], width=0.66, color=colours, edgecolor="black",
           linewidth=0.5, zorder=3)

    # the reference row has no bar by definition: marker on the zero line
    ax.plot([x[0]], [0.0], marker="D", ms=3.6, mfc="white", mec=C_V1, mew=0.9,
            zorder=4)

    for xi, r in zip(x, df.itertuples()):
        if r.rel_pct < 0:
            ax.text(xi, r.rel_pct - 0.75, f"{r.test_mae:.2f}", ha="center",
                    va="top", fontsize=8, color="black", zorder=5)
        else:
            ax.text(xi, r.rel_pct + 0.55, f"{r.test_mae:.2f}", ha="center",
                    va="bottom", fontsize=8, color="black", zorder=5)
        if r.significant == "no":
            ny = r.rel_pct - 1.75 if r.rel_pct < 0 else r.rel_pct + 1.45
            ax.text(xi, ny, "n.s.", ha="center", va="top" if r.rel_pct < 0
                    else "bottom", fontsize=6.8, color="0.35",
                    style="italic", zorder=5)

    ax.axhline(0.0, color="black", lw=0.8, zorder=4)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="0.85", lw=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{a}\n{n}" for a, n in zip(df["axis_label"], df["axis_note"])],
        linespacing=1.3)
    ax.set_xlim(-0.55, x[-1] + 0.55)
    ax.set_ylim(-18.8, 3.6)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
    ax.set_ylabel("test MAE change vs. naive foundation (%)")
    ax.set_xlabel("ladder row (execution order) — bar labels: absolute test MAE "
                  f"(portions/item; reference iter1 = {ref:.2f})", labelpad=6)

    handles = [
        mpl.patches.Patch(facecolor=C_V1, edgecolor="black", lw=0.5,
                          label="config v1 fit"),
        mpl.patches.Patch(facecolor=C_V2, edgecolor="black", lw=0.5,
                          label="config v2 fit"),
    ]
    ax.legend(handles=handles, loc="upper right", ncol=2,
              borderaxespad=0.35, labelspacing=0.25, handlelength=1.2,
              columnspacing=1.2, handletextpad=0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stem", default=STEM)
    args = ap.parse_args()

    df, ref = load(args.summary)
    fig, ax = plt.subplots(figsize=(7.16, 3.35))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.215)
    plot(ax, df, ref)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        out = args.out_dir / f"{args.stem}.{ext}"
        fig.savefig(out)
        print(f"wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
