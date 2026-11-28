#!/usr/bin/env python3
"""Ladder-stages figure: absolute test MAE (left) and paired ΔMAE with CI95 (right).

Reads `data/results/iteration-ladder/ladder-summary.csv` and `baselines.csv`.
Shows the two naive rules B1/B2 and six ladder stages. The stage names are
reader-facing labels defined in `STAGES` here; the CSV keeps its internal axis
labels for the other figures. Styling and the Typst export come from
`mae_vs_baselines_plot.py`.

Left panel: absolute test MAE on a zero-based axis (point estimates, no CI:
the CSV holds CI95 only for the paired ΔMAE against each row's comparison base).
Right panel: paired ΔMAE with its day-block bootstrap CI95, against the base
named under each stage.

Usage (from the repo root):
    .venv/bin/python src/gradient-boosting/ladder_stages_plot.py
    .venv/bin/python src/gradient-boosting/ladder_stages_plot.py --typ
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from mae_vs_baselines_plot import (
    C_BASE, C_GAIN, C_GRID, C_REF, DEFAULT_BASELINES, DEFAULT_LADDER, DEFAULT_OUT,
    write_typst)

STEM = "fig-ladder-stages"

# (row_id in ladder-summary.csv, reader-facing name, "raw" | "calibrated")
STAGES = [
    ("iter1", "reference", "raw"),
    ("iter3", "gated", "raw"),
    ("config-v2", "v2 cfg", "raw"),
    ("iter5-v2", "calib.", "cal."),
    ("iter12", "lab", "raw"),
    ("iter12-status-ensemble", "status+ens", "cal."),
]

# base row -> tick label under the ΔMAE point (line breaks keep slots narrow)
BASE_TICK = {
    "iter2": "iter2",
    "iter3": "iter3",
    "iter2-v2": "iter2-v2",
    "iter12-status-calibrated": "iter12-\nstatus cal.",
}

MINUS = "−"


def _signed(v):
    return f"{v:+.2f}".replace("-", MINUS)


def load_stages(ladder_path, baselines_path):
    base = pd.read_csv(baselines_path, keep_default_na=False, na_values=[""])
    base = base.sort_values("order")
    rules = [(r.axis_label, r.axis_note, float(r.test_mae))
             for r in base.itertuples()]

    ladder = pd.read_csv(ladder_path, keep_default_na=False, na_values=[""])
    ladder = ladder.set_index("row_id")
    stages = []
    for row_id, name, mode in STAGES:
        if row_id not in ladder.index:
            raise SystemExit(f"row_id {row_id!r} missing from {ladder_path}")
        row = ladder.loc[row_id]
        has_base = not pd.isna(row["base_row"])
        stages.append({
            "name": name,
            "mode": mode,
            "mae": float(row["test_mae"]),
            "base": row["base_row"] if has_base else None,
            "delta": float(row["delta_mae"]) if has_base else None,
            "lo": float(row["ci95_low"]) if has_base else None,
            "hi": float(row["ci95_high"]) if has_base else None,
        })
    for s in stages:
        if s["base"] is not None and s["base"] not in BASE_TICK:
            raise SystemExit(f"no tick label for base row {s['base']!r}")
    return rules, stages


def plot_stages(rules, stages, figsize=(7.16, 3.2)):
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.85], wspace=0.28,
                          left=0.070, right=0.990, top=0.88, bottom=0.25)
    ax_l = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1])

    # ---- left: absolute MAE, zero-based ---------------------------------
    best = min(stages, key=lambda s: s["mae"])
    x_l = [0.0, 1.0] + [2.6 + i for i in range(len(stages))]
    names_l = [f"{a}\n{b}" for a, b, _ in rules]
    names_l += [f"{s['name']}\n{s['mode']}" for s in stages]
    values = [m for _, _, m in rules] + [s["mae"] for s in stages]
    colours = [C_BASE] * len(rules)
    for s in stages:
        if s["base"] is None:
            colours.append(C_REF)
        else:
            colours.append(C_GAIN)

    for xi, v, c in zip(x_l, values, colours):
        ax_l.bar(xi, v, width=0.68, color=c, edgecolor="black",
                 linewidth=0.5, zorder=3)
    for i, (xi, v) in enumerate(zip(x_l, values)):
        is_best = i >= len(rules) and stages[i - len(rules)] is best
        ax_l.text(xi, v + 0.28, f"{v:.2f}", ha="center", va="bottom",
                  fontsize=7, zorder=5,
                  fontweight="bold" if is_best else "normal")

    ax_l.set_xlim(x_l[0] - 0.6, x_l[-1] + 0.6)
    ax_l.set_xticks(x_l)
    ax_l.set_xticklabels(names_l, linespacing=1.3, fontsize=6)
    ax_l.set_ylim(0.0, 23.0)
    ax_l.yaxis.set_major_locator(mticker.MultipleLocator(5))
    ax_l.set_ylabel("test MAE (portions/item, lower is better)")
    ax_l.yaxis.grid(True, color=C_GRID, lw=0.5, zorder=0)
    ax_l.set_axisbelow(True)
    ax_l.set_title("(a) absolute test MAE", fontsize=8, loc="left")

    # ---- right: paired ΔMAE with CI95 ------------------------------------
    # the reference row has no comparison base, so it has no ΔMAE column
    delta_stages = [s for s in stages if s["base"] is not None]
    x_r = np.arange(len(delta_stages), dtype=float)
    tick_r = []
    for i, s in enumerate(delta_stages):
        tick_r.append(f"{s['name']}\nvs. {BASE_TICK[s['base']]}")
        d, lo, hi = s["delta"], s["lo"], s["hi"]
        # plain primitives: errorbar's markers and caps do not survive the
        # mpl-typst export, so draw the whisker, caps and dot explicitly
        ax_r.vlines(x_r[i], lo, hi, color="black", lw=0.8, zorder=3)
        for y_cap in (lo, hi):
            ax_r.hlines(y_cap, x_r[i] - 0.08, x_r[i] + 0.08, color="black",
                        lw=0.8, zorder=3)
        ax_r.scatter([x_r[i]], [d], s=14, color=C_GAIN, edgecolors="black",
                     linewidths=0.5, zorder=4)
        ax_r.text(x_r[i], lo - 0.04,
                  f"{_signed(d)}\n[{_signed(lo)}, {_signed(hi)}]",
                  ha="center", va="top", fontsize=6, zorder=5)

    ax_r.axhline(0.0, color="black", lw=0.6, zorder=2)
    ax_r.set_xlim(-0.6, x_r[-1] + 0.9)
    ax_r.set_xticks(x_r)
    ax_r.set_xticklabels(tick_r, linespacing=1.3, fontsize=6)
    ax_r.set_ylim(-1.45, 0.25)
    ax_r.yaxis.set_major_locator(mticker.MultipleLocator(0.25))
    ax_r.set_ylabel("ΔMAE vs. comparison base (portions/item)")
    ax_r.yaxis.set_label_coords(-0.20, 0.5)   # fixed, not measured from ticks
    ax_r.yaxis.grid(True, color=C_GRID, lw=0.5, zorder=0)
    ax_r.set_axisbelow(True)
    ax_r.set_title("(b) paired ΔMAE, 95% CI", fontsize=8, loc="left")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ladder", type=Path, default=DEFAULT_LADDER)
    ap.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stem", default=STEM)
    ap.add_argument("--typ", action="store_true",
                    help="also export Typst markup (needs mpl-typst)")
    args = ap.parse_args()

    rules, stages = load_stages(args.ladder, args.baselines)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig = plot_stages(rules, stages)
    for ext in ("pdf", "png", "svg"):
        out = args.out_dir / f"{args.stem}.{ext}"
        fig.savefig(out)
        print(f"wrote {out}")
    plt.close(fig)

    if args.typ:
        factory = lambda _items, _x: plot_stages(rules, stages)  # noqa: E731
        write_typst(factory, None, None, args.out_dir / f"{args.stem}.typ")


if __name__ == "__main__":
    main()
