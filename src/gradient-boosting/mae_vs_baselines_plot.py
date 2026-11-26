#!/usr/bin/env python3
"""IEEE-style bar chart: test MAE of the naive baselines vs. ladder rows.

Derived layer: pure function of three curated tables —
`data/results/iteration-ladder/baselines.csv` (the two protocol-exact naive
rules B1/B2; they are not ladder rows and therefore live outside the ladder
table), `data/results/iteration-ladder/ladder-summary.csv` (one row per
executed ladder row) and `data/results/iteration-ladder/external-arms.csv`
(out-of-family probes, currently the tuned XGBoost arm on the iter12 feature
table; drawn translucent grey so it reads as a side comparison). No model, no
feature table, no training: light enough to run anywhere.
`docs/iteration-ladder.md` explains what each row means.

Chart: one bar per naive rule and per selected ladder row, y = absolute test
MAE (portions per item, 21,468 test rows, 2026-01-05 … 2026-09-30). The
selected ladder rows deliberately mix significant gains with honest nulls, so
the figure answers "did we beat the dumb rules, and which additions actually
moved the error?"; the grey external arm answers "does the ranking survive a
different learner family?" without pretending to be a ladder rung — it is raw
(no calibration) and lives on the iter12 feature table. Row labels and verdicts are read from the ladder table
(`axis_label`, `axis_note`, `significant`), so editing that CSV moves the
figure with it.

Why a broken y-axis (default): the two naive rules sit 4.0–6.9 MAE above the
model rows, while the iteration-to-iteration steps are 0.02–0.93. On one linear
axis (see `--zero-base`) the model bars are indistinguishable. The default
therefore draws the rule tops in a thin upper strip and the ladder rows on a
zoomed lower panel, with explicit break marks on the spines and both scales
labelled — the truncation is annotated, never silent. `--zero-base` renders the
single full 0–23 axis variant for a caption that cannot explain a break.

IEEE conventions (double-column text width, 7.16 in):
  * Times-metric serif (Liberation Serif as the Times New Roman substitute;
    fallback chain in `font.serif`),
  * 7-8 pt type, inward ticks, full box,
  * no chart junk: faint horizontal rules only, no legend frame,
  * vector output (PDF for LaTeX, SVG for slides) plus a 400 dpi PNG; SVG
    glyphs are emitted as paths so the figure renders identically without
    the serif font installed,
  * no in-figure title — the IEEE caption is typeset in the document.

Typst export (`--typ`): mpl-typst, a matplotlib backend that emits Typst
markup instead of a raster/vector image, writes the same figure as `.typ` so
the drawing stays live text/vector content in a Typst document. Every colour
literal it emits is then hoisted into a `#let` palette at the top of the file
(`move_colours_to_vars`), so the figure can be re-skinned in Typst without
touching the drawing calls. The export is optional (`pip install mpl-typst`);
the pdf/png/svg path does not need it. The legend is laid out by hand from
font-file metrics (`add_legend`) because mpl-typst reports ~zero text extents,
which collapses a backend-laid `legend()`.

Usage (from the repo root):
    .venv/bin/python src/gradient-boosting/mae_vs_baselines_plot.py
    .venv/bin/python src/gradient-boosting/mae_vs_baselines_plot.py \
        --ladder data/results/iteration-ladder/ladder-summary.csv \
        --baselines data/results/iteration-ladder/baselines.csv \
        --out-dir data/results/iteration-ladder --zero-base --stem fig-mae-zero
    .venv/bin/python src/gradient-boosting/mae_vs_baselines_plot.py \
        --zero-base --typ --stem fig-mae-vs-baselines-zero-based

Outputs: `<out-dir>/<stem>.{pdf,png,svg}` (+ `.typ` with `--typ`).
"""

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LADDER_DIR = REPO_ROOT / "data/results/iteration-ladder"
DEFAULT_LADDER = LADDER_DIR / "ladder-summary.csv"
DEFAULT_BASELINES = LADDER_DIR / "baselines.csv"
DEFAULT_EXTERNAL = LADDER_DIR / "external-arms.csv"
DEFAULT_OUT = LADDER_DIR
STEM = "fig-mae-vs-baselines"

# Okabe-Ito colour-blind-safe palette, + neutral grays
# (C_REF is a darker neutral than the sibling figure's v1 gray: the two figures
# encode different things and their grays must not read as the same category.)
C_GAIN, C_NULL, C_BASE = "#0072B2", "#C9C9C9", "#E69F00"
C_REF, C_GRID, C_NOTE = "#5F5F5F", "#E0E0E0", "#404040"
# out-of-family arms (XGBoost probe): translucent grey, so they read as a
# side comparison rather than as another rung of the CatBoost ladder
C_EXT, C_EXT_EDGE, EXT_ALPHA = "#9E9E9E", "#7A7A7A", 0.45

# (row_id, verdict override) — the rows this figure shows: both naive rules,
# the v1 chain, the v2 re-baseline and the calibrated rows, the honest nulls
# (iter2 under v1, iter4, iter7), the current best (iter12e) and the current
# ladder reference (iter12-status, ADR 0004). The verdict is derived
# from the row's `significant` column and the "best" flag from the lowest MAE
# among the selected rows, so no verdict is hardcoded. The v1 calibration row
# iter5 is left out on purpose — iter5-v2 is the same scoring layer on the v2
# basis, and the caption says so.
SELECT = [
    ("iter1", ""),
    ("iter2", ""),
    ("iter3", ""),
    ("iter4", ""),
    ("config-v2", ""),
    ("iter5-v2", ""),
    ("iter4-v2", ""),
    ("iter7", ""),
    ("iter12", ""),
    ("iter12-ensemble", ""),
    ("iter12-status", ""),
    ("iter12-status-ensemble", ""),
]

BAR_W = 0.68
GAP = 1.3              # visual gap between the naive-rule group and the models
ZOOM_LO, ZOOM_HI = 13.2, 16.85    # lower panel (ladder rows)
RULES_LO, RULES_HI = 19.4, 21.2   # upper strip (naive-rule tops)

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
    "ytick.labelsize": 7,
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


def load(ladder_path, baselines_path, external_path=DEFAULT_EXTERNAL):
    base = pd.read_csv(baselines_path, keep_default_na=False, na_values=[""])
    base = base.sort_values("order").reset_index(drop=True)
    ladder = pd.read_csv(ladder_path, keep_default_na=False, na_values=[""])
    ladder = ladder.set_index("row_id")

    items = [{"kind": "baseline", "l1": r.axis_label, "l2": r.axis_note,
              "verdict": "baseline", "mae": float(r.test_mae)}
             for r in base.itertuples()]
    for row_id, override in SELECT:
        if row_id not in ladder.index:
            raise SystemExit(f"row_id {row_id!r} missing from {ladder_path}")
        row = ladder.loc[row_id]
        if pd.isna(row["test_mae"]):
            raise SystemExit(f"row {row_id!r} has no test_mae")
        sig = str(row["significant"]).strip()
        if sig not in ("yes", "no"):
            # only a row without a comparison base may be the reference row;
            # anything else here would silently paint a scored row gray
            if not pd.isna(row["base_row"]):
                raise SystemExit(
                    f"row {row_id!r}: significant={sig!r} is not yes/no")
            sig = "reference"
        verdict = override or {"yes": "gain", "no": "null",
                               "reference": "reference"}[sig]
        items.append({"kind": "model", "l1": row["axis_label"],
                      "l2": row["axis_note"], "verdict": verdict,
                      "mae": float(row["test_mae"])})

    # out-of-family arms: same window and protocol, different learner family,
    # curated separately so the ladder table stays ladder-only
    if external_path is not None and Path(external_path).exists():
        ext = pd.read_csv(external_path, keep_default_na=False,
                          na_values=[""])
        for r in ext.sort_values("order").itertuples():
            if pd.isna(r.test_mae):
                raise SystemExit(f"external arm {r.row_id!r} has no test_mae")
            items.append({"kind": "external", "l1": r.axis_label,
                          "l2": r.axis_note, "verdict": "external",
                          "mae": float(r.test_mae)})

    # the current best row is the lowest MAE actually plotted, not a hardcode
    best = min((it for it in items if it["kind"] == "model"),
               key=lambda it: it["mae"])
    best["verdict"] = "best"
    return items


def x_positions(items):
    """x positions, one unit apart inside a group and GAP across groups."""
    xs, prev = [], None
    for it in items:
        if prev is None:
            xs.append(0.0)
        elif it["kind"] == prev:
            xs.append(xs[-1] + 1.0)
        else:
            xs.append(xs[-1] + GAP)
        prev = it["kind"]
    return np.array(xs, dtype=float)


GROUP_LABELS = {"baseline": "naive rules", "model": "ladder rows",
                "external": "external arm"}


def group_centres(items, x):
    """Mean x of each contiguous same-kind run, keyed by kind."""
    centres, run = {}, None
    for i, it in enumerate(items):
        if it["kind"] != run:
            run = it["kind"]
            start = i
        centres[it["kind"]] = float(x[start:i + 1].mean())
    return centres


def colour(verdict):
    return {"baseline": C_BASE, "null": C_NULL, "reference": C_REF,
            "gain": C_GAIN, "best": C_GAIN, "external": C_EXT}[verdict]


def face(verdict):
    if verdict == "external":
        return mpl.colors.to_rgba(C_EXT, EXT_ALPHA)
    return colour(verdict)


def edge(verdict):
    return C_EXT_EDGE if verdict == "external" else "black"


def draw_bars(ax, items, x, label_offset, dim_baselines=False):
    for xi, it in zip(x, items):
        bars = ax.bar(xi, it["mae"], width=BAR_W, color=face(it["verdict"]),
                      edgecolor=edge(it["verdict"]), linewidth=0.5, zorder=3)
        bar = bars[0]
        if it["verdict"] == "baseline" and dim_baselines:
            # off-scale in the zoomed panel: keep the slot, drop the weight
            bar.set_alpha(0.30)
            continue
        if it["verdict"] == "best":
            bar.set_linewidth(1.1)    # second, non-colour cue for the best row
        ax.text(xi, it["mae"] + label_offset, f"{it['mae']:.2f}",
                ha="center", va="bottom", fontsize=7.5, zorder=5,
                clip_on=True,
                fontweight="bold" if it["verdict"] == "best" else "normal")


def break_marks(ax, y_axes):
    """Classic spine-break notch: one short diagonal on each side."""
    d, h = 0.010, 0.030
    for x_ax in (0.0, 1.0):
        ax.plot([x_ax - d, x_ax + d], [y_axes - h, y_axes + h],
                transform=ax.transAxes, color="black", lw=0.7,
                clip_on=False, zorder=8)


def decorate_x(ax, items, x, labels=True):
    ax.set_xlim(x[0] - 0.62, x[-1] + 0.62)
    ax.set_xticks(x)
    if labels:
        ax.set_xticklabels([f"{it['l1']}\n{it['l2']}" for it in items],
                           linespacing=1.35)
        ax.tick_params(axis="x", length=3.2)
    else:
        ax.tick_params(axis="x", length=0, labelbottom=False)
        ax.spines["bottom"].set_visible(False)


LEGEND_ITEMS = [
    ("naive rule (B1/B2)", C_BASE),
    ("significant gain", C_GAIN),
    ("honest null", C_NULL),
    ("reference row (iter1)", C_REF),
    ("XGBoost probe (raw)", C_EXT),
]
LEGEND_FS = 7.5                     # pt
SWATCH_W, SWATCH_H = 0.115, 0.072   # in
LEGEND_PAD = 0.055                  # in, swatch->label and label->next entry


def _text_width_in(label, size=LEGEND_FS):
    """Label width in inches straight from the font file.

    Measuring via the backend renderer is not an option: mpl-typst reports
    ~zero text extents, which is exactly what collapses a `legend()` in the
    Typst export. TextToPath reads the font directly, so every backend gets
    the same layout.
    """
    width, _, _ = TextToPath().get_text_width_height_descent(
        label, FontProperties(size=size), ismath=False)
    return width / 72.0


def add_legend(ax, gap_in=0.11):
    """Hand-laid legend row above the axes, in axes coordinates."""
    fig = ax.figure
    box = ax.get_position()
    axes_w_in = box.width * fig.get_figwidth()
    axes_h_in = box.height * fig.get_figheight()
    widths = [_text_width_in(label) for label, _ in LEGEND_ITEMS]
    total = sum(SWATCH_W + LEGEND_PAD + w for w in widths) \
        + LEGEND_PAD * (len(LEGEND_ITEMS) - 1)

    y = 1.0 + gap_in / axes_h_in
    x = (axes_w_in - total) / 2.0
    for (label, colour), width in zip(LEGEND_ITEMS, widths):
        is_ext = colour == C_EXT
        ax.add_patch(mpatches.Rectangle(
            (x / axes_w_in, y), SWATCH_W / axes_w_in, SWATCH_H / axes_h_in,
            transform=ax.transAxes,
            facecolor=mpl.colors.to_rgba(colour, EXT_ALPHA) if is_ext
            else colour,
            edgecolor=C_EXT_EDGE if is_ext else "black",
            linewidth=0.5, clip_on=False, zorder=6))
        ax.text((x + SWATCH_W + LEGEND_PAD) / axes_w_in,
                y + 0.5 * SWATCH_H / axes_h_in, label,
                transform=ax.transAxes, ha="left", va="center",
                fontsize=LEGEND_FS, clip_on=False, zorder=6)
        x += SWATCH_W + LEGEND_PAD + width + LEGEND_PAD


def plot_broken(items, x, figsize=(7.16, 3.05)):
    n_rule = sum(1 for it in items if it["kind"] == "baseline")
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 4.6], hspace=0.06,
                          left=0.075, right=0.988, top=0.90, bottom=0.245)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    draw_bars(ax_bot, items, x, label_offset=0.05, dim_baselines=True)
    # only the rule bars live in the upper strip; the ladder rows would be
    # clipped there, and clipped text artists still land in the PDF text layer
    draw_bars(ax_top, items[:n_rule], x[:n_rule], label_offset=0.015)

    ax_top.set_ylim(RULES_LO, RULES_HI)
    ax_top.set_yticks([20.0, 21.0])
    ax_bot.set_ylim(ZOOM_LO, ZOOM_HI)
    ax_bot.set_yticks([13.5, 14.5, 15.5, 16.5])

    for ax in (ax_top, ax_bot):
        ax.yaxis.grid(True, color=C_GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    ax_top.tick_params(axis="x", labelbottom=False, bottom=False)

    decorate_x(ax_bot, items, x, labels=True)
    decorate_x(ax_top, items, x, labels=False)

    # spine break marks on the panel boundary
    break_marks(ax_top, 0.0)
    break_marks(ax_bot, 1.0)

    # the break is only honest if no bar falls into the removed segment
    for it in items[:n_rule]:
        if not RULES_LO <= it["mae"] <= RULES_HI:
            raise SystemExit(f"{it['l1']}: {it['mae']} outside the rule strip")
    for it in items[n_rule:]:
        if not ZOOM_LO <= it["mae"] <= ZOOM_HI:
            raise SystemExit(f"{it['l1']}: {it['mae']} outside the zoom panel")

    add_legend(ax_top)
    fig.supylabel("test MAE (portions/item, lower is better)", fontsize=8,
                  x=0.012, y=0.60)

    # group captions under the tick labels
    for kind, cx in group_centres(items, x).items():
        ax_bot.text(cx, -0.20, GROUP_LABELS[kind], ha="center", va="top",
                    fontsize=7.5, style="italic", color=C_NOTE,
                    transform=ax_bot.get_xaxis_transform())
    return fig


def plot_zero(items, x, figsize=(7.16, 3.15)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.075, right=0.988, top=0.87, bottom=0.245)
    draw_bars(ax, items, x, label_offset=0.28)
    ax.set_ylim(0.0, 23.0)
    for it in items:
        if it["mae"] > 23.0:
            raise SystemExit(f"{it['l1']}: {it['mae']} clipped by the y-limit")
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
    ax.yaxis.grid(True, color=C_GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("test MAE (portions/item, lower is better)")
    decorate_x(ax, items, x, labels=True)
    add_legend(ax)
    for kind, cx in group_centres(items, x).items():
        ax.text(cx, -0.16, GROUP_LABELS[kind], ha="center", va="top",
                fontsize=7.5, style="italic", color=C_NOTE,
                transform=ax.get_xaxis_transform())
    return fig


# Semantic palette for the Typst export. mpl-typst writes literal rgb(...)
# values into the markup; `move_colours_to_vars` lifts them into `#let`
# variables at the top of the file so the figure can be re-skinned in Typst.
PALETTE = [
    ("c-ink", "#000000", "axes, ticks, bar outlines, body text"),
    ("c-paper", "#ffffff", "axes / legend backgrounds"),
    ("c-clear", "#00000000", "invisible clip rectangles"),
    ("c-grid", C_GRID, "grid rules"),
    ("c-note", C_NOTE, "italic group captions"),
    ("c-baseline", C_BASE, "naive-rule bars (B1/B2)"),
    ("c-gain", C_GAIN, "significant-gain bars"),
    ("c-null", C_NULL, "honest-null bars"),
    ("c-reference", C_REF, "reference row (iter1)"),
    ("c-external", "#9e9e9e73", "external-arm bar fill (translucent)"),
    ("c-external-edge", C_EXT_EDGE, "external-arm bar outline"),
]

_HEX_RE = re.compile(r'rgb\(\s*"#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})"\s*\)')
_PCT_RE = re.compile(
    r"rgb\(\s*([\d.]+)%,\s*([\d.]+)%,\s*([\d.]+)%,\s*([\d.]+)%\s*\)")


def _canon(hexdigits):
    """Canonical `#rrggbb` / `#rrggbbaa` (lowercase, opaque = 6 digits)."""
    h = hexdigits.lower()
    if len(h) == 8:
        return h if h[6:] != "ff" else h[:6]
    return h


def _name_for(canonical):
    for name, hexv, _ in PALETTE:
        if _canon(hexv.lstrip("#")) == canonical:
            return name
    return None


def move_colours_to_vars(text):
    """Hoist every literal colour in mpl-typst output into a `#let` variable."""
    marker = "#let draw-text"
    head, body = text.split(marker, 1)
    body = marker + body
    used = []

    def repl_hex(m):
        name = _name_for(_canon(m.group(1)))
        if name is None:
            raise SystemExit(f"unmapped colour in Typst output: #{m.group(1)}")
        used.append(name)
        return name

    def repl_pct(m):
        r, g, b, a = (float(v) for v in m.groups())
        h = "%02x%02x%02x" % tuple(round(v * 2.55) for v in (r, g, b))
        canon = h if round(a) == 100 else h + "%02x" % round(a * 2.55)
        name = _name_for(canon)
        if name is None:
            raise SystemExit(f"unmapped colour in Typst output: {m.group(0)}")
        used.append(name)
        return name

    body = _HEX_RE.sub(repl_hex, body)
    body = _PCT_RE.sub(repl_pct, body)
    # mpl-typst's draw-text helper defaults to the named colour `black`
    body = body.replace("fill: black, body)", "fill: c-ink, body)")

    active = [entry for entry in PALETTE if entry[0] in set(used)]
    palette = "".join(f"#let {name} = rgb(\"{hexv}\")\n" for name, hexv, _ in
                      [(n, h, d) for n, h, d in PALETTE
                       if (n, h, d) in active])
    comments = "".join(f"//   {name:<12} {desc}\n"
                       for name, _, desc in active)
    block = (
        "// -------------------------------------------------------------------\n"
        "// Palette. Every colour used below is defined here; edit these and the\n"
        "// whole figure follows.\n"
        "//\n" + comments +
        "// -------------------------------------------------------------------\n"
        + palette + "\n")
    return head + block + body


def write_typst(factory, items, x, path):
    try:
        import mpl_typst  # noqa: F401  (optional export dependency)
    except ImportError:
        raise SystemExit(
            "--typ needs the optional dependency mpl-typst "
            "(`pip install mpl-typst`); the pdf/png/svg outputs do not")
    # the backend binds at figure creation, so build a second, identical figure
    mpl.use("module://mpl_typst", force=True)
    fig = factory(items, x)
    fig.savefig(path)
    path.write_text(move_colours_to_vars(path.read_text()))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ladder", type=Path, default=DEFAULT_LADDER)
    ap.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
    ap.add_argument("--external", type=Path, default=DEFAULT_EXTERNAL,
                    help="out-of-family arms (default: external-arms.csv)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stem", default=STEM)
    ap.add_argument("--zero-base", action="store_true",
                    help="single full 0-23 axis instead of the broken axis")
    ap.add_argument("--typ", action="store_true",
                    help="also export Typst markup (needs mpl-typst)")
    args = ap.parse_args()

    items = load(args.ladder, args.baselines, args.external)
    x = x_positions(items)
    factory = plot_zero if args.zero_base else plot_broken

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = factory(items, x)
    for ext in ("pdf", "png", "svg"):
        out = args.out_dir / f"{args.stem}.{ext}"
        fig.savefig(out)
        print(f"wrote {out}")

    if args.typ:
        write_typst(factory, items, x, args.out_dir / f"{args.stem}.typ")


if __name__ == "__main__":
    main()
