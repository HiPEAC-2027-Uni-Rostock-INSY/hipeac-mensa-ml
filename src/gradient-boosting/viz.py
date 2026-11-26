#!/usr/bin/env python3
"""Visualize one ladder iteration's results (analysis + paper figures).

Derived layer: every figure here is a pure
function of the iteration's frozen predictions.csv — the same contract
report.py consumes (numbers are reused from report.py so figures match
metrics.json / per_component.csv exactly). No model object, no feature
table, no retraining. Light enough to run anywhere (scp the model dir
from the training host first); this is NOT heavy compute.

Usage (from the repo root):
    .venv/bin/python src/gradient-boosting/viz.py --iteration 1
    .venv/bin/python src/gradient-boosting/viz.py --iteration 2 \
        --model-dir data/models/gradient-boosting/iter2
    .venv/bin/python src/gradient-boosting/viz.py \
        --predictions <path>/predictions.csv --iteration 1 \
        --out data/viz/gradient-boosting/iter1

Input contract: predictions.csv exactly as written by train.py / score.py
(see report.py for the column list).

Outputs (data/viz/gradient-boosting/iterN/, PNG 150dpi + SVG each):
    01_headline_mae          model vs B1/B2, MAE + RMSE, day-bootstrap CI95
    02_error_distribution     abs-error histograms (log count), model/B1/B2
    03_residual_bias         signed residual histogram + bias vs volume
    04_pred_vs_actual        hexbin predicted vs actual, identity line
    05_example_timeseries    top-volume (location, component): sold vs pred
    05b_example_fan_chart    quantile-forecast study sidecar dirs only: P10–P90 band + P50
                             + actuals (quantiles.csv must be present)
    06_mae_by_month          monthly MAE, model/B1/B2
    07_mae_by_weekday        weekday MAE, model/B1/B2
    08_seen_unseen           seen / unseen-later / unseen-first MAE bars
    09_component_scatter     per-component model MAE vs B2 MAE (log-log)
    10_rel_mae_distribution  per-component relative MAE distribution
"""

import argparse

from features import iteration_key
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import report  # same directory: load_predictions, per_component_table, …

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET = "sold"

# Okabe-Ito color-blind-safe palette
C_MODEL, C_B1, C_B2 = "#0072B2", "#E69F00", "#009E73"
C_SEEN, C_UNSEEN = "#0072B2", "#D55E00"

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 8,
})


def day_bootstrap_ci(t: pd.DataFrame, cols, samples=1000, seed=42):
    """Day-block bootstrap CI95 for the mean of each column (protocol:
    1000 resamples over test days, seed 42 — same as report.py)."""
    tb = t.sort_values("date", kind="stable")
    day_codes = pd.factorize(tb["date"])[0]
    n_days = int(day_codes.max()) + 1
    boundaries = np.flatnonzero(np.diff(day_codes) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(tb)]))
    slices = [np.arange(starts[k], ends[k]) for k in range(n_days)]
    data = {c: tb[c].to_numpy() for c in cols}
    rng = np.random.default_rng(seed)
    draws = {c: [] for c in cols}
    for _ in range(samples):
        idx = np.concatenate(
            [slices[d] for d in rng.integers(0, n_days, size=n_days)]
        )
        for c in cols:
            draws[c].append(float(data[c][idx].mean()))
    return {
        c: tuple(np.percentile(np.asarray(v), [2.5, 97.5]))
        for c, v in draws.items()
    }


def save(fig, out_dir: Path, name: str) -> Path:
    for ext in ("png", "svg"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return out_dir / f"{name}.png"


def fig_headline(t: pd.DataFrame, out_dir: Path) -> Path:
    """Model vs B1/B2: MAE and RMSE bars, CI95 whiskers (day bootstrap)."""
    ci = day_bootstrap_ci(t, ["abs_err", "abs_err_b1", "abs_err_b2"])
    mae = [t["abs_err"].mean(), t["abs_err_b1"].mean(), t["abs_err_b2"].mean()]
    rmse = [
        np.sqrt(t["sq_err"].mean()),
        np.sqrt(t["sq_err_b1"].mean()),
        np.sqrt(t["sq_err_b2"].mean()),
    ]
    ci_mae = [ci["abs_err"], ci["abs_err_b1"], ci["abs_err_b2"]]
    labels = ["CatBoost (iter 1)", "B1 same-weekday", "B2 cutoff-mean"]
    colors = [C_MODEL, C_B1, C_B2]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, vals, cis, title in (
        (axes[0], mae, ci_mae, "MAE (test 2026-01-05 … 2026-09-30)"),
        (axes[1], rmse, None, "RMSE"),
    ):
        bars = ax.bar(labels, vals, color=colors, width=0.6)
        if cis is not None:
            for bar, (lo, hi) in zip(bars, cis):
                ax.errorbar(
                    bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    yerr=[[bar.get_height() - lo], [hi - bar.get_height()]],
                    fmt="none", ecolor="black", capsize=3, lw=1,
                )
        ax.set_title(title)
        ax.set_ylabel("sold units")
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8)
    per = report.per_component_table(t)
    sub = per[per["test_rows"] >= 10]
    fig.suptitle(
        f"Model vs baselines — {len(t):,} test rows, "
        f"{t['component'].nunique()} components; "
        f"model beats B1 on {sub['model_beats_b1'].mean():.0%} / "
        f"B2 on {sub['model_beats_b2'].mean():.0%} of the "
        f"{len(sub)} components with ≥10 test rows",
        fontsize=9, y=1.04,
    )
    return save(fig, out_dir, "01_headline_mae")


def fig_error_distribution(t: pd.DataFrame, out_dir: Path) -> Path:
    """Absolute error histograms: where the typical and the tail error are."""
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    bins = np.linspace(0, t[["abs_err", "abs_err_b1", "abs_err_b2"]]
                       .to_numpy().max() * 1.02, 80)
    for col, color, label in (
        ("abs_err", C_MODEL, "model"),
        ("abs_err_b1", C_B1, "B1 same-weekday"),
        ("abs_err_b2", C_B2, "B2 cutoff-mean"),
    ):
        ax.hist(t[col], bins=bins, histtype="step", lw=1.6,
                color=color, label=label)
    ax.set_yscale("log")
    med = t["abs_err"].median()
    ax.axvline(med, color=C_MODEL, ls=":", lw=1)
    ax.annotate(f"model median {med:.1f}", (med, ax.get_ylim()[1]),
                xytext=(4, -4), textcoords="offset points", fontsize=8,
                va="top", color=C_MODEL)
    ax.set_xlabel("absolute error (sold units)")
    ax.set_ylabel("test rows (log)")
    ax.set_title(
        f"Absolute-error distribution — heavy tail: median {med:.1f} vs "
        f"p90 {t['abs_err'].quantile(0.9):.0f}, "
        f"p95 {t['abs_err'].quantile(0.95):.0f}"
    )
    ax.legend()
    return save(fig, out_dir, "02_error_distribution")


def fig_residual_bias(t: pd.DataFrame, out_dir: Path) -> Path:
    """Signed residuals: systematic bias and its dependence on volume."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    lo, hi = np.percentile(t["err"], [0.5, 99.5])
    ax.hist(t["err"], bins=80, range=(lo, hi), color=C_MODEL, alpha=0.8)
    mean_err = t["err"].mean()
    ax.axvline(0, color="black", lw=1)
    ax.axvline(mean_err, color=C_UNSEEN, ls="--", lw=1.2)
    ax.annotate(f"mean {mean_err:+.2f}", (mean_err, ax.get_ylim()[1]),
                xytext=(4, -4), textcoords="offset points",
                va="top", fontsize=8, color=C_UNSEEN)
    ax.set_xlabel("error (pred − sold)")
    ax.set_ylabel("test rows")
    ax.set_title("Signed residuals")

    ax = axes[1]
    binned = t.groupby(pd.cut(t[TARGET], [0, 5, 10, 25, 50, 100, 200, 1e9],
                               right=False), observed=True)
    stats = binned["err"].agg(["mean", "size"])
    centers = np.arange(len(stats))
    ax.bar(centers, stats["mean"], color=C_MODEL, width=0.7)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(centers, ["≤5", "5–10", "10–25", "25–50", "50–100",
                           "100–200", ">200"], rotation=0, fontsize=7)
    for x, (m, n) in enumerate(stats.itertuples(index=False)):
        ax.annotate(f"{n:,}", (x, 0), xytext=(0, -14),
                    textcoords="offset points", ha="center", fontsize=7,
                    color="0.4")
    ax.set_xlabel("actual sold (bin)")
    ax.set_ylabel("mean error")
    ax.set_title("Bias by component-day volume (labels: rows)")
    fig.suptitle(
        f"Residual bias — model over-predicts on average "
        f"(mean error {mean_err:+.2f}); bias concentrates on small-volume rows",
        fontsize=9, y=1.03,
    )
    return save(fig, out_dir, "03_residual_bias")


def fig_pred_vs_actual(t: pd.DataFrame, out_dir: Path) -> Path:
    """Predicted vs actual hexbin: overall credibility view."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    vmax = max(t[TARGET].max(), t["pred"].max()) * 1.02
    hb = ax.hexbin(t[TARGET], t["pred"], gridsize=45, mincnt=1,
                   extent=(0, vmax, 0, vmax), cmap="Blues", bins="log")
    lim = (0, vmax)
    ax.plot(lim, lim, color=C_UNSEEN, lw=1, label="identity")
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"actual {TARGET}")
    ax.set_ylabel("predicted")
    ax.set_title("Predicted vs actual (test rows, log-density)")
    fig.colorbar(hb, ax=ax, label="rows", shrink=0.85)
    ax.legend(loc="upper left")
    return save(fig, out_dir, "04_pred_vs_actual")


def fig_example_timeseries(t: pd.DataFrame, out_dir: Path, n=3) -> Path:
    """Daily actual vs prediction for the top-volume (location, component)."""
    volume = t.groupby(["location", "component"])[TARGET].sum()
    top = volume.sort_values(ascending=False).head(n).index
    fig, axes = plt.subplots(n, 1, figsize=(7.0, 2.2 * n), sharex=True)
    for ax, (loc, comp) in zip(np.atleast_1d(axes), top):
        s = t[(t["location"] == loc) & (t["component"] == comp)]
        s = s.sort_values("date")
        ax.plot(s["date"], s[TARGET], color="black", lw=1, label="actual")
        ax.plot(s["date"], s["pred"], color=C_MODEL, lw=1.2, label="model")
        ax.plot(s["date"], s["b1"], color=C_B1, lw=0.8, alpha=0.8,
                label="B1 same-weekday")
        ax.plot(s["date"], s["b2"], color=C_B2, lw=0.8, alpha=0.8,
                label="B2 cutoff-mean")
        mae = s["abs_err"].mean()
        ax.set_title(
            f"{loc} — {comp}  (test MAE {mae:.1f}, {len(s)} rows)",
            fontsize=8, loc="left",
        )
        ax.set_ylabel("sold")
    axes[0].legend(ncol=4, loc="upper right")
    fig.suptitle(
        "Highest-volume components: actual vs predictions (test window)",
        fontsize=9, y=1.01,
    )
    return save(fig, out_dir, "05_example_timeseries")


def fig_fan_chart(
    t: pd.DataFrame, out_dir: Path, q: pd.DataFrame, n: int = 3
) -> Path:
    """Fan chart (quantile-forecast study): P10–P90 band + P50 + actuals, top-volume units.

    ``q`` is the quantile-forecast study ``quantiles.csv`` sidecar (joined on the prediction
    keys); the band is the raw MultiQuantile P10–P90 interval — the figure
    for the paper's uncertainty story, next to 05_example_timeseries.
    """
    keys = ["date", "location", "component"]
    m = t[keys + [TARGET, "pred", "abs_err"]].merge(
        q[keys + ["p10", "p50", "p90"]], on=keys, how="inner"
    )
    volume = t.groupby(["location", "component"])[TARGET].sum()
    top = volume.sort_values(ascending=False).head(n).index
    fig, axes = plt.subplots(n, 1, figsize=(7.0, 2.2 * n), sharex=True)
    for ax, (loc, comp) in zip(np.atleast_1d(axes), top):
        s = m[(m["location"] == loc) & (m["component"] == comp)]
        s = s.sort_values("date")
        ax.fill_between(s["date"], s["p10"], s["p90"], color=C_MODEL,
                        alpha=0.22, lw=0, label="P10–P90")
        ax.plot(s["date"], s[TARGET], color="black", lw=1, label="actual")
        ax.plot(s["date"], s["p50"], color=C_MODEL, lw=1.2, label="P50")
        mae = s["abs_err"].mean()
        n_out = int(((s[TARGET] < s["p10"]) | (s[TARGET] > s["p90"])).sum())
        ax.set_title(
            f"{loc} — {comp}  (test MAE {mae:.1f}, "
            f"{n_out}/{len(s)} rows outside P10–P90)",
            fontsize=8, loc="left",
        )
        ax.set_ylabel("sold")
    axes[0].legend(ncol=3, loc="upper right")
    fig.suptitle(
        "Highest-volume components: P50 forecast with the P10–P90 band "
        "(MultiQuantile, quantile-forecast study)",
        fontsize=9, y=1.01,
    )
    return save(fig, out_dir, "05b_example_fan_chart")


def fig_mae_by_month(t: pd.DataFrame, out_dir: Path) -> Path:
    month = t["date"].dt.strftime("%Y-%m")
    g = t.groupby(month, sort=True)
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    x = np.arange(len(g))
    for col, color, label in (
        ("abs_err", C_MODEL, "model"),
        ("abs_err_b1", C_B1, "B1 same-weekday"),
        ("abs_err_b2", C_B2, "B2 cutoff-mean"),
    ):
        ax.plot(x, g[col].mean(), color=color, marker="o", ms=3, label=label)
    ax.set_xticks(x, g.size().index, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("test month")
    ax.set_ylabel("MAE (sold units)")
    ax.set_title("MAE by test month — seasonal difficulty")
    ax.legend()
    return save(fig, out_dir, "06_mae_by_month")


def fig_mae_by_weekday(t: pd.DataFrame, out_dir: Path) -> Path:
    wd = t["date"].dt.isocalendar()["day"]
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    g = t.groupby(wd, sort=True)
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    x = np.arange(len(g))
    w = 0.27
    for i, (col, color, label) in enumerate((
        ("abs_err", C_MODEL, "model"),
        ("abs_err_b1", C_B1, "B1 same-weekday"),
        ("abs_err_b2", C_B2, "B2 cutoff-mean"),
    )):
        ax.bar(x + (i - 1) * w, g[col].mean(), width=w, color=color,
               label=label)
    ax.set_xticks(x, [f"{names[k - 1]}\n(n={g.size()[k]:,})" for k in g.size().index],
                  fontsize=7)
    ax.set_xlabel("ISO weekday (test rows)")
    ax.set_ylabel("MAE (sold units)")
    ax.set_title("MAE by weekday — Mon–Fri carries virtually all rows")
    ax.legend()
    return save(fig, out_dir, "07_mae_by_weekday")


def fig_seen_unseen(t: pd.DataFrame, out_dir: Path) -> Path:
    """The iteration-1 weakness story: unseen components, first occurrences."""
    seen = t[t["seen_in_training"] != 0]
    unseen = t[t["seen_in_training"] == 0]
    first = unseen[unseen["has_history"] == 0]
    later = unseen[unseen["has_history"] != 0]
    groups = [
        ("seen\n(training)", seen, C_SEEN),
        ("unseen\n(later occ.)", later, C_UNSEEN),
        ("unseen\n(first occ.)", first, C_UNSEEN),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for x, (label, g, color) in enumerate(groups):
        mae = g["abs_err"].mean()
        ax.bar(x, mae, width=0.55, color=color,
               alpha=0.9 if "first" in label else 1.0)
        ax.annotate(f"{mae:.1f}", (x, mae), ha="center", va="bottom",
                    fontsize=8)
        ax.annotate(f"{len(g):,} rows\n{g['component'].nunique()} comps",
                    (x, 0), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=7, color="white")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8)
    ax.set_ylabel("MAE (sold units)")
    ax.set_ylim(0, max(g[1]["abs_err"].mean() for g in groups) * 1.18)
    ax.set_title(
        "Where the model struggles: unseen components, esp. first\n"
        "occurrences (no cutoff history) — motivates iter 2 embeddings"
    )
    return save(fig, out_dir, "08_seen_unseen")


def fig_component_scatter(t: pd.DataFrame, out_dir: Path) -> Path:
    """Per-component model MAE vs B2 cutoff-mean MAE (log-log)."""
    per = report.per_component_table(t)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    eps = 0.05  # log floor: components with near-zero MAE
    for mask, color, label in (
        (per["seen_in_training"], C_SEEN, "seen in training"),
        (~per["seen_in_training"], C_UNSEEN, "unseen"),
    ):
        g = per[mask]
        ax.scatter(np.maximum(g["mae_b2"], eps), np.maximum(g["mae"], eps),
                   s=4 + g["test_rows"] / 3, color=color, alpha=0.5,
                   linewidths=0, label=f"{label} ({len(g)})")
    lim = (eps, max(per["mae_b2"].max(), per["mae"].max()) * 1.1)
    ax.plot(lim, lim, color="black", lw=0.8, ls="--")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel("B2 cutoff-mean MAE (per component)")
    ax.set_ylabel("model MAE (per component)")
    ax.set_title("Per-component MAE vs B2 baseline\n(below the line = model wins; dot size = test rows)")
    ax.legend(loc="upper left")
    return save(fig, out_dir, "09_component_scatter")


def fig_rel_mae_distribution(t: pd.DataFrame, out_dir: Path) -> Path:
    per = report.per_component_table(t)
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    v = per["rel_mae"].to_numpy()
    bins = np.logspace(np.log10(max(v.min(), 1e-3)), np.log10(v.max()), 60)
    ax.hist(v, bins=bins, color=C_MODEL, alpha=0.8)
    ax.set_xscale("log")
    mean_rel = float(v.mean())
    ax.axvline(mean_rel, color=C_UNSEEN, ls="--", lw=1.2)
    ax.annotate(f"mean {mean_rel:.2f}", (mean_rel, ax.get_ylim()[1]),
                xytext=(4, -4), textcoords="offset points", va="top",
                fontsize=8, color=C_UNSEEN)
    ax.axvline(1.0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("relative MAE (MAE / component cutoff-mean sold, log)")
    ax.set_ylabel("components")
    ax.set_title(
        f"Relative MAE by component ({len(per)} comps) — small-normalizer\n"
        "components dominate the mean; many comps sit below 1 (better than mean)"
    )
    return save(fig, out_dir, "10_rel_mae_distribution")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--iteration", type=iteration_key, default=1)
    ap.add_argument("--model-dir", default=None,
                    help="model dir holding predictions.csv (default: "
                         "data/models/gradient-boosting/iter{N})")
    ap.add_argument("--predictions", default=None,
                    help="direct path to predictions.csv (overrides "
                         "--model-dir lookup)")
    ap.add_argument("--out", default=None,
                    help="output dir (default: "
                         "data/viz/gradient-boosting/iter{N})")
    args = ap.parse_args()

    if args.predictions is not None:
        pred_path = Path(args.predictions)
        if not pred_path.is_absolute():
            pred_path = REPO_ROOT / pred_path
    else:
        model_dir = (
            Path(args.model_dir)
            if args.model_dir is not None
            else REPO_ROOT / f"data/models/gradient-boosting/iter{args.iteration}"
        )
        if not model_dir.is_absolute():
            model_dir = REPO_ROOT / model_dir
        pred_path = model_dir / "predictions.csv"
    if not pred_path.is_file():
        raise SystemExit(f"predictions not found: {pred_path}")

    out_dir = (
        Path(args.out)
        if args.out is not None
        else REPO_ROOT / f"data/viz/gradient-boosting/iter{args.iteration}"
    )
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t = report.load_predictions(pred_path)
    print(f"predictions: {pred_path} ({len(t):,} rows)")
    print(f"figures ->  {out_dir}")

    figures = [
        fig_headline, fig_error_distribution, fig_residual_bias,
        fig_pred_vs_actual, fig_example_timeseries,
    ]
    # quantile-forecast study: fan-chart variant of the example figure, only when the model
    # dir carries the quantiles.csv sidecar (canonical dirs unchanged)
    quant_path = pred_path.parent / "quantiles.csv"
    if quant_path.is_file():
        q = pd.read_csv(quant_path)
        q["date"] = pd.to_datetime(q["date"])
        figures.append(
            lambda t, out, q=q: fig_fan_chart(t, out, q)
        )
        print(f"quantiles:   {quant_path} (fan chart enabled)")
    figures += [
        fig_mae_by_month, fig_mae_by_weekday, fig_seen_unseen,
        fig_component_scatter, fig_rel_mae_distribution,
    ]
    for make in figures:
        path = make(t, out_dir)
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
