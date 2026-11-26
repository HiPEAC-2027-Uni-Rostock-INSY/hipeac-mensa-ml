#!/usr/bin/env python3
"""Derive metrics.json + per_component.csv for one ladder iteration.

Derived layer: every
number here is a pure function of the iteration's frozen predictions.csv —
no model object, no feature table, no retraining. The metric/bootstrap
code is ported from train.py so the derived metrics match the train-time
numbers; report.py may evolve freely without touching training.

Usage (from the repo root):
    python3 src/gradient-boosting/report.py --iteration 1
    python3 src/gradient-boosting/report.py --iteration 2 \
        --model-dir data/models/gradient-boosting/iter2
    python3 src/gradient-boosting/report.py --predictions <path>/predictions.csv \
        --iteration 1

Input contract (predictions.csv, one row per test prediction, join key
(date, location, component), sorted by the join key):
    date, cutoff, location, component, weekday, veg,
    sold, pred, b1, b2, norm, has_history, seen_in_training,
    err, abs_err, sq_err, rel_err,
    err_b1, abs_err_b1, sq_err_b1,
    err_b2, abs_err_b2, sq_err_b2

Outputs (written next to the predictions file, i.e. the iteration's model
dir): metrics.json and per_component.csv.
"""

import argparse

from features import iteration_key
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET = "sold"

# the predictions.csv contract (mirrors train.PREDICTION_COLUMNS — the dump
# contract this layer reads; enforced on load)
PREDICTION_COLUMNS = [
    "date", "cutoff", "location", "component", "weekday", "veg",
    "sold", "pred", "b1", "b2", "norm", "has_history", "seen_in_training",
    "err", "abs_err", "sq_err", "rel_err",
    "err_b1", "abs_err_b1", "sq_err_b1",
    "err_b2", "abs_err_b2", "sq_err_b2",
]

BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 42


def load_predictions(path: Path) -> pd.DataFrame:
    """Load and validate predictions.csv against the column contract."""
    df = pd.read_csv(path)
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in PREDICTION_COLUMNS]
    if missing or extra:
        raise SystemExit(
            f"{path} violates the predictions.csv contract:\n"
            f"  missing columns: {missing or 'none'}\n"
            f"  unexpected columns: {extra or 'none'}\n"
            f"expected exactly: {PREDICTION_COLUMNS}"
        )
    df["date"] = pd.to_datetime(df["date"])
    df["cutoff"] = pd.to_datetime(df["cutoff"])
    for col in ("sold", "pred", "b1", "b2", "norm", "has_history",
                "seen_in_training", "err", "abs_err", "sq_err", "rel_err",
                "err_b1", "abs_err_b1", "sq_err_b1",
                "err_b2", "abs_err_b2", "sq_err_b2"):
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.isna().any() and not df[col].isna().any():
            raise SystemExit(
                f"{path}: column '{col}' is not numeric — "
                "predictions.csv must carry numeric error/baseline columns"
            )
        df[col] = coerced
    if df.empty:
        raise SystemExit(f"{path} contains no prediction rows")
    return df


def group_metrics(t: pd.DataFrame) -> dict:
    """MAE/RMSE over a row subset (uses the precomputed error columns)."""
    return {
        "rows": int(len(t)),
        "mae": float(t["abs_err"].mean()),
        "rmse": float(np.sqrt(t["sq_err"].mean())),
    }


def overall_block(t: pd.DataFrame) -> dict:
    """Overall MAE/RMSE for the model and the B1/B2 baselines.

    train.py computes mae(y_true, y_pred) on the raw arrays; per row
    abs_err = |pred - sold| (and likewise for B1/B2), so the column means
    are the same numbers.
    """
    return {
        "model": group_metrics(t),
        "b1_same_weekday": {
            "mae": float(t["abs_err_b1"].mean()),
            "rmse": float(np.sqrt(t["sq_err_b1"].mean())),
        },
        "b2_component_cutoff_mean": {
            "mae": float(t["abs_err_b2"].mean()),
            "rmse": float(np.sqrt(t["sq_err_b2"].mean())),
        },
    }


def per_component_table(t: pd.DataFrame) -> pd.DataFrame:
    """Per-component aggregate table (ported from train.py).

    seen_in_training comes from the row-level column (all rows of one
    component carry the same value — dumped by train.py from the train-set
    membership test); first_occurrence_rows counts has_history == 0.
    """
    per = t.groupby("component").agg(
        test_rows=(TARGET, "size"),
        mean_sold=(TARGET, "mean"),
        mean_normalizer=("norm", "mean"),
        first_occurrence_rows=("has_history", lambda s: int((s == 0).sum())),
        seen_in_training=("seen_in_training", "max"),
        mae=("abs_err", "mean"),
        mse=("sq_err", "mean"),
        bias=("err", "mean"),
        rel_mae=("rel_err", "mean"),
        mae_b1=("abs_err_b1", "mean"),
        mse_b1=("sq_err_b1", "mean"),
        mae_b2=("abs_err_b2", "mean"),
        mse_b2=("sq_err_b2", "mean"),
    )
    per["rmse"] = np.sqrt(per["mse"])
    per["rmse_b1"] = np.sqrt(per["mse_b1"])
    per["rmse_b2"] = np.sqrt(per["mse_b2"])
    # signed relative miss in percent: mean(pred - sold) / mean(sold) * 100.
    # Positive = the model predicts too HIGH on that component, negative =
    # too LOW. Percentages explode for near-zero-volume components — read
    # together with mean_sold / bias (absolute portions).
    per["rel_bias"] = per["bias"] / per["mean_sold"] * 100.0
    # bool, matching today's per_component.csv dump (True/False, not 0/1)
    per["seen_in_training"] = per["seen_in_training"].astype(bool)
    per["later_occurrence_rows"] = per["test_rows"] - per["first_occurrence_rows"]
    per["model_beats_b1"] = per["mae"] < per["mae_b1"]
    per["model_beats_b2"] = per["mae"] < per["mae_b2"]
    per_cols = [
        "test_rows", "seen_in_training", "first_occurrence_rows",
        "later_occurrence_rows", "mean_sold", "mean_normalizer",
        "mae", "rmse", "rel_mae", "bias", "rel_bias",
        "mae_b1", "rmse_b1", "mae_b2", "rmse_b2",
        "model_beats_b1", "model_beats_b2",
    ]
    return per[per_cols].sort_values("test_rows", ascending=False)


def bootstrap_day_cis(t: pd.DataFrame) -> dict:
    """Day-block bootstrap CIs (ported verbatim in spirit from train.py)."""
    tb = t.sort_values("date", kind="stable")
    day_codes = pd.factorize(tb["date"])[0]
    n_days = int(day_codes.max()) + 1
    # rows of one day are contiguous after sorting
    boundaries = np.flatnonzero(np.diff(day_codes) != 0) + 1
    starts_ix = np.concatenate(([0], boundaries))
    ends_ix = np.concatenate((boundaries, [len(tb)]))
    day_slices = [np.arange(starts_ix[k], ends_ix[k]) for k in range(n_days)]

    abs_err = tb["abs_err"].to_numpy()
    sold = tb[TARGET].to_numpy()
    rel = tb["rel_err"].to_numpy()
    comp_codes = pd.factorize(tb["component"])[0]
    n_comp_codes = int(comp_codes.max()) + 1

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = {"mae": [], "mean_rel_mae": [], "volume_weighted_mae": []}
    for _ in range(BOOTSTRAP_SAMPLES):
        idx = np.concatenate(
            [day_slices[d] for d in rng.integers(0, n_days, size=n_days)]
        )
        ae = abs_err[idx]
        sv = sold[idx]
        boot["mae"].append(float(ae.mean()))
        boot["volume_weighted_mae"].append(float((sv * ae).sum() / sv.sum()))
        sums = np.bincount(comp_codes[idx], weights=rel[idx], minlength=n_comp_codes)
        cnts = np.bincount(comp_codes[idx], minlength=n_comp_codes)
        present = cnts > 0
        boot["mean_rel_mae"].append(float((sums[present] / cnts[present]).mean()))

    def ci(key):
        v = np.asarray(boot[key])
        lo, med, hi = np.percentile(v, [2.5, 50, 97.5])
        return [round(float(lo), 4), round(float(med), 4), round(float(hi), 4)]

    return {
        "resamples": BOOTSTRAP_SAMPLES,
        "unit": "test days",
        "seed": BOOTSTRAP_SEED,
        "overall_mae_ci95": ci("mae"),
        "mean_relative_mae_ci95": ci("mean_rel_mae"),
        "volume_weighted_mae_ci95": ci("volume_weighted_mae"),
    }


def compute_metrics(t: pd.DataFrame, per: pd.DataFrame, iteration: int) -> dict:
    """metrics.json content: today's metrics.json minus the provenance /
    train-time blocks (no run, model size, validation, protocol,
    hyperparameters, best iteration, feature importance, path keys)."""
    # win fractions over components with >= 10 test rows
    sub = per[per["test_rows"] >= 10]
    win = {
        "n_components_ge10_rows": int(len(sub)),
        "vs_b1_fraction": float(sub["model_beats_b1"].mean()),
        "vs_b2_fraction": float(sub["model_beats_b2"].mean()),
    }

    # --- seen/unseen split (row-level columns; train.py derived these from
    # train-set membership and the has_history feature)
    seen_mask = t["seen_in_training"] != 0
    seen = t[seen_mask]
    unseen = t[~seen_mask]
    unseen_first = unseen[unseen["has_history"] == 0]
    unseen_later = unseen[unseen["has_history"] != 0]
    seen_unseen = {
        "seen_components": int(seen["component"].nunique()),
        "seen": group_metrics(seen),
        "unseen_components": int(unseen["component"].nunique()),
        "unseen": group_metrics(unseen),
        "unseen_first_occurrences": group_metrics(unseen_first),
        "unseen_later_occurrences": group_metrics(unseen_later),
    }

    by_month = {
        key: group_metrics(g)
        for key, g in t.groupby(t["date"].dt.strftime("%Y-%m"), sort=True)
    }
    by_weekday = {
        str(key): group_metrics(g)
        # isocalendar day == isoweekday (1=Mon..7=Sun); the dt.isoweekday
        # accessor train.py uses is missing in older pandas
        for key, g in t.groupby(t["date"].dt.isocalendar()["day"], sort=True)
    }
    residuals = {
        "mean_error": float(t["err"].mean()),
        "median_abs_err": float(t["abs_err"].median()),
        "p90_abs_err": float(t["abs_err"].quantile(0.90)),
        "p95_abs_err": float(t["abs_err"].quantile(0.95)),
    }

    return {
        "iteration": iteration,
        "test": {
            "rows": int(len(t)),
            "components": int(t["component"].nunique()),
            "overall": overall_block(t),
            "mean_relative_mae": float(per["rel_mae"].mean()),
            "volume_weighted_mae": float(
                (t[TARGET] * t["abs_err"]).sum() / t[TARGET].sum()
            ),
            "win_fractions_ge10_rows": win,
            "rel_bias_ge10_rows": {
                # signed relative miss (percent, see per_component_table):
                # positive = overprediction. Restricted to components with
                # >=10 test rows — percentages are meaningless noise for
                # near-zero-volume components.
                "n_components": int(win["n_components_ge10_rows"]),
                "median_rel_bias": float(
                    per.loc[per["test_rows"] >= 10, "rel_bias"].median()
                ),
                "fraction_overpredicted": float(
                    (per.loc[per["test_rows"] >= 10, "rel_bias"] > 0).mean()
                ),
            },
            "seen_unseen": seen_unseen,
            "bootstrap": bootstrap_day_cis(t),
            "by_month": by_month,
            "by_weekday": by_weekday,
            "residuals": residuals,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iteration", type=iteration_key, default=1)
    ap.add_argument(
        "--model-dir",
        default=None,
        help="model dir holding predictions.csv (default: "
        "data/models/gradient-boosting/iter{N})",
    )
    ap.add_argument(
        "--predictions",
        default=None,
        help="direct path to predictions.csv (overrides --model-dir lookup)",
    )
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

    t = load_predictions(pred_path)
    per = per_component_table(t)
    metrics = compute_metrics(t, per, args.iteration)

    out_dir = pred_path.parent
    per_path = out_dir / "per_component.csv"
    per.to_csv(per_path)

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\npredictions: {pred_path}")
    print(f"metrics:     {metrics_path}")
    print(f"per-component: {per_path}")
    overall = metrics["test"]["overall"]
    for name in ("model", "b1_same_weekday", "b2_component_cutoff_mean"):
        m = overall[name]
        print(f"{name:26s} MAE/RMSE: {m['mae']:.2f} / {m['rmse']:.2f}")
    test = metrics["test"]
    win = test["win_fractions_ge10_rows"]
    print(
        f"mean relative MAE: {test['mean_relative_mae']:.4f}; "
        f"volume-weighted MAE: {test['volume_weighted_mae']:.2f}"
    )
    print(
        f"win fraction (>=10 test rows, n={win['n_components_ge10_rows']}): "
        f"vs B1 {win['vs_b1_fraction']:.1%}, vs B2 {win['vs_b2_fraction']:.1%}"
    )
    su = test["seen_unseen"]
    print(
        f"seen rows: {su['seen']['rows']} (MAE {su['seen']['mae']:.2f}); "
        f"unseen rows: {su['unseen']['rows']} (MAE {su['unseen']['mae']:.2f}) — "
        f"first occurrences {su['unseen_first_occurrences']['rows']} "
        f"(MAE {su['unseen_first_occurrences']['mae']:.2f}), "
        f"later {su['unseen_later_occurrences']['rows']} "
        f"(MAE {su['unseen_later_occurrences']['mae']:.2f})"
    )
    print("MAE CI95:", test["bootstrap"]["overall_mae_ci95"])
    rb = test["rel_bias_ge10_rows"]
    print(
        f"rel bias (>=10 test rows, n={rb['n_components']}): "
        f"median {rb['median_rel_bias']:+.1f}%, "
        f"overpredicted on {rb['fraction_overpredicted']:.0%} of components"
    )


if __name__ == "__main__":
    main()
