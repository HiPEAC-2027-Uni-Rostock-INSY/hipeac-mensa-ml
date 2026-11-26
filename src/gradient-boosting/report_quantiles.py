#!/usr/bin/env python3
"""Quantile / interval forecast metrics for a quantile-forecast study model dir (derived layer).

Usage (from the repo root):

    python3 src/gradient-boosting/report_quantiles.py \\
        --model-dir data/models/gradient-boosting/iter3-quantiles

Inputs (all frozen artifacts of the model dir; no model object, no
retraining):

- ``predictions.csv`` — the fixed contract file (``pred`` = P50 for a
  MultiQuantile model), loaded via report.py's validator;
- ``quantiles.csv`` — the quantile-forecast study sidecar (p10/p50/p90 + CQR variants +
  crossing flag), written by train.py/score.py (gbquant);
- ``run.json`` — loss/alphas provenance;
- the iteration's feature table (default: run.json's ``features_path``) —
  needed *only* for the naive empirical-quantile baseline (a component's
  cutoff-known P10/P50/P90 over its last <= 12 occurrences), which requires
  the occurrence history. Everything else is a pure function of the frozen
  artifacts above.

Output: ``quantile_metrics.json`` next to the inputs, containing:

- pinball loss per alpha (model vs the naive baseline, day-block bootstrap
  CI95 on mean and delta — 1000 resamples, test days, seed 42, the
  protocol) plus the pinball of the CQR-adjusted endpoints;
- empirical coverage of [P10, P90] (target 80%) overall, by month and by
  protocol slice (seen / unseen-first / unseen-later, semester phase,
  project week, holiday distance — slices.py), before CQR, after plain
  CQR and after stratified CQR;
- mean / median interval width, absolute and relative to ``norm``;
- the monotone-rearrangement crossing rate;
- a P50-vs-pred consistency check and the acceptance flags (coverage band
  77–83% overall, >= 70% in every reported slice, pinball beats naive).

The newsvendor tau evaluation is skipped: the mensa has not supplied a cost
ratio (quantile-forecast study, open question 1) — recorded in the output.
"""

import argparse
import bisect
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import catboost
import numpy as np
import pandas as pd

import report
import slices
from compare import JOIN_KEYS
from gbquant import parse_alphas, quantile_column_name, sidecar_columns

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET = "sold"

# bootstrap protocol (same as report.py/compare.py)
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 42
CI_PERCENTILES = [2.5, 50.0, 97.5]

# naive baseline: the component's cutoff-known quantiles over its last
# <= 12 occurrences (quantile-forecast study acceptance rule)
NAIVE_MAX_OCCURRENCES = 12

# acceptance targets (quantile-forecast study)
COVERAGE_TARGET = 0.80
ACCEPTANCE_COVERAGE_BAND = (0.77, 0.83)
ACCEPTANCE_SLICE_MIN_COVERAGE = 0.70


def git_info() -> tuple:
    """(commit, dirty) of the worktree, or (None, None) if git is unavailable."""

    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ("git", "-C", str(REPO_ROOT)) + args,
                capture_output=True,
                text=True,
                check=True,
            )
            return out.stdout
        except Exception:
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return (
        commit.strip() if commit is not None else None,
        None if status is None else bool(status.strip()),
    )


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_quantiles(path: Path, alphas) -> pd.DataFrame:
    """Load and validate quantiles.csv against the quantile-forecast study sidecar contract."""
    df = pd.read_csv(path)
    expected = sidecar_columns(alphas)
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{path} violates the quantiles.csv sidecar contract: "
            f"missing columns {missing} (expected {expected})"
        )
    df["date"] = pd.to_datetime(df["date"])
    for col in expected[3:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise SystemExit(f"{path}: column '{col}' has non-numeric values")
    return df


def pinball(alpha: float, y, q) -> np.ndarray:
    """Per-row pinball (quantile) loss at level alpha."""
    y = np.asarray(y, dtype="float64")
    q = np.asarray(q, dtype="float64")
    return np.maximum(alpha * (y - q), (1.0 - alpha) * (q - y))


def day_block_bootstrap(t: pd.DataFrame, arrays: dict) -> dict:
    """Day-block bootstrap draws (1000 resamples, seed 42) of column means.

    One resampling index set per draw, shared by all arrays, so deltas
    between arrays are computed on identical resamples.
    """
    tb = t.sort_values("date", kind="stable")
    day_codes = pd.factorize(tb["date"], sort=True)[0]
    order = np.argsort(day_codes, kind="stable")
    n_days = int(day_codes.max()) + 1
    boundaries = np.flatnonzero(np.diff(day_codes[order]) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(order)]))
    day_slices = [np.arange(starts[k], ends[k]) for k in range(n_days)]
    # map day slices from the sorted order back to frame-row positions
    day_row_sets = [order[s] for s in day_slices]

    data = {key: np.asarray(v, dtype="float64") for key, v in arrays.items()}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {key: np.empty(BOOTSTRAP_SAMPLES) for key in arrays}
    for b in range(BOOTSTRAP_SAMPLES):
        idx = np.concatenate(
            [day_row_sets[d] for d in rng.integers(0, n_days, size=n_days)]
        )
        for key in arrays:
            draws[key][b] = data[key][idx].mean()
    return draws


def ci95(draws) -> list:
    lo, med, hi = np.percentile(np.asarray(draws), CI_PERCENTILES)
    return [round(float(lo), 4), round(float(med), 4), round(float(hi), 4)]


def naive_empirical_quantiles(
    preds: pd.DataFrame, features_path: Path, alphas
) -> tuple:
    """The naive baseline: cutoff-known empirical quantiles per component.

    For each test row, the (location, component)'s occurrences dated
    <= cutoff(row) — the same unit and cutoff-known history as the B2
    baseline — restricted to the last <= 12 by date; the empirical P_a for
    each alpha. Rows without any such occurrence (no cutoff history) fall
    back to the global cutoff-mean (the B2 fallback semantics; all three
    levels equal that constant), and are counted.

    Returns ``(matrix (n, k), stats)``.
    """
    feats = pd.read_csv(features_path)
    feats["date"] = pd.to_datetime(feats["date"])
    feats["cutoff"] = pd.to_datetime(feats["cutoff"])

    groups = {}
    for (loc, comp), g in feats.groupby(["location", "component"], sort=False):
        g = g.sort_values("date", kind="stable")
        groups[(loc, comp)] = (
            g["date"].to_numpy(),
            g[TARGET].to_numpy(dtype="float64"),
        )

    # global cutoff-mean per distinct cutoff (sorted full history once)
    allf = feats.sort_values("date", kind="stable")
    d_all = allf["date"].to_numpy()
    s_all = allf[TARGET].to_numpy(dtype="float64")
    csum = np.concatenate(([0.0], np.cumsum(s_all)))

    unique_cutoffs = preds["cutoff"].drop_duplicates()
    global_mean = {}
    for cutoff in unique_cutoffs:
        k = bisect.bisect_right(d_all, cutoff.to_datetime64())
        global_mean[cutoff] = float(s_all[:k].mean()) if k else 0.0

    n = len(preds)
    out = np.empty((n, len(alphas)), dtype="float64")
    n_fallback = 0
    n_occ = 0
    for i, (cutoff, loc, comp) in enumerate(
        zip(preds["cutoff"], preds["location"], preds["component"])
    ):
        dates, sold = groups.get((loc, comp), (None, None))
        if dates is not None:
            k = bisect.bisect_right(dates, cutoff.to_datetime64())
        else:
            k = 0
        if k == 0:
            gm = global_mean[cutoff]
            out[i, :] = gm
            n_fallback += 1
        else:
            vals = sold[max(0, k - NAIVE_MAX_OCCURRENCES):k]
            n_occ += k
            for j, alpha in enumerate(alphas):
                out[i, j] = float(np.quantile(vals, alpha))
    stats = {
        "form": f"(location, component) empirical P_a over its last "
                f"<= {NAIVE_MAX_OCCURRENCES} occurrences dated <= cutoff",
        "fallback": "global cutoff-mean (B2 semantics) for rows without "
                    "cutoff history",
        "n_fallback_rows": int(n_fallback),
        "mean_occurrences_available": round(float(n_occ) / max(n - n_fallback, 1), 2),
        "quantile_method": "linear (numpy default)",
    }
    return out, stats


def coverage(t: pd.DataFrame, lo_col: str, hi_col: str) -> float:
    """Empirical coverage of [lo, hi] (inclusive)."""
    y = t[TARGET].to_numpy(dtype="float64")
    return float(((t[lo_col] <= y) & (y <= t[hi_col])).mean())


def coverage_block(t: pd.DataFrame, lo_col: str, hi_col: str) -> dict:
    return {
        "rows": int(len(t)),
        "coverage": round(coverage(t, lo_col, hi_col), 4),
    }


def width_block(t: pd.DataFrame, lo_col: str, hi_col: str) -> dict:
    w = (t[hi_col] - t[lo_col]).to_numpy(dtype="float64")
    rel = w / t["norm"].to_numpy(dtype="float64")
    return {
        "mean": round(float(w.mean()), 4),
        "median": round(float(np.median(w)), 4),
        "mean_relative_to_norm": round(float(rel.mean()), 4),
        "median_relative_to_norm": round(float(np.median(rel)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--model-dir",
        required=True,
        help="quantile-forecast study model dir holding predictions.csv, quantiles.csv and "
             "run.json (e.g. data/models/gradient-boosting/iter3-quantiles)",
    )
    ap.add_argument(
        "--features",
        default=None,
        help="feature table CSV (default: the run.json features_path — only "
             "the naive empirical-quantile baseline needs it)",
    )
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir
    pred_path = model_dir / "predictions.csv"
    quant_path = model_dir / "quantiles.csv"
    run_path = model_dir / "run.json"
    for p, name in ((pred_path, "predictions.csv"),
                    (quant_path, "quantiles.csv"), (run_path, "run.json")):
        if not p.is_file():
            raise SystemExit(f"missing {name} in {model_dir}")

    with open(run_path, encoding="utf-8") as f:
        run = json.load(f)
    loss_function = run.get("hyperparameters", {}).get("loss_function", "RMSE")
    alphas = parse_alphas(loss_function)
    q_names = [quantile_column_name(a) for a in alphas]
    lo, hi = q_names[0], q_names[-1]
    mid = quantile_column_name(0.5)

    features_path = (
        Path(args.features)
        if args.features is not None
        else Path(run.get("features_path", ""))
    )
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path
    if not features_path.is_file():
        raise SystemExit(f"feature table not found: {features_path}")

    t = report.load_predictions(pred_path)
    q = load_quantiles(quant_path, alphas)
    t = t.merge(q, on=JOIN_KEYS, how="inner", validate="one_to_one")
    if len(t) != len(q):
        raise SystemExit(
            f"quantiles.csv ({len(q)} rows) does not align with "
            f"predictions.csv ({len(t)} rows after the join)"
        )

    # --- naive baseline + pinball ---------------------------------------------
    naive, naive_stats = naive_empirical_quantiles(t, features_path, alphas)
    arrays = {}
    for j, alpha in enumerate(alphas):
        name = q_names[j]
        arrays[f"pin_model_{name}"] = pinball(
            alpha, t[TARGET], t[name]
        )
        arrays[f"pin_naive_{name}"] = pinball(alpha, t[TARGET], naive[:, j])
    # pinball of the CQR-adjusted endpoints (they move away from the optimum
    # by construction — reported for honesty, never the selection metric)
    arrays[f"pin_cqr_{lo}"] = pinball(alphas[0], t[TARGET], t[f"{lo}_cqr"])
    arrays[f"pin_cqr_{hi}"] = pinball(alphas[-1], t[TARGET], t[f"{hi}_cqr"])
    arrays[f"pin_cqr_strat_{lo}"] = pinball(
        alphas[0], t[TARGET], t[f"{lo}_cqr_strat"]
    )
    arrays[f"pin_cqr_strat_{hi}"] = pinball(
        alphas[-1], t[TARGET], t[f"{hi}_cqr_strat"]
    )
    draws = day_block_bootstrap(t, arrays)

    pinball_block = {"alphas": [float(a) for a in alphas], "levels": {}}
    for j, alpha in enumerate(alphas):
        name = q_names[j]
        d_model = draws[f"pin_model_{name}"]
        d_naive = draws[f"pin_naive_{name}"]
        pinball_block["levels"][f"alpha={alpha:g}"] = {
            "model_mean": round(float(arrays[f"pin_model_{name}"].mean()), 4),
            "model_ci95": ci95(d_model),
            "naive_mean": round(float(arrays[f"pin_naive_{name}"].mean()), 4),
            "naive_ci95": ci95(d_naive),
            "delta_ci95_model_minus_naive": ci95(d_model - d_naive),
        }
    pinball_block["cqr_endpoints"] = {
        f"{lo} (alpha={alphas[0]:g})": {
            "plain": {
                "mean": round(float(arrays[f"pin_cqr_{lo}"].mean()), 4),
                "ci95": ci95(draws[f"pin_cqr_{lo}"]),
            },
            "stratified": {
                "mean": round(float(arrays[f"pin_cqr_strat_{lo}"].mean()), 4),
                "ci95": ci95(draws[f"pin_cqr_strat_{lo}"]),
            },
        },
        f"{hi} (alpha={alphas[-1]:g})": {
            "plain": {
                "mean": round(float(arrays[f"pin_cqr_{hi}"].mean()), 4),
                "ci95": ci95(draws[f"pin_cqr_{hi}"]),
            },
            "stratified": {
                "mean": round(float(arrays[f"pin_cqr_strat_{hi}"].mean()), 4),
                "ci95": ci95(draws[f"pin_cqr_strat_{hi}"]),
            },
        },
    }

    # --- coverage: overall, by month, by slice; raw vs plain vs stratified ----
    variants = {
        "raw": (lo, hi),
        "cqr": (f"{lo}_cqr", f"{hi}_cqr"),
        "cqr_strat": (f"{lo}_cqr_strat", f"{hi}_cqr_strat"),
    }
    coverage_block_out = {"target": COVERAGE_TARGET, "variants": {}}
    masks = slices.slice_masks(t)
    by_month = {
        key: g for key, g in t.groupby(t["date"].dt.strftime("%Y-%m"), sort=True)
    }
    for vname, (lc, hc) in variants.items():
        v = {
            "overall": coverage_block(t, lc, hc),
            "by_slice": {
                sname: coverage_block(t[mask], lc, hc)
                for sname, mask in masks.items()
            },
            "by_month": {
                month: coverage_block(g, lc, hc) for month, g in by_month.items()
            },
        }
        slice_covs = [
            entry["coverage"]
            for entry in v["by_slice"].values()
        ] + [
            entry["coverage"]
            for entry in v["by_month"].values()
        ]
        v["min_reported_slice_coverage"] = round(min(slice_covs), 4)
        coverage_block_out["variants"][vname] = v

    # --- widths, crossing, P50 consistency ------------------------------------
    widths = {
        vname: width_block(t, lc, hc) for vname, (lc, hc) in variants.items()
    }
    crossing = {
        "rate": round(float(t["crossed"].mean()), 4),
        "n_crossed_rows": int(t["crossed"].sum()),
        "rows": int(len(t)),
    }
    p50_vs_pred = {
        "max_abs_diff": round(float(np.abs(t[mid] - t["pred"]).max()), 6),
        "p50_mae": round(float((t[mid] - t[TARGET]).abs().mean()), 4),
        "pred_mae": round(float(t["abs_err"].mean()), 4),
        "note": "pred is contractually the P50 column (both rounded to 6 "
                "decimals on dump); pred_mae is predictions.csv's own "
                "abs_err mean — compare against the loss ablation's q50 with "
                "ablation_compare.py",
    }

    # --- acceptance flags -------------------------------------------------------
    acceptance = {"coverage": {}, "pinball_beats_naive": {}}
    for vname in variants:
        overall = coverage_block_out["variants"][vname]["overall"]["coverage"]
        acceptance["coverage"][vname] = {
            "overall": overall,
            "overall_within_77_83": bool(
                ACCEPTANCE_COVERAGE_BAND[0] <= overall
                <= ACCEPTANCE_COVERAGE_BAND[1]
            ),
            "min_slice": coverage_block_out["variants"][vname][
                "min_reported_slice_coverage"
            ],
            "every_reported_slice_ge_70": bool(
                coverage_block_out["variants"][vname][
                    "min_reported_slice_coverage"
                ] >= ACCEPTANCE_SLICE_MIN_COVERAGE
            ),
        }
    for j, alpha in enumerate(alphas):
        name = q_names[j]
        delta = pinball_block["levels"][f"alpha={alpha:g}"][
            "delta_ci95_model_minus_naive"
        ]
        acceptance["pinball_beats_naive"][f"alpha={alpha:g}"] = {
            "delta_ci95": delta,
            "beats": bool(delta[2] < 0),
        }

    metrics = {
        "kind": "quantile / interval forecast metrics (quantile-forecast study, derived layer)",
        "model_dir": repo_rel(model_dir),
        "alphas": [float(a) for a in alphas],
        "loss_function": loss_function,
        "pinball": pinball_block,
        "naive_empirical_quantile_baseline": naive_stats,
        "coverage": coverage_block_out,
        "interval_width": widths,
        "crossing": crossing,
        "p50_vs_pred": p50_vs_pred,
        "newsvendor": {
            "skipped": "no cost ratio c_under/c_over from the mensa "
                       "(quantile-forecast study open question 1) — intervals reported only",
        },
        "acceptance": acceptance,
        "provenance": {
            "git_commit": None,
            "inputs": {
                "predictions.csv": sha256_of(pred_path),
                "quantiles.csv": sha256_of(quant_path),
                "features": sha256_of(features_path),
            },
            "bootstrap": {
                "resamples": BOOTSTRAP_SAMPLES,
                "unit": "test days",
                "seed": BOOTSTRAP_SEED,
            },
            "python_version": platform.python_version(),
            "catboost_version": getattr(catboost, "__version__", None),
            "pandas_version": pd.__version__,
            "written_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    commit, dirty = git_info()
    metrics["provenance"]["git_commit"] = commit
    metrics["provenance"]["git_dirty"] = dirty

    out_path = model_dir / "quantile_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # --- summary print ------------------------------------------------------------
    print(f"\nmodel dir:  {model_dir}")
    print(f"metrics:    {out_path}")
    print(f"alphas:     {', '.join(f'{a:g}' for a in alphas)}; "
          f"rows {len(t):,}")
    print(f"crossing rate (pre-rearrangement): {crossing['rate']:.2%}")
    for vname in variants:
        c = coverage_block_out["variants"][vname]
        w = widths[vname]
        a = acceptance["coverage"][vname]
        print(
            f"coverage[{vname:9s}]: overall {c['overall']['coverage']:.1%} "
            f"(min slice {c['min_reported_slice_coverage']:.1%}), "
            f"mean width {w['mean']:.2f} "
            f"({w['mean_relative_to_norm']:.2f} x norm) — "
            f"acceptance overall {a['overall_within_77_83']}, "
            f"slices {a['every_reported_slice_ge_70']}"
        )
    for key, entry in pinball_block["levels"].items():
        d = entry["delta_ci95_model_minus_naive"]
        print(
            f"pinball[{key}]: model {entry['model_mean']:.4f} vs naive "
            f"{entry['naive_mean']:.4f}, delta CI95 {d} "
            f"({'beats naive' if acceptance['pinball_beats_naive'][key]['beats'] else 'NOT better'})"
        )
    print(f"P50 MAE:     {p50_vs_pred['p50_mae']:.4f} "
          f"(pred MAE {p50_vs_pred['pred_mae']:.4f})")


if __name__ == "__main__":
    main()
