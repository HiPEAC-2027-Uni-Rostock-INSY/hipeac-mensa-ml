#!/usr/bin/env python3
"""Paired comparison of ablation candidate dirs against a base model dir.

Derived layer (same contract as compare.py, which it reuses): a pure
function of the stored ``predictions.csv`` files — no model object, no
feature table, no retraining. compare.py's ladder machinery keys on numeric
``iterN`` dirs, but ablation model dirs (``iter3-loss-mae/``,
``iter3-treecap3000/``, …) are not ladder rows; this script applies the same
paired day-block bootstrap to *any* model dir against *any* base dir on the
protocol's identical test rows.

Usage (from the repo root):

    python3 src/gradient-boosting/ablation_compare.py \
        --base data/models/gradient-boosting/iter3 \
        --candidates data/models/gradient-boosting/iter3-loss-mae \
                      data/models/gradient-boosting/iter3-loss-q50 [...]

For each candidate it writes ``ablation_vs_<base-name>.json`` and
``ablation_component_deltas.csv`` into the candidate's model dir and prints
a summary table:

- overall MAE / RMSE / vw-MAE for both dirs and their deltas;
- paired ΔMAE with a day-block bootstrap CI95 (1000 resamples, test days,
  seed 42 — compare.py's scheme), overall and per standard slice
  (seen / unseen first occurrences / unseen later occurrences);
- mean/median rel-MAE, fraction overpredicted and median rel bias over
  components with >= 10 test rows (report.py's convention);
- per-component ΔMAE summary (n improved/worsened, median) and the
  top-20-volume component ΔMAE (the log1p high-volume risk check of
  loss ablation).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import report
from compare import JOIN_KEYS, day_bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[2]

# top-volume risk check (loss ablation): mean per-component ΔMAE over the N
# highest-volume components
TOP_VOLUME_N = 20


def resolve_dir(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not (path / "predictions.csv").is_file():
        raise SystemExit(f"missing {path}/predictions.csv")
    return path


def frame_metrics(df: pd.DataFrame, per: pd.DataFrame) -> dict:
    """Overall metrics of one predictions frame (report.py conventions)."""
    sold = df["sold"].to_numpy(dtype="float64")
    abs_err = df["abs_err"].to_numpy(dtype="float64")
    ge10 = per[per["test_rows"] >= 10]
    return {
        "rows": int(len(df)),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(df["sq_err"].mean())),
        "volume_weighted_mae": float((sold * abs_err).sum() / sold.sum()),
        "mean_rel_mae": float(per["rel_mae"].mean()),
        "median_rel_mae": float(per["rel_mae"].median()),
        "n_components_ge10_rows": int(len(ge10)),
        "fraction_overpredicted": float((ge10["rel_bias"] > 0).mean()),
        "median_rel_bias": float(ge10["rel_bias"].median()),
    }


def paired_slices(merged: pd.DataFrame) -> dict:
    """Paired ΔMAE (+ day-block CI) per standard slice on the joined rows."""
    diff = (merged["abs_err"] - merged["abs_err_base"]).to_numpy("float64")
    seen = merged["seen_in_training"].astype(bool)
    unseen = ~seen
    slices = {
        "seen": seen,
        "unseen_first_occurrences": unseen & (merged["has_history"] == 0),
        "unseen_later_occurrences": unseen & (merged["has_history"] != 0),
    }
    out = {"overall": None}
    for name, mask in slices.items():
        sub = merged[mask]
        d = diff[mask]
        entry = {
            "rows": int(len(sub)),
            "candidate_mae": float(sub["abs_err"].mean()),
            "base_mae": float(sub["abs_err_base"].mean()),
            "delta_mae": float(d.mean()),
            "delta_mae_ci95": day_bootstrap_ci(sub, d),
        }
        out[name] = entry
    out["overall"] = {
        "rows": int(len(merged)),
        "delta_mae": float(diff.mean()),
        "delta_mae_ci95": day_bootstrap_ci(merged, diff),
    }
    return out


def compare_one(base_dir: Path, cand_dir: Path) -> dict:
    """Full paired comparison of one candidate against the base dir."""
    base = report.load_predictions(base_dir / "predictions.csv")
    cand = report.load_predictions(cand_dir / "predictions.csv")

    cols = JOIN_KEYS + ["abs_err", "seen_in_training", "has_history"]
    merged = cand[cols].merge(
        base[JOIN_KEYS + ["abs_err"]],
        on=JOIN_KEYS,
        how="inner",
        suffixes=("", "_base"),
    )
    if len(merged) != len(cand) or len(merged) != len(base):
        raise SystemExit(
            f"protocol violation: paired comparison requires identical "
            f"test-row sets, but {base_dir.name} has {len(base)} rows and "
            f"{cand_dir.name} has {len(cand)} rows (inner join on {JOIN_KEYS} "
            f"matched {len(merged)}); refusing to misalign rows"
        )

    base_per = report.per_component_table(base)
    cand_per = report.per_component_table(cand)
    base_metrics = frame_metrics(base, base_per)
    cand_metrics = frame_metrics(cand, cand_per)

    # per-component paired ΔMAE (same math as compare.paired_analysis)
    per = merged.groupby("component").agg(
        rows=("abs_err", "size"),
        mae_base=("abs_err_base", "mean"),
        mae=("abs_err", "mean"),
    ).reset_index()
    per.insert(0, "candidate", cand_dir.name)
    per.insert(1, "base", base_dir.name)
    per["delta_mae"] = per["mae"] - per["mae_base"]
    per = per.sort_values("rows", ascending=False)
    per_path = cand_dir / "ablation_component_deltas.csv"
    per.to_csv(per_path, index=False)

    # top-volume risk check (loss ablation): the N highest-volume components must
    # not regress under median-type losses (volume = mean sold, identical
    # rows on both sides — ranked on the base table)
    top = base_per.sort_values("mean_sold", ascending=False).head(TOP_VOLUME_N)
    top_delta = per.set_index("component").loc[top.index, "delta_mae"]
    top20 = {
        "n_components": int(len(top)),
        "mean_delta_mae": float(top_delta.mean()),
        "median_delta_mae": float(top_delta.median()),
        "n_improved": int((top_delta < 0).sum()),
    }

    result = {
        "base": base_dir.name,
        "candidate": cand_dir.name,
        "base_metrics": base_metrics,
        "candidate_metrics": cand_metrics,
        "delta": {
            "mae": cand_metrics["mae"] - base_metrics["mae"],
            "rmse": cand_metrics["rmse"] - base_metrics["rmse"],
            "volume_weighted_mae": (
                cand_metrics["volume_weighted_mae"]
                - base_metrics["volume_weighted_mae"]
            ),
            "mean_rel_mae": (
                cand_metrics["mean_rel_mae"] - base_metrics["mean_rel_mae"]
            ),
        },
        "paired": paired_slices(merged),
        "per_component": {
            "n_components": int(len(per)),
            "n_improved": int((per["delta_mae"] < 0).sum()),
            "n_worsened": int((per["delta_mae"] > 0).sum()),
            "median_delta_mae": float(per["delta_mae"].median()),
            "top20_volume": top20,
        },
        "bootstrap": {
            "resamples": report.BOOTSTRAP_SAMPLES,
            "unit": "test days",
            "seed": report.BOOTSTRAP_SEED,
        },
        "component_deltas_path": str(per_path.relative_to(REPO_ROOT)),
    }
    out_path = cand_dir / f"ablation_vs_{base_dir.name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    result["_out_path"] = out_path
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base", required=True,
        help="base model dir (holds predictions.csv), e.g. "
             "data/models/gradient-boosting/iter3",
    )
    ap.add_argument(
        "--candidates", nargs="+", required=True,
        help="candidate model dirs to compare against the base",
    )
    args = ap.parse_args()

    base_dir = resolve_dir(args.base)
    results = []
    for raw in args.candidates:
        cand_dir = resolve_dir(raw)
        results.append(compare_one(base_dir, cand_dir))

    base_metrics = results[0]["base_metrics"]
    print(f"base: {base_dir.name} — MAE {base_metrics['mae']:.4f}, "
          f"RMSE {base_metrics['rmse']:.4f}, "
          f"vw-MAE {base_metrics['volume_weighted_mae']:.4f}")
    header = (
        f"{'candidate':24s} {'MAE':>8s} {'ΔMAE':>18s} {'ΔRMSE':>8s} "
        f"{'ΔvwMAE':>8s} {'overpr':>7s} {'medBias':>8s}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        m = r["candidate_metrics"]
        d = r["delta"]
        p = r["paired"]["overall"]
        ci = p["delta_mae_ci95"]
        print(
            f"{r['candidate']:24s} {m['mae']:8.4f} "
            f"{p['delta_mae']:+8.4f} [{ci[0]:+7.4f},{ci[2]:+7.4f}] "
            f"{d['rmse']:+8.4f} {d['volume_weighted_mae']:+8.4f} "
            f"{m['fraction_overpredicted']:7.1%} {m['median_rel_bias']:+8.1f}%"
        )
        print(f"  -> {r['_out_path']}")
    print(
        "\nslices (paired ΔMAE [CI95], day-block bootstrap):"
    )
    for r in results:
        parts = [f"{r['candidate']}:"]
        for name in ("seen", "unseen_first_occurrences",
                     "unseen_later_occurrences"):
            s = r["paired"][name]
            ci = s["delta_mae_ci95"]
            parts.append(
                f"{name} {s['delta_mae']:+.4f} [{ci[0]:+.4f},{ci[2]:+.4f}]"
            )
        print("  " + "; ".join(parts))


if __name__ == "__main__":
    main()
