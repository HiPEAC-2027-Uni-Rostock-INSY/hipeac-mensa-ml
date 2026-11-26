#!/usr/bin/env python3
"""POST-HOC ABLATION (iter5-calibcap): the pre-registered capped calibration
form applied to iteration 5's test window.

**This is not a ladder row.** The iteration-5 ladder row is frozen (decided
after execution): its stored artifacts
stand exactly as scored. This ablation quantifies — as a paper footnote, in
the tree-cap-3000 precedent's style — what the capped form
(factor cap [0.5, 2.0], K=10, 6-month window; selected on validation windows
no test score has ever touched: the calibration-form research note)
*would have* done on the same test rows. The ablation is justified by that
validation evidence, not the other way around: it is never used to select or
tune the form, and it can never replace the iter5 ladder row.

Method: exactly the iteration-5 scoring path (frozen iter3 feature table +
model, gbcal factors per test cutoff), with the form's cap switched to the
pre-registered [0.5, 2.0]; the shrinkage K=10 and 6-month window are
iter5's own values, unchanged.

Outputs (default ``data/models/gradient-boosting/iter5-calibcap/``):
    predictions.csv          same column contract as iter5 (calibrated, capped)
    calibration_factors.csv  per cutoff x component (capped c_shrunk)
    ablation.json            provenance + headline metrics (kind: post-hoc
                             ablation, not a ladder row)
    stdout                   headline metrics + paired deltas vs iter3 (raw)
                             and vs iter5 (uncapped calibrated), plus the
                             iter5 tail rows under the capped form

Usage (from the repo root, on the training host):

    python3 src/gradient-boosting/gbcal_ablation.py
"""

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from compare import JOIN_KEYS, day_bootstrap_ci
from features import get_feature_set
from gbcal import BASE_ITERATION, CALIBRATION_ITERATION
from gbdata import REPO_ROOT
from score import (
    dump_predictions,
    load_feature_table,
)

# the pre-registered calibration form (calibration-form research note):
# iter5's K and window, plus the cap the validation sweep selected
ABLATION_FORM = {"window_months": 6, "k": 10, "cap": (0.5, 2.0)}


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date", "cutoff"])
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default=None,
                    help="feature table CSV (default: iter3.csv)")
    ap.add_argument("--model-dir", default=None,
                    help="model dir holding model.cbm (default: iter3)")
    ap.add_argument("--out-dir", default=None,
                    help="ablation output dir (default: iter5-calibcap)")
    args = ap.parse_args()

    from score import build_calibrated_test_frame

    features_path = (
        Path(args.features) if args.features is not None
        else REPO_ROOT / f"data/features/gradient-boosting/iter{BASE_ITERATION}.csv"
    )
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path
    model_dir = (
        Path(args.model_dir) if args.model_dir is not None
        else REPO_ROOT / f"data/models/gradient-boosting/iter{BASE_ITERATION}"
    )
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir
    models_root = model_dir.parent
    out_dir = (
        Path(args.out_dir) if args.out_dir is not None
        else models_root / f"iter{CALIBRATION_ITERATION}-calibcap"
    )
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    feature_set = get_feature_set(BASE_ITERATION)
    model = CatBoostRegressor()
    model.load_model(str(model_dir / "model.cbm"))
    df = load_feature_table(features_path, feature_set["categorical"])

    # --- the iter5 scoring path with the pre-registered (capped) form ------
    t, factors, globals_, stats = build_calibrated_test_frame(
        df, model, feature_set["columns"], feature_set["categorical"],
        dict(ABLATION_FORM),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    dump_predictions(t, out_dir / "predictions.csv")
    out_factors = factors.copy()
    out_factors["cutoff"] = out_factors["cutoff"].dt.strftime("%Y-%m-%d")
    for col in ("c_raw", "c_shrunk"):
        out_factors[col] = out_factors[col].round(6)
    out_factors.to_csv(out_dir / "calibration_factors.csv", index=False)

    # --- headline metrics on the test window ---------------------------------
    abs_err = t["abs_err"].to_numpy(dtype="float64")
    sq_err = t["sq_err"].to_numpy(dtype="float64")
    sold = t["sold"].to_numpy(dtype="float64")
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(sq_err.mean()))
    vw = float((sold * abs_err).sum() / sold.sum())

    raw = load_predictions(models_root / f"iter{BASE_ITERATION}/predictions.csv")
    iter5 = load_predictions(models_root / f"iter{CALIBRATION_ITERATION}/predictions.csv")

    cols = JOIN_KEYS + ["abs_err"]
    m_raw = t[cols].merge(raw[cols], on=JOIN_KEYS, how="inner",
                          suffixes=("", "_raw"))
    m_iter5 = t[cols].merge(iter5[cols], on=JOIN_KEYS, how="inner",
                            suffixes=("", "_iter5"))
    if len(m_raw) != len(t) or len(m_iter5) != len(t):
        raise SystemExit("protocol violation: ablation test rows do not match "
                          "the stored iter3/iter5 predictions")

    d_vs_raw = (m_raw["abs_err"] - m_raw["abs_err_raw"]).to_numpy("float64")
    d_vs_iter5 = (m_iter5["abs_err"] - m_iter5["abs_err_iter5"]
                  ).to_numpy("float64")
    ci_vs_raw = day_bootstrap_ci(m_raw, d_vs_raw)
    ci_vs_iter5 = day_bootstrap_ci(m_iter5, d_vs_iter5)

    raw_row = raw.set_index(JOIN_KEYS)["abs_err"]
    it5_row = iter5.set_index(JOIN_KEYS)["abs_err"]
    t_idx = t.set_index(JOIN_KEYS)
    # the iter5 tail: worst rows by iter5-vs-raw damage, repaired how much?
    tail = iter5.assign(damage_iter5=iter5["abs_err"]
                        - raw_row.reindex(pd.MultiIndex.from_frame(
                            iter5[JOIN_KEYS])).to_numpy())
    tail = tail.nlargest(10, "damage_iter5")
    tail_lines = []
    for _, r in tail.iterrows():
        key = tuple(r[k] for k in JOIN_KEYS)
        capped_abs = float(t_idx.loc[key, "abs_err"])
        tail_lines.append(
            f"  {r['date'].date()} {r['location']:<12} {r['component'][:36]:<36} "
            f"raw {float(raw_row.loc[key]):7.1f} -> iter5 {float(it5_row.loc[key]):7.1f} "
            f"-> capped {capped_abs:7.1f}"
        )

    summary = {
        "kind": "post-hoc ablation (iter5-calibcap) — NOT a ladder row",
        "form": {**ABLATION_FORM, "cap": list(ABLATION_FORM["cap"])},
        "justification": "form pre-registered on validation windows "
                         "(calibration-form research note); this "
                         "ablation is a paper footnote, never a selection or "
                         "a ladder replacement",
        "base_iteration": BASE_ITERATION,
        "features_path": str(features_path),
        "model_path": str(model_dir / "model.cbm"),
        "test_rows": int(len(t)),
        "capped": {"mae": round(mae, 4), "rmse": round(rmse, 4),
                   "vw_mae": round(vw, 4)},
        "iter3_raw": {"mae": round(float(raw["abs_err"].mean()), 4),
                      "rmse": round(float((raw["sq_err"].mean()) ** 0.5), 4),
                      "vw_mae": round(float((raw["sold"] * raw["abs_err"]).sum()
                                            / raw["sold"].sum()), 4)},
        "iter5_uncapped": {
            "mae": round(float(iter5["abs_err"].mean()), 4),
            "rmse": round(float((iter5["sq_err"].mean()) ** 0.5), 4),
            "vw_mae": round(float((iter5["sold"] * iter5["abs_err"]).sum()
                                  / iter5["sold"].sum()), 4)},
        "delta_mae_capped_vs_raw": round(float(d_vs_raw.mean()), 4),
        "ci95_capped_vs_raw": ci_vs_raw,
        "delta_mae_capped_vs_iter5": round(float(d_vs_iter5.mean()), 4),
        "ci95_capped_vs_iter5": ci_vs_iter5,
        "delta_vw_mae_capped_vs_raw": round(
            vw - float((raw["sold"] * raw["abs_err"]).sum()
                       / raw["sold"].sum()), 4),
        "delta_vw_mae_capped_vs_iter5": round(
            vw - float((iter5["sold"] * iter5["abs_err"]).sum()
                       / iter5["sold"].sum()), 4),
        "calibration_stats": stats,
        "provenance": {
            "python_version": platform.python_version(),
            "written_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    with open(out_dir / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"POST-HOC ABLATION (not a ladder row): {out_dir}")
    print(f"form:          cap {ABLATION_FORM['cap']}, K={ABLATION_FORM['k']}, "
          f"window {ABLATION_FORM['window_months']} months (pre-registered)")
    print(f"test rows:     {len(t)}")
    print(f"capped:        MAE {mae:.2f}  RMSE {rmse:.2f}  vw-MAE {vw:.2f}")
    print(f"iter3 (raw):   MAE {raw['abs_err'].mean():.2f}  "
          f"vw-MAE {(raw['sold'] * raw['abs_err']).sum() / raw['sold'].sum():.2f}")
    print(f"iter5 (frozen):MAE {iter5['abs_err'].mean():.2f}  "
          f"vw-MAE {(iter5['sold'] * iter5['abs_err']).sum() / iter5['sold'].sum():.2f}")
    print(f"ΔMAE capped vs raw:   {d_vs_raw.mean():+.4f} {ci_vs_raw}")
    print(f"ΔMAE capped vs iter5: {d_vs_iter5.mean():+.4f} {ci_vs_iter5}")
    print("worst-10 iter5 damage rows (raw -> iter5 -> capped abs err):")
    print("\n".join(tail_lines))


if __name__ == "__main__":
    main()
