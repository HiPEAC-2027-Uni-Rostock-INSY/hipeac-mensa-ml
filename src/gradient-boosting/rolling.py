#!/usr/bin/env python3
"""Rolling-origin retraining: the serving-regime evaluation mode .

Usage (from the repo root, on the primary training host — this trains one model per fold):

    python3 src/gradient-boosting/rolling.py --iteration 3
    python3 src/gradient-boosting/rolling.py --iteration 3 --cadence weekly
    python3 src/gradient-boosting/rolling.py --iteration 3 --window-months 24

Model-improvements track, refit and rolling-retraining study stage 2 (refit and rolling retraining).
This is the *serving regime* evaluated end to end: the model is retrained at
the start of every test month (``--cadence monthly``, the default) or every
test week (``--cadence weekly``), each fold's test rows are scored by that
fold's model, and the fold predictions are stitched into one
``predictions.csv`` — same column contract as train.py's — so report.py /
compare.py consume it unchanged.

Fold semantics (frozen):

- fold key: the calendar month of the scored rows' ISO week start (Monday)
  for ``monthly``; the week start itself for ``weekly``;
- ``cutoff_m``: the Sunday before the first ISO week whose Monday falls in
  the fold — the last day whose sales are fully known when the fold model is
  trained;
- fit rows: all feature-table rows dated 2023-07-01 .. cutoff_m (no
  validation hold-out — everything ≤ cutoff_m is known at fold time,
  including earlier test-window rows for later folds). ``--window-months K``
  replaces the 2023-07-01 lower bound with a sliding K-month window (rows
  dated after cutoff_m − K months) to test whether old data hurts;
- trees: fixed, = ``best_iteration + 1`` of the frozen selection fit (read
  from the base iteration's train.py ``run.json``). Per-fold early stopping
  would need a fresh hold-out each month; the tree count is fixed instead —
  stage 1's ``trainval-scaled`` result tells how sensitive this is;
- scores: exactly the test rows whose ISO week starts in the fold.

Legality is asserted per fold: the fit window's max date must be ≤ the
minimum cutoff of the scored rows (the feature table is already
cutoff-relative, so scored-row features never depend on fold training rows;
this guards the *fit* side). Baselines B1/B2 are computed by
``score.build_test_frame`` per fold and are cutoff-relative by construction —
identical per fold, so the stitched baselines match the frozen ladder path.

Outputs under ``data/models/gradient-boosting/iterN-rolling-<cadence>/
`` (``-window-<K>m`` suffix with ``--window-months``):

- ``predictions.csv`` — stitched fold predictions (fixed column contract);
- ``folds.json`` — per-fold fit window, rows, trees, timing, scored rows;
- ``run.json`` — provenance (cadence, window, tree count and its source,
  features, timing, git/versions).

This is an evaluation mode, not a ladder row: the frozen single-fit ladder
stays the attribution protocol for feature-group deltas; rolling numbers are
the honest *serving* MAE, reported separately.
"""

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import catboost
import pandas as pd
from catboost import Pool

from features import get_feature_set
from gbcal import BASE_ITERATION, CALIBRATION_ITERATION
from gbdata import REPO_ROOT, TARGET
from score import (
    SPLITS,
    assign_split,
    build_test_frame,
    dump_predictions,
    load_feature_table,
)
from train import build_model, git_info, repo_rel

# expanding-window lower bound: the protocol's train split starts here (the
# seed half-year before it only seeds cutoff-relative features)
FIT_START = pd.Timestamp("2023-07-01")


def fold_plan(test: pd.DataFrame, cadence: str) -> list:
    """Folds over the test rows: (fold_id, week_starts, cutoff) per fold.

    A test row belongs to the fold of its ISO week start (Monday). The
    fold cutoff is the Sunday before the fold's first week start — for the
    monthly cadence, the Sunday before the first ISO week whose Monday
    falls in that month.
    """
    week_start = test["date"] - pd.to_timedelta(test["date"].dt.dayofweek, unit="D")
    folds = []
    if cadence == "monthly":
        keys = sorted(set(zip(week_start.dt.year, week_start.dt.month)))
        for year, month in keys:
            mask = (week_start.dt.year == year) & (week_start.dt.month == month)
            starts = sorted(pd.Timestamp(ws) for ws in week_start[mask].unique())
            folds.append(
                {
                    "fold": f"{year:04d}-{month:02d}",
                    "week_starts": starts,
                    "cutoff": starts[0] - pd.Timedelta(days=1),
                }
            )
    else:  # weekly
        for start in sorted(pd.Timestamp(ws) for ws in week_start.unique()):
            folds.append(
                {
                    "fold": start.strftime("%Y-%m-%d"),
                    "week_starts": [start],
                    "cutoff": start - pd.Timedelta(days=1),
                }
            )
    return folds


def fit_rows_for(df: pd.DataFrame, cutoff: pd.Timestamp, window_months: int | None) -> pd.DataFrame:
    """Rows the fold model may fit on: dated within the fold's fit window.

    Expanding default: 2023-07-01 .. cutoff (the protocol's train-split
    start as the lower bound). With ``window_months``: a sliding window of
    rows dated after cutoff − K months .. cutoff (the window replaces the
    expanding lower bound).
    """
    if window_months is None:
        mask = (df["date"] >= FIT_START) & (df["date"] <= cutoff)
    else:
        window_lo = cutoff - pd.DateOffset(months=window_months)
        mask = (df["date"] > window_lo) & (df["date"] <= cutoff)
    return df[mask]


def load_selection_trees(model_dir: Path) -> tuple:
    """``best_iteration + 1`` of the frozen selection fit (train.py run.json).

    The tree count is fixed across all folds (per-fold early stopping would
    need a fresh hold-out each month). Returns (trees, run_json_path).
    """
    model_dir = Path(model_dir)
    run_path = model_dir / "run.json"
    if not run_path.is_file():
        raise SystemExit(
            f"missing {run_path} — rolling folds need the frozen selection "
            "fit's best_iteration (train.py's run.json of the base iteration)"
        )
    with open(run_path, encoding="utf-8") as f:
        run = json.load(f)
    best = (run.get("training") or {}).get("best_iteration")
    if best is None:
        raise SystemExit(
            f"{run_path} has no training.best_iteration — the base iteration "
            "must be a trained ladder iteration (not e.g. the scoring-layer "
            "calibration iteration)"
        )
    return int(best) + 1, run_path


def main() -> None:
    started_utc = datetime.now(timezone.utc)  # run-block provenance
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--iteration",
        type=int,
        default=1,
        help="ladder iteration (feature-set registry key); default: 1",
    )
    ap.add_argument(
        "--cadence",
        choices=("monthly", "weekly"),
        default="monthly",
        help="retraining cadence over the test window; default: monthly "
             "(9 folds; weekly = 39 folds, the freshness upper bound)",
    )
    ap.add_argument(
        "--window-months",
        type=int,
        default=None,
        help="sliding fit window of K months instead of the expanding "
             "2023-07-01 window (ablation; default: expanding)",
    )
    ap.add_argument(
        "--features",
        default=None,
        help="feature table CSV "
             "(default: data/features/gradient-boosting/iter<iteration>.csv)",
    )
    ap.add_argument(
        "--model-dir",
        default=None,
        help="frozen base-iteration model dir whose run.json pins the fold "
             "tree count (default: data/models/gradient-boosting/iter<iteration>)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="output dir (default: "
             "data/models/gradient-boosting/iter<iteration>-rolling-<cadence>"
             "[-window-<K>m])",
    )
    args = ap.parse_args()

    iteration = args.iteration
    if iteration == CALIBRATION_ITERATION:
        raise SystemExit(
            f"iteration {CALIBRATION_ITERATION} is the scoring-layer "
            "calibration iteration — it has no selection fit to pin a tree "
            "count from; run rolling on its base iteration "
            f"({BASE_ITERATION}) instead"
        )
    if args.window_months is not None and args.window_months < 1:
        raise SystemExit("--window-months must be >= 1")

    feature_set = get_feature_set(iteration)
    feature_columns = feature_set["columns"]
    categorical_features = feature_set["categorical"]

    features_path = (
        Path(args.features)
        if args.features is not None
        else REPO_ROOT / f"data/features/gradient-boosting/iter{iteration}.csv"
    )
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path
    model_dir = (
        Path(args.model_dir)
        if args.model_dir is not None
        else REPO_ROOT / f"data/models/gradient-boosting/iter{iteration}"
    )
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir

    out_name = f"iter{iteration}-rolling-{args.cadence}"
    if args.window_months is not None:
        out_name += f"-window-{args.window_months}m"
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else REPO_ROOT / f"data/models/gradient-boosting/{out_name}"
    )
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    trees, trees_source = load_selection_trees(model_dir)

    df = load_feature_table(features_path, categorical_features)
    df["split"] = assign_split(df)
    test = df[df["split"] == "test"]
    if test.empty:
        raise SystemExit("empty split: test")

    folds = fold_plan(test, args.cadence)
    fold_frames = []
    fold_records = []
    total_fit_seconds = 0.0

    for fold in folds:
        cutoff = fold["cutoff"]
        in_fold = test["date"] - pd.to_timedelta(test["date"].dt.dayofweek, unit="D")
        in_fold = in_fold.isin(fold["week_starts"])
        scored_index = test.index[in_fold]

        fit = fit_rows_for(df, cutoff, args.window_months)
        if fit.empty:
            raise SystemExit(f"fold {fold['fold']}: empty fit window")

        # --- per-fold legality assertion --------------------------------------
        # every scored row's cutoff must be >= the fit window's max date:
        # the model has then seen only rows dated <= cutoff_m <= cutoff(X)
        scored_cutoffs = df.loc[scored_index, "cutoff"]
        fit_max = fit["date"].max()
        if fit_max > scored_cutoffs.min():
            raise SystemExit(
                f"fold {fold['fold']}: legality violation — fit rows up to "
                f"{fit_max.date()} but scored rows start at cutoff "
                f"{scored_cutoffs.min().date()}"
            )

        fold_started = time.monotonic()
        model = build_model(trees, early_stopping_rounds=None)
        model.fit(
            Pool(
                fit[feature_columns],
                fit[TARGET],
                cat_features=categorical_features,
            )
        )
        fold_fit_seconds = time.monotonic() - fold_started
        total_fit_seconds += fold_fit_seconds

        # score.py's builder is reused per fold: cutoff-relative B1/B2/norm
        # and the seen/unseen column are identical to the frozen path; only
        # `pred` comes from the fold model. The frame is subset to the fold's
        # rows afterwards (baselines are per-row cutoff-relative, so this is
        # exactly the fold's scored slice).
        t = build_test_frame(df, model, feature_columns, categorical_features)
        fold_frame = t.loc[scored_index]
        if len(fold_frame) != len(scored_index):
            raise SystemExit(
                f"fold {fold['fold']}: scored {len(fold_frame)} of "
                f"{len(scored_index)} rows — test-frame subset mismatch"
            )
        fold_frames.append(fold_frame)

        fold_records.append(
            {
                "fold": fold["fold"],
                "cutoff": str(cutoff.date()),
                "week_starts": [str(ws.date()) for ws in fold["week_starts"]],
                "fit_window": [
                    str(fit["date"].min().date()),
                    str(fit["date"].max().date()),
                ],
                "fit_rows": int(len(fit)),
                "trees": trees,
                "fit_duration_seconds": round(fold_fit_seconds, 2),
                "scored_rows": int(len(fold_frame)),
            }
        )
        print(
            f"fold {fold['fold']}: fit {len(fit)} rows "
            f"[{fold_records[-1]['fit_window'][0]} .. "
            f"{fold_records[-1]['fit_window'][1]}], {trees} trees, "
            f"{fold_fit_seconds:.1f}s -> {len(fold_frame)} scored rows"
        )

    # --- stitch fold predictions into one predictions.csv -------------------------
    stitched = pd.concat(fold_frames)
    if len(stitched) != len(test):
        raise SystemExit(
            f"folds scored {len(stitched)} rows but the test split has "
            f"{len(test)} — folds must partition the test rows exactly"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"
    dump_predictions(stitched, pred_path)

    folds_doc = {
        "cadence": args.cadence,
        "window_months": args.window_months,
        "fit_start": None if args.window_months is not None else str(FIT_START.date()),
        "trees": trees,
        "trees_source": repo_rel(trees_source),
        "folds": fold_records,
    }
    folds_path = out_dir / "folds.json"
    with open(folds_path, "w", encoding="utf-8") as f:
        json.dump(folds_doc, f, indent=2)

    # --- run.json: provenance -----------------------------------------------------
    finished_utc = datetime.now(timezone.utc)
    commit, dirty = git_info()
    run = {
        "iteration": iteration,
        "kind": "rolling-origin retraining (serving evaluation mode; "
                "model-improvements track, refit and rolling-retraining study stage 2)",
        "cadence": args.cadence,
        "window_months": args.window_months,
        "features_path": repo_rel(features_path),
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "trees": trees,
        "trees_rule": "best_iteration + 1 of the frozen selection fit "
                      "(fixed across folds; no per-fold early stopping)",
        "trees_source": repo_rel(trees_source),
        "folds": len(fold_records),
        "protocol": {
            "splits": {
                name: {"window": [lo, hi]}
                for name, lo, hi in SPLITS
            },
            "fold_rule": "cutoff_m = Sunday before the first ISO week whose "
                         "Monday falls in the fold; scores all test rows in "
                         "ISO weeks starting in the fold",
            "legality": "asserted per fold: max(fit date) <= "
                        "min(cutoff of scored rows)",
        },
        "timing": {
            "total_fit_seconds": round(total_fit_seconds, 2),
            "run": {
                "started_utc": started_utc.isoformat(),
                "finished_utc": finished_utc.isoformat(),
                "duration_seconds": (finished_utc - started_utc).total_seconds(),
            },
        },
        "predictions_path": repo_rel(pred_path),
        "folds_path": repo_rel(folds_path),
        "provenance": {
            "git_commit": commit,
            "git_dirty": dirty,
            "python_version": platform.python_version(),
            "catboost_version": getattr(catboost, "__version__", None),
            "platform": platform.platform(),
        },
    }
    run_path = out_dir / "run.json"
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)

    print(f"\nout dir:       {out_dir}")
    print(f"predictions:  {pred_path}")
    print(f"folds:        {folds_path}")
    print(f"run:          {run_path}")
    print(
        f"stitched:     {len(stitched)} rows ({stitched['component'].nunique()} "
        f"components) over {len(fold_records)} folds, {trees} trees each, "
        f"{total_fit_seconds:.1f}s total fit time"
    )


if __name__ == "__main__":
    main()
