#!/usr/bin/env python3
"""Ensemble serving layer — N-member weighted average, validation-only selection.

Usage (from the repo root, on the training machine):

    python3 src/gradient-boosting/ensemble.py --iteration 12 \
        --features data/features/gradient-boosting/iter12.csv \
        --members data/models/gradient-boosting/iter12-promo-seed42 \
                  data/models/gradient-boosting/iter12-promo-seed1 \
                  ... \
        --sizes 1,2,3,5,7 \
        --out data/models/gradient-boosting/iter12-ensemble

Ensemble layer (ADR-0002 scoring-layer row, members untouched): combines N frozen
member models (same iter12 recipe, different seeds) into a weighted average
of their predictions. The member order is best-first (seed 42, then 1, 2,
...); the first N members form the N-member ensemble.

Anti-peeking guardrail: the member count N and the
weights are selected on the VALIDATION window only (the frozen protocol's
validation split, ``score.SPLITS``). The test window is evaluated exactly
once, for the single chosen configuration N* = argmin validation MAE: this
script writes the N* ensemble's raw ``predictions.csv`` plus its Form-v2
calibration (window 6, K 10, cap [0.5, 2.0]) in one run and prints both
test MAEs. No per-N test numbers are ever computed or printed.

The layer is *derived*: member dirs are read-only inputs (model.cbm +
run.json + stored predictions.csv are never written); the ensemble row
lives in ``--out`` with its own ``run.json`` provenance:
members (dir, seed, run.json sha256, git commit), the weight-fit rule,
per-N validation MAE, the chosen N and its weights, and the calibration
block.

Weight fitting is the lab's ``fit_blend`` rule (``lab_post.py``), ported to
:mod:`gbensemble` (pure stdlib, deterministic): non-negative weights
summing to 1 minimising MAE by coordinate search. For N=1 the ensemble is
the exact identity (weight 1.0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from features import get_feature_set, iteration_key
from gbcal import (
    apply_factors,
    compute_calibration,
)
from gbdata import REPO_ROOT, TARGET
from gbensemble import (
    WEIGHT_FIT_EPS,
    WEIGHT_FIT_STEPS,
    combine,
    fit_weights,
    select_best_n,
)
from score import (
    FORM_V2,
    PREDICTION_COLUMNS,
    assign_split,
    cutoff_known_means,
    dump_predictions,
    load_feature_table,
    load_run_hyperparameters,
    predict_sold_scale,
)

MEMBER_DIR_KEY_COLUMNS = ["date", "location", "component"]


def repo_rel(path: Path) -> str:
    """Path relative to the repo root, or the absolute path if outside it."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def git_info() -> tuple:
    """(commit, dirty) of the worktree — provenance only (train.py pattern)."""
    import subprocess

    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ("git", "-C", str(REPO_ROOT)) + args,
                capture_output=True, text=True, check=True,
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


def load_member(model_dir: Path) -> dict:
    """Load one frozen member: model.cbm + run.json (read-only)."""
    run_path = model_dir / "run.json"
    if not run_path.is_file():
        raise SystemExit(f"member missing run.json: {model_dir}")
    with open(run_path, encoding="utf-8") as f:
        run = json.load(f)
    model_path = model_dir / "model.cbm"
    if not model_path.is_file():
        raise SystemExit(f"member missing model.cbm: {model_dir}")
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    hp = run.get("hyperparameters") or {}
    return {
        "dir": model_dir,
        "name": model_dir.name,
        "model": model,
        "run": run,
        "seed": hp.get("random_seed"),
        "loss_function": hp.get("loss_function", "RMSE"),
        "target_transform": hp.get("target_transform", "none"),
        "git_commit": (run.get("provenance") or {}).get("git_commit"),
    }


def member_stored_predictions(member: dict) -> pd.DataFrame:
    """The member's stored RAW test predictions (read-only).

    A self-calibrated member (score.py --calibrate, e.g. the seed-42
    row) keeps its uncalibrated scoring as the ``predictions_raw.csv``
    sidecar — the ensemble combines members on the RAW scale, so the
    sidecar is the correct source when present; plain members only have
    ``predictions.csv`` (raw by the ADR-0002 layering).
    """
    raw_path = member["dir"] / "predictions_raw.csv"
    path = raw_path if raw_path.is_file() else member["dir"] / "predictions.csv"
    if not path.is_file():
        raise SystemExit(f"member missing predictions.csv: {member['dir']}")
    member["predictions_file"] = path.name
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["cutoff"] = pd.to_datetime(df["cutoff"])
    return df


def verify_members_agree(frames: list, names: list) -> None:
    """All members' stored predictions must describe the identical test rows.

    Everything except ``pred`` (and the pred-derived error columns) must
    match bit-identically after the shared 6-decimal rounding: sold, the
    week-ahead-legal baselines b1/b2, norm and the row keys. A mismatch
    means the members were not scored on the same protocol rows — abort.
    """
    shared = [c for c in PREDICTION_COLUMNS
              if c != "pred" and not c.startswith(("err", "abs_err",
                                                   "sq_err", "rel_err"))]
    base = frames[0][shared].sort_values(MEMBER_DIR_KEY_COLUMNS,
                                         kind="stable").reset_index(drop=True)
    for frame, name in zip(frames[1:], names[1:]):
        other = frame[shared].sort_values(MEMBER_DIR_KEY_COLUMNS,
                                          kind="stable").reset_index(drop=True)
        if len(base) != len(other):
            raise SystemExit(
                f"member row-count mismatch: {names[0]} has {len(base)} rows, "
                f"{name} has {len(other)}"
            )
        for col in shared:
            a, b = base[col], other[col]
            if pd.api.types.is_float_dtype(a) and pd.api.types.is_float_dtype(b):
                if not np.allclose(a, b, rtol=0, atol=1e-6):
                    raise SystemExit(
                        f"member disagreement on shared column {col!r} "
                        f"({names[0]} vs {name}) — not the same protocol rows"
                    )
            elif not a.equals(b):
                raise SystemExit(
                    f"member disagreement on shared column {col!r} "
                    f"({names[0]} vs {name}) — not the same protocol rows"
                )


def score_members_full_table(members: list, df: pd.DataFrame,
                             feature_columns: list,
                             categorical_features: list) -> np.ndarray:
    """One sold-scale prediction column per member, aligned to ``df`` index.

    The frozen protocol's feature table is cutoff-relative by construction,
    so scoring a member on any row subset yields the week-ahead-legal
    prediction it would have served at that row's cutoff — the same
    semantics as the stored test predictions (verified against them by the
    caller) and the same basis the trainer's validation early stopping uses.
    """
    pool = Pool(df[feature_columns], cat_features=categorical_features)
    cols = []
    for member in members:
        y = predict_sold_scale(
            member["model"], pool, df[TARGET],
            member["loss_function"], member["target_transform"],
        )
        cols.append(np.asarray(y, dtype="float64"))
    return np.column_stack(cols)


def build_ensemble_test_frame(df: pd.DataFrame, pred_test: np.ndarray,
                              feature_columns: list) -> pd.DataFrame:
    """The canonical test frame with an ensemble ``pred`` column.

    Same frame semantics as ``score.build_test_frame`` (B1/B2/norm from the
    cutoff-known means, all error columns), parameterised by the prediction
    column instead of a single model. ``pred_test`` is aligned to the test
    rows in table order (the caller combines ``full[test_mask]``). The
    caller verifies the result against the members' stored predictions.csv.
    """
    if "split" not in df.columns:
        df = df.copy()
        df["split"] = assign_split(df)
    test = df[df["split"] == "test"]
    if test.empty:
        raise SystemExit("empty split: test")
    means = cutoff_known_means(df)
    normalizer = means["component_mean_asof"].fillna(means["global_mean_asof"])
    b1 = (df["sw_last_sold"]
          .fillna(means["component_mean_asof"])
          .fillna(means["global_mean_asof"]))
    b2 = means["component_mean_asof"].fillna(means["global_mean_asof"])
    t = test.copy()
    t["pred"] = np.asarray(pred_test, dtype="float64")
    t["b1"] = b1.loc[test.index]
    t["b2"] = b2.loc[test.index]
    t["norm"] = normalizer.loc[test.index]
    for name, col in (("pred", "err"), ("b1", "err_b1"), ("b2", "err_b2")):
        t[col] = t[name] - t[TARGET]
        t["abs_" + col] = t[col].abs()
        t["sq_" + col] = t[col] ** 2
    t["rel_err"] = t["abs_err"] / t["norm"]
    # same membership test as the seen/unseen reporting in report.py
    train_components = set(df.loc[df["split"] == "train", "component"].unique())
    t["seen_in_training"] = t["component"].isin(train_components)
    return t


def verify_frame_matches_stored(t: pd.DataFrame, stored: pd.DataFrame,
                                name: str) -> None:
    """The rebuilt test frame must match the reference member's stored frame.

    Guards the ensemble frame builder against drift from
    ``score.build_test_frame``: every STRUCTURAL column of the reference
    member's stored raw predictions (row keys, sold, the week-ahead-legal
    baselines b1/b2, norm, has_history/seen_in_training) must match within
    the 6-decimal rounding tolerance. ``pred`` and the pred-derived error
    columns are the ensemble's own numbers and are excluded — the ensemble
    is a weighted average, never a member's single prediction. Any mismatch
    is an unexpected error — abort before anything is written.
    """
    structural = [c for c in PREDICTION_COLUMNS
                  if c != "pred" and not c.startswith(("err", "abs_err",
                                                       "sq_err", "rel_err"))
                  and c in t.columns]
    shared = structural
    a = t[shared].sort_values(MEMBER_DIR_KEY_COLUMNS, kind="stable")
    b = stored[shared].sort_values(MEMBER_DIR_KEY_COLUMNS, kind="stable")
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if len(a) != len(b):
        raise SystemExit(
            f"frame verification failed: {len(a)} rebuilt vs {len(b)} stored "
            f"rows for {name}"
        )
    for col in shared:
        if pd.api.types.is_float_dtype(a[col]) and pd.api.types.is_float_dtype(b[col]):
            if not np.allclose(a[col], b[col], rtol=0, atol=1e-6):
                raise SystemExit(
                    f"frame verification failed on {col!r} vs stored "
                    f"predictions of {name} (max |delta| "
                    f"{float((a[col] - b[col]).abs().max()):.3g} > 1e-6)"
                )
        elif not (a[col].astype(str) == b[col].astype(str)).all():
            raise SystemExit(f"frame verification failed on {col!r} vs {name}")


def main() -> None:
    started_utc = datetime.now(timezone.utc)
    ap = argparse.ArgumentParser(
        description="Ensemble serving layer: N members, validation-fitted "
                    "weights, validation-only N selection",
    )
    ap.add_argument(
        "--iteration", type=iteration_key, default=12,
        help="feature-set registry key of the members' recipe (default: 12)",
    )
    ap.add_argument(
        "--features", default=None,
        help="feature table CSV (default: "
             "data/features/gradient-boosting/iter<iteration>.csv)",
    )
    ap.add_argument(
        "--members", nargs="+", required=True,
        help="member model dirs, best-first (the first N members form the "
             "N-member ensemble); read-only inputs, never written",
    )
    ap.add_argument(
        "--sizes", default="1,2,3,5,7",
        help="comma-separated member counts to sweep on validation "
             "(default: 1,2,3,5,7)",
    )
    ap.add_argument(
        "--out", required=True,
        help="output model dir for the ensemble row (predictions.csv, "
             "predictions_raw.csv, calibration_factors.csv, run.json)",
    )
    args = ap.parse_args()

    sizes = sorted({int(s) for s in args.sizes.split(",")})
    if not sizes or sizes[0] < 1:
        raise SystemExit("--sizes must be positive member counts")
    feature_set = get_feature_set(args.iteration)
    features_path = (
        Path(args.features) if args.features is not None
        else REPO_ROOT / f"data/features/gradient-boosting/iter{args.iteration}.csv"
    )
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    member_dirs = [
        Path(m) if Path(m).is_absolute() else REPO_ROOT / m
        for m in args.members
    ]
    if sizes[-1] > len(member_dirs):
        raise SystemExit(
            f"--sizes asks for {sizes[-1]} members but only "
            f"{len(member_dirs)} member dirs were given"
        )

    print(f"members ({len(member_dirs)}, best-first):")
    members = [load_member(d) for d in member_dirs]
    for member in members:
        print(f"  {member['name']}  seed={member['seed']}  "
              f"loss={member['loss_function']}  "
              f"transform={member['target_transform']}")

    stored = [member_stored_predictions(m) for m in members]
    verify_members_agree(stored, [m["name"] for m in members])
    print(f"members agree on the identical test rows "
          f"({len(stored[0])} rows) — OK")

    df = load_feature_table(features_path, feature_set["categorical"])
    df = df.copy()
    df["split"] = assign_split(df)

    full = score_members_full_table(
        members, df, feature_set["columns"], feature_set["categorical"]
    )

    # guardrail: the fresh scoring must reproduce each member's stored
    # canonical predictions on the test rows (6-decimal rounding tolerance)
    test_mask = df["split"] == "test"
    test_key = df.loc[test_mask, MEMBER_DIR_KEY_COLUMNS].reset_index(drop=True)
    for member, col in zip(members, full.T):
        s = stored[members.index(member)].sort_values(
            MEMBER_DIR_KEY_COLUMNS, kind="stable"
        ).reset_index(drop=True)
        if len(s) != len(test_key):
            raise SystemExit(
                f"stored predictions of {member['name']} cover a different "
                f"row set than the feature table's test split"
            )
        joined = test_key.reset_index(drop=True)
        merged = s.merge(
            joined.assign(_fresh=col[test_mask.to_numpy()]),
            on=MEMBER_DIR_KEY_COLUMNS, how="inner", validate="one_to_one",
        )
        if len(merged) != len(s):
            raise SystemExit(
                f"stored predictions of {member['name']} do not join 1:1 "
                "onto the feature table's test split (date, location, "
                "component)"
            )
        delta = float((merged["pred"] - merged["_fresh"]).abs().max())
        if delta > 1e-6:
            raise SystemExit(
                f"fresh scoring does not reproduce the stored predictions "
                f"of {member['name']} (max |delta| {delta:.3g} > 1e-6) — "
                "aborting before any ensemble artifact is written"
            )
    print("fresh scoring reproduces every member's stored predictions.csv "
          "(max |delta| <= 1e-6) — OK")

    # --- validation-only selection (anti-peeking guardrail) ---
    val_mask = df["split"] == "validation"
    y_val = df.loc[val_mask, TARGET].to_numpy(dtype="float64")
    P_val = full[val_mask.to_numpy()]
    val_mae_by_n = {}
    weights_by_n = {}
    for n in sizes:
        w, mae = fit_weights([P_val[:, i] for i in range(n)], y_val)
        val_mae_by_n[n] = float(mae)
        weights_by_n[n] = [float(x) for x in w]
        print(f"N={n}: validation MAE {mae:.4f}  "
              f"weights {[round(x, 4) for x in w]}")
    n_star = select_best_n(val_mae_by_n)
    w_star = weights_by_n[n_star]
    print(f"chosen N* = {n_star} (argmin validation MAE) — "
          f"the test window is now evaluated exactly once, for this "
          f"configuration only")

    # --- the single test evaluation: N* raw + N* calibrated ---
    pred_test_ens = combine(
        [full[test_mask.to_numpy(), i] for i in range(n_star)], w_star
    )
    t = build_ensemble_test_frame(df, pred_test_ens, feature_set["columns"])
    verify_frame_matches_stored(t, stored[0], members[0]["name"])
    print("ensemble test frame reproduces the base member's stored frame "
          "on all shared columns — OK")

    raw_mae = float(np.abs(t["pred"] - t[TARGET]).mean())
    raw_path = out_dir / "predictions_raw.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_predictions(t, raw_path)

    cutoffs = sorted(t["cutoff"].unique())
    # the ensemble's own window predictions (validation + earlier test rows,
    # cutoff-relative like the members' stored scoring) fit the factors —
    # the predict override replaces the single-model predict of the
    # self-calibration path; there is no legacy form to keep bit-identical,
    # so the pre-registered form v2 applies unconditionally
    factors, globals_, stats = compute_calibration(
        df, None, feature_set["columns"], feature_set["categorical"],
        cutoffs, **dict(FORM_V2),
        predict=lambda win: _window_ensemble(full, win.index, w_star),
    )
    c = apply_factors(t, factors, globals_)
    t["pred_raw"] = t["pred"]
    t["pred"] = t["pred"] * c
    t["err"] = t["pred"] - t[TARGET]
    t["abs_err"] = t["err"].abs()
    t["sq_err"] = t["err"] ** 2
    t["rel_err"] = t["abs_err"] / t["norm"]
    cal_mae = float(np.abs(t["pred"] - t[TARGET]).mean())

    dump_predictions(t, out_dir / "predictions.csv")
    out_factors = factors.copy()
    out_factors["cutoff"] = out_factors["cutoff"].dt.strftime("%Y-%m-%d")
    for col in ("c_raw", "c_shrunk"):
        out_factors[col] = out_factors[col].round(6)
    out_factors.to_csv(out_dir / "calibration_factors.csv", index=False)

    commit, dirty = git_info()
    run = {
        "row_type": "ensemble-scoring-layer",
        "iteration": args.iteration,
        "base_recipe": f"iter{args.iteration} (canonical ladder row)",
        "ensemble": {
            "member_order": [m["name"] for m in members],
            "sizes": sizes,
            "weight_fit": {
                "method": "coordinate search: non-negative weights summing "
                          "to 1 minimising validation MAE (lab fit_blend "
                          "rule, gbensemble.fit_weights)",
                "steps": WEIGHT_FIT_STEPS,
                "eps_sizes": list(WEIGHT_FIT_EPS),
                "deterministic": True,
                "fitted_on": "validation split only (score.SPLITS)",
            },
            "validation_mae_by_n": {str(n): val_mae_by_n[n] for n in sizes},
            "weights_by_n": {str(n): weights_by_n[n] for n in sizes},
            "chosen_n": n_star,
            "chosen_weights": w_star,
            "selection_rule": "argmin validation MAE, ties -> smaller N",
        },
        "members": [
            {
                "dir": repo_rel(m["dir"]),
                "seed": m["seed"],
                "loss_function": m["loss_function"],
                "target_transform": m["target_transform"],
                "git_commit": m["git_commit"],
                "raw_predictions_file": m["predictions_file"],
                "run_json_sha256": hashlib.sha256(
                    (m["dir"] / "run.json").read_bytes()
                ).hexdigest(),
            }
            for m in members
        ],
        "protocol": {
            "test_window": ["2026-01-05", "2026-09-30"],
            "test_rows": int(test_mask.sum()),
            "validation_window": ["2025-07-01", "2025-12-24"],
            "validation_rows": int(val_mask.sum()),
            "anti_peeking": "N and weights selected on validation only; "
                            "the test window is evaluated exactly once, "
                            "for the chosen N* (raw + Form-v2 calibration)",
        },
        "metrics": {
            "test_mae_raw": raw_mae,
            "test_mae_calibrated": cal_mae,
        },
        "calibration": {
            "form": "per-component multiplicative factor c_k: weighted "
                    "median of sold/pred with weights pred, shrunk toward "
                    "the global factor (self-calibration of the ensemble's "
                    "own predictions; form v2 — the pre-registered refit "
                    "form)",
            "shrinkage_k": FORM_V2["k"],
            "shrinkage_form": "s = n/(n+K); c_k = s*c_raw + (1-s)*c_global",
            "factor_cap": list(FORM_V2["cap"]),
            "window_months": FORM_V2["window_months"],
            "stats": stats,
            "raw_sidecar": "predictions_raw.csv (the uncalibrated ensemble "
                           "scoring)",
            "written_utc": datetime.now(timezone.utc).isoformat(),
        },
        "timing": {
            "started_utc": started_utc.isoformat(),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": (
                datetime.now(timezone.utc) - started_utc
            ).total_seconds(),
        },
        "provenance": {
            "git_commit": commit,
            "dirty": dirty,
            "python": platform.python_version(),
        },
    }
    with open(out_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)

    print(f"ensemble row:  {out_dir}")
    print(f"raw:           {raw_path}  (test MAE {raw_mae:.4f})")
    print(f"calibrated:    {out_dir / 'predictions.csv'}  "
          f"(test MAE {cal_mae:.4f}; form v2: window "
          f"{FORM_V2['window_months']}, K {FORM_V2['k']}, cap "
          f"{list(FORM_V2['cap'])})")
    print(f"factors:       {out_factors.shape[0]} over {stats['n_cutoffs']} "
          f"cutoffs, {stats['excluded_pred_leq0_rows']} rows excluded")
    print(f"run.json:      {out_dir / 'run.json'}")


def _window_ensemble(full: np.ndarray, index, w) -> np.ndarray:
    """Ensemble predictions for arbitrary feature-table rows (calibration)."""
    return np.column_stack([full[index.to_numpy(), i] for i in range(len(w))]) @ np.asarray(w)


if __name__ == "__main__":
    main()
