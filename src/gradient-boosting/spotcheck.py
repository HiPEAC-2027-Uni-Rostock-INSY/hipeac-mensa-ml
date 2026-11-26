#!/usr/bin/env python3
"""Cutoff-legality spot check for the iteration-1 feature table.

For a random sample of feature rows, rebuilds the features using ONLY mensa
data dated <= the row's knowledge cutoff (the Sunday ending the previous ISO
week) and requires every feature value to match. A mismatch would mean some
feature traces to data after the cutoff (week-ahead leakage).

When the sampled table carries the iteration-4 calendar columns, the six
calendar features are additionally recomputed from the canonical
``semesterstatus.json`` + the row's ``date`` and required to match exactly
(a pipeline-correctness check; the calendar is cutoff-legal by construction).
The same applies to the iter4-v2 ``semester_status`` column (the unified
status, recomputed from the same canonical artifact).

When the sampled table carries the component-history feature study columns (``gbhistory``), the E1
(component history) and E2 (mensa-level demand) features are additionally
recomputed from the mensa frame truncated to ``date <= cutoff`` and
required to match — E2 is where a silent leak is easiest (an off-by-one
week in the totals join), so every sampled E value is checked.

When the sampled table carries the embedding-prior study groups (iteration 11), those are
recomputed too and required to match:

- ``category``: the row's own mensa record's category (join key
  ``(location, date, component)``) — exact match;
- ``knn_*``: **from data ≤ cutoff only** — the truncated rebuild's
  ``knn_prior`` output must equal the table values. This is the embedding-prior study leak
  test: the neighbour pool is cutoff-filtered by construction, so a component
  first appearing after the cutoff can never be a neighbour (the synthetic
  unit test in ``test_gbknn.py`` covers the adversarial case explicitly). The
  check accepts either the ungated table (knn values on all rows) or a gated
  one (``× (1 - has_history)``, the f2g variant) — every sampled row must
  match the *same* hypothesis;
- ``pca_*``: recomputed from the embeddings artifact + the full data's
  first occurrences (the PCA basis is a fixed-date construction, fit on
  first occurrences ≤ 2025-06-30 — not cutoff-relative, so this is a
  pipeline-correctness check like the calendar one), gated by
  ``(1 - has_history)`` as built.
``--calibration`` switches to the iteration-5 spot check: for a random sample of
calibrated test predictions, the calibration is recomputed end to end from
the fixed inputs — frozen base model + base feature table -> fitting-window
factors (trailing 6 months <= cutoff) -> calibrated prediction — and required
to match the stored ``predictions.csv``. This checks the artifact against the
code path (stale files, wrong mapping, missing fallbacks) on top of the
window-legality guard inside gbcal. The form comes from the target dir's
``run.json`` calibration block, so a future refit's own scoring-layer row
(``iterN-calibrated/``, ADR 0002 — produced by ``score.py --iteration 5
--base-iteration N`` with form v2) is checked with the
form it was scored with; the frozen iter5 rows fall back to the
uncapped form.

Usage:
    python3 src/gradient-boosting/spotcheck.py
    python3 src/gradient-boosting/spotcheck.py --sample 60 --seed 42
    python3 src/gradient-boosting/spotcheck.py --calibration \
        --sample 40 --seed 42
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from gbcalendar import (
    CALENDAR_FEATURES,
    compute_calendar_features,
    load_semesterstatus,
)
from gbembed import (
    PCA_FIT_CUTOFF,
    fit_pca,
    load_component_embeddings,
    pca_columns,
)
from gbknn import (
    CATEGORY_FEATURE,
    K,
    KNN_FEATURES,
    KNN_SAME_CATEGORY,
    knn_prior,
)
from features import iteration_key
from gbsemester import STATUS_FEATURE, unified_status
from gbdata import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    REPO_ROOT,
    TARGET,
    build_features,
    load_mensa,
)
from gbhistory import E_FEATURES, compute_E_features


def _values_match(old_v, new_v) -> bool:
    """Exact-match rule shared by the feature/calendar/E recomputations."""
    if isinstance(old_v, str) or isinstance(new_v, str):
        return str(old_v) == str(new_v)
    if pd.isna(old_v) or pd.isna(new_v):
        return pd.isna(old_v) and pd.isna(new_v)
    return bool(np.isclose(float(old_v), float(new_v)))


def calibration_check(args) -> None:
    """Iteration-5 spot check: recompute sampled calibrated predictions.

    For a random sample of the stored calibrated ``predictions.csv`` rows:
    reload the frozen base-iteration model, re-derive each row's raw
    prediction from the base feature table, re-fit the calibration factors
    for the sampled cutoffs from the trailing 6-month windows, and
    require ``factor * pred_raw`` to match the stored prediction. The
    recomputation shares only the fixed inputs (model + feature table) with
    the scoring run — it catches stale artifacts, wrong factor mapping, and
    missing fallbacks on top of the window-legality guard inside gbcal.
    """
    from catboost import CatBoostRegressor, Pool

    from features import get_feature_set
    from gbcal import BASE_ITERATION, CALIBRATION_ITERATION, apply_factors, compute_calibration
    from score import (
        ITER5_CALIBRATION_FORM,
        load_feature_table,
        load_run_hyperparameters,
        predict_sold_scale,
    )

    def resolve(path: str, default: Path) -> Path:
        p = Path(path) if path is not None else default
        return p if p.is_absolute() else REPO_ROOT / p

    features_path = resolve(
        args.calibration_features,
        REPO_ROOT / f"data/features/gradient-boosting/iter{BASE_ITERATION}.csv",
    )
    model_path = resolve(
        args.calibration_model,
        REPO_ROOT / f"data/models/gradient-boosting/iter{BASE_ITERATION}/model.cbm",
    )
    pred_path = resolve(
        args.calibration_predictions,
        REPO_ROOT / f"data/models/gradient-boosting/iter{CALIBRATION_ITERATION}/predictions.csv",
    )

    stored = pd.read_csv(pred_path, parse_dates=["date", "cutoff"])
    if stored.empty:
        raise SystemExit(f"{pred_path} contains no rows")
    sample = stored.sample(n=min(args.sample, len(stored)), random_state=args.seed)
    sample = sample.reset_index(drop=True)

    # the base iteration's feature set defines the model inputs (the
    # calibration iteration adds no model inputs)
    base_iteration = (
        getattr(args, "calibration_base_iteration", None) or BASE_ITERATION
    )
    feature_set = get_feature_set(base_iteration)
    df = load_feature_table(features_path, feature_set["categorical"])
    model = CatBoostRegressor()
    model.load_model(str(model_path))

    # loss ablation serving semantics of the frozen base model (log1p models fit on
    # log1p(sold) — the window/test predictions must be back-transformed to
    # the sold scale before the sold/pred ratios are formed; missing keys =
    # default settings, so the canonical iter3 base stays bit-identical)
    hp = load_run_hyperparameters(model_path.parent)
    loss_function = hp.get("loss_function", "RMSE")
    target_transform = hp.get("target_transform", "none")

    def _predict_sold_scale(frame: pd.DataFrame) -> np.ndarray:
        pool = Pool(
            frame[feature_set["columns"]],
            cat_features=feature_set["categorical"],
        )
        return predict_sold_scale(
            model, pool, frame["sold"], loss_function, target_transform
        )

    # --- calibration factors: re-fit for the sampled cutoffs -----------------
    # the iter5 ladder rows are frozen to their form; a
    # self-calibrated trained row (score.py --calibrate, e.g. iter4-v2)
    # records its own form (v2: window 6, K 10, cap) in its run.json's
    # calibration block — the check uses whichever the target dir records
    form = dict(ITER5_CALIBRATION_FORM)
    target_run_path = pred_path.parent / "run.json"
    if target_run_path.is_file():
        with open(target_run_path, encoding="utf-8") as f:
            target_run = json.load(f)
        block = target_run.get("calibration")
        if block:
            form = {
                "window_months": block["window_months"],
                "k": block["shrinkage_k"],
                "cap": (tuple(block["factor_cap"])
                        if block.get("factor_cap") else None),
            }
            print(f"calibration form:  {form} (from {target_run_path})")
    cutoffs = sorted(sample["cutoff"].unique())
    factors, globals_, stats = compute_calibration(
        df, model, feature_set["columns"], feature_set["categorical"], cutoffs,
        predict=_predict_sold_scale,
        **form,
    )
    c = apply_factors(sample, factors, globals_)

    # --- raw model predictions for the sampled rows ---------------------------
    keys = ["location", "date", "component"]
    feature_cols = feature_set["columns"]
    # merge only the join keys (the stored frame carries its own weekday/veg/
    # has_history columns that would collide with the feature columns and
    # land as _x/_y suffixes); "component" is both a key and a model input,
    # so dedupe the frame-side column list
    merged = sample[keys].merge(
        df[list(dict.fromkeys(keys + ["sold"] + feature_cols))],
        on=keys, how="left", validate="one_to_one",
    )
    if merged[feature_cols[0]].isna().any():
        raise SystemExit(
            "sampled prediction rows missing from the base feature table"
        )
    raw = _predict_sold_scale(merged)

    recomputed = raw * c
    stored_pred = sample["pred"].to_numpy(dtype="float64")
    # stored values are rounded to 6 decimals; the recompute shares the model
    # and the feature rows, so anything beyond rounding is a wiring mistake
    bad = np.abs(recomputed - stored_pred) > 1.5e-6
    n_bad = int(bad.sum())

    print(f"calibration spot check (iteration {CALIBRATION_ITERATION})")
    print(f"stored predictions:  {pred_path}")
    print(f"base model:         {model_path}")
    print(f"base features:      {features_path}")
    print(f"rows sampled:       {len(sample)} (cutoffs: {len(cutoffs)})")
    print(
        f"factors re-fit:     {stats['n_factors']} over {stats['n_cutoffs']} "
        f"cutoffs ({stats['excluded_pred_leq0_rows']} rows excluded, "
        "pred <= 0)"
    )
    print(
        f"factor range:       [{c.min():.4f}, {c.max():.4f}] "
        f"(median {np.median(c):.4f})"
    )
    print(f"values checked:     {len(sample)}")
    print(f"mismatches:         {n_bad}")
    if n_bad:
        for i in np.flatnonzero(bad)[:10]:
            row = sample.loc[i]
            print(
                f"MISMATCH {row['location']} {row['date'].date()} "
                f"{row['component']}: stored={stored_pred[i]:.6f} "
                f"recomputed={recomputed[i]:.6f} (raw {raw[i]:.3f}, "
                f"factor {c[i]:.4f})"
            )
        raise SystemExit("CALIBRATION SPOT CHECK FAILED")
    print("calibration spot check PASSED")


def _close(a, b) -> bool:
    """NaN-aware float comparison with a tight tolerance (recompute check)."""
    a_nan, b_nan = pd.isna(a), pd.isna(b)
    if a_nan or b_nan:
        return a_nan and b_nan
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def _gated(value, gate: int):
    """Gate a kNN value exactly like the builder (``x (1 - has_history)``):
    NaN stays NaN (numpy semantics: 0 x NaN = NaN)."""
    if pd.isna(value):
        return value
    return float(value) * gate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mensa",
        default=str(REPO_ROOT / "data/canonical/mensa.json"),
    )
    ap.add_argument(
        "--features",
        default=str(REPO_ROOT / "data/features/gradient-boosting/iter1.csv"),
    )
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--calibration",
        action="store_true",
        help="run the iteration-5 calibration spot check instead of the "
             "feature cutoff-legality check",
    )
    ap.add_argument(
        "--calibration-features",
        default=None,
        help="base-iteration feature table for the calibration check "
             "(default: data/features/gradient-boosting/iter3.csv)",
    )
    ap.add_argument(
        "--calibration-model",
        default=None,
        help="frozen base model for the calibration check (default: "
             "data/models/gradient-boosting/iter3/model.cbm)",
    )
    ap.add_argument(
        "--calibration-predictions",
        default=None,
        help="stored calibrated predictions to verify (default: "
             "data/models/gradient-boosting/iter5/predictions.csv)",
    )
    ap.add_argument(
        "--calibration-base-iteration",
        type=iteration_key,
        default=None,
        help="base iteration whose feature-set registry entry defines the "
             "model inputs (default: 3, the canonical iter5 base; e.g. 2 "
             "for the re-based iter5-v2, or N for a future refit's "
             "iterN-calibrated row — pair with the path overrides above)",
    )
    args = ap.parse_args()

    if args.calibration:
        calibration_check(args)
        return

    mensa_path = Path(args.mensa)
    if not mensa_path.is_absolute():
        mensa_path = REPO_ROOT / mensa_path
    features_path = Path(args.features)
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path

    table = pd.read_csv(features_path, parse_dates=["date", "cutoff"])
    sample = table.sample(n=args.sample, random_state=args.seed)

    # component-history feature study group: all-or-nothing presence (a partial group is a broken
    # pipeline, same policy as the calendar group)
    e_columns = [c for c in E_FEATURES if c in table.columns]
    if e_columns and len(e_columns) != len(E_FEATURES):
        raise SystemExit(
            "feature table has a partial component-history feature study group; missing column(s): "
            f"{[c for c in E_FEATURES if c not in table.columns]}"
        )
    if e_columns:
        print("component-history feature study columns detected: recomputing E1/E2 from data <= cutoff")

    # --- embedding-prior study groups (iteration 11): partial groups are hard errors -------
    knn_present = [c for c in KNN_FEATURES if c in table.columns]
    if knn_present and len(knn_present) != len(KNN_FEATURES):
        raise SystemExit(
            f"feature table has a partial kNN group; present: {knn_present}, "
            f"expected all of {KNN_FEATURES}"
        )
    pca_present = [c for c in pca_columns() if c in table.columns]
    if pca_present and len(pca_present) != len(pca_columns()):
        raise SystemExit(
            f"feature table has a partial PCA group; present: {len(pca_present)} "
            f"of {len(pca_columns())} columns"
        )
    category_present = CATEGORY_FEATURE in table.columns
    embeddings = (
        load_component_embeddings() if (knn_present or pca_present) else None
    )
    mensa = load_mensa(mensa_path)
    # iter4-v2 semester-status group: pure date function — recompute from
    # the canonical calendar and require an exact match (pipeline
    # correctness; the feature is trivially cutoff-legal)
    status_present = STATUS_FEATURE in table.columns
    status_calendar = None
    if status_present:
        from gbcalendar import load_semesterstatus

        status_calendar = load_semesterstatus()
        print(f"{STATUS_FEATURE} detected: recomputing from the canonical "
              "semester status artifact")
    mismatches = 0
    checked = 0
    e_mismatches = 0
    e_checked = 0
    keys = ["location", "date", "component"]
    # knn hypothesis counters: every sampled row must match the same table
    # (ungated values on all rows, or gated x (1 - has_history))
    knn_checked = 0
    knn_match_ungated = 0
    knn_match_gated = 0
    knn_neither = []
    # rows sharing a cutoff can share one truncated rebuild; the target rows
    # themselves are appended to the truncated history (their dates lie after
    # the cutoff, so they cannot contaminate each other's cutoff-relative
    # features — a component-week block freezes its history at the block start)
    for cutoff, rows in sample.groupby("cutoff"):
        truncated = mensa[mensa["date"] <= cutoff]
        targets = rows[["location", "date", "component", "sold", "veg"]].copy()
        targets["date"] = pd.to_datetime(targets["date"])
        targets["veg"] = targets["veg"].map({"vegan": "vegan", "vegetarian": "vegetarian"})
        rebuilt = build_features(pd.concat([truncated, targets], ignore_index=True))
        e_rebuilt = None
        if e_columns:
            e_rebuilt = compute_E_features(
                pd.concat([truncated, targets], ignore_index=True)
            )
            e_rebuilt = e_rebuilt.set_index(["location", "component", "date"])
        if knn_present:
            rebuilt = pd.concat(
                [
                    rebuilt,
                    knn_prior(
                        rebuilt, embeddings, k=K, same_category=KNN_SAME_CATEGORY
                    ),
                ],
                axis=1,
            )
        rows = rows.copy()
        rows["date"] = rows["date"].dt.date
        merged = rows.merge(rebuilt, on=keys, suffixes=("", "_rebuilt"))
        if len(merged) != len(rows):
            print(f"MISSING after truncation at cutoff {cutoff.date()}: {len(rows) - len(merged)} rows")
            mismatches += len(rows) - len(merged)
        for _, row in merged.iterrows():
            row_id = (row["location"], row["date"], row["component"])
            for col in FEATURE_COLUMNS + [TARGET]:
                if col in keys:
                    continue  # identical by the merge itself
                old_v, new_v = row[col], row[col + "_rebuilt"]
                ok = _values_match(old_v, new_v)
                checked += 1
                if not ok:
                    print(
                        f"MISMATCH {row_id} cutoff={cutoff.date()} {col}: "
                        f"table={old_v!r} rebuilt={new_v!r}"
                    )
                    mismatches += 1
            # iter4-v2 semester-status group: pure recomputation from the
            # canonical artifact (the join key is the row's own date)
            if status_present:
                rebuilt_status = unified_status(
                    pd.Series([row["date"]]), status_calendar
                ).iloc[0]
                ok = row[STATUS_FEATURE] == rebuilt_status
                checked += 1
                if not ok:
                    print(
                        f"MISMATCH {row_id} cutoff={row['cutoff']} "
                        f"{STATUS_FEATURE}: table={row[STATUS_FEATURE]!r} "
                        f"rebuilt={rebuilt_status!r}"
                    )
                    mismatches += 1

            # component-history feature study group: recompute E1/E2 from the same truncated history
            # (a separate recomputation from the iteration-1 builder — E2's
            # totals joins are the classic off-by-one-week leak point)
            for col in e_columns:
                new_v = e_rebuilt.at[
                    (row["location"], row["component"], pd.Timestamp(row["date"])),
                    col,
                ]
                old_v = row[col]
                ok = _values_match(old_v, new_v)
                e_checked += 1
                if not ok:
                    print(
                        f"MISMATCH {row_id} cutoff={cutoff.date()} {col}: "
                        f"table={old_v!r} rebuilt_e={new_v!r}"
                    )
                    e_mismatches += 1

            if knn_present:
                hh = int(row["has_history"])
                m_ungated = all(
                    _close(row[c], row[c + "_rebuilt"]) for c in KNN_FEATURES
                )
                gate = 1 - hh
                m_gated = all(
                    _close(row[c], _gated(row[c + "_rebuilt"], gate))
                    for c in KNN_FEATURES
                )
                knn_checked += 1
                knn_match_ungated += m_ungated
                knn_match_gated += m_gated
                if not (m_ungated or m_gated):
                    knn_neither.append(
                        (
                            row_id,
                            cutoff.date(),
                            hh,
                            {c: (row[c], row[c + "_rebuilt"]) for c in KNN_FEATURES},
                        )
                    )
    # --- calendar group: pure recomputation from the canonical JSON -------------
    # The iteration-4 calendar features are pure functions of the target day,
    # so this is a pipeline-correctness check (not a legality check): rebuild
    # all six from the canonical artifact + the ``date`` column and require
    # exact matches. A table carrying calendar columns without the artifact is
    # a hard error (load_semesterstatus raises).
    calendar_checked = 0
    calendar_mismatches = 0
    present = [c for c in CALENDAR_FEATURES if c in table.columns]
    if present:
        missing_cols = [c for c in CALENDAR_FEATURES if c not in table.columns]
        if missing_cols:
            raise SystemExit(
                "feature table has a partial calendar group; missing "
                f"column(s): {missing_cols}"
            )
        print(f"calendar columns detected: rebuilding from the canonical JSON")
        calendar = load_semesterstatus()
        rebuilt_cal = compute_calendar_features(sample["date"], calendar)
        rows = sample.reset_index(drop=True)
        rebuilt_cal = rebuilt_cal.reset_index(drop=True)
        for i in range(len(rows)):
            row_id = (
                rows.loc[i, "location"], rows.loc[i, "date"], rows.loc[i, "component"]
            )
            for col in CALENDAR_FEATURES:
                old_v, new_v = rows.loc[i, col], rebuilt_cal.loc[i, col]
                if isinstance(old_v, str) or isinstance(new_v, str):
                    ok = str(old_v) == str(new_v)
                elif pd.isna(old_v) or pd.isna(new_v):
                    ok = pd.isna(old_v) and pd.isna(new_v)
                else:
                    ok = int(old_v) == int(new_v)
                calendar_checked += 1
                if not ok:
                    print(
                        f"CALENDAR MISMATCH {row_id} {col}: "
                        f"table={old_v!r} rebuilt={new_v!r}"
                    )
                    calendar_mismatches += 1

    # --- kNN verdict: one uniform gating hypothesis over all sampled rows --
    knn_mismatches = 0
    if knn_present:
        if knn_checked == 0:
            raise SystemExit("kNN columns present but no sampled row was checked")
        if knn_match_ungated == knn_checked:
            knn_gated_table = False
        elif knn_match_gated == knn_checked:
            knn_gated_table = True
        else:
            knn_gated_table = None
            knn_mismatches = len(knn_neither)
        print(
            f"kNN values checked:   {knn_checked} rows "
            f"(k={K}, same_category={KNN_SAME_CATEGORY}; table is "
            + (
                "UNGATED" if knn_gated_table is False
                else "GATED (x (1 - has_history))" if knn_gated_table is True
                else "NEITHER hypothesis"
            )
            + ")"
        )
        if knn_neither:
            for row_id, cutoff_date, hh, values in knn_neither[:10]:
                preview = ", ".join(
                    f"{c}: table={t!r} rebuilt={r!r}" for c, (t, r) in values.items()
                )
                print(
                    f"KNN MISMATCH {row_id} cutoff={cutoff_date} "
                    f"has_history={hh}: {preview}"
                )

    # --- PCA group: pipeline-correctness recompute (fixed-date basis) ------
    pca_checked = 0
    pca_mismatches = 0
    if pca_present:
        # the basis is fit on first occurrences <= 2025-06-30 measured on the
        # full data (a fixed-date construction, not cutoff-relative)
        weekday = mensa[mensa["date"].dt.dayofweek < 5]
        first_occurrence = weekday.groupby("component")["date"].min()
        pca_frame = fit_pca(embeddings, first_occurrence)
        expected = pca_frame.reindex(sample["component"]).to_numpy(dtype="float64")
        gate = (1 - sample["has_history"].astype(int)).to_numpy(dtype="float64")
        expected_gated = expected * gate[:, None]
        actual = sample[pca_columns()].to_numpy(dtype="float64")
        # NaN x 0 = NaN — treat NaN-vs-NaN as equal
        both_nan = np.isnan(expected_gated) & np.isnan(actual)
        close = np.isclose(
            expected_gated, actual, rtol=1e-9, atol=1e-9, equal_nan=True
        )
        pca_checked = int(close.size)
        pca_mismatches = int((~close & ~both_nan).sum())
        # isclose with equal_nan already counts NaN==NaN as close; both_nan is
        # belt-and-braces for the mismatch count
        for i in np.flatnonzero(~close & ~both_nan)[:10]:
            row = sample.iloc[i]
            col = pca_columns()[int(np.flatnonzero(~close[i])[0])]
            print(
                f"PCA MISMATCH {(row['location'], row['date'].date(), row['component'])} "
                f"{col}: table={actual[i, int(np.flatnonzero(~close[i])[0])]!r} "
                f"rebuilt={expected_gated[i, int(np.flatnonzero(~close[i])[0])]!r}"
            )
        print(
            f"PCA values checked:   {len(sample)} rows x {len(pca_columns())} "
            f"columns (basis: first occurrences <= {PCA_FIT_CUTOFF.date()})"
        )
        print(f"PCA mismatches:       {pca_mismatches}")

    # --- category group: row-level mensa record check ---------------------
    category_checked = 0
    category_mismatches = 0
    if category_present:
        cat_lookup = {
            (loc, d.date(), comp): cat
            for loc, d, comp, cat in zip(
                mensa["location"],
                mensa["date"],
                mensa["component"],
                mensa[CATEGORY_FEATURE],
            )
        }
        for _, row in sample.iterrows():
            expected_cat = cat_lookup.get(
                (row["location"], row["date"].date(), row["component"])
            )
            category_checked += 1
            if expected_cat is None or str(row[CATEGORY_FEATURE]) != str(expected_cat):
                category_mismatches += 1
                print(
                    f"CATEGORY MISMATCH {(row['location'], row['date'].date(), row['component'])}: "
                    f"table={row[CATEGORY_FEATURE]!r} mensa={expected_cat!r}"
                )
        print(f"category values checked: {category_checked}")
        print(f"category mismatches:     {category_mismatches}")

    print(f"rows sampled: {len(sample)} (cutoffs: {sample['cutoff'].nunique()})")
    print(f"feature values checked: {checked}")
    print(f"mismatches: {mismatches}")
    if e_columns:
        print(f"component-history feature study values checked: {e_checked}")
        print(f"component-history feature study mismatches: {e_mismatches}")
    if present:
        print(f"calendar values checked: {calendar_checked}")
        print(f"calendar mismatches: {calendar_mismatches}")
    failed = bool(
        mismatches or e_mismatches or calendar_mismatches
        or knn_mismatches or pca_mismatches or category_mismatches
    )
    if failed:        raise SystemExit("CUTOFF-LEGALITY SPOT CHECK FAILED")
    print("cutoff-legality spot check PASSED")


if __name__ == "__main__":
    main()
