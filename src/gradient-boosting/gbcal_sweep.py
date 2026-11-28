#!/usr/bin/env python3
"""Calibration-form sweep on evaluation windows no test score has touched.

Research deliverable of the calibration-form research note —
pre-registration of the calibration *form* (factor cap, shrinkage K, window
length L) for iteration 6+'s calibration refits, before iteration 6's test
scoring. This is not a re-tune of iteration 5: iter5 is frozen, and this
script never reads a test-window row.

Simulation: for each distinct cutoff C of the evaluation rows, fit the
candidate form's factors on the trailing window (C − L, C] using the frozen
iter3 model's predictions on those window rows (the same machinery as
``gbcal.compute_calibration`` — weighted-median factors, shrinkage toward
the window's global factor, global fallback), then apply the factors to the
evaluation rows whose cutoff is C (the week after C) and measure the paired
per-row delta abs_err (calibrated − raw).

Grid (36 cells, closed form, minutes on the training host, CPU only):

    factor cap  : none (iter5 form) · [0.5, 2.0] · [1/3, 3.0] · [0.25, 4.0]
                  — clip of the shrunk per-component factor applied AFTER
                  shrinkage; the global factor / fallback path is never capped
    shrinkage K : 10 (iter5) · 25 · 50   (s = n/(n+K))
    window L    : 3 · 6 (iter5) · 12 months

Protocol guards (hard aborts, never warnings):
    - an explicit ``date < 2026-01-01`` filter on the simulation frame plus a
      cutoff check — no test-window row is read at any point;
    - ``gbcal.assert_window_legal`` on every single fit (no fitting row dated
      after its cutoff);
    - determinism: closed-form fits (weighted medians, no seed); the paired
      ΔMAE bootstrap reuses ``compare.day_bootstrap_ci`` (day-block, 1000
      resamples, unit = days, seed 42) — identical resampled day indices for
      every cell, so cells are compared under the same resampling noise.

Evaluation windows:
    ``--eval-window validation`` (default): the protocol validation split
      2025-07-01 .. 2025-12-24 (caveat, recorded in the study notes: iter3's early
      stopping touched this window — acceptable for form selection, not for
      ladder numbers);
    ``--eval-window custom --eval-lo L --eval-hi H``: any pre-2026 date range
      (e.g. the secondary robustness replication on late 2024 / early 2025,
      which early stopping never touched).

Outputs (to ``--out``, default
``data/models/gradient-boosting/iter5/form-sweep``):
    ``results_<tag>.csv`` — one row per grid cell, all metrics + guards;
    stdout — the same table, human-readable, plus the guard log lines.

The script never writes into the ladder's model dirs and never rewrites
iteration 5's stored artifacts.

Usage (from the repo root):

    python3 src/gradient-boosting/gbcal_sweep.py
    python3 src/gradient-boosting/gbcal_sweep.py --eval-window custom \\
        --eval-lo 2024-10-01 --eval-hi 2025-03-31 --tag late2024-early2025
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from compare import day_bootstrap_ci
from features import get_feature_set
from gbcal import assert_window_legal, fit_window_factors, window_slice
from gbdata import REPO_ROOT, _static_category, load_mensa
from score import SPLITS, assign_split, load_feature_table

# base iteration whose frozen feature table + model the simulation reuses
BASE_ITERATION = 3
# the sweep grid (calibration-form research note)
GRID_WINDOW_MONTHS = (3, 6, 12)
GRID_SHRINKAGE_K = (10, 25, 50)
GRID_FACTOR_CAP = (None, (0.5, 2.0), (1.0 / 3.0, 3.0), (0.25, 4.0))
# hard test-window guard: no row dated on/after this date may be read
TEST_GUARD = pd.Timestamp("2026-01-01")
# worst-row tail size for the guard metric
TAIL_ROWS = 50

RESULT_COLUMNS = [
    "window_months", "shrinkage_k", "factor_cap",
    "eval_rows", "eval_components", "raw_mae",
    "delta_mae", "ci_lo", "ci_med", "ci_hi",
    "vw_delta_mae", "worst_row_delta", "worst50_mean_delta",
    "rows_delta_gt50", "max_abs_log_c", "zero_factors",
    "frac_components_worsened",
]


def cap_label(cap) -> str:
    return "none" if cap is None else f"[{cap[0]:.4g}, {cap[1]:.4g}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iteration", type=int, default=BASE_ITERATION,
                    help="frozen base iteration to reuse (default: 3)")
    ap.add_argument("--features", default=None,
                    help="feature table CSV (default: iter<iteration>.csv)")
    ap.add_argument("--model-dir", default=None,
                    help="model dir holding model.cbm (default: iter<iteration>)")
    ap.add_argument("--eval-window", choices=("validation", "custom"),
                    default="validation",
                    help="evaluation rows: the validation split, or a custom "
                         "pre-2026 date range")
    ap.add_argument("--eval-lo", default=None,
                    help="custom window: first eval date (inclusive)")
    ap.add_argument("--eval-hi", default=None,
                    help="custom window: last eval date (inclusive)")
    ap.add_argument("--tag", default=None,
                    help="tag for the results file (default: eval-window name)")
    ap.add_argument("--out", default=None,
                    help="output dir (default: "
                         "data/models/gradient-boosting/iter5/form-sweep)")
    ap.add_argument("--k-grid", default=",".join(map(str, GRID_SHRINKAGE_K)),
                    help="comma-separated shrinkage K values (default: "
                         "10,25,50 — the pre-registered grid; K=0 is no "
                         "shrinkage)")
    ap.add_argument("--months-grid",
                    default=",".join(map(str, GRID_WINDOW_MONTHS)),
                    help="comma-separated window lengths in months "
                         "(default: 3,6,12)")
    ap.add_argument("--category", default=None,
                    help="restrict to components of one menu category "
                         "(e.g. lunch_component; category as derived by "
                         "gbdata: the component's modal category)")
    ap.add_argument("--category-scope", choices=("eval", "all"),
                    default="eval",
                    help="eval: only the evaluation rows are restricted, "
                         "factors are fitted on all components (the "
                         "production fit); all: fitting windows and the "
                         "global factor are restricted too")
    ap.add_argument("--mensa", default=str(REPO_ROOT / "data/canonical/mensa.json"),
                    help="canonical mensa JSON, used only for --category")
    args = ap.parse_args()

    if args.eval_window == "custom" and (args.eval_lo is None
                                         or args.eval_hi is None):
        ap.error("--eval-window custom needs --eval-lo and --eval-hi")
    k_grid = tuple(int(x) for x in args.k_grid.split(",") if x.strip())
    months_grid = tuple(int(x) for x in args.months_grid.split(",")
                        if x.strip())
    if not k_grid or not months_grid or min(k_grid) < 0:
        ap.error("--k-grid and --months-grid need non-negative integers")

    features_path = (
        Path(args.features) if args.features is not None
        else REPO_ROOT / f"data/features/gradient-boosting/iter{args.iteration}.csv"
    )
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path
    model_dir = (
        Path(args.model_dir) if args.model_dir is not None
        else REPO_ROOT / f"data/models/gradient-boosting/iter{args.iteration}"
    )
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir
    out_dir = Path(args.out) if args.out is not None else (
        REPO_ROOT / "data/models/gradient-boosting/iter5/form-sweep"
    )
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    tag = args.tag or args.eval_window

    feature_set = get_feature_set(args.iteration)
    model = CatBoostRegressor()
    model.load_model(str(model_dir / "model.cbm"))

    # --- protocol guard: the simulation frame must exclude the test window --
    df = load_feature_table(features_path, feature_set["categorical"])
    n_all = int(len(df))
    sim = df[df["date"] < TEST_GUARD]
    category_components = None
    if args.category is not None:
        mensa = load_mensa(Path(args.mensa))
        category_components = set(
            mensa.groupby("component")["category"]
            .agg(_static_category)
            .loc[lambda c: c == args.category].index
        )
        print(f"category:      {args.category} -> "
              f"{len(category_components)} components (scope {args.category_scope})")
        if args.category_scope == "all":
            sim = sim[sim["component"].isin(category_components)]
    n_dropped = n_all - int(len(sim))
    if (sim["cutoff"] >= TEST_GUARD).any():
        raise SystemExit(
            "test-window guard violated: a kept row's cutoff is on/after "
            f"{TEST_GUARD.date()} — refusing to continue"
        )
    max_date, max_cutoff = sim["date"].max(), sim["cutoff"].max()
    print(f"guard: {n_dropped} of {n_all} rows dropped (date >= "
          f"{TEST_GUARD.date()} — the test window is never read)")
    print(f"guard: simulation frame max date {max_date.date()}, "
          f"max cutoff {max_cutoff.date()}")

    # --- evaluation rows -----------------------------------------------------
    if args.eval_window == "validation":
        split = assign_split(sim)
        eval_mask = split == "validation"
        window_desc = next(
            f"{lo}..{hi}" for name, lo, hi in SPLITS if name == "validation"
        )
        window_kind = "protocol validation split"
    else:
        lo, hi = pd.Timestamp(args.eval_lo), pd.Timestamp(args.eval_hi)
        if hi >= TEST_GUARD:
            ap.error(f"custom eval window must end before {TEST_GUARD.date()}")
        eval_mask = (sim["date"] >= lo) & (sim["date"] <= hi)
        window_desc = f"{lo.date()}..{hi.date()}"
        window_kind = "custom"
    if args.category is not None and args.category_scope == "eval":
        eval_mask = eval_mask & sim["component"].isin(category_components)
    if not eval_mask.any():
        raise SystemExit("empty evaluation window")

    # --- score the frozen model once (eval rows + all fitting windows) -------
    eval_dates = sim.loc[eval_mask, "date"]
    scored = sim[sim["date"] <= eval_dates.max()].copy()
    scored = scored.assign(pred=model.predict(
        Pool(scored[feature_set["columns"]],
             cat_features=feature_set["categorical"])
    ))
    evalf = scored[eval_mask.loc[scored.index]].reset_index(drop=True)
    cutoffs = sorted(evalf["cutoff"].unique())
    print(f"eval window:   {window_desc} ({window_kind} — caveats recorded "
          "in the research note)")
    print(f"eval rows:     {len(evalf)} over {len(cutoffs)} cutoffs "
          f"({evalf['component'].nunique()} components)")
    print(f"scored rows:   {len(scored)} (frozen iter{args.iteration} model, "
          "one pass over all fitting windows + eval rows)")

    sold = evalf["sold"].to_numpy(dtype="float64")
    pred = evalf["pred"].to_numpy(dtype="float64")
    abs_err_raw = np.abs(pred - sold)
    raw_mae = float(abs_err_raw.mean())
    vw_raw = float((sold * abs_err_raw).sum() / sold.sum())
    print(f"raw MAE:       {raw_mae:.4f} (vw-MAE {vw_raw:.4f}) — the "
          "uncalibrated reference")

    # --- raw factor fits per (L, cutoff): c_raw / n / global are cap- and
    #     K-independent, so fit once and reuse across the K x cap cells
    raw_fits = {}
    n_invalid_total = 0
    for months in months_grid:
        for cutoff in cutoffs:
            w = window_slice(scored, cutoff, months=months)
            assert_window_legal(w, cutoff)  # hard abort, never a warning
            fit = fit_window_factors(
                w, k=k_grid[0])  # c_raw/n/global are K-independent
            n_invalid_total += fit["n_invalid"]
            per = fit["per_component"]
            names = sorted(per)
            raw_fits[(months, cutoff)] = {
                "global": fit["global"],
                "names": np.asarray(names, dtype="object"),
                "c_raw": np.asarray([per[c][2] for c in names],
                                    dtype="float64"),
                "n": np.asarray([per[c][1] for c in names],
                                dtype="float64"),
            }
    n_fits = len(months_grid) * len(cutoffs)
    print(f"guard: window legality asserted for all {n_fits} fits "
          "(gbcal.assert_window_legal)")
    print(f"window fits:   {n_invalid_total} rows excluded across fits "
          "(pred <= 0, same rule as gbcal)")

    # --- per-cell paired deltas ----------------------------------------------
    cells = [
        (months, k, cap)
        for months in months_grid
        for k in k_grid
        for cap in GRID_FACTOR_CAP
    ]
    deltas = {cell: np.zeros(len(evalf), dtype="float64") for cell in cells}
    factors = {cell: np.ones(len(evalf), dtype="float64") for cell in cells}
    cutoff_arr = evalf["cutoff"].to_numpy()
    comp_arr = evalf["component"].to_numpy()
    for months in months_grid:
        for cutoff in cutoffs:
            idx = np.flatnonzero(cutoff_arr == cutoff)
            fit = raw_fits[(months, cutoff)]
            g = fit["global"]
            pos = pd.Series(np.arange(len(fit["names"])), index=fit["names"])
            comp_pos = pd.Series(comp_arr[idx]).map(pos)
            pos_arr = comp_pos.to_numpy(dtype="float64")
            has = ~np.isnan(pos_arr)
            pos_idx = np.where(has, pos_arr, 0).astype(np.int64)
            c_raw, n = fit["c_raw"], fit["n"]
            for k in k_grid:
                s = n / (n + k)
                c_shrunk = s * c_raw + (1.0 - s) * g
                for cap in GRID_FACTOR_CAP:
                    c = (np.clip(c_shrunk, cap[0], cap[1]) if cap is not None
                         else c_shrunk)
                    c_row = np.full(len(idx), g, dtype="float64")
                    c_row[has] = c[pos_idx[has]]
                    abs_cal = np.abs(c_row * pred[idx] - sold[idx])
                    cell = (months, k, cap)
                    deltas[cell][idx] = abs_cal - abs_err_raw[idx]
                    factors[cell][idx] = c_row
    print(f"grid:          {len(cells)} cells evaluated "
          f"({len(months_grid)} windows x {len(k_grid)} K "
          f"x {len(GRID_FACTOR_CAP)} caps)")

    # --- metrics per cell ------------------------------------------------------
    n_components = int(evalf["component"].nunique())
    comp_codes = pd.factorize(evalf["component"], sort=True)[0]
    rows = []
    for cell in cells:
        months, k, cap = cell
        delta = deltas[cell]
        c_row = factors[cell]
        abs_cal = abs_err_raw + delta
        ci = day_bootstrap_ci(evalf, delta)
        # per-component mean delta -> fraction worsened (guard metric)
        comp_sum = np.bincount(comp_codes, weights=delta, minlength=n_components)
        frac_worse = float((comp_sum > 0).mean())
        positive = c_row[c_row > 0]
        rows.append({
            "window_months": months,
            "shrinkage_k": k,
            "factor_cap": cap_label(cap),
            "eval_rows": int(len(evalf)),
            "eval_components": n_components,
            "raw_mae": round(raw_mae, 6),
            "delta_mae": round(float(delta.mean()), 6),
            "ci_lo": ci[0], "ci_med": ci[1], "ci_hi": ci[2],
            "vw_delta_mae": round(
                float((sold * abs_cal).sum() / sold.sum()) - vw_raw, 6),
            "worst_row_delta": round(float(delta.max()), 6),
            "worst50_mean_delta": round(
                float(np.sort(delta)[-min(TAIL_ROWS, len(delta)):].mean()), 6),
            "rows_delta_gt50": int((delta > 50).sum()),
            "max_abs_log_c": round(
                float(np.abs(np.log(positive)).max()), 6) if len(positive)
                else float("inf"),
            "zero_factors": int((c_row <= 0).sum()),
            "frac_components_worsened": round(frac_worse, 6),
        })
    results = pd.DataFrame(rows, columns=RESULT_COLUMNS).sort_values(
        "delta_mae", kind="stable"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"results_{tag}.csv"
    results.to_csv(results_path, index=False)

    print(f"\nresults ({results_path}); sorted by delta_mae "
          "(calibrated - raw, negative = calibration helps):")
    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.max_rows", None):
        print(results.to_string(index=False,
                                float_format=lambda x: f"{x:.4f}"))
    print("\nGUARD OK: no test-window row read (date < "
          f"{TEST_GUARD.date()} filter + cutoff check); all {n_fits} fits "
          "cutoff-legal; bootstrap seed 42 via compare.day_bootstrap_ci")


if __name__ == "__main__":
    main()
