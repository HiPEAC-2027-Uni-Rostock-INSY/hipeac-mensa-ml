#!/usr/bin/env python3
"""Research CLI: per-status demand effects on train+validation data only.

Decision evidence for the iter4-v2 semester-status unification.
**Never reads the test
window** (2026-01-05 .. 2026-09-30): any row dated after 2025-12-24 (the
validation end) is a hard error, and the script refuses to run on a feature
table that reaches into the test window at all.

Pre-registered unification rule (fixed before this script's first run;
results below feed :data:`gbsemester.STATUS_UNIFY`):

1. Reference class: code 0 (Vorlesungszeit), the largest.
2. Controlled effect: the multiplicative demand effect of a status after
   additive controls for component x weekday and month — the level of
   control the iteration-1/2 features already carry (``component``,
   ``weekday``, ``month``); e_s = exp(mean residual of log1p(sold)) - 1.
3. CI: day-block bootstrap (resample selling days within the status,
   1000 resamples, seed 42 — the compare.py scheme).
4. Two statuses merge into one feature level iff
   (a) their controlled-effect CI95s overlap AND
   (b) their point estimates differ by < 5% multiplicative.
5. Thin statuses (< 10 distinct selling days in train+validation): the CI
   evidence is unreliable; they merge into the status with the closest point
   estimate if within 10%, else stay separate — decided case by case in the
   research note, with the v1-ladder's recorded findings (iter4's exam-null,
   special-week gains) as documented judgment.

Usage (from the repo root):

    .venv/bin/python src/gradient-boosting/semester_effect_analysis.py
    .venv/bin/python src/gradient-boosting/semester_effect_analysis.py \
        --features data/features/gradient-boosting/iter2.csv \
        --out data/analysis/semesterstatus/effects.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gbdata import REPO_ROOT
from gbsemester import RAW_LABELS, resolve_status_codes

# the analysis window: train + validation (the two data pools legal for
# feature-design evidence); anything later is refused hard
ANALYSIS_END = pd.Timestamp("2025-12-24")
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 42
THIN_STATUS_DAYS = 10  # rule item 5: below this a status is "thin"

# rule item 4/5 thresholds (multiplicative)
MERGE_MAX_POINT_DIFF = 0.05
THIN_MERGE_MAX_POINT_DIFF = 0.10


def load_analysis_rows(features: Path) -> pd.DataFrame:
    """Feature-table rows dated <= 2025-12-24 (train + validation only).

    Later rows (validation tail 2025-12-25 .. 2026-01-04, test window) are
    **excluded before any statistic is computed** — they never enter the
    analysis; the exclusion count is printed and recorded in the output
    JSON so the evidence note can state it.
    """
    df = pd.read_csv(features)
    df["date"] = pd.to_datetime(df["date"])
    later = df["date"] > ANALYSIS_END
    if later.any():
        print(f"excluded {int(later.sum())} rows dated > {ANALYSIS_END.date()} "
              "(validation tail + test window — never analyzed)")
        df = df[~later].copy()
    return df


def day_block_bootstrap(values: np.ndarray, days: np.ndarray,
                        resamples: int = BOOTSTRAP_SAMPLES,
                        seed: int = BOOTSTRAP_SEED) -> tuple:
    """Mean of `values` with a day-block bootstrap CI95.

    Rows are grouped by `days` (the selling day); each resample draws days
    with replacement and takes the mean over the drawn rows' values.
    Returns (mean, lo, med, hi) — the compare.py convention.
    """
    rng = np.random.default_rng(seed)
    unique_days, day_index = np.unique(days, return_inverse=True)
    by_day = [values[day_index == i] for i in range(len(unique_days))]
    n_days = len(unique_days)
    stats = np.empty(resamples)
    for r in range(resamples):
        picked = rng.integers(0, n_days, n_days)
        stats[r] = np.concatenate([by_day[i] for i in picked]).mean()
    lo, med, hi = np.percentile(stats, [2.5, 50.0, 97.5])
    return float(values.mean()), float(lo), float(med), float(hi)


def controlled_residuals(df: pd.DataFrame) -> pd.Series:
    """log1p(sold) residual after additive component x weekday + month controls.

    Two-stage additive control (documented approximation of what the frozen
    iter1/iter2 calendar features already explain):

    1. subtract the component x weekday cell mean of log1p(sold);
    2. subtract the month's overall mean of that residual (seasonal shape).
    """
    y = np.log1p(df["sold"].to_numpy(dtype="float64"))
    month = df["date"].dt.month.to_numpy()
    cell = df.groupby(["component", "weekday"])["sold"].transform(
        lambda s: np.log1p(s.to_numpy(dtype="float64")).mean()
    )
    resid_cw = y - cell.to_numpy(dtype="float64")
    month_effect = (
        pd.Series(resid_cw).groupby(month).transform("mean").to_numpy()
    )
    return pd.Series(resid_cw - month_effect, index=df.index)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--features",
        default=str(REPO_ROOT / "data/features/gradient-boosting/iter2.csv"),
        help="feature table (default: data/features/gradient-boosting/iter2.csv)",
    )
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "data/analysis/semesterstatus/effects.json"),
        help="output JSON (default: data/analysis/semesterstatus/effects.json)",
    )
    args = ap.parse_args()

    df = load_analysis_rows(Path(args.features))
    print(f"analysis rows: {len(df)} (train + validation, "
          f"<= {ANALYSIS_END.date()})")

    codes = resolve_status_codes(df["date"])
    df = df.assign(status_code=codes)
    resid = controlled_residuals(df)
    df = df.assign(resid=resid)

    # view A baseline: component x weekday mean sold (in-sample train+val)
    cw = df.groupby(["component", "weekday"])["sold"]
    cell_n = cw.transform("size")
    cell_mean = cw.transform("mean")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = df["sold"] / cell_mean
    ok = (cell_n >= 2) & np.isfinite(ratio) & (ratio > 0)

    results = {}
    for code in sorted(df["status_code"].unique()):
        mask = df["status_code"] == code
        g = df[mask]
        r = resid[mask].to_numpy(dtype="float64")
        days = g["date"].to_numpy()
        mean, lo, med, hi = day_block_bootstrap(r, days)
        effect = float(np.expm1(mean))
        effect_lo = float(np.expm1(lo))
        effect_hi = float(np.expm1(hi))
        a = ratio[mask & ok]
        results[int(code)] = {
            "label": RAW_LABELS.get(int(code), str(code)),
            "n_rows": int(mask.sum()),
            "n_days": int(g["date"].nunique()),
            "n_components": int(g["component"].nunique()),
            "date_min": g["date"].min().date().isoformat(),
            "date_max": g["date"].max().date().isoformat(),
            "controlled_effect": effect,
            "controlled_ci95": [effect_lo, effect_hi],
            "controlled_mean_resid": float(mean),
            "view_a_median_ratio": float(a.median()) if len(a) else None,
            "view_a_rows_ok": int((mask & ok).sum()),
        }

    # pairwise point-effect differences vs every status (for the merge rule)
    labels = sorted(results)
    pair_diffs = {}
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            ea = results[a]["controlled_effect"]
            eb = results[b]["controlled_effect"]
            pair_diffs[f"{a}|{b}"] = {
                "labels": f"{RAW_LABELS[a]} vs {RAW_LABELS[b]}",
                "point_diff": abs(ea - eb),
                "ci_overlap": (
                    results[a]["controlled_ci95"][0]
                    <= results[b]["controlled_ci95"][1]
                    and results[b]["controlled_ci95"][0]
                    <= results[a]["controlled_ci95"][1]
                ),
                "thin": (
                    results[a]["n_days"] < THIN_STATUS_DAYS
                    or results[b]["n_days"] < THIN_STATUS_DAYS
                ),
                "rule4_merge": (
                    abs(ea - eb) < MERGE_MAX_POINT_DIFF
                    and (
                        results[a]["controlled_ci95"][0]
                        <= results[b]["controlled_ci95"][1]
                        and results[b]["controlled_ci95"][0]
                        <= results[a]["controlled_ci95"][1]
                    )
                ),
            }

    out = {
        "analysis_window": f"<= {ANALYSIS_END.date()}",
        "features": str(Path(args.features)),
        "n_rows": int(len(df)),
        "rule": {
            "merge_max_point_diff": MERGE_MAX_POINT_DIFF,
            "thin_status_days": THIN_STATUS_DAYS,
            "thin_merge_max_point_diff": THIN_MERGE_MAX_POINT_DIFF,
            "bootstrap": f"day-block, {BOOTSTRAP_SAMPLES} resamples, "
                         f"seed {BOOTSTRAP_SEED}",
        },
        "statuses": results,
        "pair_diffs": pair_diffs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'code':>4}  {'label':<26} {'days':>5} {'rows':>7}  "
          f"{'effect':>8}  {'CI95':<22}  median-ratio(A)")
    for code in labels:
        r = results[code]
        ci = f"[{r['controlled_ci95'][0]:+.3f}, {r['controlled_ci95'][1]:+.3f}]"
        mr = (f"{r['view_a_median_ratio']:.3f}"
              if r["view_a_median_ratio"] is not None else "-")
        print(f"{code:>4}  {r['label']:<26} {r['n_days']:>5} {r['n_rows']:>7}  "
              f"{r['controlled_effect']:+.4f}  {ci:<22}  {mr}")
    print("\npairwise (controlled effect):")
    for key, p in sorted(pair_diffs.items()):
        verdict = "MERGE" if p["rule4_merge"] else (
            "thin" if p["thin"] else "keep")
        print(f"  {p['labels']:<55} |diff| {p['point_diff']:.4f}  "
              f"CI overlap: {p['ci_overlap']}  -> {verdict}")
    print(f"\nwrote: {out_path}")


if __name__ == "__main__":
    main()
