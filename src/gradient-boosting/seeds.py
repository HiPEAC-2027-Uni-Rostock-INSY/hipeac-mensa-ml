#!/usr/bin/env python3
"""Seed-variance aggregation over the ladder (derived layer — never retrains).

Usage (from the repo root):
    python3 src/gradient-boosting/seeds.py --iterations 1 2 3 4 --seeds 42 1 2 3 4
    python3 src/gradient-boosting/seeds.py --iterations 1 2 3 4 --seeds 42 1 2 3 --suffix -v2

Expects one trained model per (iteration, seed): the canonical ``iterN/`` dirs
hold the seed-42 artifacts (reused unchanged), every other seed lives in
``iterN-seedS/`` (written by ``train.py --iteration N --seed S --model-dir
data/models/gradient-boosting/iterN-seedS``). Writes ``seeds.csv`` +
``seeds.json`` under the models root. ``--suffix`` (hyperparameter re-baseline) reads a parallel
ladder of suffixed dirs (``iterN-v2/`` + ``iterN-v2-seedS/`` — the config-v2
re-baseline) and writes ``seeds<suffix>.csv`` / ``seeds<suffix>.json``, so
the v2 ladder's seed verdicts land next to the seed-variance study's without touching them.

What it computes:

- per iteration: mean / std / min / max over seeds of the headline metrics
  (overall MAE, RMSE, volume-weighted MAE, mean + median component
  rel-MAE) and of every protocol slice MAE (shared masks from ``slices.py``);
- per iteration pair: the distribution of the seed-paired ΔMAEs (seed s of
  the row minus seed s of its base) plus a **two-level bootstrap** — resample
  seeds with replacement, then day blocks within the (seed × day) grid —
  giving one CI that covers both training-seed noise and test-sampling
  noise. The base mirrors compare.py's resolution: a row's run.json-recorded
  pairing base (``ladder_paired_base`` for self-calibrated rows, e.g.
  iter4-v2 -> 5; ``base_iteration`` for calibration rows, e.g. iter5-v2 -> 2)
  wins over the previous iteration in the sorted list. The day-block unit and the resampling constants are
  reused from ``compare.py``'s scheme; the seed level extends it.
- per iteration: the **seed-averaged ensemble** (mean of the seeds'
  predictions) as a by-product — a "free" variance reduction. It is *not*
  comparable to single-seed ladder rows and is reported in its own block.

Slice masks come from ``slices.py`` (lifted from iter4's slice_analysis.py) so
seeds.py, compare.py and later plans all slice identically.

Bootstrap protocol: TWO_LEVEL_RESAMPLES resamples, seed 42 (both fixed, same
convention as compare.py), percentile [2.5, 50, 97.5]. The day resample is
shared across the picked seeds of one resample (seeds and days are crossed
independently). Std is the sample std (ddof=1) over seeds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare import (
    BOOTSTRAP_SEED,
    CI_PERCENTILES,
    DEFAULT_MODELS_ROOT,
    JOIN_KEYS,
    PREDICTION_COLUMNS,
    REPO_ROOT,
    write_csv,
)
from gbcalendar import load_semesterstatus
from slices import SLICE_ORDER, slice_masks

CANONICAL_SEED = 42  # the protocol seed; its artifacts are iterN/ itself
TWO_LEVEL_RESAMPLES = 2000
STD_DDOF = 1

# headline metric order (slice metrics follow, in SLICE_ORDER)
METRIC_ORDER = ["mae", "rmse", "vw_mae", "mean_rel_mae", "median_rel_mae"]

SEEDS_COLUMNS = [
    "kind", "iteration", "pair", "metric",
    "mean", "std", "min", "max",
    "ci95_lo", "ci95_med", "ci95_hi", "n_seeds",
]


def seed_model_dir(models_root: Path, iteration: int, seed: int,
                    suffix: str = "") -> Path:
    """Model dir of (iteration, seed): canonical iterN<suffix>/ for
    seed 42, ``iterN<suffix>-seedS/`` for ablation seeds (train.py --seed
    layout; ``suffix`` = the hyperparameter re-baseline's parallel config ladder, e.g. ``-v2``)."""
    if seed == CANONICAL_SEED:
        return models_root / f"iter{iteration}{suffix}"
    return models_root / f"iter{iteration}{suffix}-seed{seed}"


def load_seed_predictions(models_root: Path, iteration: int,
                          seed: int, suffix: str = "") -> pd.DataFrame:
    """predictions.csv of one (iteration, seed) run, provenance-checked."""
    model_dir = seed_model_dir(models_root, iteration, seed, suffix)
    path = model_dir / "predictions.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path} (train.py --iteration {iteration} "
                         f"--seed {seed} --model-dir {model_dir} writes it)")
    df = pd.read_csv(path)
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing prediction columns {missing}")

    run_path = model_dir / "run.json"
    if run_path.is_file():
        with open(run_path, encoding="utf-8") as f:
            run = json.load(f)
        recorded = (run.get("hyperparameters") or {}).get("random_seed")
        if recorded is not None and int(recorded) != seed:
            raise SystemExit(
                f"{run_path}: records random_seed {recorded}, expected {seed} "
                f"— wrong model dir layout or a mislabeled run"
            )
    return df


def align_keys(reference: pd.DataFrame, df: pd.DataFrame, what: str) -> pd.DataFrame:
    """Return ``df`` reordered to ``reference``'s row order on JOIN_KEYS.

    The frozen protocol guarantees identical test rows in every run, so the
    join must be lossless in both directions; a mismatch is a protocol
    violation and aborts instead of silently misaligning rows.
    """
    if len(df) != len(reference):
        raise SystemExit(f"protocol violation: {what} has {len(df)} rows, "
                         f"expected {len(reference)}")
    if (df[JOIN_KEYS] == reference[JOIN_KEYS]).all().all():
        return df  # already row-aligned (the normal case)
    merged = df[JOIN_KEYS].reset_index().merge(
        reference[JOIN_KEYS].reset_index(), on=JOIN_KEYS,
        how="inner", suffixes=("", "_ref"),
    )
    if len(merged) != len(reference):
        raise SystemExit(f"protocol violation: {what} test rows do not match "
                         f"the reference frame's ({len(merged)} of "
                         f"{len(reference)} joined)")
    return df.iloc[merged["index"].to_numpy()].reset_index(drop=True)


def frame_metrics(df: pd.DataFrame, masks: dict) -> dict:
    """Headline + slice MAEs of one run's predictions frame."""
    abs_err = df["abs_err"].to_numpy(dtype="float64")
    sold = df["sold"].to_numpy(dtype="float64")
    rel = df.groupby("component")["rel_err"].mean()
    m = {
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(df["sq_err"].to_numpy(dtype="float64").mean())),
        "vw_mae": float((sold * abs_err).sum() / sold.sum()),
        "mean_rel_mae": float(rel.mean()),
        "median_rel_mae": float(rel.median()),
    }
    for name in SLICE_ORDER:
        mask = masks[name]
        m[f"slice_{name}_mae"] = (
            float(abs_err[mask].mean()) if mask.any() else None
        )
    return m


def over_seeds(values: dict) -> dict:
    """mean / std (ddof=1) / min / max over seeds, plus the per-seed values."""
    arr = np.asarray(list(values.values()), dtype="float64")
    out = {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=STD_DDOF)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "per_seed": {str(s): round(float(v), 4)
                     for s, v in values.items()},
    }
    return out


def two_level_ci(per_seed_diffs: list, dates: np.ndarray,
                 resamples: int = TWO_LEVEL_RESAMPLES,
                 seed: int = BOOTSTRAP_SEED) -> list | None:
    """Two-level bootstrap CI95 of the mean per-row diff (seed × day grid).

    ``per_seed_diffs`` holds one aligned diff array per seed. Per resample:
    draw the seeds with replacement and the day blocks with replacement
    (independently — the day resample is crossed with the picked seeds), then
    average the picked seeds' day-resample means. Same day-block unit and
    constants as compare.py's ``day_bootstrap_ci``.
    """
    if not per_seed_diffs:
        return None
    day_codes = pd.factorize(dates, sort=True)[0]
    n_days = int(day_codes.max()) + 1
    n_seeds = len(per_seed_diffs)
    day_sum = np.stack([
        np.bincount(day_codes, weights=d, minlength=n_days)
        for d in per_seed_diffs
    ])
    day_cnt = np.bincount(day_codes, minlength=n_days).astype("float64")

    rng = np.random.default_rng(seed)
    stats = np.empty(resamples)
    for b in range(resamples):
        w = np.bincount(rng.integers(0, n_days, n_days),
                        minlength=n_days).astype("float64")
        cnt = w @ day_cnt
        picks = rng.integers(0, n_seeds, n_seeds)
        stats[b] = (day_sum[picks] @ w / cnt).mean()
    lo, med, hi = np.percentile(stats, CI_PERCENTILES)
    return [round(float(x), 4) for x in (lo, med, hi)]


def pair_delta_analysis(prev: dict, cur: dict, seeds: list,
                        masks: dict) -> dict:
    """Seed-paired ΔMAE distribution + two-level CI per slice, for one pair.

    ``prev``/``cur`` map seed -> predictions frame (row-aligned on JOIN_KEYS).
    Metrics: ``overall`` plus one entry per protocol slice.
    """
    diffs = {s: (cur[s]["abs_err"].to_numpy(dtype="float64")
                 - prev[s]["abs_err"].to_numpy(dtype="float64"))
             for s in seeds}
    dates = cur[seeds[0]]["date"].to_numpy()

    out = {}
    for name in ("overall",) + SLICE_ORDER:
        mask = None if name == "overall" else masks[name]
        vals = {}
        for s in seeds:
            d = diffs[s] if mask is None else diffs[s][mask]
            vals[s] = float(d.mean()) if len(d) else None
        if all(v is None for v in vals.values()):
            out[name] = None
            continue
        rows = [d for d in ([diffs[s] if mask is None else diffs[s][mask]
                             for s in seeds]) if len(d)]
        dmask_dates = dates if mask is None else dates[mask]
        out[name] = {
            "delta_mean": round(float(np.mean([v for v in vals.values()
                                               if v is not None])), 4),
            "delta_std": round(float(np.std([v for v in vals.values()
                                             if v is not None],
                                            ddof=STD_DDOF)), 4),
            "per_seed": {str(s): (round(v, 4) if v is not None else None)
                         for s, v in vals.items()},
            "two_level_ci95": two_level_ci(rows, dmask_dates),
        }
    return out


def ensemble_metrics(preds: dict, seeds: list, masks: dict) -> dict:
    """Metrics of the seed-averaged ensemble (mean of the seeds' predictions).

    Reported in its own block only — never against single-seed ladder rows.
    """
    sold = preds[seeds[0]]["sold"].to_numpy(dtype="float64")
    ens_pred = np.mean(
        [preds[s]["pred"].to_numpy(dtype="float64") for s in seeds], axis=0
    )
    err = ens_pred - sold
    abs_err = np.abs(err)
    m = {
        "mae": round(float(abs_err.mean()), 4),
        "rmse": round(float(np.sqrt((err ** 2).mean())), 4),
        "vw_mae": round(float((sold * abs_err).sum() / sold.sum()), 4),
    }
    for name in SLICE_ORDER:
        mask = masks[name]
        m[f"slice_{name}_mae"] = (
            round(float(abs_err[mask].mean()), 4) if mask.any() else None
        )
    return m


def sig(ci: list | None) -> str:
    """Significance tag under the rule: two-level CI95 excludes 0."""
    if ci is None:
        return "n/a"
    return "SIG" if (ci[0] > 0 or ci[2] < 0) else "n.s."


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--iterations", nargs="+", type=int, metavar="N",
        default=[1, 2, 3, 4],
        help="ladder iterations to aggregate, space-separated "
             "(default: 1 2 3 4)",
    )
    ap.add_argument(
        "--seeds", nargs="+", type=int, metavar="S",
        default=[CANONICAL_SEED, 1, 2, 3, 4],
        help="seeds to aggregate, space-separated (42 = the canonical runs; "
             "default: 42 1 2 3 4)",
    )
    ap.add_argument(
        "--models-root", default=str(DEFAULT_MODELS_ROOT),
        help=f"models root holding the iterN/ and iterN-seedS/ dirs and "
             f"receiving seeds.csv/seeds.json (default: {DEFAULT_MODELS_ROOT})",
    )
    ap.add_argument(
        "--suffix", default="",
        help="read iterN<suffix>/ + iterN<suffix>-seedS/ dirs and write "
             "seeds<suffix>.csv/json instead (the hyperparameter re-baseline's config-v2 ladder; "
             "default: the canonical dirs and seeds.csv/seeds.json)",
    )
    args = ap.parse_args()

    models_root = Path(args.models_root)
    if not models_root.is_absolute():
        models_root = REPO_ROOT / models_root
    iterations = sorted(set(args.iterations))
    seeds = list(dict.fromkeys(args.seeds))  # order-preserving dedupe
    if CANONICAL_SEED not in seeds:
        print(f"warning: canonical seed {CANONICAL_SEED} not in --seeds; "
              f"seed-42 artifacts (iterN/) will not be used", flush=True)

    # --- load every (iteration, seed) frame, aligned on the shared test rows
    calendar = load_semesterstatus()
    preds = {}  # iteration -> seed -> frame
    runs = {}  # iteration -> canonical dir's run.json ({} if absent)
    reference = None
    for it in iterations:
        preds[it] = {}
        run_path = (
            models_root / f"iter{it}{args.suffix}" / "run.json"
        )
        if run_path.is_file():
            with open(run_path, encoding="utf-8") as f:
                runs[it] = json.load(f)
        else:
            runs[it] = {}
        for s in seeds:
            df = load_seed_predictions(models_root, it, s, args.suffix)
            if reference is None:
                reference = df[JOIN_KEYS].reset_index(drop=True)
            df = align_keys(reference, df.reset_index(drop=True),
                            f"iteration {it} seed {s}")
            preds[it][s] = df
    masks = slice_masks(preds[iterations[0]][seeds[0]], calendar=calendar)

    # --- per-iteration seed stats + ensemble ---------------------------------
    csv_rows = []
    iter_blocks = []
    for it in iterations:
        metrics = {s: frame_metrics(preds[it][s], masks) for s in seeds}
        block = {
            "iteration": it,
            "n_seeds": len(seeds),
            "model_dirs": {str(s): str(seed_model_dir(models_root, it, s,
                                                       args.suffix))
                           for s in seeds},
            "metrics": {},
        }
        names = METRIC_ORDER + [f"slice_{n}_mae" for n in SLICE_ORDER]
        for name in names:
            vals = {s: metrics[s][name] for s in seeds
                    if metrics[s][name] is not None}
            if not vals:
                continue  # empty slice in every seed
            stats = over_seeds(vals)
            block["metrics"][name] = stats
            csv_rows.append({
                "kind": "seed_stats", "iteration": it, "pair": "",
                "metric": name, **stats, "n_seeds": len(seeds),
            })
        ens = ensemble_metrics(preds[it], seeds, masks)
        block["ensemble"] = ens
        for name, v in ens.items():
            if v is None:
                continue
            csv_rows.append({
                "kind": "ensemble", "iteration": it, "pair": "",
                "metric": name, "mean": v, "n_seeds": len(seeds),
            })
        iter_blocks.append(block)

    # --- paired seed-paired deltas + two-level bootstrap CIs ----------------
    # pairing mirrors compare.py's resolution: a row's run.json may record
    # its pairing base (ladder_paired_base for self-calibrated rows, e.g.
    # iter4-v2 -> 5; base_iteration for calibration rows, e.g. iter5-v2 ->
    # 2); without a record, the previous iteration in the sorted list is
    # the base (the historical consecutive-pair behavior)
    pair_blocks = []
    for i, cur_it in enumerate(iterations[1:], start=1):
        run = runs.get(cur_it, {})
        recorded = run.get(
            "ladder_paired_base", run.get("base_iteration")
        )
        prev_it = (
            int(recorded) if recorded is not None else iterations[i - 1]
        )
        if prev_it not in preds:
            raise SystemExit(
                f"iteration {cur_it} is paired against iteration "
                f"{prev_it} (recorded pairing base), but iteration "
                f"{prev_it} was not loaded; pass --iterations ... "
                f"{prev_it} {cur_it}"
            )
        analysis = pair_delta_analysis(
            preds[prev_it], preds[cur_it], seeds, masks
        )
        pair = f"{cur_it}->{prev_it}"
        pair_blocks.append({"pair": pair, "from": prev_it, "to": cur_it,
                            "metrics": analysis})
        for name in ("overall",) + SLICE_ORDER:
            entry = analysis[name]
            if entry is None:
                continue
            ci = entry["two_level_ci95"]
            csv_rows.append({
                "kind": "pair_delta", "iteration": cur_it, "pair": pair,
                "metric": name,
                "mean": entry["delta_mean"], "std": entry["delta_std"],
                "min": min(v for v in entry["per_seed"].values()
                           if v is not None),
                "max": max(v for v in entry["per_seed"].values()
                           if v is not None),
                "ci95_lo": ci[0] if ci else None,
                "ci95_med": ci[1] if ci else None,
                "ci95_hi": ci[2] if ci else None,
                "n_seeds": len(seeds),
            })

    # --- outputs ---------------------------------------------------------------
    result = {
        "protocol": {
            "suffix": args.suffix,
            "seeds": seeds,
            "canonical_seed": CANONICAL_SEED,
            "std_ddof": STD_DDOF,
            "two_level_bootstrap": {
                "resamples": TWO_LEVEL_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "unit": "seeds resampled with replacement, then test-day "
                        "blocks (independent crossing)",
                "percentiles": CI_PERCENTILES,
            },
            "slice_source": "slices.py (lifted from iter4 slice_analysis.py)",
        },
        "iterations": iter_blocks,
        "pairs": pair_blocks,
    }
    models_root.mkdir(parents=True, exist_ok=True)
    seeds_csv = models_root / f"seeds{args.suffix}.csv"
    seeds_json = models_root / f"seeds{args.suffix}.json"
    write_csv(seeds_csv, SEEDS_COLUMNS, csv_rows)
    with open(seeds_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # --- summary ----------------------------------------------------------------
    print(f"seeds:        {seeds_csv}")
    print(f"seeds (json): {seeds_json}")
    for block in iter_blocks:
        mae = block["metrics"].get("mae", {})
        print(f"iter {block['iteration']}: MAE {mae.get('mean'):.4f} "
              f"± {mae.get('std'):.4f} seed std "
              f"[min {mae.get('min')}, max {mae.get('max')}]; "
              f"ensemble MAE {block['ensemble']['mae']:.4f}")
    for pair in pair_blocks:
        print(f"pair {pair['pair']} (ΔMAE, seed-paired, two-level CI95):")
        for name in ("overall",) + SLICE_ORDER:
            entry = pair["metrics"][name]
            if entry is None:
                continue
            ci = entry["two_level_ci95"]
            print(f"  {name:14s} {entry['delta_mean']:+8.4f} "
                  f"[{ci[0]:+.4f}, {ci[2]:+.4f}] {sig(ci)}")


if __name__ == "__main__":
    main()
