#!/usr/bin/env python3
"""Cross-iteration ladder comparison (derived layer — never retrains).

Usage (from the repo root):
    python3 src/gradient-boosting/compare.py
    python3 src/gradient-boosting/compare.py --iterations 1 2 3
    python3 src/gradient-boosting/compare.py --models-root tmp/ladder-test

Joins the raw per-iteration artifacts written once by train.py/score.py
(``iterN/predictions.csv`` + ``iterN/run.json``) across ladder iterations into
the paper's Table 1, written under the models root (default
``data/models/gradient-boosting/``):

- ``ladder.csv`` / ``ladder.json`` — one row per iteration (same rows; JSON is
  a list of objects, CSV writes empty cells for missing values);
- ``ladder_component_deltas.csv`` — per-component paired ΔMAE for each
  consecutive iteration pair (header-only if fewer than two iterations).

Everything here is a pure function of the stored raw artifacts: deriving new
views from stored predictions is post-hoc analysis, not model selection, so
this script can be re-run freely without touching any frozen model.

Ladder row definitions ("ladder.csv"):

- ``iteration`` — ladder iteration N (directory ``iterN``);
- ``features_added`` / ``n_features`` — from the append-only registry
  (``features.FEATURE_SETS``); empty if the iteration is not registered;
- ``trees_trained``, ``best_iteration`` — provenance from the nested
  ``run.json`` blocks ``training.trees_trained`` /
  ``training.best_iteration``; ``fit_duration_seconds`` from
  ``timing.fit_duration_seconds``; ``model_size_bytes`` top-level (empty cell
  when the key or block is missing rather than crashing);
- ``test_rows``, ``test_mae``, ``test_rmse`` — over the stored test rows
  (MAE from ``abs_err``, RMSE from ``sq_err``);
- ``mean_rel_mae`` — unweighted mean over components of the component's mean
  ``rel_err``;
- ``volume_weighted_mae`` — sum(sold * abs_err) / sum(sold);
- ``mae_ci95_lo/med/hi`` — day-block bootstrap (1000 resamples, unit = test
  days, seed 42, same scheme as train.py) percentile [2.5, 50, 97.5] of MAE;
- ``win_vs_b1`` / ``win_vs_b2`` — fraction of components with >= 10 test rows
  whose model MAE is below the B1/B2 MAE (empty if no component qualifies);
- ``unseen_mae`` — MAE over rows with ``seen_in_training`` falsy;
- ``first_occurrence_mae`` — MAE over rows with ``seen_in_training`` falsy
  AND ``has_history == 0``;
- ``delta_mae_vs_prev`` / ``delta_vw_mae_vs_prev`` — this iteration's
  test_mae / volume_weighted_mae minus iteration N-1's (empty for the first
  iteration in the run).

``--suffix`` (hyperparameter re-baseline) reads a parallel ladder of suffixed model dirs
(``iterN-v2/`` — the config-v2 re-baseline rerun) and writes its own ladder
files (``ladder-v2.csv`` etc.), so the v1 and v2 ladders can be reported
side by side without touching the canonical artifacts.

Scoring-layer suffix ladder (``--suffix -calibrated``, and a candidate on a
parallel config ladder via ``-v2-calibrated``; ADR 0002): the calibration
refit of a candidate model is its own row (``iterN-calibrated/`` —
``score.py --iteration 5 --base-iteration N``), so the trained row
``iterN/`` keeps its raw predictions. Such a row records
``base_iteration: N`` — the trained row it isolates — and therefore pairs
against that row under the ladder's prefix suffix (``iterN`` for
``-calibrated``, ``iterN-v2`` for ``-v2-calibrated``), which the
scoring-layer ladder does not load: ``main`` reads that base frame for the
paired delta only (the suffixed row stays the only output row). Existing
canonical and ``-v2`` runs are unaffected (a ``-v2`` calibration row records
a base with a different number, e.g. iter5-v2 -> 2, which the suffixed run
does load).

Paired iteration-over-iteration analysis: for each consecutive pair
(N-1, N) the predictions frames are inner-joined on
``(date, location, component)``. The frozen protocol guarantees every
iteration scores the same test rows, so the join must be lossless in both
directions; a test-row-set mismatch between consecutive iterations is a
protocol violation and aborts with an error instead of silently misaligning
rows. On the paired rows we report per-component ΔMAE (component-level MAE
of N minus MAE of N-1) and a paired day-block bootstrap on the per-row
absolute-error difference, whose CI lands in the ladder row as
``delta_mae_ci95_lo/med/hi`` (empty for the first iteration).

Exception — ``PAIRED_BASE``: the scoring-layer calibration iteration (5)
is paired against its frozen base iteration (3), not its numeric
predecessor (4) — the iter5 - iter3 delta isolates the calibration effect
on identical test rows; the recorded base shows up in the ladder as
``paired_base_iteration`` (filled for every paired row — equals N-1 for the
plain consecutive pairs).
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_SETS
from slices import seen_unseen_masks

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_ROOT = REPO_ROOT / "data" / "models" / "gradient-boosting"

# join key of predictions.csv across iterations (protocol: same test rows)
JOIN_KEYS = ["date", "location", "component"]

# predictions.csv column contract (mirrors train.py's
# PREDICTION_COLUMNS — compared, not imported, so a contract break in a
# sibling module cannot silently change what this layer reads)
PREDICTION_COLUMNS = [
    "date", "cutoff", "location", "component", "weekday", "veg",
    "sold", "pred", "b1", "b2", "norm", "has_history", "seen_in_training",
    "err", "abs_err", "sq_err", "rel_err",
    "err_b1", "abs_err_b1", "sq_err_b1",
    "err_b2", "abs_err_b2", "sq_err_b2",
]

# bootstrap protocol (same as train.py): resample test days with
# replacement, 1000 resamples, seed 42
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 42
CI_PERCENTILES = [2.5, 50.0, 97.5]

# win fractions are computed over components with at least this many test rows
WIN_MIN_TEST_ROWS = 10

# iterations paired against a non-numeric-predecessor base (see module
# docstring): the scoring-layer calibration iteration compares against its
# frozen base iteration, so the paired delta isolates the calibration effect
# (iter4 in between was an honest null, but 5 - 4 would mix its shift in)
# Fallback only: a calibration row's run.json records its actual base
# iteration (score.py --base-iteration, e.g. the re-based iter5-v2 on
# iter2-v2), and that recorded base takes precedence.
PAIRED_BASE = {5: 3}

LADDER_COLUMNS = [
    "iteration", "features_added", "n_features", "trees_trained",
    "best_iteration", "fit_duration_seconds", "model_size_bytes",
    "test_rows", "test_mae", "test_rmse", "mean_rel_mae",
    "volume_weighted_mae", "mae_ci95_lo", "mae_ci95_med", "mae_ci95_hi",
    "win_vs_b1", "win_vs_b2", "unseen_mae", "first_occurrence_mae",
    "delta_mae_vs_prev", "delta_vw_mae_vs_prev",
    "delta_mae_ci95_lo", "delta_mae_ci95_med", "delta_mae_ci95_hi",
    "paired_base_iteration",
]

DELTA_COLUMNS = ["iteration", "component", "rows", "mae_prev", "mae", "delta_mae"]


def scoring_layer_base_suffix(suffix: str):
    """Base-row suffix of a scoring-layer ladder suffix (ADR 0002).

    ``-calibrated`` -> ``''`` (pair against the canonical ``iterN`` row);
    ``-v2-calibrated`` -> ``'-v2'`` (pair against the ``iterN-v2`` row); any
    other ladder suffix (canonical ``''``, config ladder ``-v2``) -> None —
    not a scoring-layer ladder.
    """
    tail = "-calibrated"
    if suffix.endswith(tail):
        return suffix[: -len(tail)]
    return None


def discover_iterations(models_root: Path, suffix: str = "") -> list[int]:
    """All iterN/ (or iterN<suffix>/) dirs with predictions.csv."""
    found = []
    pattern = rf"iter(\d+){re.escape(suffix)}" if suffix else r"iter(\d+)"
    for pred in models_root.glob("iter*/predictions.csv"):
        m = re.fullmatch(pattern, pred.parent.name)
        if m:
            found.append(int(m.group(1)))
    if not found:
        raise SystemExit(
            f"no iterN/predictions.csv found under {models_root}; "
            f"pass --iterations N [M ...] explicitly"
        )
    return sorted(set(found))


def load_predictions(models_root: Path, iteration: int,
                     suffix: str = "") -> pd.DataFrame:
    path = models_root / f"iter{iteration}{suffix}" / "predictions.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path} (train.py/score.py writes it)")
    df = pd.read_csv(path)
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{path}: missing prediction columns {missing} "
            f"(contract: {PREDICTION_COLUMNS})"
        )
    return df


def load_run_json(models_root: Path, iteration: int,
                  suffix: str = "") -> dict:
    """run.json provenance; missing file/keys -> empty, never a crash."""
    path = models_root / f"iter{iteration}{suffix}" / "run.json"
    if not path.is_file():
        print(f"warning: {path} not found; provenance cells stay empty",
              file=sys.stderr)
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"warning: cannot read {path} ({exc}); provenance cells "
              f"stay empty", file=sys.stderr)
        return {}
    if not isinstance(run, dict):
        print(f"warning: {path} is not a JSON object; provenance cells "
              f"stay empty", file=sys.stderr)
        return {}
    return run


def per_component_table(df: pd.DataFrame) -> pd.DataFrame:
    """Component-level MAE / mean rel_err / baseline MAEs (train.py math)."""
    return df.groupby("component").agg(
        test_rows=("abs_err", "size"),
        mae=("abs_err", "mean"),
        rel_mae=("rel_err", "mean"),
        mae_b1=("abs_err_b1", "mean"),
        mae_b2=("abs_err_b2", "mean"),
    )


def win_fractions(per: pd.DataFrame) -> tuple:
    """(vs B1, vs B2) win fractions over components with >= 10 test rows.

    Empty (None, None) when no component qualifies.
    """
    sub = per[per["test_rows"] >= WIN_MIN_TEST_ROWS]
    if sub.empty:
        return None, None
    return (
        float((sub["mae"] < sub["mae_b1"]).mean()),
        float((sub["mae"] < sub["mae_b2"]).mean()),
    )


def day_bootstrap_ci(df: pd.DataFrame, values) -> list:
    """Percentile CI [2.5, 50, 97.5] of the mean of ``values`` under a
    day-block bootstrap (port of train.py's scheme: rows of one test day are
    contiguous after a stable date sort; resample whole days with replacement).

    ``values`` must be row-aligned with ``df``. Returns None for an empty
    frame.
    """
    if len(df) == 0:
        return None
    codes = pd.factorize(df["date"], sort=True)[0]  # aligned with df rows
    order = np.argsort(codes, kind="stable")  # rows of one day contiguous
    v = np.asarray(values, dtype="float64")[order]
    c = codes[order]
    n_days = int(c.max()) + 1
    boundaries = np.flatnonzero(np.diff(c) != 0) + 1
    starts_ix = np.concatenate(([0], boundaries))
    ends_ix = np.concatenate((boundaries, [len(c)]))
    day_slices = [np.arange(starts_ix[k], ends_ix[k]) for k in range(n_days)]

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    stats = np.empty(BOOTSTRAP_SAMPLES)
    for b in range(BOOTSTRAP_SAMPLES):
        idx = np.concatenate(
            [day_slices[d] for d in rng.integers(0, n_days, size=n_days)]
        )
        stats[b] = v[idx].mean()
    lo, med, hi = np.percentile(stats, CI_PERCENTILES)
    # rounded to 4 decimals, same convention as train.py's bootstrap CIs
    return [round(float(lo), 4), round(float(med), 4), round(float(hi), 4)]


def iteration_row(iteration: int, df: pd.DataFrame, run: dict) -> dict:
    """One ladder row's per-iteration metrics (deltas filled in later)."""
    per = per_component_table(df)
    sold = df["sold"].to_numpy(dtype="float64")
    abs_err = df["abs_err"].to_numpy(dtype="float64")
    mae_ci = day_bootstrap_ci(df, abs_err)
    win_b1, win_b2 = win_fractions(per)

    # shared protocol slice masks (slices.py — same definitions as seeds.py)
    masks = seen_unseen_masks(df)
    unseen = masks["unseen_first"] | masks["unseen_later"]
    unseen_first = masks["unseen_first"]

    training = run.get("training") or {}
    timing = run.get("timing") or {}
    spec = FEATURE_SETS.get(iteration)
    return {
        "iteration": iteration,
        "features_added": spec["description"] if spec else None,
        "n_features": len(spec["columns"]) if spec else None,
        "trees_trained": training.get("trees_trained"),
        "best_iteration": training.get("best_iteration"),
        "fit_duration_seconds": timing.get("fit_duration_seconds"),
        "model_size_bytes": run.get("model_size_bytes"),
        "test_rows": int(len(df)),
        "test_mae": float(abs_err.mean()),
        "test_rmse": float(np.sqrt(df["sq_err"].mean())),
        "mean_rel_mae": float(per["rel_mae"].mean()),
        "volume_weighted_mae": float((sold * abs_err).sum() / sold.sum()),
        "mae_ci95_lo": mae_ci[0],
        "mae_ci95_med": mae_ci[1],
        "mae_ci95_hi": mae_ci[2],
        "win_vs_b1": win_b1,
        "win_vs_b2": win_b2,
        "unseen_mae": float(abs_err[unseen].mean()) if unseen.any() else None,
        "first_occurrence_mae": (
            float(abs_err[unseen_first].mean()) if unseen_first.any() else None
        ),
        "delta_mae_vs_prev": None,
        "delta_vw_mae_vs_prev": None,
        "delta_mae_ci95_lo": None,
        "delta_mae_ci95_med": None,
        "delta_mae_ci95_hi": None,
        "paired_base_iteration": None,
    }


def paired_analysis(prev_iter: int, prev: pd.DataFrame,
                     cur_iter: int, cur: pd.DataFrame) -> tuple:
    """Paired N-1 -> N comparison on the (identical) test rows.

    Returns (per-component delta table, paired ΔMAE bootstrap CI). Raises
    SystemExit on a test-row-set mismatch — the protocol guarantees the same
    test rows every iteration, so a mismatch means something is wrong upstream
    and must not be silently misaligned.
    """
    cols = JOIN_KEYS + ["abs_err"]
    merged = cur[cols].merge(
        prev[cols], on=JOIN_KEYS, how="inner", suffixes=("", "_prev")
    )
    if len(merged) != len(cur) or len(merged) != len(prev):
        raise SystemExit(
            f"protocol violation: paired analysis requires identical "
            f"test-row sets, but iteration {prev_iter} has {len(prev)} "
            f"rows and iteration {cur_iter} has {len(cur)} rows "
            f"(inner join on {JOIN_KEYS} matched {len(merged)}); "
            f"refusing to misalign rows"
        )

    per = merged.groupby("component").agg(
        rows=("abs_err", "size"),
        mae_prev=("abs_err_prev", "mean"),
        mae=("abs_err", "mean"),
    ).reset_index()
    per["delta_mae"] = per["mae"] - per["mae_prev"]

    diff = (merged["abs_err"] - merged["abs_err_prev"]).to_numpy("float64")
    ci = day_bootstrap_ci(merged, diff)
    return per, ci


def write_csv(path: Path, columns: list, rows: list) -> None:
    """CSV with empty cells for missing values (None -> '')."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for row in rows:
            w.writerow(["" if row.get(c) is None else row[c] for c in columns])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--iterations", nargs="+", type=int, metavar="N", default=None,
        help="ladder iterations to compare, space-separated (e.g. "
             "--iterations 1 2 3); default: auto-discover every iterN/ "
             "under the models root that contains predictions.csv",
    )
    ap.add_argument(
        "--models-root", default=str(DEFAULT_MODELS_ROOT),
        help=f"models root holding iterN/ dirs and receiving the ladder "
             f"outputs (default: {DEFAULT_MODELS_ROOT})",
    )
    ap.add_argument(
        "--suffix", default="",
        help="read iterN<suffix>/ dirs and write ladder<suffix>.* instead "
             "of the canonical iterN/ dirs and ladder.* (hyperparameter re-baseline: e.g. "
             "--suffix -v2 for the config-v2 re-baseline ladder; ADR 0002: "
             "--suffix -calibrated for the scoring-layer calibration rows, "
             "paired against their canonical base rows; default: none, the "
             "canonical ladder)",
    )
    args = ap.parse_args()

    models_root = Path(args.models_root)
    if not models_root.is_absolute():
        models_root = REPO_ROOT / models_root

    # a ``-calibrated`` suffix ladder holds scoring-layer rows (ADR 0002):
    # their paired base row lives under the prefix suffix of the same ladder
    # (``iterN`` for ``-calibrated``, ``iterN-v2`` for ``-v2-calibrated``)
    calibration_suffix = scoring_layer_base_suffix(args.suffix)

    if args.iterations:
        iterations = sorted(set(args.iterations))
        if not iterations:
            raise SystemExit("no iterations given")
    else:
        iterations = discover_iterations(models_root, args.suffix)

    preds, runs = {}, {}
    for n in iterations:
        preds[n] = load_predictions(models_root, n, args.suffix)
        runs[n] = load_run_json(models_root, n, args.suffix)

    # two passes: every row is built first, then the paired deltas — a
    # row's recorded pairing base may come LATER in the sorted iteration
    # order (e.g. the v2 ladder [2, 4, 5]: iter4-v2 pairs against 5,
    # iter5-v2 against 2), so deltas must not depend on processing order
    rows = [iteration_row(n, preds[n], runs[n]) for n in iterations]
    rows_by_iter = {n: row for n, row in zip(iterations, rows)}
    delta_rows = []
    for i, n in enumerate(iterations):
        row = rows_by_iter[n]
        if i == 0 and n not in PAIRED_BASE and "base_iteration" not in runs[n] \
                and "ladder_paired_base" not in runs[n]:
            continue
        # pairing resolution, most specific first: a self-calibrated row
        # records its ladder pairing base (score.py --ladder-paired-base,
        # e.g. iter4-v2 -> 5), a calibration row records the frozen base
        # model it calibrates (score.py --base-iteration, e.g. iter5-v2 ->
        # 2); PAIRED_BASE is the legacy fallback, the previous iteration
        # the default
        recorded = runs[n].get(
            "ladder_paired_base", runs[n].get("base_iteration")
        )
        base = (
            int(recorded) if recorded is not None
            else PAIRED_BASE.get(n, iterations[i - 1])
        )
        # a scoring-layer row (``-calibrated`` suffix ladder, ADR 0002)
        # records the base model it calibrates; the scoring-layer ladder does
        # not load that trained row — read it from the prefix-suffix ladder
        # for the paired delta only
        if calibration_suffix is not None and recorded is not None:
            base_preds = load_predictions(models_root, base, calibration_suffix)
            base_run = load_run_json(models_root, base, calibration_suffix)
            base_row = iteration_row(base, base_preds, base_run)
        elif base in preds:
            base_preds = preds[base]
            base_row = rows_by_iter[base]
        else:
            raise SystemExit(
                f"iteration {n} is paired against iteration {base} "
                f"(recorded pairing base), but iteration {base} was not "
                f"loaded; pass --iterations ... {base} {n}"
            )
        per, ci = paired_analysis(base, base_preds, n, preds[n])
        per.insert(0, "iteration", n)
        delta_rows.extend(per.to_dict("records"))
        row["delta_mae_vs_prev"] = row["test_mae"] - base_row["test_mae"]
        row["delta_vw_mae_vs_prev"] = (
            row["volume_weighted_mae"] - base_row["volume_weighted_mae"]
        )
        row["delta_mae_ci95_lo"], row["delta_mae_ci95_med"], \
            row["delta_mae_ci95_hi"] = ci
        row["paired_base_iteration"] = base

    ladder_csv = models_root / f"ladder{args.suffix}.csv"
    ladder_json = models_root / f"ladder{args.suffix}.json"
    deltas_csv = models_root / f"ladder_component_deltas{args.suffix}.csv"

    models_root.mkdir(parents=True, exist_ok=True)
    write_csv(ladder_csv, LADDER_COLUMNS, rows)
    with open(ladder_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    # header-only artifact when there are no consecutive pairs
    write_csv(deltas_csv, DELTA_COLUMNS, delta_rows)

    print(f"ladder:       {ladder_csv}")
    print(f"ladder (json): {ladder_json}")
    print(f"deltas:       {deltas_csv}")
    for row in rows:
        line = (
            f"iter {row['iteration']}: rows {row['test_rows']}, "
            f"MAE {row['test_mae']:.4f} "
            f"[{row['mae_ci95_lo']:.4f}, {row['mae_ci95_hi']:.4f}], "
            f"vw-MAE {row['volume_weighted_mae']:.4f}"
        )
        if row["delta_mae_vs_prev"] is not None:
            base = row["paired_base_iteration"]
            base_suffix = (
                calibration_suffix
                if calibration_suffix is not None
                else args.suffix
            )
            base_label = f"iter{base}{base_suffix}"
            ref = (
                "vs prev"
                if base_label == f"iter{row['iteration'] - 1}"
                else f"vs {base_label}"
            )
            line += (
                f", ΔMAE {ref} {row['delta_mae_vs_prev']:+.4f} "
                f"[{row['delta_mae_ci95_lo']:.4f}, "
                f"{row['delta_mae_ci95_hi']:.4f}]"
            )
        print(line)


if __name__ == "__main__":
    main()
