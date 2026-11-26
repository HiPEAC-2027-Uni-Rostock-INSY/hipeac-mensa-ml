#!/usr/bin/env python3
"""Seed-robust comparison of two model dirs across seeds (derived layer).

Usage (from the repo root):

    python3 src/gradient-boosting/seeds_compare.py \\
        --base data/models/gradient-boosting/iter3 \\
        --candidate data/models/gradient-boosting/iter3-v2 \\
        --seeds 42 1 2 3

The hyperparameter re-baseline acceptance rule: "iter3-v2 vs iter3-v1 paired
ΔMAE on test, under the seed-variance study's significance rule" — i.e. the **two-level
(seed x day-block) bootstrap CI95 must exclude 0**. ``compare.py`` /
``ablation_compare.py`` only do the single-seed day-block CI;
``seeds.py`` pairs *consecutive ladder iterations* of one config. This
driver fills the remaining cell: two **model dirs** (any two dirs, e.g. the
same iteration under config v1 vs config v2), each with a seed run
``<dir>-seed<S>/`` for every seed S != 42 (the dir itself is seed 42,
``train.py --seed`` layout) — the exact machinery of ``seeds.py``
(``pair_delta_analysis``: seed-paired deltas + two-level CIs) applied to
the two dir families. It writes ``seed_compare_<base>_<candidate>.json``
next to them under the models root and prints the verdicts.

Never retrains: a pure function of the stored predictions.csv files.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from compare import DEFAULT_MODELS_ROOT, JOIN_KEYS, PREDICTION_COLUMNS, REPO_ROOT
from gbcalendar import load_semesterstatus
from seeds import (
    CANONICAL_SEED,
    frame_metrics,
    over_seeds,
    pair_delta_analysis,
    sig,
)
from slices import slice_masks

STD_DDOF = 1


def load_frame(model_dir: Path, seed: int, what: str) -> pd.DataFrame:
    """predictions.csv of one dir family member, provenance-checked."""
    path = model_dir / "predictions.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path} ({what})")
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
                f"{run_path}: records random_seed {recorded}, expected {seed}"
            )
    return df


def seed_dir(model_dir: Path, seed: int) -> Path:
    """Dir of (dir family, seed): the dir itself for 42, <dir>-seedS else."""
    if seed == CANONICAL_SEED:
        return model_dir
    return model_dir.parent / f"{model_dir.name}-seed{seed}"


def align(reference: pd.DataFrame, df: pd.DataFrame, what: str) -> pd.DataFrame:
    """Reorder ``df`` onto ``reference``'s row order (lossless join required)."""
    if len(df) != len(reference):
        raise SystemExit(f"protocol violation: {what} has {len(df)} rows, "
                         f"expected {len(reference)}")
    if (df[JOIN_KEYS] == reference[JOIN_KEYS]).all().all():
        return df
    merged = df[JOIN_KEYS].reset_index().merge(
        reference[JOIN_KEYS].reset_index(), on=JOIN_KEYS,
        how="inner", suffixes=("", "_ref"),
    )
    if len(merged) != len(reference):
        raise SystemExit(f"protocol violation: {what} test rows do not match "
                         f"the reference frame's ({len(merged)} of "
                         f"{len(reference)} joined)")
    return df.iloc[merged["index"].to_numpy()].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--base", required=True,
        help="base model dir (seed 42 = the dir itself; <dir>-seedS/ for "
             "the other seeds), e.g. data/models/gradient-boosting/iter3",
    )
    ap.add_argument(
        "--candidate", required=True,
        help="candidate model dir (same seed layout), e.g. "
             "data/models/gradient-boosting/iter3-v2",
    )
    ap.add_argument(
        "--seeds", nargs="+", type=int, metavar="S", required=True,
        help="seeds present in BOTH dir families (42 = the dirs themselves)",
    )
    ap.add_argument(
        "--models-root", default=str(DEFAULT_MODELS_ROOT),
        help=f"models root receiving the output JSON "
             f"(default: {DEFAULT_MODELS_ROOT})",
    )
    args = ap.parse_args()

    def resolve(raw: str) -> Path:
        path = Path(raw)
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path

    base_dir, cand_dir = resolve(args.base), resolve(args.candidate)
    models_root = Path(args.models_root)
    if not models_root.is_absolute():
        models_root = REPO_ROOT / models_root
    seeds = list(dict.fromkeys(args.seeds))
    if CANONICAL_SEED not in seeds:
        raise SystemExit(f"--seeds must include the canonical seed "
                         f"{CANONICAL_SEED} (the dirs themselves)")

    calendar = load_semesterstatus()
    reference = None

    def load_family(model_dir: Path, what: str) -> dict:
        nonlocal reference
        frames = {}
        for s in seeds:
            d = seed_dir(model_dir, s)
            df = load_frame(d, s, f"{what} seed {s}")
            if reference is None:
                reference = df[JOIN_KEYS].reset_index(drop=True)
            frames[s] = align(reference, df.reset_index(drop=True),
                             f"{what} seed {s}")
        return frames

    base = load_family(base_dir, base_dir.name)
    cand = load_family(cand_dir, cand_dir.name)
    masks = slice_masks(base[seeds[0]], calendar=calendar)

    # per-seed headline metrics + seed stats for both dirs
    metrics = {
        side: {s: frame_metrics(frames[s], masks) for s in seeds}
        for side, frames in ((base_dir.name, base), (cand_dir.name, cand))
    }
    seed_stats = {
        side: {name: over_seeds({s: metrics[side][s][name] for s in seeds})
               for name in ("mae", "rmse", "vw_mae", "mean_rel_mae")}
        for side in metrics
    }

    # the acceptance comparison: candidate - base, seed-paired, two-level CI
    delta = pair_delta_analysis(base, cand, seeds, masks)

    result = {
        "pinned_significance_rule": "two-level (seed x day-block) CI95 "
                                    "excludes 0 (seed-variance study)",
        "comparison": "candidate - base (paired per seed)",
        "seeds": seeds,
        "base": {"model_dir": str(base_dir), "n": len(seeds),
                 "metrics_over_seeds": seed_stats[base_dir.name]},
        "candidate": {"model_dir": str(cand_dir), "n": len(seeds),
                      "metrics_over_seeds": seed_stats[cand_dir.name]},
        "delta": delta,
        "sig": {name: sig(delta[name]["two_level_ci95"])
                for name in ("overall",) + tuple(delta.keys())},
    }
    out_path = models_root / (
        f"seed_compare_{base_dir.name}_{cand_dir.name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    for side in (base_dir.name, cand_dir.name):
        m = seed_stats[side]["mae"]
        print(f"{side}: MAE {m['mean']:.4f} ± {m['std']:.4f} over seeds "
              f"{m['per_seed']}")
    print(f"\n{cand_dir.name} − {base_dir.name} (ΔMAE, seed-paired, "
          f"two-level CI95):")
    for name, entry in delta.items():
        if entry is None:
            continue
        ci = entry["two_level_ci95"]
        print(f"  {name:26s} {entry['delta_mean']:+8.4f} "
              f"[{ci[0]:+.4f}, {ci[2]:+.4f}] {sig(ci)} "
              f"(per-seed {entry['per_seed']})")
    print(f"output: {out_path}")


if __name__ == "__main__":
    main()
