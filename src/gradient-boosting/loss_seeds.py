#!/usr/bin/env python3
"""Seed-robustness judging for the loss/target ablation (loss ablation, stage 2).

Usage (from the repo root):
    python3 src/gradient-boosting/loss_seeds.py --candidates log1p mae \
        --seeds 42 1 2 3

The loss ablation's two-stage rule (deferred in stage 1 until seed-variance study landed): run the
top-2 candidates over >= 3 seeds, then judge

1. the **log1p-vs-mae validation ordering** — per-seed
   ``validation.best_iteration_validation_mae`` (recorded by ``train.py``
   for every ablation run): does the stage-1 winner hold across seeds?
2. the **winner-vs-iter3 test delta under the seed-variance study's significance
   rule** — a two-level (seed x day-block) bootstrap CI95 must exclude 0
   (``seeds.py`` machinery, reused as-is).

Model-dir layout (all inside the loss ablation's own namespace):
- candidate, seed 42:   ``iter3-loss-<tag>/``            (stage-1 runs)
- candidate, seed S:     ``iter3-loss-<tag>-seed<S>/``    (this stage)
- base (iter3), seed 42: ``iter3/``                       (canonical)
- base (iter3), seed S:  ``iter3-seed<S>/``              (the seed-variance study's runs)

Writes ``loss_seeds.json`` under the models root.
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
from slices import SLICE_ORDER, slice_masks


def candidate_dir(models_root: Path, tag: str, seed: int) -> Path:
    if seed == CANONICAL_SEED:
        return models_root / f"iter3-loss-{tag}"
    return models_root / f"iter3-loss-{tag}-seed{seed}"


def base_dir(models_root: Path, seed: int) -> Path:
    if seed == CANONICAL_SEED:
        return models_root / "iter3"
    return models_root / f"iter3-seed{seed}"


def load_frame(model_dir: Path, seed: int, what: str) -> pd.DataFrame:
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


def load_validation_mae(model_dir: Path) -> float:
    with open(model_dir / "run.json", encoding="utf-8") as f:
        run = json.load(f)
    return float(run["validation"]["best_iteration_validation_mae"])


def align(reference: pd.DataFrame, df: pd.DataFrame, what: str) -> pd.DataFrame:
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
        "--candidates", nargs="+", required=True, metavar="TAG",
        help="candidate tags (model dirs iter3-loss-<tag>[-seed<S>]); the "
             "first is the stage-1 validation winner",
    )
    ap.add_argument(
        "--seeds", nargs="+", type=int, metavar="S",
        default=[CANONICAL_SEED, 1, 2, 3],
        help="seeds to judge (42 = the stage-1 runs; default: 42 1 2 3)",
    )
    ap.add_argument(
        "--models-root", default=str(DEFAULT_MODELS_ROOT),
        help=f"models root (default: {DEFAULT_MODELS_ROOT})",
    )
    args = ap.parse_args()

    models_root = Path(args.models_root)
    if not models_root.is_absolute():
        models_root = REPO_ROOT / models_root
    seeds = list(dict.fromkeys(args.seeds))
    tags = list(dict.fromkeys(args.candidates))

    calendar = load_semesterstatus()
    reference = None

    base = {}  # seed -> frame (iter3, seed-variance study seed layout)
    for s in seeds:
        df = load_frame(base_dir(models_root, s), s, f"iter3 seed {s}")
        if reference is None:
            reference = df[JOIN_KEYS].reset_index(drop=True)
        base[s] = align(reference, df.reset_index(drop=True),
                        f"iter3 seed {s}")

    cand = {}  # tag -> seed -> frame
    for tag in tags:
        cand[tag] = {}
        for s in seeds:
            d = candidate_dir(models_root, tag, s)
            df = load_frame(d, s, f"{tag} seed {s}")
            cand[tag][s] = align(reference, df.reset_index(drop=True),
                                 f"{tag} seed {s}")

    masks = slice_masks(base[seeds[0]], calendar=calendar)

    # --- 1. validation-MAE ordering across seeds (the selection metric) ----
    val = {tag: {str(s): load_validation_mae(candidate_dir(models_root, tag, s))
                 for s in seeds} for tag in tags}
    ordering = {
        tag: {**over_seeds({s: v for s, v in val[tag].items()}),
              "model_dirs": {str(s): str(candidate_dir(models_root, tag, s))
                             for s in seeds}}
        for tag in tags
    }
    winner, other = tags[0], tags[1]
    per_seed_wins = sum(
        1 for s in seeds if val[winner][str(s)] < val[other][str(s)]
    )
    val_diffs = {str(s): round(val[winner][str(s)] - val[other][str(s)], 4)
                 for s in seeds}

    # --- 2. test metrics per candidate over seeds + two-level CIs -----------
    metrics = {tag: {s: frame_metrics(cand[tag][s], masks) for s in seeds}
               for tag in tags}
    seed_stats = {
        tag: {name: over_seeds({s: metrics[tag][s][name] for s in seeds})
              for name in ("mae", "rmse", "vw_mae", "mean_rel_mae")}
        for tag in tags
    }

    vs_base = {
        tag: pair_delta_analysis(base, cand[tag], seeds, masks)
        for tag in tags
    }
    winner_vs_other = pair_delta_analysis(cand[other], cand[winner], seeds,
                                         masks)

    result = {
        "stage": "loss ablation seed robustness (top-2 x seeds)",
        "pinned_significance_rule": "two-level (seed x day-block) CI95 "
                                    "excludes 0 (seed-variance study)",
        "seeds": seeds,
        "base": {
            "iteration": 3,
            "model_dirs": {str(s): str(base_dir(models_root, s))
                           for s in seeds},
            "metrics_over_seeds": {
                "mae": over_seeds({s: frame_metrics(base[s], masks)["mae"]
                                   for s in seeds}),
            },
        },
        "validation_mae": ordering,
        "validation_ordering": {
            "winner": winner,
            "per_seed_wins": per_seed_wins,
            "of_n_seeds": len(seeds),
            "per_seed_diff_val_mae": val_diffs,
        },
        "test_metrics_over_seeds": seed_stats,
        "winner_vs_base_two_level": vs_base[winner],
        "other_vs_base_two_level": vs_base[other],
        "winner_vs_other_two_level": winner_vs_other,
        "sig": {
            "winner_vs_base_overall": sig(
                vs_base[winner]["overall"]["two_level_ci95"]
            ),
            "other_vs_base_overall": sig(
                vs_base[other]["overall"]["two_level_ci95"]
            ),
            "winner_vs_other_overall": sig(
                winner_vs_other["overall"]["two_level_ci95"]
            ),
        },
    }
    out_path = models_root / "loss_seeds.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"seeds: {seeds}; candidates: {tags} (winner: {winner})")
    for tag in tags:
        m = seed_stats[tag]["mae"]
        print(f"{tag:6s} val MAE mean {ordering[tag]['mean']:.4f} "
              f"± {ordering[tag]['std']:.4f} (range {ordering[tag]['min']}…"
              f"{ordering[tag]['max']}); test MAE mean {m['mean']:.4f} "
              f"± {m['std']:.4f} (per-seed {m['per_seed']})")
    print(f"validation ordering: {winner} < {other} on "
          f"{per_seed_wins}/{len(seeds)} seeds; per-seed val-MAE diffs "
          f"({winner}−{other}): {val_diffs}")
    for name, block, a, b in (
        ("vs iter3 (base)", vs_base[winner], winner, "iter3"),
        ("vs iter3 (base)", vs_base[other], other, "iter3"),
        ("winner vs other", winner_vs_other, winner, other),
    ):
        o = block["overall"]
        print(f"{a} {name} [{b}]: ΔMAE {o['delta_mean']:+.4f} "
              f"(per-seed {o['per_seed']}) CI95 {o['two_level_ci95']} "
              f"-> {sig(o['two_level_ci95'])}")
        for sl in ("seen", "unseen_first", "unseen_later"):
            e = block[sl]
            print(f"    slice {sl:13s} ΔMAE {e['delta_mean']:+.4f} "
                  f"CI95 {e['two_level_ci95']} -> {sig(e['two_level_ci95'])}")
    print(f"output: {out_path}")


if __name__ == "__main__":
    main()
