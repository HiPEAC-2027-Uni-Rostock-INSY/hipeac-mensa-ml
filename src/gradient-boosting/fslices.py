#!/usr/bin/env python3
"""Embedding-prior study ablation slice report (derived layer — never retrains).

Usage (from the repo root):

    python3 src/gradient-boosting/fslices.py
    python3 src/gradient-boosting/fslices.py --candidates f1 f2u f2g f3 f23

Pairs every embedding-prior study ablation variant's ``predictions.csv``
(``iter11-<tag>/``) against the iter3 reference's ``predictions.csv`` on the
identical protocol test rows and reports, per variant, the slices named ("Hypotheses
and slices" / "Acceptance"):

- overall / seen / unseen / **unseen first occurrences** (the headline slice)
  / unseen later — paired ΔMAE with a day-block bootstrap CI95 (the same
  scheme as compare.py: 1000 resamples, seed 42);
- **rare components**: rows whose component has ≤ 3 occurrences dated ≤
  cutoff (the ``hist_n`` 1–3 slice; the component-history feature's ``hist_n`` is
  not merged, so the occurrence count is recomputed from the iter11 feature
  table);
- per-``category`` rows (category hypothesis: the cafe/bakery/snack volume
  regime) — category joined from the iter11 feature table;
- mean rel-MAE and volume-weighted-MAE deltas (the iter2 post-mortem's mean
  rel-MAE caveat lives here);
- the iter2/iter3 caveat components called out explicitly (name
  containing ``Bag Brötchen`` / ``Langnese``): per-component MAE, base vs
  variant.

Writes ``slice_deltas.txt`` into each variant's model dir (the convention
introduced by iter4/iter5's slice analyses) and prints the same to stdout.
The test window is only ever *reported* here, never selected on — the embedding-prior study
promotion decision is deferred (config v2, hyperparameter re-baseline).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare import JOIN_KEYS, day_bootstrap_ci
from gbdata import REPO_ROOT
from report import load_predictions

DEFAULT_MODELS_ROOT = REPO_ROOT / "data/models/gradient-boosting"
DEFAULT_CANDIDATES = ["f1", "f2u", "f2g", "f3", "f23"]
DEFAULT_FEATURES = REPO_ROOT / "data/features/gradient-boosting/iter11.csv"

# the iter2 post-mortem caveat items to report explicitly
CAVEAT_NAME_PATTERNS = ["Bag Brötchen", "Langnese"]

RARE_MAX_OCCURRENCES = 3


def occurrence_counts(table: pd.DataFrame) -> dict:
    """component -> sorted occurrence dates (for the rare-component slice)."""
    dates = pd.to_datetime(table["date"])
    out = {}
    for comp, idx in table.groupby("component").groups.items():
        out[comp] = np.sort(dates.loc[idx].to_numpy())
    return out


def category_lookup(table: pd.DataFrame) -> dict:
    """(component, date) -> category, from the iter11 feature table."""
    dates = pd.to_datetime(table["date"])
    return dict(
        zip(
            zip(table["component"], dates.dt.date),
            table["category"] if "category" in table.columns else [""] * len(table),
        )
    )


def load_feature_context(path: Path) -> tuple:
    table = pd.read_csv(path)
    return occurrence_counts(table), category_lookup(table)


def slice_masks(t: pd.DataFrame, occ: dict, cats: dict) -> dict:
    """Named row masks over a predictions frame (embedding-prior study slices)."""
    seen = t["seen_in_training"].astype(bool).to_numpy()
    unseen = ~seen
    cutoffs = pd.to_datetime(t["cutoff"]).to_numpy()
    n_occ = np.array(
        [int(np.searchsorted(occ.get(c, np.array([])), cu, side="right"))
         for c, cu in zip(t["component"], cutoffs)],
        dtype="int64",
    )
    cat = np.array(
        [cats.get((c, d.date()), "?") for c, d in zip(t["component"], pd.to_datetime(t["date"]))]
    )
    masks = {
        "overall": np.ones(len(t), dtype=bool),
        "seen": seen,
        "unseen": unseen,
        "unseen_first": unseen & (t["has_history"] == 0).to_numpy(),
        "unseen_later": unseen & (t["has_history"] != 0).to_numpy(),
        "rare_le3_occurrences": n_occ <= RARE_MAX_OCCURRENCES,
    }
    for value in sorted(set(cat)):
        masks[f"category={value}"] = cat == value
    return masks


def paired_slices(
    base: pd.DataFrame, cand: pd.DataFrame, occ: dict, cats: dict
) -> pd.DataFrame:
    """One row per slice: row counts, base/candidate MAE, paired ΔMAE + CI95."""
    base_err = base.set_index(JOIN_KEYS)["abs_err"].rename("abs_err_base")
    if base_err.index.duplicated().any():
        raise SystemExit(f"base predictions have duplicate {JOIN_KEYS} keys")
    merged = cand.join(base_err, on=JOIN_KEYS)
    if len(merged) != len(cand) or len(merged) != len(base) or merged["abs_err_base"].isna().any():
        raise SystemExit(
            "protocol violation: paired analysis requires identical "
            f"test-row sets (base {len(base)}, candidate {len(cand)}, "
            f"lossless join failed)"
        )
    masks = slice_masks(merged, occ, cats)

    rows = []
    for name, mask in masks.items():
        sub = merged[mask]
        diff = (sub["abs_err"] - sub["abs_err_base"]).to_numpy("float64")
        ci = day_bootstrap_ci(sub, diff)
        rows.append(
            {
                "slice": name,
                "rows": int(mask.sum()),
                "mae_base": float(sub["abs_err_base"].mean()) if len(sub) else float("nan"),
                "mae_cand": float(sub["abs_err"].mean()) if len(sub) else float("nan"),
                "delta_mae": float(diff.mean()) if len(diff) else float("nan"),
                "delta_ci95_lo": ci[0] if ci else float("nan"),
                "delta_ci95_med": ci[1] if ci else float("nan"),
                "delta_ci95_hi": ci[2] if ci else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def mean_rel_mae(t: pd.DataFrame) -> float:
    per = t.groupby("component")["rel_err"].mean()
    return float(per.mean())


def volume_weighted_mae(t: pd.DataFrame) -> float:
    sold = t["sold"].to_numpy(dtype="float64")
    return float((sold * t["abs_err"].to_numpy(dtype="float64")).sum() / sold.sum())


def caveat_components(base: pd.DataFrame, cand: pd.DataFrame) -> pd.DataFrame:
    """Per-component MAE for the iter2/iter3 caveat name patterns."""
    pattern = "|".join(CAVEAT_NAME_PATTERNS)
    names = base["component"][base["component"].str.contains(pattern, case=False)]
    names = pd.unique(
        pd.concat([names, cand["component"][cand["component"].str.contains(pattern, case=False)]])
    )
    rows = []
    for comp in sorted(names):
        b = base[base["component"] == comp]
        c = cand[cand["component"] == comp]
        rows.append(
            {
                "component": comp,
                "rows": int(len(b)),
                "mae_base": float(b["abs_err"].mean()),
                "mae_cand": float(c["abs_err"].mean()),
                "delta_mae": float(c["abs_err"].mean()) - float(b["abs_err"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--models-root", default=str(DEFAULT_MODELS_ROOT),
        help="models root holding iter3/ and the iter11-<tag>/ dirs",
    )
    ap.add_argument(
        "--base-dir", default="iter3",
        help="reference model dir relative to --models-root (default: iter3)",
    )
    ap.add_argument(
        "--candidates", nargs="+", default=DEFAULT_CANDIDATES,
        help="embedding-prior study variant tags (default: f1 f2u f2g f3 f23; dirs iter11-<tag>)",
    )
    ap.add_argument(
        "--features", default=str(DEFAULT_FEATURES),
        help="iter11 feature table (rare-component counts + category slices)",
    )
    args = ap.parse_args()

    models_root = Path(args.models_root)
    if not models_root.is_absolute():
        models_root = REPO_ROOT / models_root
    features_path = Path(args.features)
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path

    base = load_predictions(models_root / args.base_dir / "predictions.csv")
    occ, cats = load_feature_context(features_path)

    for tag in args.candidates:
        cand_dir = models_root / f"iter11-{tag}"
        cand = load_predictions(cand_dir / "predictions.csv")

        slices = paired_slices(base, cand, occ, cats)
        caveat = caveat_components(base, cand)

        lines = []
        lines.append(f"embedding-prior study ablation slice report: iter11-{tag} vs {args.base_dir}")
        lines.append("=" * 78)
        lines.append(
            f"{'slice':24s} {'rows':>6s} {'MAE base':>9s} {'MAE cand':>9s} "
            f"{'dMAE':>8s} {'CI95 (day-block)':>22s}"
        )
        for _, r in slices.iterrows():
            lines.append(
                f"{r['slice']:24s} {r['rows']:6d} {r['mae_base']:9.3f} "
                f"{r['mae_cand']:9.3f} {r['delta_mae']:+8.3f} "
                f"[{r['delta_ci95_lo']:+.3f}, {r['delta_ci95_hi']:+.3f}]"
            )
        lines.append("")
        lines.append(
            f"mean rel-MAE: {mean_rel_mae(base):.4f} -> {mean_rel_mae(cand):.4f} "
            f"(delta {mean_rel_mae(cand) - mean_rel_mae(base):+.4f}; "
            "iter2's was 1.09, iter3's 1.57)"
        )
        lines.append(
            f"volume-weighted MAE: {volume_weighted_mae(base):.2f} -> "
            f"{volume_weighted_mae(cand):.2f} "
            f"(delta {volume_weighted_mae(cand) - volume_weighted_mae(base):+.2f})"
        )
        lines.append("")
        lines.append(
            "iter2/iter3 caveat components (name contains "
            f"{CAVEAT_NAME_PATTERNS}):"
        )
        if caveat.empty:
            lines.append("  (none in the test window)")
        for _, r in caveat.iterrows():
            lines.append(
                f"  {r['component'][:52]:52s} rows {int(r['rows']):4d} "
                f"MAE {r['mae_base']:7.3f} -> {r['mae_cand']:7.3f} "
                f"(delta {r['delta_mae']:+7.3f})"
            )
        report_text = "\n".join(lines) + "\n"
        print(report_text)

        out_path = cand_dir / "slice_deltas.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"[written: {out_path}]\n")


if __name__ == "__main__":
    main()
