#!/usr/bin/env python3
"""Build the per-iteration gradient-boosting feature table from the canonical mensa JSON.

Usage (from the repo root):

    python3 src/gradient-boosting/process.py --iteration 1
    python3 src/gradient-boosting/process.py --iteration 2 \\
        --mensa data/canonical/mensa_2025.json --out path/to/iter2.csv
    python3 src/gradient-boosting/process.py --iteration 11 --variant all
        # embedding-prior study: every variant table (iter11-<variant>.csv) + the
        # canonical iter11.csv (the canonical_table variant)

The iteration selects the feature set from the append-only registry in
``features.py``; entries may additionally define ablation ``variants``
(component-history and embedding-prior studies) selected via ``--variant`` — the same builder restricted to a
variant's column set, written to ``iterN-<variant>.csv`` (a variant marked
``canonical_table`` writes the canonical ``iterN.csv``) so nothing is
shared on disk. The output defaults to the iteration-specific path
``data/features/gradient-boosting/iterN.csv`` (one feature table per
iteration, nothing shared on disk). The feature table has one row per
prediction unit ``(location, component, day)``, with the knowledge cutoff
(the Sunday ending the ISO week before the target day) in the ``cutoff``
column.
"""

import argparse
from pathlib import Path

from features import get_feature_set, iteration_key
from gbdata import REPO_ROOT, ROLE_MODES, load_mensa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--iteration",
        type=iteration_key,
        default=1,
        help="ladder iteration (feature-set registry key); default: 1",
    )
    ap.add_argument(
        "--mensa",
        default=str(REPO_ROOT / "data/canonical/mensa.json"),
        help="canonical mensa JSON (default: data/canonical/mensa.json)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="output feature table CSV "
        "(default: data/features/gradient-boosting/iter<iteration>.csv; "
        "iter<iteration>-<variant>.csv when --variant is given)",
    )
    ap.add_argument(
        "--variant",
        default=None,
        help="ablation variant of the registry entry (component-history and embedding-prior studies): one of "
             "the entry's registered variants, or 'all' for every variant "
             "table; each variant builds only that variant's columns and "
             "writes iter<iteration>-<variant>.csv (a variant marked "
             "canonical_table writes the canonical iter<iteration>.csv). "
             "Without the flag the entry's canonical table is written — "
             "bit-identical to before",
    )
    ap.add_argument(
        "--role-feature",
        choices=ROLE_MODES,
        default="none",
        help="Structure-driven dish-role column: 'none' (default, "
             "byte-identical frozen table), 'static' (component-static "
             "category + name-token + portion role, static-role ablation arm) or 'day' "
             "(same-day-composition role, day-role ablation arm). Only iterations "
             "whose registry entry supports it (2 and 12) accept a non-none "
             "value.",
    )
    args = ap.parse_args()

    feature_set = get_feature_set(args.iteration)
    registered = feature_set.get("variants", {})

    # Role injection is opt-in and registry-gated. A non-none value is
    # forwarded to the builders that accept ``role_feature``; no other code
    # path changes, so ``none`` is byte-identical.
    role_kwargs = {}
    if args.role_feature != "none":
        if not feature_set.get("role_feature"):
            raise SystemExit(
                f"iteration {args.iteration} does not support "
                f"--role-feature {args.role_feature!r} (supported entries: 2, 12)"
            )
        role_kwargs["role_feature"] = args.role_feature

    if args.variant is None:
        variants = [None]
    elif args.variant == "all":
        variants = list(registered.keys()) or [None]
    elif args.variant in registered:
        variants = [args.variant]
    else:
        raise SystemExit(
            f"iteration {args.iteration} has no variant {args.variant!r}; "
            f"registered variants: {sorted(registered) or 'none'}"
        )

    default_out = (
        REPO_ROOT / f"data/features/gradient-boosting/iter{args.iteration}.csv"
    )
    mensa_path = REPO_ROOT / args.mensa if not args.mensa.startswith("/") else Path(args.mensa)

    mensa = load_mensa(mensa_path)

    # embedding-prior study: when the entry exposes a superset + derivation, build the
    # superset once and derive every requested variant from it — deriving
    # is exactly equivalent to building each variant separately (the knn/PCA
    # values do not depend on the kept columns)
    superset = (
        feature_set["superset_build"](mensa, **role_kwargs)
        if variants and "superset_build" in feature_set
        and "variant_frame" in feature_set
        else None
    )
    # component-history feature study: entries without superset machinery share the canonical build;
    # every variant is a column subset of it (the registry lists each
    # variant's columns in canonical order)
    base_table = None
    if any(v is not None for v in variants) and superset is None:
        base_table = feature_set["build"](mensa, **role_kwargs)

    for variant in variants:
        if variant is None:
            out = default_out if args.out is None else (
                REPO_ROOT / args.out if not args.out.startswith("/") else Path(args.out)
            )
            features = feature_set["build"](mensa, **role_kwargs)
            description = feature_set["description"]
        else:
            spec = registered[variant]
            base = (
                default_out
                if spec.get("canonical_table")
                else REPO_ROOT
                / f"data/features/gradient-boosting/iter{args.iteration}-{variant}.csv"
            )
            out = base if args.out is None or len(variants) > 1 else (
                REPO_ROOT / args.out if not args.out.startswith("/") else Path(args.out)
            )
            if superset is not None:
                features = feature_set["variant_frame"](superset, variant)
            elif "variant_build" in feature_set:
                features = feature_set["variant_build"](mensa, variant, **role_kwargs)
            else:
                missing = [c for c in spec["columns"] if c not in base_table.columns]
                if missing:
                    raise SystemExit(
                        f"internal error: --variant {variant}: columns "
                        f"missing from the built table: {missing}"
                    )
                # keep the table's non-model-input columns (location, date,
                # cutoff, the target) ahead of the variant's model-input
                # columns: train.py's loader (date/cutoff), protocol splits
                # (date) and target need them, and this mirrors the embedding-prior study
                # variant_frame table layout (meta columns + kept features)
                meta = [
                    c for c in base_table.columns
                    if c not in feature_set["columns"]
                ]
                features = base_table[meta + spec["columns"]]
            description = spec["description"]

        out.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(out, index=False)

        print(f"iteration:           {args.iteration}")
        if variant is not None:
            print(f"variant:             {variant}")
        print(f"feature set:         {description}")
        print(f"mensa rows loaded:   {len(mensa)}")
        print(f"feature rows:        {len(features)}")
        print(f"components:          {features['component'].nunique()}")
        print(f"date range:          {features['date'].min()} .. {features['date'].max()}")
        print(f"rows without cutoff history (first occurrences): {(features['has_history'] == 0).sum()}")
        print(f"written:             {out}")
        print()


if __name__ == "__main__":
    main()
