#!/usr/bin/env python3
"""Daily mensa aggregation from the canonical mensa JSON (schema v3).

One output row per calendar date present in the canonical data, with
portion-normalized `sold` summed per category. The mensa is closed on days
without rows (holidays etc.) — absent dates simply have no row.

Stdlib only; deterministic output (no timestamps).
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# categories per docs/schemas/mensa.md (tables/categories.json)
CATEGORIES = [
    "lunch_component",
    "cafe_bakery",
    "snack_beverage",
    "condiment",
    "fruit",
    "catering_event",
    "other_food",
]


def load_mensa(path: Path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    version = doc.get("schema_version")
    if version != "v3":
        sys.exit(f"unexpected mensa schema_version {version!r} (want v3)")
    return doc["data"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mensa",
        type=Path,
        default=REPO_ROOT / "data" / "canonical" / "mensa.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "mensa_daily.csv",
    )
    args = ap.parse_args()

    data = load_mensa(args.mensa)

    # date -> {category: sold_sum, n_components}
    daily: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    components: dict[str, set] = defaultdict(set)
    n_records = 0
    unknown_categories: dict[str, int] = defaultdict(int)
    for rec in data:
        d = rec["date"]
        cat = rec["category"]
        if cat not in CATEGORIES:
            unknown_categories[cat] += 1
            cat = "other_food"
        daily[d][cat] += rec["sold"]
        components[d].add(rec["component"])
        n_records += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["date", "weekday"] + [f"{c}_sold" for c in CATEGORIES]
            + ["total_sold", "n_components"]
        )
        for d in sorted(daily):
            y, m, dd = map(int, d.split("-"))
            wd = date(y, m, dd).isoweekday()
            row = daily[d]
            total = sum(row[c] for c in CATEGORIES)
            w.writerow(
                [d, wd]
                + [f"{row[c]:.2f}" for c in CATEGORIES]
                + [f"{total:.2f}", len(components[d])]
            )

    if unknown_categories:
        sys.stderr.write(
            f"warning: unknown categories folded into other_food: "
            f"{dict(unknown_categories)}\n"
        )
    n_days = len(daily)
    lo, hi = min(daily), max(daily)
    print(
        f"mensa_daily: {n_records} records -> {n_days} days "
        f"({lo} .. {hi}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
