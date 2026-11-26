#!/usr/bin/env python3
"""Generate fake raw mensa sales CSVs in the as-received schema (stdlib only).

Every dish name, price and quantity is invented; nothing here comes from real
sales data. The output mirrors the layout the converter in
src/data-processing/mensa expects:

- one file per calendar year, ``2023.csv`` .. ``2026.csv``;
- UTF-8 with a BOM, comma-separated, no header row, exactly 4 columns:
  day (``<Monat>-<Tag>``, German month abbreviation, day not zero-padded),
  item name, sold quantity, revenue;
- exactly the number of selling days per year that the converter validates
  (261 / 254 / 239 / 179 for 2023-2026, 2026 partial ending Sep 30).

Usage:

    python3 make_sample_data.py [OUT_DIR] [--seed N]

OUT_DIR defaults to ``work/mensa-csv`` next to this script (git-ignored).
"""

import argparse
import csv
import datetime as dt
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "work" / "mensa-csv"

# Selling days per year, as validated by mensa_csv_to_json_conv.py
# (EXPECTED_SELLING_DAYS). Checked again by this script before writing.
SELLING_DAYS = {2023: 261, 2024: 254, 2025: 239, 2026: 179}

# Date window per year. 2026 is a partial year, as in the delivered data.
WINDOWS = {
    2023: (dt.date(2023, 1, 2), dt.date(2023, 12, 30)),
    2024: (dt.date(2024, 1, 2), dt.date(2024, 12, 24)),
    2025: (dt.date(2025, 1, 6), dt.date(2025, 12, 30)),
    2026: (dt.date(2026, 1, 5), dt.date(2026, 9, 30)),
}

MONTHS = ["Jan", "Feb", "Mrz", "Apr", "Mai", "Jun",
          "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]

# Lunch components: (name, mean daily portions, unit price in EUR).
# Names are invented. A `+` prefix and (vegan)/(vegetarisch) labels follow the
# real POS label style; `gross` and `BIG` variants exercise portion folding.
LUNCH = [
    ("+Kräuterpfanne mit Reis", 120, 3.90),
    ("+Linsen-Eintopf (vegan)", 95, 3.40),
    ("+Käse-Lauch-Auflauf (vegetarisch)", 80, 3.60),
    ("+Hähnchen-Wrap mit Dip", 70, 4.20),
    ("+Kartoffelgratin (vegetarisch)", 60, 3.50),
    ("+Pilzragout mit Nudeln (vegan)", 55, 3.70),
    ("+Schweinebraten mit Soße", 110, 4.50),
    ("+Gemüse-Curry (vegan)", 50, 3.60),
    ("+Fischstäbchen mit Kartoffeln", 45, 4.10),
    ("+Bratwurst mit Sauerkraut", 65, 4.00),
]
LUNCH_VARIANTS = [
    # (name, mean daily portions, unit price, parent index into LUNCH or None)
    ("+Pommes frites (vegan)", 90, 1.80, None),
    ("+Pommes frites BIG (vegan)", 30, 2.40, None),
    ("+Kräuterpfanne mit Reis gross", 25, 6.20, 0),
]

# Other sales rows that the converter keeps (snacks, bakery, sides).
OTHER = [
    ("Fritz-Kola 0,33l", 40, 1.80),
    ("Mineralwasser 0,5l", 35, 1.10),
    ("Schokoriegel Nuss", 25, 1.20),
    ("Brötchen Sesam", 30, 0.60),
    ("KU Apfelstrudel", 20, 2.20),
    ("Portionsbutter", 15, 0.20),
    ("Suppe 250ml", 40, 1.50),
]

# Rows the converter drops (deposits, card accounting, tally buttons, ...).
DROP = [
    ("LG MW-Flasche 0,15 EURO", 30, 0.15),
    ("Kartenaufladung", 12, 10.00),
    ("Tragetasche", 10, 0.20),
    ("Zähltaste Gäste", 8, 0.00),
]
# Negative fee/refill rows (sold < 0) are dropped by the converter too.
NEGATIVE = [("Kartenleihgebühr", -1, 2.00), ("Pfand Rückgabe", -2, 0.30)]

# Weekday demand factors (Mon..Sat).
WEEKDAY_FACTOR = [1.10, 1.00, 1.05, 0.95, 0.80, 0.40]


def selling_days(year, rng):
    """Pick exactly SELLING_DAYS[year] dates inside the year's window."""
    start, end = WINDOWS[year]
    days = []
    day = start
    while day <= end:
        days.append(day)
        day += dt.timedelta(days=1)
    weekdays = [d for d in days if d.weekday() < 5]
    saturdays = [d for d in days if d.weekday() == 5]
    wanted = SELLING_DAYS[year]
    if len(weekdays) >= wanted:
        chosen = set(rng.sample(weekdays, wanted))
    else:
        # Fewer weekdays than needed: add a few random Saturdays (events).
        chosen = set(weekdays) | set(rng.sample(saturdays, wanted - len(weekdays)))
    return sorted(chosen)


def gauss_count(rng, mean):
    """Non-negative integer count around `mean` (normal approximation)."""
    return max(0, round(rng.gauss(mean, math.sqrt(mean))))


def day_rows(day, rng):
    """Yield (item, sold, revenue) rows for one selling day."""
    factor = WEEKDAY_FACTOR[day.weekday()]
    # Menu rotation: a random subset of the lunch line on each day.
    menu = rng.sample(range(len(LUNCH)), rng.randint(5, 7))
    rows = []
    for index in menu:
        name, mean, price = LUNCH[index]
        rows.append((name, mean * factor, price))
    for name, mean, price, _parent in LUNCH_VARIANTS:
        rows.append((name, mean * factor, price))
    for name, mean, price in OTHER:
        rows.append((name, mean * factor, price))
    for name, mean, price in DROP:
        rows.append((name, mean * factor, price))
    out = []
    for name, mean, price in rows:
        sold = gauss_count(rng, mean)
        if sold == 0:
            continue
        if rng.random() < 0.02 and sold > 1:
            # A few fractional quantities, as in the delivered files.
            value = sold + 0.5
            out.append((name, _fmt_sold(value), repr(value * price)))
        else:
            out.append((name, str(sold), repr(sold * price)))
    if rng.random() < 0.05:
        name, sold, price = rng.choice(NEGATIVE)
        out.append((name, str(sold), repr(sold * price)))
    rng.shuffle(out)
    return out


def _fmt_sold(value):
    return str(int(value)) if float(value).is_integer() else repr(value)


def write_year(out_dir, year, seed):
    rng = random.Random(f"{seed}-{year}")
    days = selling_days(year, rng)
    if len(days) != SELLING_DAYS[year]:
        raise SystemExit(f"internal error: {len(days)} selling days for {year}")
    path = out_dir / f"{year}.csv"
    rows_written = 0
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for day in days:
            label = f"{MONTHS[day.month - 1]}-{day.day}"
            for item, sold, revenue in day_rows(day, rng):
                writer.writerow([label, item, sold, revenue])
                rows_written += 1
    return path, len(days), rows_written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", nargs="?", type=Path, default=DEFAULT_OUT,
                        help="directory for 2023.csv .. 2026.csv "
                             "(default: work/mensa-csv next to this script)")
    parser.add_argument("--seed", type=int, default=20240101,
                        help="random seed (default: 20240101)")
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for year in sorted(SELLING_DAYS):
        path, days, rows = write_year(out_dir, year, args.seed)
        print(f"wrote {path}: {days} selling days, {rows} rows (synthetic)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
