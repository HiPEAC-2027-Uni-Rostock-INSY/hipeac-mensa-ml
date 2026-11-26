#!/usr/bin/env python3
"""
Statistical analysis of mensa data - Holiday distance effect (Section 04)
Evaluates whether sales of the three core components (Kartoffeln, Reis/Curryreis/Chilireis,
Nudeln) are reduced on days that lie between two holidays (including weekends).

Inputs: canonical semesterstatus artifact ``data/canonical/semesterstatus.json``
(schema v1 — the public holidays live in ``data.feiertage``; see
``docs/schemas/semesterstatus.md`` and ``docs/schemas/feiertage.md``) and the
canonical mensa artifact ``data/canonical/mensa.json`` (schema v3, see
``docs/schemas/mensa.md``). Output: figure in ``results/04-holiday-distance`` (next to this script).
"""

from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt

from canonical_inputs import (
    canonical_mensa_path,
    canonical_semesterstatus_path,
    load_holiday_dates,
    load_sales_by_date,
)

# -------------------------- Configuration --------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
MENSA_JSON = canonical_mensa_path(REPO_ROOT)
SEMESTERSTATUS_JSON = canonical_semesterstatus_path(REPO_ROOT)
RESULTS_DIR = REPO_ROOT / "analysis" / "results" / "04-holiday-distance"

# Core components of interest (canonical names, see docs/schemas/mensa.md)
MAIN_COMPONENTS = {"Kartoffeln", "Reis/Curryreis/Chilireis", "Nudeln"}


def distance_to_nearest_holiday(target: datetime, sorted_holidays) -> int:
    """Return the minimal absolute distance in days to any holiday.
    0 means the day itself is a holiday (or weekend).
    """
    # Binary search could be used, but list is small enough for linear scan
    min_dist = None
    for h in sorted_holidays:
        d = abs((target - h).days)
        if min_dist is None or d < min_dist:
            min_dist = d
            if min_dist == 0:
                break
    return min_dist if min_dist is not None else 0


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------- Load holiday list --------------------------
    holiday_dates = load_holiday_dates(SEMESTERSTATUS_JSON)

    # -------------------------- Load mensa sales --------------------------
    sales_by_date = load_sales_by_date(MENSA_JSON, MAIN_COMPONENTS)

    # Determine overall date range
    all_dates = [datetime.strptime(d, "%Y-%m-%d") for d in sales_by_date]
    if not all_dates:
        print("No sales data found.")
        return 0
    start_date = min(all_dates)
    end_date = max(all_dates)

    # Build full set of holiday dates, adding weekends (Sat, Sun)
    full_holidays = set()
    cur = start_date
    while cur <= end_date:
        iso = cur.strftime("%Y-%m-%d")
        if cur.weekday() >= 5:  # Saturday=5, Sunday=6
            full_holidays.add(iso)
        cur += timedelta(days=1)
    # Add explicit holidays from the canonical calendar
    full_holidays.update(holiday_dates)

    # Pre-compute sorted list of holiday dates for distance calculation
    sorted_holidays = sorted(datetime.strptime(d, "%Y-%m-%d") for d in full_holidays)

    # Group sales by distance
    sales_by_distance = {}
    for iso_date, total_sales in sales_by_date.items():
        dt = datetime.strptime(iso_date, "%Y-%m-%d")
        dist = distance_to_nearest_holiday(dt, sorted_holidays)
        sales_by_distance.setdefault(dist, []).append(total_sales)

    # Compute statistics per distance (mean sales)
    max_dist = max(sales_by_distance.keys())
    mean_sales = []
    distances = []
    for d in range(0, max_dist + 1):
        values = sales_by_distance.get(d, [])
        if values:
            mean = sum(values) / len(values)
            distances.append(d)
            mean_sales.append(mean)

    # -------------------------- Plot --------------------------
    plt.figure(figsize=(10, 6))
    plt.plot(distances, mean_sales, marker="o", linestyle="-")
    plt.title("Average sales vs distance to nearest holiday (incl. weekends)")
    plt.xlabel("Distance to nearest holiday (days)")
    plt.ylabel("Mean sold portions of core components")
    plt.grid(True)
    plt.tight_layout()
    plot_path = RESULTS_DIR / "holiday_distance.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Plot saved to: {plot_path}")
    plt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
