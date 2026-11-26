#!/usr/bin/env python3
"""
Statistical analysis of mensa data - Rain vs sales correlation (Section 03)
Analyzes whether precipitation correlates with lower sales of the three core components
(Kartoffeln, Reis/Curryreis/Chilireis, Nudeln) over the full covered period.

Inputs: canonical weather artifact ``data/canonical/weather.json`` (schema v1,
see ``docs/schemas/weather.md``) and canonical mensa artifact
``data/canonical/mensa.json`` (schema v3, see ``docs/schemas/mensa.md``).
Output: figure in ``results/03-rain-sales`` (next to this script).
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from canonical_inputs import canonical_mensa_path, load_sales_by_date
from weather_source import canonical_weather_path, load_precipitation_by_date

# -------------------------- Configuration --------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
WEATHER_FILE = canonical_weather_path(REPO_ROOT)
MENSA_JSON = canonical_mensa_path(REPO_ROOT)
RESULTS_DIR = REPO_ROOT / "analysis" / "results" / "03-rain-sales"

# Core components of interest (canonical names, see docs/schemas/mensa.md)
MAIN_COMPONENTS = {"Kartoffeln", "Reis/Curryreis/Chilireis", "Nudeln"}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # -------------------------- Load weather data --------------------------
    # Mapping of ISO date -> precipitation (mm), as published by the contract
    precip_by_date = load_precipitation_by_date(WEATHER_FILE)

    # -------------------------- Load mensa sales data (core components) --------------------------
    sales_by_date = load_sales_by_date(MENSA_JSON, MAIN_COMPONENTS)

    # -------------------------- Align datasets --------------------------
    # Keep only dates present in both datasets (weather may have missing days, fill with 0)
    common_dates = sorted(set(sales_by_date) & set(precip_by_date))
    if not common_dates:
        print("No overlapping dates – nothing to correlate.")
        return 0

    sales = np.array([sales_by_date[d] for d in common_dates])
    precip = np.array([precip_by_date[d] for d in common_dates])

    # -------------------------- Correlation analysis --------------------------
    if len(sales) < 2:
        corr = float('nan')
    else:
        corr = np.corrcoef(precip, sales)[0, 1]

    print(f"Pearson correlation (precipitation vs total sales of core components) = {corr:.4f}")

    # -------------------------- Plot --------------------------
    plt.figure(figsize=(10, 6))
    plt.scatter(precip, sales, alpha=0.7, label="Daily data")
    # Fit a simple linear regression line for visual aid
    if len(precip) > 1:
        coeffs = np.polyfit(precip, sales, 1)
        x_vals = np.linspace(precip.min(), precip.max(), 100)
        y_vals = np.polyval(coeffs, x_vals)
        plt.plot(x_vals, y_vals, color="red", label="Linear fit")
    plt.title("Rainfall vs Sales of Core Components")
    plt.xlabel("Precipitation (mm)")
    plt.ylabel("Sold portions (Kartoffeln, Reis/Curryreis/Chilireis, Nudeln)")
    plt.legend()
    plt.tight_layout()
    plot_path = RESULTS_DIR / "rain_sales_correlation.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Plot saved to: {plot_path}")
    plt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
