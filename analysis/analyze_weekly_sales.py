#!/usr/bin/env python3
"""
Statistical analysis of mensa data - Weekly sales analysis
Analyzes sales statistics of main components (Kartoffeln, Reis, Nudeln) by week

Input: canonical mensa artifact ``data/canonical/mensa.json`` (schema v3, see
``docs/schemas/mensa.md``). Output: figures in ``results/02-weekly-sales`` (next to this script).
"""

import os
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from canonical_inputs import canonical_mensa_path, load_component_sales_by_date

REPO_ROOT = Path(__file__).resolve().parents[1]
MENSA_JSON = canonical_mensa_path(REPO_ROOT)
RESULTS_DIR = REPO_ROOT / "analysis" / "results" / "02-weekly-sales"
YEAR = 2025

COMPONENTS = ['Kartoffeln', 'Reis/Curryreis/Chilireis', 'Nudeln']
MAIN_COMPONENTS = COMPONENTS + ['Gesamt']
COLORS = {
    'Kartoffeln': '#2ecc71',
    'Reis/Curryreis/Chilireis': '#3498db',
    'Nudeln': '#9b59b6',
    'Gesamt': '#e74c3c',
}


def safe_avg(values):
    if not values:
        return None
    return sum(values) / len(values)


def safe_median(values):
    if not values:
        return None
    return statistics.median(values)


def safe_max(values):
    if not values:
        return None
    return max(values)


def safe_min(values):
    if not values:
        return None
    return min(values)


def safe_variance(values):
    if len(values) < 2:
        return None
    return statistics.variance(values)


def safe_stddev(values):
    if len(values) < 2:
        return None
    return statistics.stdev(values)


def calculate_stats(values):
    return {
        'mean': safe_avg(values),
        'median': safe_median(values),
        'max': safe_max(values),
        'min': safe_min(values),
        'variance': safe_variance(values),
        'stddev': safe_stddev(values)
    }


def main():
    weekly_sales = defaultdict(lambda: defaultdict(list))

    # group per date first: Gesamt is the day's total over the main
    # components, so a day without one of them still contributes on its own
    # date instead of being paired positionally with a different day.
    sales_by_date = load_component_sales_by_date(MENSA_JSON, set(COMPONENTS), year=YEAR)
    for date_str, per_component in sales_by_date.items():
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')
        iso_cal = date_obj.isocalendar()
        year_week = f"{iso_cal[0]}-W{iso_cal[1]:02d}"

        for component, sold in per_component.items():
            weekly_sales[year_week][component].append(sold)
        weekly_sales[year_week]['Gesamt'].append(sum(per_component.values()))

    weekly_stats = {week: {} for week in weekly_sales}
    sorted_weeks = sorted(weekly_sales.keys())

    for week in sorted_weeks:
        for component in MAIN_COMPONENTS:
            if component in weekly_sales[week]:
                sales_list = weekly_sales[week][component]
                weekly_stats[week][component] = calculate_stats(sales_list)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    def plot_metric(metric, title, ylabel, metric_label):
        plt.figure(figsize=(24, 8))
        x = range(len(sorted_weeks))
        width = 0.25

        for i, comp in enumerate(MAIN_COMPONENTS):
            if comp in weekly_stats[sorted_weeks[0]]:
                data_points = [weekly_stats[week].get(comp, {}).get(metric) for week in sorted_weeks]
                data_points = [dp if dp is not None else 0 for dp in data_points]
                plt.bar([x_val + i*width for x_val in x], data_points, width,
                        label=comp, color=COLORS[comp])

        plt.xlabel('Woche')
        plt.ylabel(ylabel)
        plt.title(f'{title} nach Woche ({YEAR})')
        plt.xticks([x_val + 1.5*width for x_val in x], sorted_weeks, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()

        plot_path = f'{RESULTS_DIR}/{metric_label}.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {plot_path}")
        plt.close()

    plot_metric('mean', 'Mittlerer Verkauf', 'Durchschnittlicher Verkauf', 'weekly_mean')
    plot_metric('median', 'Median-Verkauf', 'Median-Verkauf', 'weekly_median')
    plot_metric('max', 'Maximalverkauf', 'Maximalverkauf', 'weekly_max')
    plot_metric('min', 'Minimalverkauf', 'Minimalverkauf', 'weekly_min')
    plot_metric('variance', 'Varianz des Verkaufs', 'Varianz', 'weekly_variance')
    plot_metric('stddev', 'Standardabweichung des Verkaufs', 'Standardabweichung', 'weekly_stddev')

    print("\n=== Statistiken pro Woche ===")
    for week in sorted_weeks:
        print(f"\n{week}:")
        for comp in MAIN_COMPONENTS:
            if comp in weekly_stats[week]:
                stats = weekly_stats[week][comp]
                if stats['mean'] is not None:
                    print(f"  {comp}:")
                    print(f"    mean:   {stats['mean']:.2f}")
                    print(f"    median: {stats['median']:.2f}")
                    print(f"    max:    {stats['max']:.2f}")
                    print(f"    min:    {stats['min']:.2f}")
                    print(f"    var:    {stats['variance']:.2f}" if stats['variance'] is not None else "    var:    N/A")
                    print(f"    stddev: {stats['stddev']:.2f}" if stats['stddev'] is not None else "    stddev: N/A")
                else:
                    print(f"  {comp}: Keine Daten")

    print("\n=== Gesamtstatistik (nur Tage mit Verkauf) ===")
    for comp in MAIN_COMPONENTS:
        all_sales = []
        for week in sorted_weeks:
            if comp in weekly_sales[week]:
                all_sales.extend(weekly_sales[week][comp])
        if all_sales:
            stats = calculate_stats(all_sales)
            print(f"\n{comp}:")
            print(f"  mean:   {stats['mean']:.2f}")
            print(f"  median: {stats['median']:.2f}")
            print(f"  max:    {stats['max']:.2f}")
            print(f"  min:    {stats['min']:.2f}")
            print(f"  var:    {stats['variance']:.2f}")
            print(f"  stddev: {stats['stddev']:.2f}")


if __name__ == '__main__':
    main()
