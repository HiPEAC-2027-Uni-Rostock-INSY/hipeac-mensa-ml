#!/usr/bin/env python3
"""Tests for the correlation-significance artifact.

Run with ``python3 test_correlation_significance.py`` from this directory.
Strictly stdlib. Three layers:

1. the Student-t p-value helper against an independent numeric integration;
2. the correlation helpers (Pearson/Spearman/ties/Fisher CI) on synthetic data;
3. an end-to-end regression pin: the artifact on the *committed*
   ``results/05-lsf-occupancy/joined_daily.csv`` must reproduce the published
   ``findings.json`` correlations and the precipitation numbers quoted in
   ``correlation_significance.md``.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_correlation_significance as sig

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "05-lsf-occupancy"
JOINED = RESULTS / "joined_daily.csv"
FINDINGS = RESULTS / "findings.json"


def t_pdf(x: float, df: int) -> float:
    return (math.gamma((df + 1) / 2.0)
            / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))
            * (1.0 + x * x / df) ** (-(df + 1) / 2.0))


def t_p_numeric(t: float, df: int, steps: int = 20000, span: float = 60.0) -> float:
    """Two-sided p by Simpson integration of the t density (independent route)."""
    lo, hi = abs(t), span
    h = (hi - lo) / steps
    total = t_pdf(lo, df) + t_pdf(hi, df)
    for i in range(1, steps):
        total += (4.0 if i % 2 else 2.0) * t_pdf(lo + i * h, df)
    return 2.0 * total * h / 3.0


class TestTPValue(unittest.TestCase):
    def test_matches_numeric_integration(self):
        for t, df in ((0.188, 268), (2.48, 255), (2.0, 18), (0.75, 268)):
            self.assertAlmostEqual(sig.t_p_value(t, df),
                                   t_p_numeric(t, df), places=6,
                                   msg="t=%s df=%s" % (t, df))

    def test_zero_t_is_one(self):
        self.assertAlmostEqual(sig.t_p_value(0.0, 10), 1.0, places=12)

    def test_symmetric_and_monotone(self):
        self.assertAlmostEqual(sig.t_p_value(-2.5, 30),
                               sig.t_p_value(2.5, 30), places=12)
        self.assertLess(sig.t_p_value(4.0, 30), sig.t_p_value(2.0, 30))

    def test_normal_limit(self):
        # t(1.959964) -> 0.05 for huge df
        self.assertAlmostEqual(sig.t_p_value(1.959964, 2_000_000), 0.05,
                               places=3)

    def test_degenerate_inputs(self):
        self.assertTrue(math.isnan(sig.t_p_value(float("nan"), 10)))
        self.assertTrue(math.isnan(sig.t_p_value(1.0, 0)))


class TestCorrelationHelpers(unittest.TestCase):
    def test_pearson_perfect(self):
        self.assertAlmostEqual(sig.pearson([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)

    def test_spearman_ignores_monotone_shape(self):
        xs = [1, 2, 3, 4, 5]
        ys = [x ** 3 for x in xs]
        self.assertLess(sig.pearson(xs, ys), 0.999)
        self.assertAlmostEqual(sig.spearman(xs, ys), 1.0)

    def test_ranks_average_ties(self):
        self.assertEqual(sig._rank([10.0, 10.0, 5.0]), [2.5, 2.5, 1.0])

    def test_zero_variance_returns_none(self):
        self.assertIsNone(sig.pearson([1, 1, 1], [1, 2, 3]))
        self.assertTrue(math.isnan(sig.corr_p(None, 10)))

    def test_corr_p_known_value(self):
        # r = 0.5, n = 20 -> t = 2.44949 on df = 18 -> p = 0.02477
        p = sig.corr_p(0.5, 20)
        self.assertAlmostEqual(p, 0.02477, places=5)
        self.assertAlmostEqual(p, t_p_numeric(2.449489742783178, 18), places=6)

    def test_fisher_ci_brackets_r_and_contains_zero_at_null(self):
        lo, hi = sig.fisher_ci(0.0, 100)
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertAlmostEqual(lo, -hi, places=12)
        wide = sig.fisher_ci(0.0, 20)
        self.assertGreater(wide[1] - wide[0], hi - lo)

    def test_welch_identical_groups(self):
        out = sig.welch([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(out["diff"], 0.0)
        self.assertAlmostEqual(out["p"], 1.0)


@unittest.skipUnless(JOINED.exists(),
                     "joined_daily.csv not present (generated data, not exported)")
class TestArtifactEndToEnd(unittest.TestCase):
    """Pin the artifact against the committed join table."""

    @classmethod
    def setUpClass(cls):
        cls.report = sig.build_report(JOINED, FINDINGS, permutations=500,
                                      tolerance=5e-4)
        cls.lunch = cls.report["correlations"]["lunch"]
        cls.precip = cls.lunch["precip"]

    def test_populations(self):
        self.assertEqual(self.report["populations"]["weekdays"], 454)
        self.assertEqual(self.report["populations"]["lecture_weekdays"], 270)
        self.assertEqual(self.precip["n"], 270)

    def test_precipitation_numbers(self):
        self.assertAlmostEqual(self.precip["pearson"], -0.0115, places=4)
        self.assertAlmostEqual(self.precip["spearman"], 0.0119, places=4)
        self.assertAlmostEqual(self.precip["pearson_p"], 0.851, places=3)
        self.assertAlmostEqual(self.precip["spearman_p"], 0.846, places=3)
        self.assertAlmostEqual(self.precip["ci95_low"], -0.131, places=3)
        self.assertAlmostEqual(self.precip["ci95_high"], 0.108, places=3)
        self.assertGreater(self.precip["pearson_p"], 0.5)

    def test_permutation_p_agrees_with_t_approximation(self):
        headline = self.report["precip_focus"]["headline"]
        self.assertIn("permutation_p", headline)
        self.assertLessEqual(abs(headline["permutation_p"]
                                 - headline["pearson_p"]), 0.05)

    def test_wet_dry_counts(self):
        wd = self.report["precip_focus"]["wet_vs_dry"]
        self.assertEqual(wd["n_a"], 125)
        self.assertEqual(wd["n_b"], 145)
        self.assertAlmostEqual(wd["diff"], -4.2, places=0)
        self.assertGreater(wd["p"], 0.9)

    def test_verification_gate_against_findings(self):
        verification = self.report["verification"]
        self.assertGreater(verification["n_compared"], 25)
        self.assertLessEqual(verification["pearson"], 5e-4)
        self.assertLessEqual(verification["spearman"], 5e-4)

    def test_degenerate_columns_are_dropped(self):
        self.assertFalse([c for c in self.lunch if c.endswith("_no_time")])

    def test_ols_weather_p_values(self):
        coefs = {c["name"]: c
                 for c in self.report["ols"]["M1w_plus_weather"]["coefs"]}
        self.assertAlmostEqual(coefs["precip"]["t"], -2.48, places=2)
        self.assertAlmostEqual(coefs["precip"]["p"], 0.0138, places=4)
        self.assertAlmostEqual(coefs["tavg"]["p"], 0.304, places=3)
        self.assertEqual(self.report["ols"]["M1w_plus_weather"]["df"], 255)

    def test_markdown_and_json_render(self):
        md = sig.render_markdown(self.report)
        for needle in ("## Precipitation focus", "Bonferroni",
                       "Wet-vs-dry contrast", "**`precip`**"):
            self.assertIn(needle, md)
        json.dumps(self.report)  # must stay serialisable
        self.assertEqual(self.report["multiple_comparisons"]["n_signals"],
                         len(self.lunch))


if __name__ == "__main__":
    unittest.main(verbosity=2)
