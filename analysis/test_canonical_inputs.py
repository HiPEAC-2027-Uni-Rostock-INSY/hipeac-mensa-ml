#!/usr/bin/env python3
"""Tests for the canonical input loaders of the legacy analysis scripts.

Run with ``python3 test_canonical_inputs.py`` from this directory, or with
``python -m pytest analysis`` from the repo root. Strictly stdlib; all
fixtures are synthetic and inline. The legacy scripts must read the pipeline
artifacts under ``data/canonical/`` and keep no private snapshot copy.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import canonical_inputs as ci

HERE = Path(__file__).resolve().parent
SCRIPTS = (
    "analyze_weekday_sales.py",
    "analyze_weekly_sales.py",
    "analyze_rain_sales.py",
    "analyze_holiday_distance.py",
)


def _write_json(tmp_dir: Path, name: str, payload: object) -> Path:
    path = tmp_dir / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _mensa_payload(records: list[dict]) -> dict:
    return {"schema_version": "v3", "data": records}


class TestCanonicalPaths(unittest.TestCase):
    def test_mensa_path_below_repo_root(self):
        self.assertEqual(
            ci.canonical_mensa_path(Path("/some/repo")),
            Path("/some/repo/data/canonical/mensa.json"),
        )

    def test_semesterstatus_path_below_repo_root(self):
        self.assertEqual(
            ci.canonical_semesterstatus_path("/some/repo"),
            Path("/some/repo/data/canonical/semesterstatus.json"),
        )

    def test_repo_root_from_script_location(self):
        # the loader lives at <repo>/analysis/.
        repo_root = HERE.parent
        self.assertEqual(
            ci.canonical_mensa_path(repo_root),
            repo_root / "data" / "canonical" / "mensa.json",
        )
        self.assertEqual(
            ci.canonical_semesterstatus_path(repo_root),
            repo_root / "data" / "canonical" / "semesterstatus.json",
        )


class TestSchemaVersionGuards(unittest.TestCase):
    def test_mensa_rejects_unexpected_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                {"schema_version": "v2", "data": []},
            )
            with self.assertRaises(SystemExit) as raised:
                list(ci.iter_mensa_records(path))
            self.assertIn("mensa", str(raised.exception))
            self.assertIn("v2", str(raised.exception))

    def test_mensa_rejects_missing_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(Path(tmp), "mensa.json", {"data": []})
            with self.assertRaises(SystemExit) as raised:
                list(ci.iter_mensa_records(path))
            self.assertIn("want v3", str(raised.exception))

    def test_semesterstatus_rejects_unexpected_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "semesterstatus.json",
                {"schema_version": "v2", "data": {"feiertage": []}},
            )
            with self.assertRaises(SystemExit) as raised:
                ci.load_holiday_dates(path)
            self.assertIn("semesterstatus", str(raised.exception))

    def test_semesterstatus_rejects_missing_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp), "semesterstatus.json", {"data": {"feiertage": []}}
            )
            with self.assertRaises(SystemExit) as raised:
                ci.load_holiday_dates(path)
            self.assertIn("want v1", str(raised.exception))


class TestIterMensaRecords(unittest.TestCase):
    def test_yields_triples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload(
                    [
                        {"date": "2025-01-06", "component": "Nudeln", "sold": 12.5},
                        {"date": "2025-01-07", "component": "Kartoffeln", "sold": 3},
                    ]
                ),
            )
            self.assertEqual(
                list(ci.iter_mensa_records(path)),
                [
                    ("2025-01-06", "Nudeln", 12.5),
                    ("2025-01-07", "Kartoffeln", 3.0),
                ],
            )

    def test_year_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload(
                    [
                        {"date": "2024-12-30", "component": "Nudeln", "sold": 1.0},
                        {"date": "2025-01-06", "component": "Nudeln", "sold": 2.0},
                    ]
                ),
            )
            self.assertEqual(
                list(ci.iter_mensa_records(path, year=2025)),
                [("2025-01-06", "Nudeln", 2.0)],
            )

    def test_incomplete_records_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload(
                    [
                        {"component": "Nudeln", "sold": 1.0},
                        {"date": "", "component": "Nudeln", "sold": 2.0},
                        {"date": "2025-02-03", "sold": 3.0},
                        {"date": "2025-02-04", "component": "Reis", "sold": 4.0},
                    ]
                ),
            )
            self.assertEqual(
                list(ci.iter_mensa_records(path)),
                [("2025-02-04", "Reis", 4.0)],
            )

    def test_missing_sold_counts_as_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload([{"date": "2025-03-03", "component": "Nudeln"}]),
            )
            self.assertEqual(
                list(ci.iter_mensa_records(path)),
                [("2025-03-03", "Nudeln", 0.0)],
            )

    def test_missing_data_key_yields_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(Path(tmp), "mensa.json", {"schema_version": "v3"})
            self.assertEqual(list(ci.iter_mensa_records(path)), [])


class TestLoadSalesByDate(unittest.TestCase):
    def test_sums_components_per_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload(
                    [
                        {"date": "2025-01-06", "component": "Nudeln", "sold": 2.5},
                        {"date": "2025-01-06", "component": "Kartoffeln", "sold": 1.5},
                        {"date": "2025-01-06", "component": "Apfelmus", "sold": 99.0},
                        {"date": "2025-01-07", "component": "Nudeln", "sold": 4.0},
                    ]
                ),
            )
            self.assertEqual(
                ci.load_sales_by_date(path, {"Nudeln", "Kartoffeln"}),
                {"2025-01-06": 4.0, "2025-01-07": 4.0},
            )

    def test_year_restricts_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload(
                    [
                        {"date": "2024-12-30", "component": "Nudeln", "sold": 1.0},
                        {"date": "2025-01-06", "component": "Nudeln", "sold": 2.0},
                    ]
                ),
            )
            self.assertEqual(
                ci.load_sales_by_date(path, {"Nudeln"}, year=2025),
                {"2025-01-06": 2.0},
            )

    def test_no_matching_component_yields_empty_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload([{"date": "2025-01-06", "component": "Nudeln", "sold": 2.0}]),
            )
            self.assertEqual(ci.load_sales_by_date(path, {"Reis"}), {})


class TestComponentSalesPerDate(unittest.TestCase):
    def test_missing_component_day_sums_on_its_own_date(self):
        # Day 2 has no Kartoffeln, day 3 no Nudeln. A positional zip of the
        # per-component lists would pair day 2's Reis with day 3's Kartoffeln
        # (and truncate day 3 entirely); Gesamt must aggregate by date.
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload(
                    [
                        {"date": "2025-01-06", "component": "Kartoffeln", "sold": 2.0},
                        {"date": "2025-01-06", "component": "Reis/Curryreis/Chilireis", "sold": 3.0},
                        {"date": "2025-01-06", "component": "Nudeln", "sold": 5.0},
                        {"date": "2025-01-07", "component": "Reis/Curryreis/Chilireis", "sold": 4.0},
                        {"date": "2025-01-07", "component": "Nudeln", "sold": 1.0},
                        {"date": "2025-01-08", "component": "Kartoffeln", "sold": 7.0},
                        {"date": "2025-01-08", "component": "Reis/Curryreis/Chilireis", "sold": 2.0},
                    ]
                ),
            )
            components = {
                "Kartoffeln",
                "Reis/Curryreis/Chilireis",
                "Nudeln",
            }
            by_date = ci.load_component_sales_by_date(path, components)
            self.assertEqual(
                by_date["2025-01-07"],
                {"Reis/Curryreis/Chilireis": 4.0, "Nudeln": 1.0},
            )
            self.assertEqual(
                ci.total_sales_by_date(by_date),
                {
                    "2025-01-06": 10.0,
                    "2025-01-07": 5.0,
                    "2025-01-08": 9.0,
                },
            )

    def test_repeated_component_on_a_date_is_summed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "mensa.json",
                _mensa_payload(
                    [
                        {"date": "2025-01-06", "component": "Nudeln", "sold": 2.0},
                        {"date": "2025-01-06", "component": "Nudeln", "sold": 1.0},
                    ]
                ),
            )
            by_date = ci.load_component_sales_by_date(path, {"Nudeln"})
            self.assertEqual(by_date, {"2025-01-06": {"Nudeln": 3.0}})


class TestLoadHolidayDates(unittest.TestCase):
    def test_reads_canonical_feiertage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "semesterstatus.json",
                {
                    "schema_version": "v1",
                    "data": {
                        "semesterstatus": [],
                        "feiertage": [
                            {"date": "2025-01-01", "weekday": "Mittwoch", "occasion": "Neujahr"},
                            {"date": "2025-04-18", "weekday": "Freitag", "occasion": "Karfreitag"},
                        ],
                    },
                },
            )
            self.assertEqual(
                ci.load_holiday_dates(path),
                {"2025-01-01", "2025-04-18"},
            )

    def test_entries_without_date_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "semesterstatus.json",
                {
                    "schema_version": "v1",
                    "data": {"feiertage": [{"date": ""}, {"occasion": "Neujahr"}]},
                },
            )
            self.assertEqual(ci.load_holiday_dates(path), set())

    def test_missing_feiertage_key_yields_empty_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(Path(tmp), "semesterstatus.json", {"schema_version": "v1"})
            self.assertEqual(ci.load_holiday_dates(path), set())


class TestLegacyScriptsUseCanonicalInputs(unittest.TestCase):
    def test_scripts_are_wired_to_canonical_paths(self):
        for name in SCRIPTS:
            source = (HERE / name).read_text(encoding="utf-8")
            with self.subTest(script=name):
                self.assertIn("canonical_mensa_path(REPO_ROOT)", source)
                # no private snapshot copy in a local data folder
                self.assertNotIn('"data"', source)
                self.assertNotIn("'data'", source)

    def test_holiday_script_reads_the_semesterstatus_artifact(self):
        source = (HERE / "analyze_holiday_distance.py").read_text(encoding="utf-8")
        self.assertIn("canonical_semesterstatus_path(REPO_ROOT)", source)
        self.assertIn("load_holiday_dates", source)


if __name__ == "__main__":
    unittest.main()
