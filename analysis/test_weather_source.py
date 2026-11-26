#!/usr/bin/env python3
"""Tests for the canonical weather source used by analyze_rain_sales.py.

Run with ``python3 test_weather_source.py`` from this directory.
Strictly stdlib; all fixtures are synthetic and inline. The canonical
``data/canonical/weather.json`` artifact (schema v1) is the only weather
input; there is no private snapshot copy.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import weather_source as ws

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "analyze_rain_sales.py"


def _write_weather(tmp_dir: Path, payload: object) -> Path:
    path = tmp_dir / "weather.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestCanonicalWeatherPath(unittest.TestCase):
    def test_resolves_below_repo_root(self):
        repo_root = Path("/some/repo")
        self.assertEqual(
            ws.canonical_weather_path(repo_root),
            Path("/some/repo/data/canonical/weather.json"),
        )

    def test_accepts_str_and_path(self):
        self.assertEqual(
            ws.canonical_weather_path("/some/repo"),
            ws.canonical_weather_path(Path("/some/repo")),
        )

    def test_repo_root_from_script_location(self):
        # analyze_rain_sales.py lives at <repo>/analysis/.
        repo_root = SCRIPT.resolve().parents[1]
        path = ws.canonical_weather_path(repo_root)
        self.assertEqual(
            path,
            repo_root / "data" / "canonical" / "weather.json",
        )

    def test_script_is_wired_to_canonical_path(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("canonical_weather_path(REPO_ROOT)", source)


class TestSchemaVersionGuard(unittest.TestCase):
    def test_rejects_unexpected_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_weather(
                Path(tmp),
                {"schema_version": "v0", "data": []},
            )
            with self.assertRaises(SystemExit) as raised:
                ws.load_precipitation_by_date(path)
            self.assertIn("weather", str(raised.exception))
            self.assertIn("v0", str(raised.exception))

    def test_rejects_missing_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_weather(Path(tmp), {"data": []})
            with self.assertRaises(SystemExit) as raised:
                ws.load_precipitation_by_date(path)
            self.assertIn("want v1", str(raised.exception))


class TestLoadPrecipitationByDate(unittest.TestCase):
    def test_maps_dates_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_weather(
                Path(tmp),
                {
                    "schema_version": "v1",
                    "data": [
                        {
                            "date": "2025-01-01",
                            "location": "warnemuende",
                            "precipitation_mm": 1.7,
                            "temperature_c": 4.0,
                        },
                        {
                            "date": "2025-01-02",
                            "location": "warnemuende",
                            "precipitation_mm": 0.0,
                            "temperature_c": 3.0,
                        },
                    ],
                },
            )
            self.assertEqual(
                ws.load_precipitation_by_date(path),
                {"2025-01-01": 1.7, "2025-01-02": 0.0},
            )

    def test_null_precipitation_fills_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_weather(
                Path(tmp),
                {
                    "schema_version": "v1",
                    "data": [
                        {
                            "date": "2025-02-01",
                            "precipitation_mm": None,
                        }
                    ],
                },
            )
            self.assertEqual(ws.load_precipitation_by_date(path), {"2025-02-01": 0.0})

    def test_negative_precipitation_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_weather(
                Path(tmp),
                {
                    "schema_version": "v1",
                    "data": [
                        {"date": "2025-03-01", "precipitation_mm": -999.0},
                        {"date": "2025-03-02", "precipitation_mm": 2.5},
                    ],
                },
            )
            self.assertEqual(ws.load_precipitation_by_date(path), {"2025-03-02": 2.5})

    def test_missing_date_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_weather(
                Path(tmp),
                {
                    "schema_version": "v1",
                    "data": [
                        {"precipitation_mm": 3.0},
                        {"date": "", "precipitation_mm": 4.0},
                        {"date": "2025-04-01", "precipitation_mm": 5.0},
                    ],
                },
            )
            self.assertEqual(ws.load_precipitation_by_date(path), {"2025-04-01": 5.0})

    def test_missing_data_key_yields_empty_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_weather(Path(tmp), {"schema_version": "v1"})
            self.assertEqual(ws.load_precipitation_by_date(path), {})


if __name__ == "__main__":
    unittest.main()
