#!/usr/bin/env python3
"""Tests for lsf_daily_occupancy.

Run with ``python3 test_lsf_daily_occupancy.py`` from this directory.
Strictly stdlib; all fixtures are synthetic and inline.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lsf_daily_occupancy as occ


class TestParseDauer(unittest.TestCase):
    def test_single_with_suffix(self):
        kind, start, end = occ.parse_dauer("am 11.06.2025 Projekttage")
        self.assertEqual(kind, "single")
        self.assertEqual(start, date(2025, 6, 11))
        self.assertEqual(end, date(2025, 6, 11))

    def test_single_plain(self):
        kind, start, end = occ.parse_dauer("am 24.06.2025")
        self.assertEqual((kind, start, end), ("single", date(2025, 6, 24), date(2025, 6, 24)))

    def test_range(self):
        kind, start, end = occ.parse_dauer("07.04.2025 bis 21.04.2025")
        self.assertEqual((kind, start, end), ("range", date(2025, 4, 7), date(2025, 4, 21)))

    def test_year_rollover_missing_end_year(self):
        kind, start, end = occ.parse_dauer("01.12.2025 bis 15.01.")
        self.assertEqual(kind, "range")
        self.assertEqual(start, date(2025, 12, 1))
        self.assertEqual(end, date(2026, 1, 15))

    def test_yearless_end_within_year(self):
        kind, start, end = occ.parse_dauer("01.02.2025 bis 15.03.")
        self.assertEqual((kind, start, end), ("range", date(2025, 2, 1), date(2025, 3, 15)))

    def test_three_digit_year_treated_as_missing(self):
        # "DD.MM.YYY" is treated like a missing end year.
        kind, start, end = occ.parse_dauer("01.12.2025 bis 15.01.026")
        self.assertEqual(kind, "range")
        self.assertEqual(end, date(2026, 1, 15))

    def test_empty(self):
        self.assertEqual(occ.parse_dauer("")[0], "empty")
        self.assertEqual(occ.parse_dauer(None)[0], "empty")

    def test_unparseable(self):
        self.assertEqual(occ.parse_dauer("Dauer")[0], "unparseable")
        self.assertEqual(occ.parse_dauer("irgendwas")[0], "unparseable")


class TestParseZeit(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(occ.parse_zeit("13:00 bis 15:00"), ("13:00", "15:00", 2.0, "ok"))

    def test_single_digit_hour(self):
        self.assertEqual(occ.parse_zeit("9:15 bis 10:45"), ("09:15", "10:45", 1.5, "ok"))

    def test_missing(self):
        self.assertEqual(occ.parse_zeit(None), (None, None, None, "missing"))
        self.assertEqual(occ.parse_zeit(""), (None, None, None, "missing"))
        self.assertEqual(occ.parse_zeit("Zeit"), (None, None, None, "missing"))
        self.assertEqual(occ.parse_zeit("keine Zeit"), (None, None, None, "missing"))

    def test_end_before_start(self):
        self.assertEqual(occ.parse_zeit("15:00 bis 13:00"), (None, None, None, "negative"))


class TestBuildingRoom(unittest.TestCase):
    def test_standard_with_comma_address(self):
        self.assertEqual(
            occ.extract_building_room("Ulmenstr. 69 - SR 1, Ulmenstr. 69"),
            ("Ulmenstr. 69", "SR 1"),
        )

    def test_standard_with_ha_001(self):
        self.assertEqual(
            occ.extract_building_room(
                "A.-Einstein-Str. 26 - HS 001, A.-Einstein-Str. 26"
            ),
            ("A.-Einstein-Str. 26", "HS 001"),
        )

    def test_empty_room_after_dash(self):
        self.assertEqual(
            occ.extract_building_room("Sonstiges Gebäude (extern / virtuell) - "),
            ("Sonstiges Gebäude (extern / virtuell)", ""),
        )

    def test_comma_in_building(self):
        self.assertEqual(
            occ.extract_building_room(
                "Jakobi-Passage, Kröpeliner Str. 57 - Seminarraum 9, Jakobi-Passage"
            ),
            ("Jakobi-Passage, Kröpeliner Str. 57", "Seminarraum 9"),
        )

    def test_room_with_extra_dash(self):
        self.assertEqual(
            occ.extract_building_room(
                "Ernst-Heydemann-Str. 6 - Beratungsraum ZIM - R. 1.227, Ernst-Heydemann-Str. 6"
            ),
            ("Ernst-Heydemann-Str. 6", "Beratungsraum ZIM - R. 1.227"),
        )

    def test_empty_and_header(self):
        self.assertEqual(occ.extract_building_room(""), (None, None))
        self.assertEqual(occ.extract_building_room("Raum"), (None, None))
        self.assertEqual(occ.extract_building_room(None), (None, None))

    def test_fallback_before_comma(self):
        self.assertEqual(
            occ.extract_building_room("Nur Gebäude, ohne Raum"),
            ("Nur Gebäude", None),
        )


class TestCancellations(unittest.TestCase):
    def test_single(self):
        self.assertEqual(
            occ.parse_cancelled_dates("07.05.2025: Studentische Vollversammlung"),
            {date(2025, 5, 7)},
        )

    def test_multi_tokens(self):
        value = (
            "05.10.2026: 12.10.2026: Workshop 02.11.2026: Workshop "
            "09.11.2026: Workshop 23.11.2026:"
        )
        self.assertEqual(
            occ.parse_cancelled_dates(value),
            {
                date(2026, 10, 5),
                date(2026, 10, 12),
                date(2026, 11, 2),
                date(2026, 11, 9),
                date(2026, 11, 23),
            },
        )

    def test_none_and_header(self):
        self.assertEqual(occ.parse_cancelled_dates(None), set())
        self.assertEqual(occ.parse_cancelled_dates("fällt aus am"), set())


class TestExpandRhythm(unittest.TestCase):
    def test_einzel(self):
        d = date(2025, 6, 11)
        self.assertEqual(occ.expand_rhythm("Einzel", d, d, None), [d])

    def test_woch_boundaries(self):
        got = occ.expand_rhythm(
            "woch", date(2025, 4, 7), date(2025, 4, 21), weekday=1
        )
        self.assertEqual(got, [date(2025, 4, 7), date(2025, 4, 14), date(2025, 4, 21)])

    def test_ger_woch_iso_even(self):
        # 2025-01-06 is Monday of ISO week 2 (even); 2025-01-13 week 3 (odd).
        got = occ.expand_rhythm(
            "gerWoch", date(2025, 1, 6), date(2025, 1, 27), weekday=1
        )
        self.assertEqual(got, [date(2025, 1, 6), date(2025, 1, 20)])

    def test_unger_woch_iso_odd(self):
        got = occ.expand_rhythm(
            "ungerWoch", date(2025, 1, 6), date(2025, 1, 27), weekday=1
        )
        self.assertEqual(got, [date(2025, 1, 13), date(2025, 1, 27)])

    def test_14taegl_anchoring(self):
        got = occ.expand_rhythm(
            "14tägl", date(2025, 4, 7), date(2025, 5, 5), weekday=1
        )
        self.assertEqual(
            got, [date(2025, 4, 7), date(2025, 4, 21), date(2025, 5, 5)]
        )

    def test_vierwoech_and_drewoech(self):
        got4 = occ.expand_rhythm(
            "vierwöch", date(2025, 4, 7), date(2025, 6, 2), weekday=1
        )
        self.assertEqual(got4, [date(2025, 4, 7), date(2025, 5, 5), date(2025, 6, 2)])
        got3 = occ.expand_rhythm(
            "dreiwöch", date(2025, 4, 7), date(2025, 5, 19), weekday=1
        )
        self.assertEqual(got3, [date(2025, 4, 7), date(2025, 4, 28), date(2025, 5, 19)])

    def test_block(self):
        got = occ.expand_rhythm("Block", date(2025, 4, 7), date(2025, 4, 9), None)
        self.assertEqual(got, [date(2025, 4, 7), date(2025, 4, 8), date(2025, 4, 9)])

    def test_block_sa_so(self):
        got = occ.expand_rhythm("BlockSaSo", date(2025, 4, 7), date(2025, 4, 13), None)
        self.assertEqual(got, [date(2025, 4, 12), date(2025, 4, 13)])

    def test_block_sa(self):
        got = occ.expand_rhythm("BlockSa", date(2025, 4, 7), date(2025, 4, 13), None)
        self.assertEqual(got, [date(2025, 4, 12)])


class TestExpandTermin(unittest.TestCase):
    def _stats(self):
        return occ.new_stats()

    def test_status_cancelled_skipped(self):
        stats = self._stats()
        termin = {
            "Tag": "Di.",
            "Zeit": "08:00 bis 10:00",
            "Rhythmus": "woch",
            "Dauer": "08.04.2025 bis 15.04.2025",
            "Raum": "X - Y",
            "Status": "fällt aus",
            "fällt aus am": None,
        }
        self.assertEqual(occ.expand_termin(termin, stats), [])
        self.assertEqual(stats["skip_reasons"], {occ.SKIP_STATUS_CANCELLED: 1})

    def test_header_artifact_skipped(self):
        stats = self._stats()
        termin = {
            "Tag": "Tag",
            "Zeit": "Zeit",
            "Rhythmus": "Rhythmus",
            "Dauer": "Dauer",
            "Raum": "Raum",
            "Status": "Status",
            "fällt aus am": "fällt aus am",
        }
        self.assertEqual(occ.expand_termin(termin, stats), [])
        self.assertEqual(stats["skip_reasons"], {occ.SKIP_HEADER: 1})

    def test_empty_dauer_skipped(self):
        stats = self._stats()
        termin = {
            "Tag": "Mi.",
            "Zeit": "10:00 bis 12:00",
            "Rhythmus": "woch",
            "Dauer": "",
            "Raum": None,
            "Status": "findet statt",
            "fällt aus am": None,
        }
        self.assertEqual(occ.expand_termin(termin, stats), [])
        self.assertEqual(stats["skip_reasons"], {occ.SKIP_EMPTY_DAUER: 1})

    def test_unknown_rhythm_skipped(self):
        stats = self._stats()
        termin = {
            "Tag": "Mi.",
            "Zeit": "10:00 bis 12:00",
            "Rhythmus": "monatlich",
            "Dauer": "07.05.2025 bis 07.05.2026",
            "Raum": None,
            "Status": "findet statt",
            "fällt aus am": None,
        }
        self.assertEqual(occ.expand_termin(termin, stats), [])
        self.assertEqual(stats["skip_reasons"], {occ.SKIP_UNKNOWN_RHYTHM: 1})
        self.assertEqual(stats["unknown_rhythms"], {"monatlich": 1})

    def test_einzel_with_range_skipped(self):
        stats = self._stats()
        termin = {
            "Tag": "Mo.",
            "Zeit": "10:00 bis 12:00",
            "Rhythmus": "Einzel",
            "Dauer": "07.04.2025 bis 21.04.2025",
            "Raum": None,
            "Status": "findet statt",
            "fällt aus am": None,
        }
        self.assertEqual(occ.expand_termin(termin, stats), [])
        self.assertEqual(stats["skip_reasons"], {occ.SKIP_EINZEL_WITH_RANGE: 1})

    def test_negative_time_skipped(self):
        stats = self._stats()
        termin = {
            "Tag": "Mo.",
            "Zeit": "15:00 bis 13:00",
            "Rhythmus": "woch",
            "Dauer": "07.04.2025 bis 14.04.2025",
            "Raum": None,
            "Status": "findet statt",
            "fällt aus am": None,
        }
        self.assertEqual(occ.expand_termin(termin, stats), [])
        self.assertEqual(stats["skip_reasons"], {occ.SKIP_TIME_NEGATIVE: 1})

    def test_missing_time_emits_nulls(self):
        stats = self._stats()
        termin = {
            "Tag": "Mo.",
            "Zeit": None,
            "Rhythmus": "Einzel",
            "Dauer": "am 07.04.2025",
            "Raum": None,
            "Status": "findet statt",
            "fällt aus am": None,
        }
        got = occ.expand_termin(termin, stats)
        self.assertEqual(got, [(date(2025, 4, 7), None, None, None)])

    def test_multi_date_cancellation_dropped(self):
        stats = self._stats()
        termin = {
            "Tag": "Do.",
            "Zeit": "10:00 bis 12:00",
            "Rhythmus": "woch",
            "Dauer": "03.04.2025 bis 17.04.2025",
            "Raum": None,
            "Status": "findet statt",
            "fällt aus am": "10.04.2025: entfällt, 17.04.2025: Feiertag",
        }
        got = occ.expand_termin(termin, stats)
        self.assertEqual([d for d, *_ in got], [date(2025, 4, 3)])
        self.assertEqual(stats["cancelled_dates_dropped"], 2)


class TestAggregate(unittest.TestCase):
    def test_building_null_becomes_empty_string(self):
        rows = [
            {"date": "2025-04-07", "building": None, "hours": None, "publishid": 1},
            {"date": "2025-04-07", "building": None, "hours": 2.0, "publishid": 1},
            {"date": "2025-04-07", "building": None, "hours": 1.5, "publishid": 2},
        ]
        daily = occ.aggregate_daily(rows)
        self.assertEqual(len(daily), 1)
        self.assertEqual(daily[0]["building"], "")
        self.assertEqual(daily[0]["sessions"], 3)
        self.assertEqual(daily[0]["session_hours"], 3.5)
        self.assertEqual(daily[0]["courses"], 2)
        self.assertEqual(daily[0]["sessions_no_time"], 1)


class TestEndToEnd(unittest.TestCase):
    def _course(self, publishid, title, termine):
        return {
            "publishid": publishid,
            "title": title,
            "number": "1",
            "type": "Vorlesung",
            "semester": "SS 2025",
            "institution": None,
            "detail_url": "https://example.invalid",
            "details": {"Veranstaltungsart": "Vorlesung", "termine": termine},
        }

    def _termin(self, **overrides):
        base = {
            "Tag": "Mo.",
            "Zeit": "10:00 bis 12:00",
            "Rhythmus": "woch",
            "Dauer": "07.04.2025 bis 21.04.2025",
            "Raum": "A.-Einstein-Str. 26 - HS 001, A.-Einstein-Str. 26",
            "Status": "findet statt",
            "fällt aus am": None,
        }
        base.update(overrides)
        return base

    def test_full_pipeline(self):
        items = [
            self._course(
                101,
                "Einführung, Teil 1",  # comma -> CSV quoting
                [
                    self._termin(),
                    self._termin(
                        Tag="Tag",
                        Zeit="Zeit",
                        Rhythmus="Rhythmus",
                        Dauer="Dauer",
                        Raum="Raum",
                        Status="Status",
                        **{"fällt aus am": "fällt aus am"},
                    ),
                    self._termin(
                        Tag="Di.",
                        Zeit="08:00 bis 10:00",
                        Rhythmus="woch",
                        Dauer="08.04.2025 bis 15.04.2025",
                        Status="fällt aus",
                    ),
                    self._termin(
                        Tag="Di.",
                        Zeit=None,
                        Rhythmus="Einzel",
                        Dauer="am 24.06.2025",
                        Raum="Ulmenstr. 69 - SR 1, Ulmenstr. 69",
                    ),
                    self._termin(
                        Tag="Mi.",
                        Rhythmus="woch",
                        Dauer="",
                        Raum="Sonstiges Gebäude (extern / virtuell) - ",
                    ),
                ],
            ),
            self._course(
                202,
                "Statistik",
                [
                    self._termin(
                        Tag="Do.",
                        Dauer="03.04.2025 bis 17.04.2025",
                        Raum="Schillingallee 70d - SR 6, Biomedicum, Schillingallee 70d",
                        **{"fällt aus am": "10.04.2025: entfällt"},
                    )
                ],
            ),
        ]
        document = {
            "query": "test",
            "total_hits": len(items),
            "returned": len(items),
            "items": items,
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lsf_dir = tmp_path / "lsf"
            out_dir = tmp_path / "out"
            lsf_dir.mkdir()
            (lsf_dir / "20251.json").write_text(
                json.dumps(document), encoding="utf-8"
            )

            rc = occ.main(
                [
                    "--lsf-dir",
                    str(lsf_dir),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)

            with (out_dir / "occurrences.csv").open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(
                list(rows[0].keys()),
                [
                    "publishid",
                    "title",
                    "type",
                    "semester_file",
                    "date",
                    "weekday",
                    "start",
                    "end",
                    "hours",
                    "building",
                    "room",
                    "rhythm",
                ],
            )
            self.assertEqual(len(rows), 6)
            # sorted by date -> first is 2025-04-03
            self.assertEqual(rows[0]["date"], "2025-04-03")
            self.assertEqual(rows[0]["building"], "Schillingallee 70d")
            self.assertEqual(rows[-1]["date"], "2025-06-24")
            self.assertEqual(rows[-1]["building"], "Ulmenstr. 69")
            self.assertEqual(rows[-1]["start"], "")
            self.assertEqual(rows[-1]["hours"], "")
            # title quoting round-trips
            self.assertEqual(
                {r["title"] for r in rows},
                {"Einführung, Teil 1", "Statistik"},
            )
            self.assertEqual(rows[0]["semester_file"], "20251")

            with (out_dir / "daily_building.csv").open(
                encoding="utf-8", newline=""
            ) as fh:
                daily = list(csv.DictReader(fh))
            self.assertEqual(
                list(daily[0].keys()),
                [
                    "date",
                    "building",
                    "sessions",
                    "session_hours",
                    "courses",
                    "sessions_no_time",
                ],
            )
            by_key = {(r["date"], r["building"]): r for r in daily}
            self.assertEqual(len(daily), 6)
            self.assertEqual(by_key[("2025-04-03", "Schillingallee 70d")]["sessions"], "1")
            self.assertEqual(
                by_key[("2025-06-24", "Ulmenstr. 69")]["sessions_no_time"], "1"
            )
            self.assertEqual(
                by_key[("2025-06-24", "Ulmenstr. 69")]["session_hours"], "0"
            )

            report = json.loads(
                (out_dir / "occupancy_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["total_items"], 2)
            self.assertEqual(report["total_termine"], 6)
            self.assertEqual(report["occurrence_rows"], 6)
            self.assertEqual(report["date_min"], "2025-04-03")
            self.assertEqual(report["date_max"], "2025-06-24")
            self.assertEqual(report["skip_reasons"][occ.SKIP_HEADER], 1)
            self.assertEqual(report["skip_reasons"][occ.SKIP_STATUS_CANCELLED], 1)
            self.assertEqual(report["skip_reasons"][occ.SKIP_EMPTY_DAUER], 1)
            self.assertEqual(report["cancelled_dates_dropped"], 1)
            self.assertEqual(report["occurrences_no_time"], 1)
            self.assertEqual(report["rhythm_counts"], {"woch": 2, "Einzel": 1})
            self.assertEqual(
                report["per_semester_file"]["20251"],
                {"items": 2, "termine": 6, "occurrences": 6},
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
