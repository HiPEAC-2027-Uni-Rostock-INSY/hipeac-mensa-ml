#!/usr/bin/env python3
"""Canonicalize the academic calendar + MV holidays into one JSON artifact.

Iteration 4 (semester phase and holidays, decision 1)
folds the academic-calendar interval tables (``semesterstatus.py``) and the
Mecklenburg-Vorpommern public holidays
(``data/raw/feiertage/feiertage-mecklenburg-vorpommern-2023-2026.csv``) into
a single canonical artifact, ``data/canonical/semesterstatus.json`` (schema
v1). The gradient-boosting layer (``src/gradient-boosting/gbcalendar.py``)
joins it by date and never imports ``semesterstatus.py`` directly.

This generator folds in and supersedes the former
``src/data-processing/feiertage/feiertage_json.py`` (and its driver
``generate_feiertage_json.sh``): the holidays are parsed here, with the
provenance/validation the old throwaway script lacked.

Usage:
    ./generate_semesterstatus_json.sh          # writes data/canonical/
    python3 semesterstatus_json.py             # writes ./output.json only

The script is stdlib-only (like the mensa/weather converters). It imports the
interval tables from ``semesterstatus.py`` rather than duplicating them, and
fails loudly on any structural inconsistency.

Output contract (schema v1) — must satisfy the loader in
``src/gradient-boosting/gbcalendar.py``:

    {
      "schema_version": "v1",
      "data": {
        "semesterstatus": [
          {"code": 0, "label": "vorlesungszeit", "intervals": [["YYYY-MM-DD", ...]]},
          ...
        ],
        "feiertage": [
          {"date": "YYYY-MM-DD", "weekday": "...", "occasion": "..."},
          ...
        ]
      },
      "provenance": {
        "generator": ..., "generated_at": ..., "schema_version": "v1",
        "source_urls": [...],
        "inputs": {"<name>": {"path": ..., "sha256": ...}},
        "notes": [...]
      }
    }

All seven raw status codes are emitted, including code 5
(``vorlesungsfrei``), which has no interval table of its own and is emitted
with an empty ``intervals`` list: the GB loader requires every code used by
the phase-collapse map (0-6) to be present, and treats an empty set as "never
matches" so the collapse default (break) applies.
"""

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

sys.path.insert(0, str(SCRIPT_DIR))
import semesterstatus  # noqa: E402  (local module, imported from SCRIPT_DIR)

SCHEMA_VERSION = "v1"

HOLIDAYS_CSV = (
    REPO_ROOT
    / "data/raw/feiertage/feiertage-mecklenburg-vorpommern-2023-2026.csv"
)
SEMESTERSTATUS_PY = SCRIPT_DIR / "semesterstatus.py"
SCHEMA_DOC = REPO_ROOT / "docs/schemas/semesterstatus.md"

# code -> (module attribute holding the interval table, canonical label)
CODE_TABLES = {
    0: ("vorlesungszeit", "vorlesungszeit"),
    1: ("pruefungszeit", "pruefungszeit"),
    2: ("lehramtsfrei", "lehramtsfrei"),
    3: ("ferien", "ferien"),
    4: ("projektwoche", "projektwoche"),
    5: (None, "vorlesungsfrei"),  # unmapped default; no interval table
    6: ("einfuehrungsw", "einfuehrungswoche"),
}

# The raw CSV carries 11 rows per year (44 total), NOT the 13 stated in the
# Mecklenburg-Vorpommern has 11 statutory public
# holidays per year (Neujahr, Internationaler Frauentag, Karfreitag,
# Ostermontag, Tag der Arbeit, Christi Himmelfahrt, Pfingstmontag, Tag der
# Deutschen Einheit, Reformationstag, 1./2. Weihnachtsfeiertag). The raw CSV
# is the authoritative source and is parsed as-is; see the report note. The
# expected count is asserted per year so a silently short CSV fails loudly.
EXPECTED_HOLIDAY_YEARS = {2023, 2024, 2025, 2026}
EXPECTED_HOLIDAYS_PER_YEAR = 11


def int_to_iso(date_int):
    """``20240129`` -> ``"2024-01-29"`` (strict 8-digit integer)."""
    text = str(date_int)
    if len(text) != 8 or not text.isdigit():
        raise ValueError(f"malformed date integer {date_int!r}")
    return f"{text[0:4]}-{text[4:6]}-{text[6:8]}"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dmy_to_iso(date_dmy):
    """``"01.01.2023"`` -> ``"2023-01-01"``."""
    parts = date_dmy.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"malformed holiday date {date_dmy!r}")
    day, month, year = parts
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def load_holidays():
    """Parse the MV holidays CSV into ``[{date, weekday, occasion}, ...]``.

    The raw file is semicolon-separated, BOM-prefixed on the first line, with
    ``DD.MM.YYYY`` dates and a header-less ``date;weekday;occasion`` layout.
    """
    if not HOLIDAYS_CSV.exists():
        raise SystemExit(f"holidays CSV not found: {HOLIDAYS_CSV}")

    holidays = []
    # utf-8-sig strips the UTF-8 BOM the raw file carries
    with open(HOLIDAYS_CSV, encoding="utf-8-sig") as f:
        for lineno, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 3:
                raise SystemExit(
                    f"{HOLIDAYS_CSV}:{lineno}: expected 3 fields, got {parts!r}"
                )
            date, weekday, occasion = parts[0], parts[1], parts[2]
            holidays.append(
                {
                    "date": dmy_to_iso(date),
                    "weekday": weekday,
                    "occasion": occasion,
                }
            )

    if not holidays:
        raise SystemExit(f"{HOLIDAYS_CSV}: no holiday rows parsed")

    # sanity: 13 public holidays per expected year, unique (date) pairs
    by_year = {}
    seen = set()
    for holiday in holidays:
        iso = holiday["date"]
        if iso in seen:
            raise SystemExit(f"{HOLIDAYS_CSV}: duplicate holiday date {iso}")
        seen.add(iso)
        by_year.setdefault(int(iso[:4]), []).append(iso)

    if set(by_year) != EXPECTED_HOLIDAY_YEARS:
        raise SystemExit(
            f"{HOLIDAYS_CSV}: holiday years {sorted(by_year)} != "
            f"expected {sorted(EXPECTED_HOLIDAY_YEARS)}"
        )
    for year, dates in sorted(by_year.items()):
        if len(dates) != EXPECTED_HOLIDAYS_PER_YEAR:
            raise SystemExit(
                f"{HOLIDAYS_CSV}: {year} has {len(dates)} holidays, expected "
                f"{EXPECTED_HOLIDAYS_PER_YEAR}"
            )
    return holidays


def build_semesterstatus():
    """Read the interval tables from ``semesterstatus.py`` and validate them."""
    entries = []
    for code, (attr, label) in CODE_TABLES.items():
        if attr is None:
            raw_intervals = []
        else:
            if not hasattr(semesterstatus, attr):
                raise SystemExit(
                    f"semesterstatus.{attr} missing (needed for raw code {code})"
                )
            raw_intervals = getattr(semesterstatus, attr)

        intervals = []
        for interval in raw_intervals:
            if len(interval) != 2:
                raise SystemExit(
                    f"raw code {code}: malformed interval {interval!r}"
                )
            start, end = int_to_iso(interval[0]), int_to_iso(interval[1])
            if start > end:
                raise SystemExit(
                    f"raw code {code}: interval start {start} is after end {end}"
                )
            intervals.append([start, end])

        entries.append({"code": code, "label": label, "intervals": intervals})
    return entries


def load_source_urls():
    """Extract the official source URLs listed in the schema doc."""
    if not SCHEMA_DOC.exists():
        return []
    text = SCHEMA_DOC.read_text(encoding="utf-8")
    urls = []
    for match in re.findall(r"https?://[^\s)>\]]+", text):
        # drop trailing markdown/punctuation artefacts
        urls.append(match.rstrip(".,;"))
    # de-duplicate, preserve order
    return list(dict.fromkeys(urls))


def build_payload():
    return {
        "schema_version": SCHEMA_VERSION,
        "data": {
            "semesterstatus": build_semesterstatus(),
            "feiertage": load_holidays(),
        },
        "provenance": {
            "generator": "src/data-processing/semesterstatus/semesterstatus_json.py",
            "generated_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "schema_version": SCHEMA_VERSION,
            "source_urls": load_source_urls(),
            "inputs": {
                "semesterstatus.py": {
                    "path": "src/data-processing/semesterstatus/semesterstatus.py",
                    "sha256": sha256_file(SEMESTERSTATUS_PY),
                },
                "feiertage-mecklenburg-vorpommern-2023-2026.csv": {
                    "path": (
                        "data/raw/feiertage/"
                        "feiertage-mecklenburg-vorpommern-2023-2026.csv"
                    ),
                    "sha256": sha256_file(HOLIDAYS_CSV),
                },
            },
            "notes": [
                "Academic-calendar intervals are manually extracted from the "
                "official University of Rostock semester-planning PDFs; see "
                "the source_urls and docs/schemas/semesterstatus.md.",
                "v1: the WS 2023/24 Pruefungszeit end date 2024-03-31 is "
                "PATTERN-INFERRED and NOT officially verified. The original "
                "entry (20240129,20240128) was empty (start > end); it was "
                "fixed to (20240129,20240331) following the neighbouring "
                "years' pattern. Easter 2024 fell on 2024-03-31, so the true "
                "exam end may be a few days earlier.",
                "Known overlap in the source module: lehramtsfrei "
                "(20250302,20250327) overlaps (20250224,20250321). Left "
                "as-is; overlaps are resolved by the consumer's priority "
                "order and are harmless.",
                "MV public holidays are parsed from the raw CSV (11 per year, "
                "2023-2026: MV has 11 statutory holidays). The former "
                "standalone feiertage_json.py is superseded by this "
                "generator.",
                "All seven raw status codes 0-6 are emitted; code 5 "
                "(vorlesungsfrei) has no interval table and is emitted with an "
                "empty interval list (the phase-collapse default is break).",
            ],
        },
    }


def main():
    payload = build_payload()
    output = Path("output.json")
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"wrote {output}: "
        f"{len(payload['data']['semesterstatus'])} status codes, "
        f"{len(payload['data']['feiertage'])} holidays"
    )


if __name__ == "__main__":
    main()
