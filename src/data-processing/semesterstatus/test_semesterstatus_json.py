#!/usr/bin/env python3
"""Contract test for the canonical semesterstatus artifact (schema v1).

Validates the generated ``data/canonical/semesterstatus.json`` against the
gradient-boosting layer's own loader/validation
(``src/gradient-boosting/gbcalendar.py``), plus sanity checks on the
holiday and semester counts. Run from anywhere with the worktree venv::

    .venv/bin/python src/data-processing/semesterstatus/test_semesterstatus_json.py

Assumes the artifact already exists (run
``src/data-processing/semesterstatus/generate_semesterstatus_json.sh`` first).
Exits non-zero on the first failed check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
GB_DIR = SCRIPT_DIR.parents[1] / "gradient-boosting"
sys.path.insert(0, str(GB_DIR))

import pandas as pd  # noqa: E402

import gbcalendar  # noqa: E402
from gbcalendar import compute_calendar_features, load_semesterstatus  # noqa: E402

ARTIFACT = gbcalendar.DEFAULT_SEMESTERSTATUS_PATH


def main() -> int:
    if not ARTIFACT.is_file():
        # The artifact lives under the excluded data/ tree, so public exports never have it.
        print("Skipped: semesterstatus artifact not generated "
              "(run generate_semesterstatus_json.sh)")
        return 0

    # 1. the GB loader/validator accepts the generated artifact
    calendar = load_semesterstatus(ARTIFACT)
    print(f"ok: gbcalendar.load_semesterstatus accepted {ARTIFACT}")

    payload = json.loads(ARTIFACT.read_text(encoding="utf-8"))

    # 2. 11 holidays x 4 years = 44 (the raw CSV carries 11 MV public
    #    holidays per year, not the 13 stated in the documentation; the raw
    #    CSV is authoritative and is parsed as-is)
    feiertage = payload["data"]["feiertage"]
    assert len(feiertage) == 44, f"expected 44 feiertage, got {len(feiertage)}"
    assert all("date" in h and "occasion" in h for h in feiertage)
    by_year = {}
    for holiday in feiertage:
        by_year.setdefault(holiday["date"][:4], 0)
        by_year[holiday["date"][:4]] += 1
    assert by_year == {"2023": 11, "2024": 11, "2025": 11, "2026": 11}, by_year
    print("ok: 44 feiertage entries (11/year x 4) with date/occasion")

    # 3. all seven raw codes present; all intervals well-formed (start <= end)
    codes = {entry["code"] for entry in payload["data"]["semesterstatus"]}
    assert codes == set(range(7)), f"codes {sorted(codes)} != 0..6"
    for entry in payload["data"]["semesterstatus"]:
        for start, end in entry["intervals"]:
            assert start <= end, f"code {entry['code']}: {start} > {end}"
    print("ok: all 7 codes present, every interval start <= end")

    # 4. the v1 pattern-inferred fix is present
    pruefung = next(
        e for e in payload["data"]["semesterstatus"] if e["code"] == 1
    )
    assert ["2024-01-29", "2024-03-31"] in pruefung["intervals"], (
        f"fixed interval missing: {pruefung['intervals']}"
    )
    print("ok: fixed interval ['2024-01-29', '2024-03-31'] present")

    # 5. 2024-10-31 is a feiertag (Reformationstag)
    dates = {h["date"] for h in feiertage}
    assert "2024-10-31" in dates, "2024-10-31 missing from feiertage"
    print("ok: 2024-10-31 present as a feiertag")

    # 6. known days map to the expected collapsed phase
    probes = {
        "2023-10-16": "lecture",  # start of WS 2023/24 Vorlesungszeit
        "2024-02-15": "exam",     # inside the fixed WS 2023/24 Pruefungszeit
        "2026-05-25": "special",  # Projektwoche 2026 (incl. Pfingstmontag)
        "2026-05-26": "special",
        "2026-05-27": "special",
        "2026-05-28": "special",
        "2026-05-29": "special",
    }
    frame = compute_calendar_features(pd.to_datetime(list(probes)), calendar)
    got = frame["semester_phase"].tolist()
    expected = [probes[d] for d in probes]
    assert got == expected, f"phase mismatch: {dict(zip(probes, got))}"
    print("ok: known-day phase mapping (2023-10-16 lecture, 2024-02-15 exam, "
          "2026-05-25..29 special)")

    print("\nall canonical-artifact checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
