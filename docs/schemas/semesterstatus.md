# Semesterstatus / Academic calendar

`src/data-processing/semesterstatus/semesterstatus.py` contains
`get_semester_status(dateStr)`: given a date in the format specified in
`_common.md` (`YYYY-MM-DD`), it returns that day's semester status.

Since iteration 4, the academic calendar and the Mecklenburg-Vorpommern
public holidays are canonicalized into one artifact,
**`data/canonical/semesterstatus.json` (schema v1)**. The gradient-boosting
layer joins it by date (`src/gradient-boosting/gbcalendar.py`); it never
imports the raw module directly.

## Encoding (raw module)

| Code | Label | Collapsed phase (iteration 4) |
|---|---|---|
| 0 | Vorlesungszeitraum | `lecture` |
| 1 | allgemeiner Prüfungszeitraum | `exam` |
| 2 | prüfungsfreier Zeitraum für Lehramtsstudierende | `exam` |
| 3 | Ferien | `break` |
| 4 | Projektwoche | `special` |
| 5 | vorlesungsfreier Zeitraum ohne Prüfungen | `break` |
| 6 | Einführungswoche | `special` |
| -1 | Error (currently unused) | — |

The 7 raw codes collapse into the 4 phases `lecture` / `exam` / `break` /
`special`; collapse map and priority resolution live in
`gbcalendar.PHASE_COLLAPSE` / `gbcalendar.PHASE_PRIORITY`. Code 5 is also the
default for a covered day that matches no interval.

Since iteration 4-v2 (v2-ladder re-attempt of the calendar group, executed
2026-11-04) the GB layer has a **second consumer** with its own
**data-driven unification**: `gbsemester.py` resolves the same raw codes
(same priority, same vorlesungsfrei default) and maps them to `teaching`
(codes 0/1/2 — lecture, exam and Lehramt windows merged; nearly equivalent
demand effects), `break` (3/5) and `special` (4/6). The map is pinned in
`gbsemester.STATUS_UNIFY`; the canonical JSON artifact is unchanged (the
unification lives in the GB layer).

## Usage (raw module)

```python
from semesterstatus import get_semester_status

if get_semester_status("2024-04-12") == 0:
	print("April 12, 2024 is during the lecture period.")
else:
	print("April 12, 2024 is not during the lecture period.")
```

## Canonical generator

`src/data-processing/semesterstatus/generate_semesterstatus_json.sh` is the
driver (mensa/weather pipeline style): it runs the stdlib-only
`semesterstatus_json.py`, formats the result with `python3 -m json.tool`, and
writes `data/canonical/semesterstatus.json`. The generator

- imports the interval tables from `semesterstatus.py` (no duplication),
- parses the MV public holidays CSV
  (`data/raw/feiertage/feiertage-mecklenburg-vorpommern-2023-2026.csv`:
  semicolon-separated, BOM, `DD.MM.YYYY` dates, columns
  `date;weekday;occasion`),
- validates the result loudly (all 7 codes, well-formed `start <= end`
  intervals, 11 holidays per expected year, no duplicate holiday dates),
- records a `provenance` block (generated-at UTC, source URLs, sha256 of the
  module and the CSV, and the known-issue notes).

It folds in and supersedes the former
`src/data-processing/feiertage/feiertage_json.py` and its driver
`generate_feiertage_json.sh` (both removed): holidays now live inside
`semesterstatus.json`. See `docs/schemas/feiertage.md`.

Local validation of the generated artifact against the GB loader:

```bash
src/data-processing/semesterstatus/generate_semesterstatus_json.sh
.venv/bin/python src/data-processing/semesterstatus/test_semesterstatus_json.py
```

## Canonical JSON schema (v1)

```json
{
  "schema_version": "v1",
  "data": {
    "semesterstatus": [
      {"code": 0, "label": "vorlesungszeit",
       "intervals": [["2023-01-02", "2023-01-27"], "..."]}
    ],
    "feiertage": [
      {"date": "2023-01-01", "weekday": "Sonntag", "occasion": "Neujahr"}
    ]
  },
  "provenance": {
    "generator": "...", "generated_at": "YYYY-MM-DDTHH:MM:SSZ",
    "schema_version": "v1", "source_urls": ["..."],
    "inputs": {"semesterstatus.py": {"path": "...", "sha256": "..."},
               "feiertage-mecklenburg-vorpommern-2023-2026.csv": {"path": "...", "sha256": "..."}},
    "notes": ["..."]
  }
}
```

| Field | Type | Semantics |
|---|---|---|
| `schema_version` | string | `v1` (must equal `gbcalendar.SCHEMA_VERSION`) |
| `data.semesterstatus[].code` | int | raw status code 0–6 |
| `data.semesterstatus[].label` | string | human-readable raw label |
| `data.semesterstatus[].intervals` | array | `[start, end]` ISO `YYYY-MM-DD` pairs, inclusive; `start <= end` |
| `data.feiertage[].date` | string | ISO `YYYY-MM-DD` |
| `data.feiertage[].weekday` | string | German weekday from the raw CSV |
| `data.feiertage[].occasion` | string | holiday name from the raw CSV |
| `provenance` | object | generator metadata; not consumed by the GB layer |

All seven raw codes 0–6 are emitted. Code 5 (`vorlesungsfrei`) has no
interval table of its own and is emitted with an empty `intervals` list;
the GB loader requires every code used by the collapse map to be present.

## Range of validity

The raw module covers 2023-01 … 2027-03; the canonical artifact's coverage
is min interval start / max interval end (extended by the holiday range) —
the GB layer hard-fails on any target date outside it.

Iteration 4 performs such merging via the 4-phase collapse (see Encoding).
The semester-duration data lives in the module.

## Known issues

- The WS 2023/24 Prüfungszeit end date `2024-03-31` is pattern-inferred,
  **not officially verified** (see v1 below): Easter 2024 fell on 2024-03-31,
  so the true exam end may be a few days earlier.
- The `lehramtsfrei` intervals `(20250224, 20250321)` and `(20250302,
  20250327)` overlap. Left as-is: overlaps are harmless under the consumers'
  priority resolution, and changing the year (`20250302` looks like a typo,
  but the intended value is unverified) would be guesswork.
- "vorlesungsfreier Zeitraum ohne Prüfungen" is technically much the same as
  "Ferien" (Easter may lie in it); both collapse to `break`.
- Data starts on 2023-01-02 (the first half of that semester is NOT
  included).
- Some weekend days return nothing sensible (e.g. the weekend between
  "Vorlesungszeit" and "Prüfungszeit").
- On national holidays there are no lectures despite falling in the
  "Vorlesungszeit", so `get_semester_status()` returns 0 for them (e.g.
  Pfingstmontag 2024-05-20). Flagging those is the holidays source's job.
  **Example:** 202x-12-24 is always during uni holidays => returns 3.

## Sources

The dates are extracted manually from the online site of the University Rostock:
- ws2022/23: https://www.imd.uni-rostock.de/storages/uni-rostock/UniHome/Verwaltung/Intranet/News/2021-09-13_Kalender-Semesterplanung_WiSe_2022-23.pdf
- ss2023: https://www.bwl.uni-rostock.de/storages/uni-rostock/UniHome/Verwaltung/Intranet/News/2021-09-13_Kalender-Semesterplanung_SoSe_23.pdf
- ws2023/24: https://typo3.uni-rostock.de/storages/uni-rostock/UniHome/Studium/5._Studienorganisation/5.2_Im_Studium/5.2.2_Termine_im_Studium/Kalender-Semesterplanung_WS_23_24_neu.pdf
- ss2024: https://typo3.uni-rostock.de/storages/uni-rostock/UniHome/Studium/5._Studienorganisation/5.2_Im_Studium/5.2.2_Termine_im_Studium/Kalender-Semesterplanung_SS_24_neu.pdf
- ws2024/25 https://typo3.uni-rostock.de/storages/uni-rostock/UniHome/Studium/5._Studienorganisation/5.2_Im_Studium/5.2.2_Termine_im_Studium/Kalender-Semesterplanung_WS_24_25.pdf
- ss2025: https://typo3.uni-rostock.de/storages/uni-rostock/UniHome/Studium/5._Studienorganisation/5.2_Im_Studium/5.2.2_Termine_im_Studium/Kalender-Semesterplanung_SoSe_25.pdf
- ws2025/26: https://typo3.uni-rostock.de/storages/uni-rostock/UniHome/Studium/9._Referenzenpool/9.1_Dateien/Kalender-Semesterplanung_WS__2025_26.pdf
- ss2026: https://typo3.uni-rostock.de/storages/uni-rostock/UniHome/Studium/9._Referenzenpool/9.1_Dateien/Kalender-Semesterplanung_SoSe__2026.pdf
- ws2026/27: https://typo3.uni-rostock.de/storages/uni-rostock/UniHome/Studium/9._Referenzenpool/9.1_Dateien/Kalender-Semesterplanung_WiSe_2026_2027_3.pdf

The MV public holidays come from
`data/raw/feiertage/feiertage-mecklenburg-vorpommern-2023-2026.csv` (11
statutory holidays per year, 2023–2026).

### Versions
- **v0** initial
- **v1** (iteration 4, decision 2): fixed the empty `pruefungszeit` interval
  `(20240129, 20240128)` (start > end) to `(20240129, 20240331)`, pattern-
  inferred from the neighbouring years (Monday after lecture end … Mar 31);
  the end date is **not officially verified**. Added the canonical generator
  + JSON schema v1 and removed the standalone `feiertage_json.py`.
