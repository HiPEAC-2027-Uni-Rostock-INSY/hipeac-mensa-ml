# Feiertage
Gesetzliche Feiertage in Mecklenburg Vorpommern

> **Superseded (iteration 4):** holidays are no longer canonicalized into a
> standalone `data/canonical/feiertage.json`; the former
> `src/data-processing/feiertage/feiertage_json.py` and its driver
> `generate_feiertage_json.sh` were removed. Holidays now live in
> `data/canonical/semesterstatus.json` (schema v1, `data.feiertage`), produced
> by `src/data-processing/semesterstatus/semesterstatus_json.py`. See
> [`semesterstatus.md`](semesterstatus.md).

## Raw format
`.csv` separated by `;`, BOM-prefixed, no header. Columns:
`date;weekday;occasion`, `DD.MM.YYYY` dates, 2023–2026, 11 statutory
holidays per year.

## Canonical format

Holiday records inside `data/canonical/semesterstatus.json` (`data.feiertage`):

| Field | Type | Semantics |
|---|---|---|
| `date` | string | ISO `YYYY-MM-DD` |
| `weekday` | string | German weekday from the raw CSV |
| `occasion` | string | holiday name from the raw CSV |

The semesterstatus generator parses and provenance-records them, validates
11 holidays per expected year, and rejects duplicate dates.

## Version & changelog

- **v1**: initial standalone format, only `date`.
- **iteration 4**: standalone artifact and generator removed; holidays folded
  into `data/canonical/semesterstatus.json` v1 (adds `weekday` + `occasion`).
