# Weather Data

Source: **weather** · Entity: **day (per station)** · Status: **implemented (v1)**

## Purpose

Daily weather observations (and forecasts, later) as exogenous features
for the prediction — e.g. precipitation influences mensa attendance.

## Access

Implemented: `src/data-processing/weather/weather.py` (driver
`generate_weather_json.sh`) reads DWD Climate Data Center (CDC) **daily
station observations** for station `04271` (Warnemünde) and writes
`data/canonical/weather.json`. No API key or live service; the raw DWD text
files are committed under `data/raw/weather/`:
`produkt_klima_tag_19470101_20251231_04271.txt` and
`produkt_klima_tag_20250416_20261017_04271.txt`. The converter selects
`2023-01-01 … 2026-09-30`; no forecast data is ingested.

## Raw format

DWD `produkt_klima_tag` daily-climate export: semicolon-separated text with
a header row beginning `STATIONS_ID`. Columns used (0-based position):
`MESS_DATUM` (YYYYMMDD, pos 1), `RSK` precipitation height in mm (pos 6),
`TMK` daily mean temperature in °C (pos 13). Missing/sentinel values below
`-900` (e.g. `-999`) become `null`. The full DWD column set is in
`data/raw/weather/produkt_klima_tag_19470101_20251231_04271.txt`.

## Canonical format

Emitted by `weather.py` (schema `v1`; the reset from the unversioned
pre-contract shape is a breaking change):

| Field | Type | Semantics |
|---|---|---|
| `schema_version` | string | `"v1"` |
| `date` | string | ISO `YYYY-MM-DD` |
| `location` | string | lowercase station slug — `warnemuende` |
| `precipitation_mm` | number\|null | explicit unit in field name (see `_common.md`) |
| `temperature_c` | number\|null | |

Wind and sunshine duration are not yet emitted. Conventions from
[`_common.md`](_common.md) apply.

## Known issues

None known as of v1.

## Version & changelog

- **v0**: stub, no canonical contract yet.
- **v0.1**: fixed an issue where untracked percipation data was marked with "-999.9" instead of null as specified in _common.md
- **v1**: canonical contract compliance (breaking): top-level
  `schema_version` replaces `ver`, `precipation_mm` is renamed to
  `precipitation_mm`, and `location` uses the lowercase slug `warnemuende`.
