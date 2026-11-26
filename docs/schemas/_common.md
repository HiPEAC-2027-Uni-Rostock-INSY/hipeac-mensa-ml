# Common Conventions

Version: **v1.0**

Shared types and conventions for all schema docs in `docs/schemas/`. Every
schema doc builds on this file. If a schema doc deviates from a convention
here, it states the deviation explicitly (section *Known issues* or the
field itself).

This file follows the versioning rules of `docs/architecture.md`.

## Dates, times, weekdays

- Dates: ISO 8601, `YYYY-MM-DD` (e.g. `2026-10-13`).
- Times: 24-hour local time, `HH:MM` (Europe/Berlin). Ranges (raw:
  `"13:00 bis 15:00"`) become two fields (`start`, `end`) in canonical data.
- Weekdays: ISO 8601 numbers, `1`=Monday … `7`=Sunday.

## Semester

Canonical semester label:

- Winter: `ws-<startyear>` → e.g. `ws-2026`
- Summer: `ss-<year>` → e.g. `ss-2026`

Semester *phases* (lecture period, exam period, break) are derived data
(separate dataset, later), not part of the semester value.

## Locations

Two location namespaces exist; they are never mixed:

- **Mensa locations** — the prediction targets. Stable lowercase slugs
  (e.g. `mensa-sued`). Registry (to be filled as sources are known):

  | Slug | Name | Notes |
  |---|---|---|
  | `mensa-sued` | Mensa SÜD | only location with historical sales data (2023–2026) |
  | *tbd* | | other locations, when data sources are known |

- **University sites/rooms** — where courses happen (LSF/Stud.IP data).
  Canonical room record: building address, room name, and raw address string
  (e.g. `A.-Einstein-Str. 26 - HS 001`).

## Money & quantities

- Money: integer **Euro cents**, field name suffix `_cents`
  (e.g. `price_cents: 350`). Never floats.
- Counts (sold pieces, participants): integers.
- Other quantities: explicit unit in the field name
  (e.g. `precipitation_mm`).

## Nulls & identifiers

- Canonical objects **always contain all documented keys**; unknown/missing
  values are `null` — never `""`, `0`, or an omitted key. This keeps schema
  validation simple and diffs meaningful.
- Records carry a globally unique `id`:
  `<source>.<entity>.<source-id>` (e.g. `lsf.course.189273`). The original
  source id is kept in its own, source-prefixed field (e.g.
  `lsf_publishid: 189273`). Joins across datasets use `id` or the
  source-prefixed ids, never display names.
- Canonical data carries a top-level `schema_version` string
  (see `docs/architecture.md`).
