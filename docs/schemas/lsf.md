# LSF Course Data

Source: **lsf** · Entity: **course** (`Veranstaltung`)

## Purpose

Course schedules from the LSF portal of the University of Rostock (HISinOne
QIS): *which courses take place where and when, and which degree programs
(Studiengänge) — in which Fachsemester — attend them*. Feeds the feature
layer for the prediction unit `(location, component, day)`.

## Access

Unauthenticated GET requests against
`https://lsf.uni-rostock.de/qisserver/rds`. Parameters, endpoints, and the
harvest workflow: [`docs/lsf-api.md`](../lsf-api.md).

- Semester catalogue from the search mask (`lsf_cli.py --filter-options`);
  pattern `YYYY(1=SS|2=WS)`:

  | LSF id | Label | Canonical semester |
  |---|---|---|
  | `20261` | SS 2026 | `ss-2026` |
  | `20262` | WS 2026/27 | `ws-2026` |
  | `20252` | WS 2025/26 | `ws-2025` |
  | … | … | … |

- Schedule details and Studiengang assignments require one detail-page fetch
  per course (~4000 courses/semester) — sequential, with politeness delay.

## Raw format

Fetcher: `src/data-processing/lsf/lsf_cli.py` (prototype; `studiengaenge[]`
is not yet fetched).
One JSON document per harvest run (envelope: `query`, `total_hits`,
`returned`, `items[]`); each item = search row + `details` from the detail
page. Source labels verbatim; no normalization.

Per course: `publishid`, `title`, `number`, `type`, `semester`,
`institution`, `detail_url` + from the detail page:

- `details` (Grunddaten): `Veranstaltungsart`, `SWS`,
  `Veranstaltungsnummer`, `Semester`, `Sprache`, `Hyperlink`, `Stud.IP`,
- `termine[]`: `Tag`, `Zeit`, `Rhythmus`, `Dauer`, `Raum`, `Raum-plan`,
  `Lehrperson`, `Status`, `Bemerkung`, `fällt aus am`, `Max. Teilnehmer/-innen`
- `studiengaenge[]` *(not yet emitted by the fetcher)*: `Abschluss`,
  `Studiengang/Abschluss/Prüfungsversion`,
  `Semester`, `Prüfungsversion`, `Teilnahmeart`, `Fachkennzeichen`,
  `Leistungspunkte`, `Bonuspunkte`, `ECTS`

The detail page also carries `Module`, `Verantwortliche Dozenten`,
`Zugehörige Übungen`, `zugehörige Einrichtungen` — kept in raw, not used
canonically.

Shape (trimmed to one record):

```json
{
  "publishid": 189273, "title": "Stochastik für Elektrotechnik und Informatik",
  "number": "11213", "type": "Vorlesung", "semester": "WS 2026/27",
  "institution": null, "detail_url": "https://lsf.uni-rostock.de/qisserver/rds?state=verpublish&...",
  "details": {
    "Veranstaltungsart": "Vorlesung", "SWS": "3.00", "Sprache": "Deutsch",
    "Stud.IP": "https://studip.uni-rostock.de/dispatch.php/course/details?sem_id=97ad...&again=yes",
    "termine": [{
      "Tag": "Di.", "Zeit": "13:00 bis 15:00", "Rhythmus": "woch",
      "Dauer": "13.10.2026 bis 26.01.2027",
      "Raum": "A.-Einstein-Str. 26 - HS 001, A.-Einstein-Str. 26",
      "Status": "findet statt", "fällt aus am": null, "Max. Teilnehmer/-innen": null
    }],
    "studiengaenge": [{
      "Studiengang/Abschluss/Prüfungsversion": "Elektrotechnik, Bachelor (2021)",
      "Semester": "3. Semester", "Teilnahmeart": "obligatorisch"
    }]
  }
}
```

## Canonical format

One record per course (not per Termin). Conventions from
[`_common.md`](_common.md) apply: all keys always present, missing = `null`;
dates ISO `YYYY-MM-DD`; times `HH:MM`; weekdays ISO `1`–`7`.

Top level:

| Field | Type | Semantics |
|---|---|---|
| `schema_version` | string | e.g. `"v1"` |
| `id` | string | `lsf.course.<publishid>` |
| `lsf_publishid` | int | source id |
| `title` | string | |
| `number` | string\|null | Veranstaltungsnummer |
| `type` | string | source label, verbatim (`"Vorlesung"`, `"Seminar"`, …) |
| `sws` | number\|null | semester hours per week, from raw `SWS` (`"3.00"` → `3.0`) |
| `semester` | string | canonical label (`ws-2026`, `ss-2026`) |
| `language` | string\|null | `"de"`/`"en"` (from `Sprache`; ids `1`=de, `2`=en) |
| `institution` | string\|null | responsible institution, from raw `institution` |
| `studip_course_id` | string\|null | `sem_id` extracted from the `Stud.IP` URL — **join key to the studip dataset** |
| `termine[]` | list | schedule entries (below) |
| `studiengaenge[]` | list | degree-program assignments (below) |

`termine[]`:

| Field | Type | Semantics |
|---|---|---|
| `weekday` | int | ISO `1`=Mo … `7`=So (from `"Di."` etc.) |
| `start` | string | `"HH:MM"` (from `"13:00 bis 15:00"`) |
| `end` | string | `"HH:MM"` |
| `rhythm` | string | source label, verbatim (`"woch"`, `"gerWoch"`, `"ungerWoch"`, `"Einzeln"`, …) |
| `date_from` | string\|null | ISO date (from `Dauer`) |
| `date_to` | string\|null | ISO date (from `Dauer`) |
| `room.raw` | string\|null | full source string |
| `room.building` | string\|null | parsed, e.g. `"A.-Einstein-Str. 26"` |
| `room.room` | string\|null | parsed, e.g. `"HS 001"` |
| `status` | string | source label (`"findet statt"`) |
| `cancelled_dates` | list\|null | ISO dates parsed from `fällt aus am` |
| `max_participants` | int\|null | |

`studiengaenge[]`:

| Field | Type | Semantics |
|---|---|---|
| `subject` | string | e.g. `"Elektrotechnik"` |
| `degree` | string\|null | e.g. `"Bachelor"`, `"Master"` |
| `spso_version` | string\|null | year of the Studien- und Prüfungsordnung, e.g. `"2021"` |
| `semesters` | list\|null | Fachsemester the attendees are normally in, e.g. `[3]`, `[1, 2]` |
| `obligation` | string\|null | source label (`"obligatorisch"`, `"wahlobligatorisch"`, `"fakultativ"`) |

Raw-only (not canonical): the detail-page-only fields listed above
(`Module`, `Verantwortliche Dozenten`, `Zugehörige Übungen`,
`zugehörige Einrichtungen`) plus `Lehrperson` per Termin, `Hyperlink`,
`Raum-plan`, `Bemerkung`, and the ECTS/`Leistungspunkte` columns.

Shape (trimmed to one record):

```json
{
  "schema_version": "v1", "id": "lsf.course.189273", "lsf_publishid": 189273,
  "title": "Stochastik für Elektrotechnik und Informatik",
  "number": "11213", "type": "Vorlesung", "sws": 3.0,
  "semester": "ws-2026", "language": "de",
  "institution": "MNF/Institut für Mathematik (IfMA)",
  "studip_course_id": "97ad4a73078e27f5307676e9a68d1ff0",
  "termine": [{
    "weekday": 2, "start": "13:00", "end": "15:00", "rhythm": "woch",
    "date_from": "2026-10-13", "date_to": "2027-01-26",
    "room": {"raw": "A.-Einstein-Str. 26 - HS 001, A.-Einstein-Str. 26",
             "building": "A.-Einstein-Str. 26", "room": "HS 001"},
    "status": "findet statt", "cancelled_dates": null, "max_participants": null
  }],
  "studiengaenge": [{
    "subject": "Elektrotechnik", "degree": "Bachelor", "spso_version": "2021",
    "semesters": [3], "obligation": "obligatorisch"
  }]
}
```

## Known issues

- **Rhythm value set is unconfirmed.** Known: `woch`, `gerWoch`,
  `ungerWoch`, `"Einzeln"`. Unknown values pass through verbatim and are
  added here when observed.
- **`fällt aus am` format is not pinned.** Observed entries are
  `DD.MM.YYYY: <optional free text>`, several entries separated by spaces.
  The free text can state a reason (e.g. `entfällt`, `Raumtausch`) or a new
  date (`verschoben auf den DD.MM.YYYY`), so the field is not a plain date
  list. Canonical target: a list of ISO dates; the parsing rule for the
  free-text entries is pinned once it is decided.
- **Single-date Termine:** for a non-range rhythm, `Dauer` has the form
  `am DD.MM.YYYY`, optionally followed by a label (e.g. a holiday name).
  It is never a from–to range. The mapping of such a value to `date_from` /
  `date_to` is not pinned.
- **Room parsing is best effort.** Pattern so far:
  `"<address> - <room>, <address>[, Haus N]"`. Non-matching rooms keep
  `room.raw`; `building`/`room` become `null`.
- **Studiengang label splitting is best effort.** Pattern:
  `"<subject>, <degree> (<year>)"`. Non-matching labels: `subject` = whole
  label, `degree`/`spso_version` = `null`.
- **`studiengaenge` requires detail-page fetches** for every course — raw
  search rows do not contain them.
- **`studip_course_id` may be `null`** for courses without a Stud.IP link.
  The LSF Stud.IP URL contains a redirect/timestamp — only `sem_id` is
  stable.
- Language mapping assumes `Deutsch`→`de`, `Englisch`→`en`; other languages
  pass through verbatim.

## Version & changelog

- **v1** (draft): first canonical contract. Raw `studiengaenge[]` and the
  module/dozenten/übung tables are not yet emitted by the fetcher.
