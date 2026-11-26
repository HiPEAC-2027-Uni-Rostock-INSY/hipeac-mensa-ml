# Stud.IP Course Data

Source: **studip** · Entity: **course** · Status: **not yet documented**

## Purpose

Enrollment/participation data from Stud.IP (studip.uni-rostock.de):
*how many students are actually registered in which course* — the attendance
signal behind the LSF schedule (a timetable course does not mean people
attend; a Stud.IP registration count is the better proxy).

Join key to the LSF dataset: the Stud.IP `sem_id`
(`lsf.studip_course_id` ↔ `studip.<course id>`). Other fields TBD.

## Access

Implemented in `src/data-processing/studip/studip_cli.py`: the course page is
**scraped over HTTP** (no REST API/export), reading the
`Aktuelle Anzahl der Teilnehmenden` row from the HTML. Authentication is an
optional Stud.IP session cookie supplied with `--session-token`, sent as
`Cookie: Seminar_Session=<token>` (multiple tokens rotate round-robin).
Requests are throttled via `--rate` (requests per second). Input is a JSON
file with an `items` list (LSF-CLI compatible); each item's
`details["Stud.IP"]` URL is fetched and the count stored under `participants`.

## Raw format

TBD.

## Canonical format

TBD — sketch (fields expected, not fixed):

| Field | Type | Semantics |
|---|---|---|
| `schema_version` | string | |
| `id` | string | `studip.course.<sem_id>` |
| `studip_course_id` | string | `sem_id` — join key to `lsf.studip_course_id` |
| `semester` | string | canonical label (`ws-2026`, `ss-2026`) |
| `participants_count` | int\|null | registered participants |
| … | | course title, type, Studiengang breakdown of participants — TBD |

Conventions from [`_common.md`](_common.md) apply.

## Known issues

TBD.

## Version & changelog

- **v0**: no canonical contract yet.
