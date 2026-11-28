# Stud.IP Course Data

Source: **studip** · Entity: **course** · Status: **raw collection implemented; no canonical contract yet**

## Purpose

Enrollment/participation data from Stud.IP (studip.uni-rostock.de):
*how many students are actually registered in which course* — the attendance
signal behind the LSF schedule (a timetable course does not mean people
attend; a Stud.IP registration count is the better proxy).

Join key to the LSF dataset: the Stud.IP `sem_id`
(`lsf.studip_course_id` ↔ `studip.<course id>`).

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

The CLI output is the input JSON document with its top-level keys kept and
each item of `items` extended by one key:

| Key | Type | Semantics |
|---|---|---|
| `participants` | int\|null | value of `Aktuelle Anzahl der Teilnehmenden` on the course page (`details["Stud.IP"]`); `null` if the item has no Stud.IP URL, the row is not found, or the request fails |

## Canonical format

No canonical contract is defined yet. The join key to the LSF dataset is the
`sem_id` in the Stud.IP URL (see `studip_course_id` in [`lsf.md`](lsf.md)).

## Known issues

- The count is read only from the exact markup
  `<strong>Aktuelle Anzahl der Teilnehmenden</strong></td><td>N</td>`. A page
  with different markup yields `null`.
- A failed request (network error or HTTP error status) also yields `null`
  for that item, and the run continues.

## Version & changelog

- **v0**: no canonical contract yet.
