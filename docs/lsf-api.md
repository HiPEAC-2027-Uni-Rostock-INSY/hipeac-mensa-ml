# LSF Rostock API Reference

LSF is the University of Rostock's course-schedule portal. It runs at
`lsf.uni-rostock.de` (HISinOne QIS). All data comes from unauthenticated
GET requests to one servlet: `/qisserver/rds?...`.

- Pagination: `P_start` (offset), `P_anzahl` (page size, capped at 1000;
  dot variants `P.start`/`P.anzahl` also accepted).
- Total result count: `<div class="InfoLeiste"> N Treffer`.

## Endpoints

Base: `GET /qisserver/rds?`

| Purpose | Parameters |
|---|---|
| Search mask (option lists) | `state=change&type=5&moduleParameter=veranstaltungSearch&nextdir=change&next=search.vm&subdir=veranstaltung&_form=display&function=search&clean=y&category=veranstaltung.search` |
| Search results | `state=wsearchv&search=1&subdir=veranstaltung&choice.veranstaltung.semester=y&veranstaltung.semester=20262&P_start=0&P_anzahl=1000&_form=display` |
| Course detail | `state=verpublish&status=init&vmfile=no&publishid=<id>&moduleCall=webInfo&publishConfFile=webInfo&publishSubDir=veranstaltung` |
| Catalog tree (browse by faculty) | `state=wtree&search=1&category=veranstaltung.browse` then `state=wtree&search=1&trex=step&root120262=15011\|<facultyId>&P.vx=kurz` |

The search-results example uses semester `20262`; replace it with the
semester code you need (see the semester parameter below).

Results: an HTML table
(`<table summary="Übersicht über alle Veranstaltungen">`); each row links
to the detail page via `publishid=<id>`.

Detail page fields: title, Veranstaltungsart, Veranstaltungsnummer,
semester, Sprache, Hyperlink, Bemerkung, schedule table (Tag, Zeit,
Rhythmus, Dauer, Raum, Lehrperson, Status, fällt aus am, Max. Teilnehmer).

## Search parameters (`state=wsearchv`)

Convention: every criterion `X` requires companion `choice.X=y`, else it
is ignored.

| Parameter | Meaning | Values |
|---|---|---|
| `veranstaltung.semester` | semester | `YYYY(1=SS\|2=WS)` — format example: `20262` = WS 2026/27 |
| `veranstaltung.dtxt` | title (free text) | string |
| `veranstaltung.veranstnr` | course number | string |
| `veranstaltung.verartid` | course type | `9`=Vorlesung, `7`=Seminar, `30`=Übung, `35`=Tutorium, `64`=Praktikum (full list: search mask) |
| `einrichtung.dtxt` | organisational unit | string |
| `k_abstgv.dtxt` | degree program | string |
| `personal.nachname` | lecturer surname | string |
| `raum.dtxt` | room | string |
| `k_wochentag.wochentagid` | weekday | `2`=Mo … `8`=So |
| `veranstaltung.unterrsprache` | language | `1`=de, `2`=en |
| `r_zuordabstgv.ppflichtid` | obligation | `6`=obligatorisch, `7`=wahlobligatorisch, `8`=fakultativ |
| `lsfmodule.pnr` | module number | string |
| `P.sort` | sort order | empty = default |
| `P.vx` | row view | `kurz` / `mittel` / `lang` |

## Harvest workflow

1. Loop `state=wsearchv` with `P_anzahl=1000`, incrementing `P_start` by
   1000 until `P_start >= Treffer`.
2. Extract `publishid` + title per results-table row.
3. Fetch each detail page (`state=verpublish&publishid=...`) for schedule
   data.
4. Sequential requests, small delay. No cookies/tokens; idempotent,
   cacheable GETs.
