#!/usr/bin/env python3
"""Expand LSF course-schedule ``termine`` into concrete per-day occurrences.

Input: LSF JSON documents as stored under ``data/canonical/lsf/`` (files named
``YYYYs.json``, ``s in {1, 2}`` where 1 = summer semester Apr--Sep and
2 = winter semester Oct--Mar).  Envelope:
``{"query", "total_hits", "returned", "items"}``; each item is a course with
``publishid``, ``title``, ``type`` and ``details.termine[]``.

The script expands every recurring ``Termin`` into the concrete calendar dates
it takes place on and aggregates them:

* ``occurrences.csv``    -- one row per (termin, concrete date)
* ``daily_building.csv`` -- per (date, building) aggregation
* ``occupancy_report.json`` -- parse-coverage / skip-reason audit report

Stdlib only, Python 3.10+, deterministic output.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants / regexes
# ---------------------------------------------------------------------------

#: Fields whose literal header name leaked into scraped rows.
HEADER_FIELDS = ("Tag", "Zeit", "Rhythmus", "Dauer", "Status")

#: ``am DD.MM.YYYY`` optionally followed by free text.
AM_RE = re.compile(r"^am (\d{2})\.(\d{2})\.(\d{4})")

#: ``DD.MM.YYYY bis DD.MM.YYYY`` and the (defensive) year-less end variants
#: ``DD.MM.YYY`` / ``DD.MM.``.
RANGE_RE = re.compile(
    r"^(\d{2})\.(\d{2})\.(\d{4})\s+bis\s+(\d{2})\.(\d{2})\.(\d{2,4})?\s*$"
)

#: ``HH:MM bis HH:MM`` (hours may be one or two digits in the source).
TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})\s+bis\s+(\d{1,2}):(\d{2})$")

#: A German date token inside a free-text cancellation note.
DATE_RE = re.compile(r"\d{2}\.\d{2}\.\d{4}")

WEEKDAYS = {
    "Mo.": 1,
    "Di.": 2,
    "Mi.": 3,
    "Do.": 4,
    "Fr.": 5,
    "Sa.": 6,
    "So.": 7,
}

#: Rhythms that recur on a specific weekday and therefore need ``Tag``.
WEEKDAY_RHYTHMS = {
    "woch",
    "gerWoch",
    "ungerWoch",
    "14tägl",
    "vierwöch",
    "dreiwöch",
}

#: Rhythms we know how to expand.
KNOWN_RHYTHMS = {
    "Einzel",
    "woch",
    "gerWoch",
    "ungerWoch",
    "14tägl",
    "vierwöch",
    "dreiwöch",
    "Block",
    "BlockSaSo",
    "BlockSa",
}

# Skip reasons (exact strings used in the report).
SKIP_HEADER = "header_artifact"
SKIP_STATUS_CANCELLED = "status_cancelled"
SKIP_EMPTY_DAUER = "empty_dauer"
SKIP_UNPARSEABLE_DAUER = "unparseable_dauer"
SKIP_EINZEL_WITH_RANGE = "einzel_with_range"
SKIP_UNKNOWN_RHYTHM = "unknown_rhythm"
SKIP_UNKNOWN_WEEKDAY = "unknown_weekday"
SKIP_TIME_NEGATIVE = "zeit_end_before_start"


# ---------------------------------------------------------------------------
# Low-level parsers
# ---------------------------------------------------------------------------


def parse_dauer(dauer):
    """Parse a ``Dauer`` value.

    Returns ``(kind, start, end)`` where ``kind`` is one of ``"empty"``,
    ``"single"``, ``"range"`` or ``"unparseable"``.  For ``"single"`` both
    ``start`` and ``end`` are the same date; for the others dates are ``None``.
    """
    if dauer is None:
        return "empty", None, None
    text = str(dauer).strip()
    if text == "":
        return "empty", None, None

    match = AM_RE.match(text)
    if match:
        day, month, year = (int(g) for g in match.groups())
        try:
            single = date(year, month, day)
        except ValueError:
            return "unparseable", None, None
        return "single", single, single

    match = RANGE_RE.match(text)
    if match:
        start = _make_date(match.group(3), match.group(2), match.group(1))
        if start is None:
            return "unparseable", None, None
        end_year = match.group(6)
        if end_year is None or len(end_year) != 4:
            # Year-less end: assume start's year, roll over if needed.
            end = _make_date(start.year, match.group(5), match.group(4))
            if end is None:
                # e.g. 29.02. in a non-leap start year -> try the next year
                end = _make_date(start.year + 1, match.group(5), match.group(4))
            if end is None:
                return "unparseable", None, None
            if end < start:
                end = _make_date(start.year + 1, match.group(5), match.group(4))
                if end is None:
                    return "unparseable", None, None
        else:
            end = _make_date(end_year, match.group(5), match.group(4))
            if end is None:
                return "unparseable", None, None
        return "range", start, end

    return "unparseable", None, None


def _make_date(year, month, day):
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None


def parse_weekday(tag):
    """Map a ``Tag`` label (``"Mo."`` ... ``"So."``) to ISO weekday 1--7."""
    if tag is None:
        return None
    return WEEKDAYS.get(str(tag).strip())


def parse_zeit(zeit):
    """Parse ``HH:MM bis HH:MM``.

    Returns ``(start, end, hours, status)`` with ``status`` one of
    ``"ok"``, ``"missing"`` (absent/unparseable) or ``"negative"``
    (parsed but ``end < start``).
    """
    if zeit is None:
        return None, None, None, "missing"
    text = str(zeit).strip()
    if text == "" or text == "Zeit":
        return None, None, None, "missing"
    match = TIME_RE.match(text)
    if not match:
        return None, None, None, "missing"
    sh, sm, eh, em = (int(g) for g in match.groups())
    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    if end_min < start_min:
        return None, None, None, "negative"
    hours = (end_min - start_min) / 60.0
    return f"{sh:02d}:{sm:02d}", f"{eh:02d}:{em:02d}", hours, "ok"


def parse_cancelled_dates(value):
    """Extract every ``DD.MM.YYYY`` token from a ``fällt aus am`` note."""
    if value is None:
        return set()
    text = str(value).strip()
    if text == "" or text == "fällt aus am":
        return set()
    dates = set()
    for token in DATE_RE.findall(text):
        day, month, year = token.split(".")
        parsed = _make_date(year, month, day)
        if parsed is not None:
            dates.add(parsed)
    return dates


def extract_building_room(raum):
    """Split a raw ``Raum`` string into ``(building, room)``.

    * ``building`` = text before the first ``" - "`` (fallback: before the
      first comma), stripped.
    * ``room`` = remainder of the first ``" - "`` segment up to the first
      comma, stripped (may be the empty string; ``None`` when there is no
      ``" - "``).
    * Empty / ``"Raum"`` / ``None`` -> ``(None, None)``.
    """
    if raum is None:
        return None, None
    text = str(raum)
    if text.strip() == "" or text.strip() == "Raum":
        return None, None
    if " - " in text:
        building, rest = text.split(" - ", 1)
        building = building.strip()
        room = rest.split(",", 1)[0].strip()
    elif text.rstrip().endswith(" -"):
        # e.g. "Sonstiges Gebäude (extern / virtuell) - " (trailing space
        # means the " - " delimiter is lost on strip)
        building = text.rstrip()[:-2].strip()
        room = ""
    else:
        building = text.split(",", 1)[0].strip()
        room = None
    if building == "":
        building = None
    return building, room


# ---------------------------------------------------------------------------
# Rhythm expansion
# ---------------------------------------------------------------------------


def expand_rhythm(rhythm, start, end, weekday):
    """Return the sorted list of concrete dates for one termin.

    ``start``/``end`` are :class:`datetime.date`; ``weekday`` is the ISO
    weekday required by weekday-based rhythms (may be ``None`` only for
    ``Einzel`` / block rhythms).
    """
    if rhythm == "Einzel":
        return [start]

    dates = []
    if rhythm in WEEKDAY_RHYTHMS:
        if weekday is None:
            return []
        moment = start
        while moment <= end:
            if moment.isoweekday() == weekday:
                include = False
                if rhythm == "woch":
                    include = True
                elif rhythm == "gerWoch":
                    include = moment.isocalendar()[1] % 2 == 0
                elif rhythm == "ungerWoch":
                    include = moment.isocalendar()[1] % 2 == 1
                elif rhythm == "14tägl":
                    include = (moment - start).days % 14 == 0
                elif rhythm == "vierwöch":
                    include = (moment - start).days % 28 == 0
                elif rhythm == "dreiwöch":
                    include = (moment - start).days % 21 == 0
                if include:
                    dates.append(moment)
            moment += timedelta(days=1)
        return dates

    if rhythm == "Block":
        moment = start
        while moment <= end:
            dates.append(moment)
            moment += timedelta(days=1)
        return dates

    if rhythm == "BlockSaSo":
        moment = start
        while moment <= end:
            if moment.isoweekday() in (6, 7):
                dates.append(moment)
            moment += timedelta(days=1)
        return dates

    if rhythm == "BlockSa":
        moment = start
        while moment <= end:
            if moment.isoweekday() == 6:
                dates.append(moment)
            moment += timedelta(days=1)
        return dates

    return []


def expand_termin(termin, stats):
    """Expand a single termin into occurrence tuples, updating ``stats``.

    Returns a list of ``(day, start, end, hours)`` tuples; times/hours are
    ``None`` when the ``Zeit`` is missing or unparseable.
    """
    # 1. scrape header-artifact rows
    if any(termin.get(field) == field for field in HEADER_FIELDS):
        _bump(stats["skip_reasons"], SKIP_HEADER)
        return []

    # 2. whole termin cancelled
    if termin.get("Status") == "fällt aus":
        _bump(stats["skip_reasons"], SKIP_STATUS_CANCELLED)
        return []

    # 3. anchor date range
    kind, start, end = parse_dauer(termin.get("Dauer"))
    if kind == "empty":
        _bump(stats["skip_reasons"], SKIP_EMPTY_DAUER)
        return []
    if kind == "unparseable":
        _bump(stats["skip_reasons"], SKIP_UNPARSEABLE_DAUER)
        return []

    # 4. rhythm
    rhythm = termin.get("Rhythmus")
    rhythm = "" if rhythm is None else str(rhythm).strip()
    if rhythm not in KNOWN_RHYTHMS:
        _bump(stats["skip_reasons"], SKIP_UNKNOWN_RHYTHM)
        _bump(stats["unknown_rhythms"], rhythm)
        return []
    if rhythm == "Einzel" and kind == "range":
        _bump(stats["skip_reasons"], SKIP_EINZEL_WITH_RANGE)
        return []

    weekday = parse_weekday(termin.get("Tag"))
    if rhythm in WEEKDAY_RHYTHMS and weekday is None:
        _bump(stats["skip_reasons"], SKIP_UNKNOWN_WEEKDAY)
        return []

    dates = expand_rhythm(rhythm, start, end, weekday)
    _bump(stats["rhythm_counts"], rhythm)

    # 5. cancellations
    cancelled = parse_cancelled_dates(termin.get("fällt aus am"))
    if cancelled:
        before = len(dates)
        dates = [day for day in dates if day not in cancelled]
        stats["cancelled_dates_dropped"] += before - len(dates)

    # 6. time
    start_time, end_time, hours, status = parse_zeit(termin.get("Zeit"))
    if status == "negative":
        _bump(stats["skip_reasons"], SKIP_TIME_NEGATIVE)
        return []

    return [(day, start_time, end_time, hours) for day in dates]


# ---------------------------------------------------------------------------
# Collection / aggregation
# ---------------------------------------------------------------------------


def _bump(counter, key):
    counter[key] = counter.get(key, 0) + 1


def new_stats():
    return {
        "total_items": 0,
        "total_termine": 0,
        "skip_reasons": {},
        "rhythm_counts": {},
        "unknown_rhythms": {},
        "cancelled_dates_dropped": 0,
        "occurrences_no_time": 0,
        "per_semester_file": {},
    }


def _file_stats(stats, semester_file):
    return stats["per_semester_file"].setdefault(
        semester_file, {"items": 0, "termine": 0, "occurrences": 0}
    )


def collect(lsf_dir):
    """Read every ``*.json`` under ``lsf_dir`` and return ``(rows, stats)``."""
    lsf_path = Path(lsf_dir)
    files = sorted(lsf_path.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no LSF JSON files found in {lsf_dir!r}")

    stats = new_stats()
    rows = []

    for path in files:
        semester_file = path.stem
        with path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
        items = document.get("items") or []
        file_stats = _file_stats(stats, semester_file)

        for item in items:
            stats["total_items"] += 1
            file_stats["items"] += 1
            details = item.get("details") or {}
            termine = details.get("termine") or []
            for termin in termine:
                stats["total_termine"] += 1
                file_stats["termine"] += 1
                occurrences = expand_termin(termin, stats)
                if not occurrences:
                    continue
                building, room = extract_building_room(termin.get("Raum"))
                for day, start_time, end_time, hours in occurrences:
                    if hours is None:
                        stats["occurrences_no_time"] += 1
                    rows.append(
                        {
                            "publishid": item.get("publishid"),
                            "title": item.get("title"),
                            "type": item.get("type"),
                            "semester_file": semester_file,
                            "date": day.isoformat(),
                            "weekday": day.isoweekday(),
                            "start": start_time,
                            "end": end_time,
                            "hours": hours,
                            "building": building,
                            "room": room,
                            "rhythm": termin.get("Rhythmus"),
                        }
                    )
                    file_stats["occurrences"] += 1

    return rows, stats


def aggregate_daily(rows):
    """Aggregate occurrence rows per ``(date, building)``."""
    groups = {}
    for row in rows:
        key = (row["date"], row["building"] or "")
        group = groups.setdefault(
            key,
            {
                "sessions": 0,
                "session_hours": 0.0,
                "courses": set(),
                "sessions_no_time": 0,
            },
        )
        group["sessions"] += 1
        if row["hours"] is None:
            group["sessions_no_time"] += 1
        else:
            group["session_hours"] += row["hours"]
        group["courses"].add(row["publishid"])

    aggregated = []
    for (day, building), group in sorted(groups.items()):
        aggregated.append(
            {
                "date": day,
                "building": building,
                "sessions": group["sessions"],
                "session_hours": round(group["session_hours"], 4),
                "courses": len(group["courses"]),
                "sessions_no_time": group["sessions_no_time"],
            }
        )
    return aggregated


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def fmt_num(value):
    """Format a float deterministically, trimming trailing zeros."""
    if value is None:
        return ""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def write_occurrences(rows, path):
    columns = [
        "publishid",
        "title",
        "type",
        "semester_file",
        "date",
        "weekday",
        "start",
        "end",
        "hours",
        "building",
        "room",
        "rhythm",
    ]
    ordered = sorted(
        rows,
        key=lambda r: (
            r["date"],
            r["building"] or "",
            r["start"] or "",
            r["publishid"] if r["publishid"] is not None else -1,
            r["title"] or "",
        ),
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in ordered:
            writer.writerow(
                [
                    row["publishid"],
                    row["title"],
                    row["type"],
                    row["semester_file"],
                    row["date"],
                    row["weekday"],
                    row["start"],
                    row["end"],
                    fmt_num(row["hours"]),
                    row["building"] or "",
                    row["room"] if row["room"] is not None else "",
                    row["rhythm"],
                ]
            )


def write_daily_building(rows, path):
    columns = [
        "date",
        "building",
        "sessions",
        "session_hours",
        "courses",
        "sessions_no_time",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(
                [
                    row["date"],
                    row["building"],
                    row["sessions"],
                    fmt_num(row["session_hours"]),
                    row["courses"],
                    row["sessions_no_time"],
                ]
            )


def build_report(rows, stats):
    dates = [row["date"] for row in rows]
    return {
        "total_items": stats["total_items"],
        "total_termine": stats["total_termine"],
        "skip_reasons": dict(sorted(stats["skip_reasons"].items())),
        "rhythm_counts": dict(sorted(stats["rhythm_counts"].items())),
        "unknown_rhythms": dict(sorted(stats["unknown_rhythms"].items())),
        "occurrence_rows": len(rows),
        "date_min": min(dates) if dates else None,
        "date_max": max(dates) if dates else None,
        "occurrences_no_time": stats["occurrences_no_time"],
        "cancelled_dates_dropped": stats["cancelled_dates_dropped"],
        "per_semester_file": {
            stem: dict(values)
            for stem, values in sorted(stats["per_semester_file"].items())
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DEFAULT_LSF_DIR = "data/canonical/lsf"
DEFAULT_OUT_DIR = str(Path(__file__).resolve().parent / "data")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Expand LSF termine into per-day building occupancy."
    )
    parser.add_argument(
        "--lsf-dir",
        default=DEFAULT_LSF_DIR,
        help=f"directory with LSF JSON documents (default: {DEFAULT_LSF_DIR})",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--occurrences",
        default=None,
        help="override path for occurrences.csv",
    )
    parser.add_argument(
        "--daily",
        default=None,
        help="override path for daily_building.csv",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="override path for the JSON report",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    occurrences_path = (
        Path(args.occurrences) if args.occurrences else out_dir / "occurrences.csv"
    )
    daily_path = (
        Path(args.daily) if args.daily else out_dir / "daily_building.csv"
    )
    report_path = (
        Path(args.report) if args.report else out_dir / "occupancy_report.json"
    )

    rows, stats = collect(args.lsf_dir)
    daily = aggregate_daily(rows)
    report = build_report(rows, stats)

    write_occurrences(rows, occurrences_path)
    write_daily_building(daily, daily_path)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")

    print(
        f"items={report['total_items']} termine={report['total_termine']} "
        f"occurrences={report['occurrence_rows']} "
        f"date_range={report['date_min']}..{report['date_max']}",
        file=sys.stderr,
    )
    print(f"wrote {occurrences_path}", file=sys.stderr)
    print(f"wrote {daily_path}", file=sys.stderr)
    print(f"wrote {report_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
