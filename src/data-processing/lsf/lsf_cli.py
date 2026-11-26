#!/usr/bin/env python3
"""CLI to fetch course ("Veranstaltung") data from LSF Rostock (HISinOne QIS)
and output it as JSON.

STATUS: prototype. This is a first exploratory implementation to validate the
data source (see docs/lsf-api.md). The HTML scraping approach, the output
format, and the module layout are not final and may change without notice.

The LSF portal has no JSON API; this tool scrapes the server-rendered HTML of
the search endpoint (state=wsearchv) and, optionally, the per-course detail
pages (state=verpublish). All requests are plain anonymous GETs.

Examples:
    # All courses of WS 2026/27 (semester id, see --filter-options)
    python3 lsf_cli.py --semester 20262 > ws2026.json

    # Only lectures, with schedule details, limited to 50, saved to file
    python3 lsf_cli.py --semester 20262 --type 9 --details --limit 50 --out lectures.json

    # Show valid IDs for semester/type/weekday/language/obligation filters
    python3 lsf_cli.py --filter-options
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from html.parser import HTMLParser

import requests

BASE_URL = "https://lsf.uni-rostock.de/qisserver/rds"
PAGE_SIZE = 1000  # server caps P_anzahl at 1000
USER_AGENT = "lsf-data-collection-cli/1.0"

# LSF search criteria -> (query param, needs choice.<param>=y flag)
FILTERS = {
    "semester":   ("veranstaltung.semester", True),
    "title":      ("veranstaltung.dtxt", False),
    "number":     ("veranstaltung.veranstnr", False),
    "type":       ("veranstaltung.verartid", True),
    "institution": ("einrichtung.dtxt", False),
    "degree":     ("k_abstgv.dtxt", False),
    "lecturer":   ("personal.nachname", False),
    "room":       ("raum.dtxt", False),
    "weekday":    ("k_wochentag.wochentagid", True),
    "language":   ("veranstaltung.unterrsprache", True),
    "obligation": ("r_zuordabstgv.ppflichtid", True),
    "module_number": ("lsfmodule.pnr", False),
    "time_from":  ("veransttermin.beginn", False),
    "time_to":    ("veransttermin.ende", False),
}


# ---------------------------------------------------------------- HTML parsing

class _TableParser(HTMLParser):
    """Extracts the rows of the (single, non-nested) <table summary=...> of
    a QIS page. Cells: {"tag", "attrs", "text", "links": [{"href", "text"}]}."""

    def __init__(self, summary: str):
        super().__init__(convert_charrefs=True)
        self.summary = summary
        self.rows: list[list[dict]] = []
        self._in_target = False
        self._nest = 0
        self._row: list[dict] | None = None
        self._cell: dict | None = None
        self._link: dict | None = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            if self._in_target:
                self._nest += 1
            elif a.get("summary") == self.summary:
                self._in_target = True
        elif not (self._in_target and self._nest == 0):
            return
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = {"tag": tag, "attrs": a, "text": [], "links": []}
        elif tag == "a" and self._cell is not None:
            self._link = {"href": a.get("href", ""), "text": []}

    def handle_data(self, data):
        if self._cell is not None:
            (self._link["text"] if self._link else self._cell["text"]).append(data)

    def _end_cell(self):
        if self._cell is not None:
            self._cell["text"] = clean(self._cell["text"])
            for link in self._cell["links"]:
                link["text"] = clean(link["text"])
            self._row.append(self._cell)
            self._cell = None

    def handle_endtag(self, tag):
        if tag == "table":
            if not self._in_target:
                return
            if self._nest == 0:
                self._in_target = False
            else:
                self._nest -= 1
        elif not (self._in_target and self._nest == 0):
            return
        if tag == "a" and self._link is not None:
            self._cell["links"].append(self._link)
            self._link = None
        elif tag in ("td", "th"):
            self._end_cell()
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None


def clean(texts) -> str:
    """Join collected text fragments into a single trimmed string."""
    return re.sub(r"\s+", " ", "".join(texts)).strip()


def cell_value(cell: dict) -> str | None:
    """A cell's text; falls back to link text (room/lecturer cells) or, for
    image-only links, to the link href (e.g. the Stud.IP course URL)."""
    if cell["text"]:
        return cell["text"]
    for link in cell["links"]:
        if link["text"]:
            return link["text"]
    for link in cell["links"]:
        if link["href"]:
            return link["href"]
    return None


def parse_table(html: str, summary: str) -> list[list[dict]]:
    parser = _TableParser(summary)
    parser.feed(html)
    return parser.rows


def parse_total_hits(html: str) -> int | None:
    m = re.search(r"([\d.]+)\s+Treffer", html)
    return int(m.group(1).replace(".", "")) if m else None


# ---------------------------------------------------------------- HTTP client

class LsfClient:
    def __init__(self, base_url: str = BASE_URL, delay: float = 0.0,
                 timeout: float = 30.0):
        self.base_url = base_url
        self.delay = delay
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last_request = 0.0

    def get(self, params: dict) -> str:
        """GET rds with rate-limit politeness."""
        wait = self.delay - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        resp = self.session.get(self.base_url, params=params,
                                timeout=self.timeout)
        self._last_request = time.monotonic()
        resp.raise_for_status()
        if resp.encoding is None:  # no charset declared in headers
            resp.encoding = resp.apparent_encoding or "utf-8"
        return resp.text

    # ---- search mask: valid option IDs for the select filters
    def filter_options(self) -> dict[str, list[dict]]:
        html = self.get({
            "state": "change", "type": 5,
            "moduleParameter": "veranstaltungSearch",
            "nextdir": "change", "next": "search.vm",
            "subdir": "veranstaltung", "_form": "display",
            "function": "search", "clean": "y",
            "category": "veranstaltung.search",
        })
        options: dict[str, list[dict]] = {}
        for param, key in [("veranstaltung.semester", "semester"),
                           ("veranstaltung.verartid", "type"),
                           ("k_wochentag.wochentagid", "weekday"),
                           ("veranstaltung.unterrsprache", "language"),
                           ("r_zuordabstgv.ppflichtid", "obligation")]:
            opts = []
            sel = re.search(
                r'<select[^>]*name="%s"[^>]*>(.*?)</select>' % param,
                html, flags=re.S)
            if sel:
                for m in re.finditer(
                        r'<option[^>]*value="([^"]*)"[^>]*>([^<]*)</option>',
                        sel.group(1)):
                    value, label = m.group(1).strip(), clean([m.group(2)])
                    if value:
                        opts.append({"id": value, "label": label})
            options[key] = opts
        return options

    # ---- course search
    def search(self, filters: dict, limit: int | None = None,
               view: str = "mittel") -> tuple[list[dict], int | None]:
        """Search courses; returns (items, total_hits)."""
        params: dict[str, str] = {
            "state": "wsearchv", "search": 1, "subdir": "veranstaltung",
            "_form": "display", "P.vx": view, "P.sort": "",
        }
        for name, value in filters.items():
            if value in (None, ""):
                continue
            param, needs_choice = FILTERS[name]
            params[param] = value
            if needs_choice:
                params[f"choice.{param}"] = "y"

        items: list[dict] = []
        seen_ids: set[int] = set()
        total: int | None = None
        start = 0
        while True:
            page = dict(params, P_start=start, P_anzahl=PAGE_SIZE)
            html = self.get(page)
            if total is None:
                total = parse_total_hits(html)
            page_items = parse_search_rows(html)
            # server pagination can repeat a boundary row -> dedupe
            page_items = [i for i in page_items
                          if i["publishid"] not in seen_ids]
            seen_ids.update(i["publishid"] for i in page_items)
            items.extend(page_items)
            if limit is not None and len(items) >= limit:
                items = items[:limit]
                break
            if not page_items or (total is not None and start + PAGE_SIZE >= total):
                break
            start += PAGE_SIZE
        return items, total

    # ---- course detail page
    def course_details(self, publishid: int) -> dict:
        html = self.get({
            "state": "verpublish", "status": "init", "vmfile": "no",
            "publishid": publishid, "moduleCall": "webInfo",
            "publishConfFile": "webInfo",
            "publishSubDir": "veranstaltung",
        })
        details: dict = {}
        label = None
        for row in parse_table(html, "Grunddaten zur Veranstaltung"):
            for cell in row:
                if cell["tag"] == "th":
                    label = cell["text"] or label
                elif label and cell["tag"] == "td":
                    details[label] = cell_value(cell)
                    label = None
        header, termine = None, []
        for row in parse_table(html, "Übersicht über alle Veranstaltungstermine"):
            if header is None and all(c["tag"] == "th" for c in row):
                header = [c["text"] for c in row]
                continue
            if header and row:
                termine.append({header[i]: cell_value(cell)
                                for i, cell in enumerate(row)
                                if i < len(header) and header[i]})
        if termine:
            details["termine"] = termine
        return details


# ------------------------------------------------------------- result parsing

def parse_search_rows(html: str) -> list[dict]:
    """Parse the result table (view 'mittel': number, title+link, type,
    semester, institution). Returns [] when the table is absent/empty."""
    rows = parse_table(html, "Übersicht über alle Veranstaltungen")
    items = []
    for row in rows:
        if not row or row[0]["tag"] == "th":  # skip header row
            continue
        cells = row
        number = cells[0]["text"] if cells else None
        if number == "(Keine Nummer)":
            number = None
        title_cell = cells[1] if len(cells) > 1 else None
        if not title_cell or not title_cell["links"]:
            continue  # not a course row
        link = title_cell["links"][0]
        m = re.search(r"publishid=(\d+)", link["href"])
        if not m:
            continue
        items.append({
            "publishid": int(m.group(1)),
            "title": link["text"] or title_cell["text"],
            "number": number,
            "type": cells[2]["text"] if len(cells) > 2 else None,
            "semester": cells[3]["text"] if len(cells) > 3 else None,
            "institution": cells[4]["text"] or None if len(cells) > 4 else None,
            "detail_url": link["href"],
        })
    return items


# ------------------------------------------------------------------------ CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fetch LSF Rostock course data as JSON.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--filter-options", action="store_true",
                   help="print valid IDs for the select filters (semester, "
                        "type, weekday, language, obligation) and exit")
    p.add_argument("--semester", help="semester ID, e.g. 20262 (WS 2026/27)")
    p.add_argument("--title", help="course title text (veranstaltung.dtxt)")
    p.add_argument("--number", help="course number (veranstaltung.veranstnr)")
    p.add_argument("--type", help="course type ID, e.g. 9=Vorlesung, 7=Seminar "
                                  "(see --filter-options)")
    p.add_argument("--institution", help="organisational unit (einrichtung.dtxt)")
    p.add_argument("--degree", help="degree program (k_abstgv.dtxt)")
    p.add_argument("--lecturer", help="lecturer surname (personal.nachname)")
    p.add_argument("--room", help="room (raum.dtxt)")
    p.add_argument("--weekday", help="weekday ID, 2=Mon..8=Sun (see --filter-options)")
    p.add_argument("--language", help="teaching language ID, 1=de, 2=en (see --filter-options)")
    p.add_argument("--obligation", help="obligation ID, 6=obligatorisch, 7=wahlobligatorisch, 8=fakultativ")
    p.add_argument("--module-number", help="module number (lsfmodule.pnr)")
    p.add_argument("--time-from", help="event time range start (veransttermin.beginn, format untested)")
    p.add_argument("--time-to", help="event time range end (veransttermin.ende, format untested)")
    p.add_argument("--details", action="store_true",
                   help="also fetch the detail page of every result "
                        "(schedule, room, lecturer) — one request per course")
    p.add_argument("--limit", type=int, default=None,
                   help="maximum number of results")
    p.add_argument("--view", choices=["kurz", "mittel", "lang"], default="mittel",
                   help="result list view; mittel adds semester+institution columns")
    p.add_argument("--delay", type=float, default=0.5,
                   help="politeness delay between requests, seconds")
    p.add_argument("--timeout", type=float, default=30.0,
                   help="HTTP timeout per request, seconds")
    p.add_argument("--out", help="write JSON to this file instead of stdout")
    p.add_argument("--pretty", action="store_true", help="indent JSON output")
    p.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    client = LsfClient(base_url=args.base_url, delay=args.delay,
                       timeout=args.timeout)

    if args.filter_options:
        print(json.dumps(client.filter_options(), ensure_ascii=False,
                         indent=2 if args.pretty else None))
        return 0

    filters = {k: getattr(args, k) for k in FILTERS}
    if not any(v for v in filters.values()):
        print("warning: no filter given — searching without criteria will "
              "return the whole catalogue", file=sys.stderr)

    items, total = client.search(filters, limit=args.limit, view=args.view)
    if args.details:
        for i, item in enumerate(items, 1):
            item["details"] = client.course_details(item["publishid"])
            print(f"fetched details {i}/{len(items)}: {item['title']}",
                  file=sys.stderr)

    result = {
        "query": {k: v for k, v in filters.items() if v},
        "total_hits": total,
        "returned": len(items),
        "items": items,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"wrote {len(items)} items to {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
