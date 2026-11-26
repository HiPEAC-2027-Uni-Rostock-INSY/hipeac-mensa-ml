#!/usr/bin/env python3
"""CLI to fetch participant counts for Stud.IP courses from a JSON file.

The tool reads a JSON file (compatible with the output of ``lsf_cli.py`` – i.e. a
dictionary with an ``items`` list).  For each item it extracts the ``Stud.IP``
URL (found in ``item["details"]["Stud.IP"]``) and performs an HTTP GET request.
The HTML response is parsed for the table row containing
``Aktuelle Anzahl der Teilnehmenden`` and the integer in the adjacent ``<td>``
cell is taken as the participant count.  The count is added to the item under
the key ``"participants"``.

A rate limit can be set via ``--rate`` (requests per second).  The CLI respects
the limit by inserting an appropriate delay between requests.  If the target
website requires an authentication cookie, it can be supplied with ``--session-token``
(which is sent as a ``Cookie: Seminar_Session=<token>`` header).

Output is JSON written to stdout or to a file via ``--out``.  ``--pretty``
pretty‑prints the JSON.

**Example usage**::

    # Basic usage – read lectures.json and write enriched output
    python -m src.data-processing.studip.studip_cli --json lectures.json --session-token "abcdef123456;hbhebefhebf;bfehbfhibfejbf" --out enriched.json

    # Limit to 2 requests per second and pretty‑print
    python -m src.data-processing.studip.studip_cli --json lectures.json --rate 2 --pretty
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

USER_AGENT = "studip-data-collection-cli/1.0"


class StudipClient:
    """Simple HTTP client with optional session token and rate limiting."""

    def __init__(self, delay: float = 0.0, timeout: float = 30.0, session_tokens: Optional[List[str]] = None):
        self.delay = delay
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        # Store tokens list for round‑robin usage
        self.tokens: List[str] = []
        if session_tokens:
            # Accept a list of tokens (may be empty strings after split)
            self.tokens = [t for t in session_tokens if t]
        self._token_index = 0
        self._last_request = 0.0

    def get(self, url: str) -> str:
        """GET ``url`` respecting the configured politeness delay and rotating
        session tokens (if multiple were supplied)."""
        wait = self.delay - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        # Rotate token if we have any
        if self.tokens:
            token = self.tokens[self._token_index % len(self.tokens)]
            self.session.headers["Cookie"] = f"Seminar_Session={token}"
            self._token_index += 1
        resp = self.session.get(url, timeout=self.timeout)
        self._last_request = time.monotonic()
        resp.raise_for_status()
        # Ensure we have a proper encoding
        if resp.encoding is None:
            resp.encoding = resp.apparent_encoding or "utf-8"
        return resp.text


def extract_participant_count(html: str) -> Optional[int]:
    """Extract the participant count from a Stud.IP course detail page.

    The page contains a table row like:
    <tr>
        <td><strong>Aktuelle Anzahl der Teilnehmenden</strong></td>
        <td>44</td>
    </tr>
    This function searches for that label and returns the integer in the
    following ``<td>``.  If the pattern is not found, ``None`` is returned.
    """
    # Look for the label and capture the number in the next <td>
    match = re.search(
        r"<strong>Aktuelle Anzahl der Teilnehmenden</strong>\s*</td>\s*<td>\s*(\d+)\s*</td>",
        html,
        flags=re.IGNORECASE,
    )
    if match:
        return int(match.group(1))
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fetch participant numbers for Stud.IP courses from a JSON file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--json", required=True, help="Path to the input JSON file (e.g. lectures.json).")
    p.add_argument("--out", help="Write output JSON to this file instead of stdout.")
    p.add_argument("--pretty", action="store_true", help="Pretty‑print the resulting JSON.")
    p.add_argument(
        "--rate",
        type=float,
        default=1.0,
        help="Maximum number of requests per second (rate limit).",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout per request, seconds.",
    )
    p.add_argument(
        "--session-token",
        help="Seminar_Session cookie token(s); separate multiple tokens with ';' (e.g. 't1;t2;t3').",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    # Load the JSON input
    try:
        with open(args.json, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading JSON file {args.json}: {e}", file=sys.stderr)
        return 1

    items: List[Dict[str, Any]] = data.get("items", [])
    if not isinstance(items, list):
        print("Invalid JSON structure: 'items' must be a list.", file=sys.stderr)
        return 1

    # Compute delay from rate (requests per second)
    delay = 0.0 if args.rate <= 0 else 1.0 / args.rate
    # Parse semicolon‑separated tokens into a list for round‑robin usage
    token_list: Optional[List[str]] = None
    if args.session_token:
        token_list = [t for t in args.session_token.split(";") if t]
    client = StudipClient(delay=delay, timeout=args.timeout, session_tokens=token_list)

    for idx, item in enumerate(items, 1):
        # Resolve the Stud.IP URL – it may be nested in details
        url = None
        if isinstance(item.get("details"), dict):
            url = item["details"].get("Stud.IP")
        if not url:
            # Fallback: maybe a top‑level key
            url = item.get("Stud.IP")
        if not url:
            print(f"[{idx}/{len(items)}] No Stud.IP URL found for item, setting participants to None.", file=sys.stderr)
            item["participants"] = None
            continue
        try:
            html = client.get(url)
            count = extract_participant_count(html)
            item["participants"] = count
            print(f"[{idx}/{len(items)}] Fetched participants: {count if count is not None else 'N/A'}", file=sys.stderr)
        except Exception as exc:
            print(f"[{idx}/{len(items)}] Error fetching {url}: {exc}", file=sys.stderr)
            item["participants"] = None

    # Prepare output JSON – keep original top‑level keys but replace items
    output = dict(data)
    output["items"] = items

    text = json.dumps(output, ensure_ascii=False, indent=2 if args.pretty else None)
    if args.out:
        try:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
            print(f"Wrote {len(items)} items with participant counts to {args.out}", file=sys.stderr)
        except Exception as e:
            print(f"Error writing output file {args.out}: {e}", file=sys.stderr)
            return 1
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
