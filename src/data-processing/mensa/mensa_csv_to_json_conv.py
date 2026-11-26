#!/usr/bin/env python3
"""Mensa SÜD canonicalization (raw POS CSV -> canonical schema v3).

Replaces the v1/v2 streaming fuzzy-merge prototype. Implements
the canonicalization rules below exactly:

1. Parse all four raw CSVs (2023-2026), BOM-aware, no header.
2. Classify each row: drop provable non-consumption rows, assign ``category``
   to the rest (``tables/categories.json``). The leading ``+`` is NOT a filter.
3. Normalize the name: strip diet labels + portion tokens -> base component +
   multiplier (``tables/portion_multipliers.json``), collapse
   whitespace/punctuation variants, expand the known abbreviations, apply the
   curated alias table (``tables/aliases.json``).
4. Merge by exact ``groupby (date, canonical_component)``, summing
   ``sold * multiplier``. No streaming, no adjacency assumption,
   order-independent.
5. Emit schema v3 canonical records with provenance.
6. Validate loudly (see ``validate`` below) and write a Markdown report.

No fuzzy matching anywhere in this pipeline. Similarity metrics may propose
alias-table candidates; they never decide. The old streaming Jaccard>0.8 rule
is re-implemented **for the report only** (``old_fuzzy_events``) so the Lead
can audit what the new pipeline refuses to merge.


normalization pipeline (deterministic, order-independent)
--------------------------------------------------------
For every raw item name:

1. Strip the leading ``+`` (not a semantic boundary — café items carry it).
2. Strip the diet-label tokens ``(vegan)`` / ``(vegetarisch)`` (they set
   ``menu_context``; see below).
3. Strip pack-size tokens ``(Nx)`` *before* punctuation collapse (they use
   parentheses).
4. Collapse punctuation/whitespace and expand abbreviations:
   - NFC unicode normalization, NBSP -> space
   - abbreviation expansion: ``Gem.``->``Gemüse``, ``Kart.``->``Kartoffel``,
     ``Kohlr.``->``Kohlrabi``, ``Hamb.``->``Hamburger`` (case-sensitive)
   - decimal commas (digit,digit) are protected
   - the procurement label ``TK`` (Tiefkühl), bare `` TK`` or parenthesised
     ``(TK)``, -> space.  Only a standalone token is stripped: ``…tTK``
     (e.g. ``Bandn.RucundKirschtTK``) is left verbatim.
   - ``,``, ``(``, ``)``, ``.``, ``-``, ``&``, ``_``, ``!``, ``;`` -> space
   - spaces around ``/`` removed, whitespace runs collapsed, trimmed
5. Apply the alias table (normalized ``variant`` -> normalized ``canonical``).
6. Strip the remaining portion tokens, each time re-normalizing and
   re-applying the alias table until it reaches a fixpoint (alias targets such
   as ``grüne Erbsensuppe mit Möhren klein`` still carry a portion token):
   - ``BIG`` -> x1.5, ``gross``/``groß`` -> x2.0, ``klein`` -> x1.0
   - egg count ``Rühreier/Spiegeleier N`` -> xN (sold becomes egg units)
   - a single weight token (``100g``, ``0,33l``, ``0,2 l``, ``4cl`` ...) ->
     value / smallest value observed for the same normalized base
   - a count token -> value / smallest count observed for the same normalized
     base.  Two forms are recognized: a leading ``N <dish>``
     (``4 Maultaschen ...``) and an embedded or parenthesised
     ``<digit> Stück`` / ``(N Stück)`` (a digit is required, so
     ``Marmorkuchen Stück 75g`` and ``Wiener Würstchen Stück Imbiß`` do not
     match; spelled-out numbers are not recognized).
7. The result is the canonical ``component``. All multipliers detected on the
   raw name (pack x BIG x weight/count, ...) multiply together.


menu_context (mechanical rule)
------------------------------
``menu_context`` is decided from the raw name before any normalization:

- ``"vegan"`` if the exact token ``(vegan)`` occurs,
- else ``"vegetarian"`` if the exact token ``(vegetarisch)`` occurs,
- else ``null``.

Only the exact parenthesised labels count — the substring ``vegan``/``vegeta``
must NOT fire. That is what makes the ``/``-separated catch-all rows (which mix
pork-based and vegan alternatives, e.g. ``+Sauce Schweinebraten/.../vegane
Majoransauce/...``) come out as ``null`` instead of being mislabelled ``vegan``
by the v1 rule.

When several raw rows fold into one ``(date, component)`` record the merge
rule is selected by ``--veg-label-mode``:

- ``strict`` (default): a unique non-null label wins the merge. Portion
  variants such as ``+Kartoffeln BIG`` carry no ``(vegan)`` token, so they
  inherit the label from the labelled sibling row. The record's
  ``menu_context`` is ``null`` only when no variant carries a label, or when
  distinct non-null labels conflict (e.g. ``vegan`` and ``vegetarian``).
  This is byte-identical to the output before the flag existed.
- ``first``: the earlier rule that produced the standard canonical. The
  record keeps the sole distinct ``menu_context`` value (which may be
  ``null``); a record mixing a labelled and an unlabelled variant therefore
  stays ``null``. Reproduces the earlier canonical exactly.


usage
-----
    python3 mensa_csv_to_json_conv.py [--csv-dir DIR] [--out FILE]
                                      [--report FILE] [--tables DIR]
                                      [--veg-label-mode {strict,first}]

``--csv-dir`` defaults to the repo raw directory relative to this script,
``--out`` defaults to ``output.json`` in the current directory (so the shell
wrapper can reformat it), ``--report`` defaults to
``data/reports/mensa-validation.md`` under the repo root, and ``--veg-label-mode``
defaults to ``strict``.
``generate_mensa_json.sh`` drives this with no arguments.
Exit code is non-zero when any validation rule in ``validate`` fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date as _date
from pathlib import Path

from string_compare import jaccard_ratio

SCHEMA_VERSION = "v3"
LOCATION = "mensa-sued"
YEARS = (2023, 2024, 2025, 2026)
# Selling-day counts documented in docs/schemas/mensa.md.
EXPECTED_SELLING_DAYS = {2023: 261, 2024: 254, 2025: 239, 2026: 179}
MONTHS = {
    "Jan": 1, "Feb": 2, "Mrz": 3, "Apr": 4, "Mai": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Okt": 10, "Nov": 11, "Dez": 12,
}

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_DIR = SCRIPT_DIR / "../../../data/raw/mensa-csv"
DEFAULT_TABLES_DIR = SCRIPT_DIR / "tables"
DEFAULT_REPORT = SCRIPT_DIR / "../../../data/reports/mensa-validation.md"

# --- portion-token grammar (detection regexes; values live in the JSON table) ---
PACK_RE = re.compile(r"\(\s*(\d+)\s*x\s*\)")
BIG_RE = re.compile(r"\s*\bBIG\b\s*")
GROSS_RE = re.compile(r"(?i)\s*\bgro(?:ss|ß)\b\s*")
KLEIN_RE = re.compile(r"(?i)\s*\bklein\b\s*")
EGG_RE = re.compile(r"\b(Rühreier|Spiegeleier)(\s*/\s*Spiegeleier)?\s+(\d+)\b")
WEIGHT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(kg|g|ml|l|cl)\b", re.IGNORECASE)
# count tokens: a leading "N <dish>" or an embedded/parenthesised "<digit> Stück"
COUNT_RE = re.compile(r"(\d+)\s+")
PIECE_RE = re.compile(r"\(?\s*(\d+)\s*Stück\b\s*\)?")
# procurement label (standalone token only; may be flanked by a stray separator)
TK_RE = re.compile(r"\s*(?:/\s*)?\bTK\b(?:\s*/)?\s*")

DIET_RE = re.compile(r"\((vegan|vegetarisch)\)")
ABBREVIATIONS = (
    ("Gem.", "Gemüse"),
    ("Kart.", "Kartoffel"),
    ("Kohlr.", "Kohlrabi"),
    ("Hamb.", "Hamburger"),
)
# punctuation replaced by a space during generic normalization
_PUNCT_RE = re.compile(r"[,().\-&_!;]")


# --------------------------------------------------------------------------- #
# normalization
# --------------------------------------------------------------------------- #
def normalize(text: str) -> str:
    """Collapse whitespace/punctuation variants and expand abbreviations.

    See the module docstring for the exact rule. Idempotent.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ")
    for short, full in ABBREVIATIONS:
        text = text.replace(short, full)
    text = TK_RE.sub(" ", text)
    # protect decimal commas (digit , digit) while removing punctuation commas
    text = re.sub(r"(?<=\d),(?=\d)", "\x01", text)
    text = _PUNCT_RE.sub(" ", text)
    text = text.replace("\x01", ",")
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def menu_context(raw_name: str):
    """Mechanical menu_context rule (see module docstring)."""
    if "(vegan)" in raw_name:
        return "vegan"
    if "(vegetarisch)" in raw_name:
        return "vegetarian"
    return None


# --------------------------------------------------------------------------- #
# portion-token detection
# --------------------------------------------------------------------------- #
def _weight_dimension(unit: str):
    unit = unit.lower()
    if unit == "kg":
        return "mass", 1000.0
    if unit == "g":
        return "mass", 1.0
    if unit == "l":
        return "volume", 1000.0
    if unit == "ml":
        return "volume", 1.0
    if unit == "cl":
        return "volume", 10.0
    raise ValueError(f"unknown weight unit {unit!r}")


def strip_portions(text: str):
    """Remove one round of portion tokens; return (text, tokens).

    ``tokens`` is a list of ``(kind, value)`` tuples:
    ``("BIG"|"gross"|"klein", multiplier)``, ``("egg_count", N)``,
    ``("weight", (grams, dimension))``, ``("count", N)``.
    """
    tokens = []

    big_matches = BIG_RE.findall(text)
    for _ in big_matches:
        tokens.append(("BIG", None))
    text = BIG_RE.sub(" ", text)

    for _ in GROSS_RE.findall(text):
        tokens.append(("gross", None))
    text = GROSS_RE.sub(" ", text)

    for _ in KLEIN_RE.findall(text):
        tokens.append(("klein", None))
    text = KLEIN_RE.sub(" ", text)

    egg = EGG_RE.search(text)
    if egg:
        tokens.append(("egg_count", int(egg.group(3))))
        kept = egg.group(1) + (egg.group(2) or "")
        text = text[: egg.start()] + " " + kept + " " + text[egg.end():]

    weight_matches = list(WEIGHT_RE.finditer(text))
    if len(weight_matches) == 1:
        match = weight_matches[0]
        value = float(match.group(1).replace(",", "."))
        dimension, factor = _weight_dimension(match.group(2))
        tokens.append(("weight", (round(value * factor, 6), dimension)))
        text = text[: match.start()] + " " + text[match.end():]

    piece = PIECE_RE.search(text)
    if piece:
        tokens.append(("count", int(piece.group(1))))
        text = text[: piece.start()] + " " + text[piece.end():]

    count_match = COUNT_RE.match(text)
    if count_match:
        tokens.append(("count", int(count_match.group(1))))
        text = text[count_match.end():]

    return text, tokens


def analyze_name(raw_name: str, alias_map: dict, alias_hits: list):
    """Return a dict describing the canonical base + portion tokens of a name."""
    menu = menu_context(raw_name)
    text = raw_name[1:] if raw_name.startswith("+") else raw_name
    text = DIET_RE.sub(" ", text)

    pack_mult = 1.0
    def _pack(match):
        nonlocal pack_mult
        pack_mult *= int(match.group(1))
        return " "
    text = PACK_RE.sub(_pack, text)

    text = normalize(text)
    text = apply_alias(text, alias_map, alias_hits)

    tokens = []
    for _ in range(8):
        stripped, found = strip_portions(text)
        tokens.extend(found)
        stripped = normalize(stripped)
        aliased = apply_alias(stripped, alias_map, alias_hits)
        if aliased == stripped:
            text = aliased
            break
        text = aliased
    else:  # pragma: no cover - defensive; loops converge in <=2 rounds
        stripped, found = strip_portions(text)
        tokens.extend(found)
        text = normalize(stripped)

    return {
        "base": text,
        "menu": menu,
        "pack_mult": pack_mult,
        "tokens": tokens,
        "alias_hits": alias_hits,
    }


def apply_alias(text: str, alias_map: dict, alias_hits: list) -> str:
    seen = set()
    while text in alias_map and text not in seen:
        seen.add(text)
        alias_hits.append(text)
        text = alias_map[text]
    return text


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def load_tables(tables_dir: Path):
    with open(tables_dir / "portion_multipliers.json", encoding="utf-8") as handle:
        portions = json.load(handle)
    with open(tables_dir / "aliases.json", encoding="utf-8") as handle:
        aliases = json.load(handle)
    with open(tables_dir / "categories.json", encoding="utf-8") as handle:
        categories = json.load(handle)

    fixed = {entry["token"]: entry["multiplier"] for entry in portions["fixed_tokens"]}
    overrides = {}
    for entry in portions["explicit_overrides"]:
        key = (
            normalize(entry["base"]),
            entry["kind"],
            entry.get("dimension"),
            round(float(entry["value"]), 6),
        )
        overrides[key] = entry["multiplier"]

    alias_map = {}
    alias_meta = []
    for entry in aliases["aliases"]:
        variant = normalize(entry["variant"])
        canonical = normalize(entry["canonical"])
        alias_map[variant] = canonical
        alias_meta.append({"variant": entry["variant"], "key": variant,
                           "canonical": entry["canonical"], "note": entry.get("note", "")})

    drop_rules = [(re.compile(rule["pattern"]), rule["reason"]) for rule in categories["drop"]]
    category_rules = [(rule["category"], re.compile(rule["pattern"]))
                      for rule in categories["categories"]]

    return {
        "fixed": fixed,
        "overrides": overrides,
        "alias_map": alias_map,
        "alias_meta": alias_meta,
        "drop_rules": drop_rules,
        "category_rules": category_rules,
        "default_category": categories["default_category"],
        "catering_threshold": float(categories["catering_unit_revenue_threshold_eur"]),
    }


def classify(name: str, tables: dict):
    """Return (drop_reason_or_None, category)."""
    for pattern, reason in tables["drop_rules"]:
        if pattern.search(name):
            return reason, None
    for category, pattern in tables["category_rules"]:
        if pattern.search(name):
            return None, category
    return None, tables["default_category"]


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def parse_date(raw_day: str, year: int):
    raw_day = raw_day.lstrip("\ufeff").strip()
    month_abbr, _, day_text = raw_day.partition("-")
    if month_abbr not in MONTHS:
        raise ValueError(f"unknown month abbreviation {raw_day!r}")
    return _date(year, MONTHS[month_abbr], int(day_text))


def read_rows(csv_dir: Path):
    """Read all four raw CSVs in canonical order (year, then file order)."""
    rows = []
    for year in YEARS:
        path = csv_dir / f"{year}.csv"
        with open(path, encoding="utf-8-sig", newline="") as handle:
            for line_number, raw in enumerate(csv.reader(handle), start=1):
                if not raw:
                    continue
                if len(raw) != 4:
                    raise ValueError(f"{path}:{line_number}: expected 4 columns, got {len(raw)}")
                day = parse_date(raw[0], year)
                rows.append({
                    "year": year,
                    "date": day,
                    "date_iso": day.isoformat(),
                    "name": raw[1],
                    "sold": float(raw[2]),
                    "revenue": float(raw[3]),
                })
    return rows


# --------------------------------------------------------------------------- #
# multiplier resolution
# --------------------------------------------------------------------------- #
def resolve_multiplier(analysis: dict, default_weight: dict, default_count: dict,
                       tables: dict, override_usage: Counter):
    multiplier = analysis["pack_mult"]
    fixed = tables["fixed"]
    overrides = tables["overrides"]
    base = analysis["base"]

    for kind, value in analysis["tokens"]:
        if kind in fixed:  # BI G / gross / klein
            multiplier *= fixed[kind]
            continue
        if kind == "egg_count":
            multiplier *= value
            continue
        if kind == "weight":
            grams, dimension = value
            key = (base, "weight", dimension, round(float(grams), 6))
            if key in overrides:
                multiplier *= overrides[key]
                override_usage[key] += 1
            else:
                multiplier *= grams / default_weight[(base, dimension)]
            continue
        if kind == "count":
            key = (base, "count", None, round(float(value), 6))
            if key in overrides:
                multiplier *= overrides[key]
                override_usage[key] += 1
            else:
                multiplier *= value / default_count[base]
            continue
        raise ValueError(f"unknown token kind {kind!r}")
    return multiplier


# --------------------------------------------------------------------------- #
# old fuzzy rule (report only)
# --------------------------------------------------------------------------- #
def old_component(name: str) -> str:
    """Exact v1 prototype normalization (for the audit report only)."""
    return (name
            .replace(" (vegan)", "")
            .replace(" (vegetarisch)", "")
            .removeprefix("+")
            .replace(" BIG", ""))


def old_fuzzy_events(rows: list):
    """Re-run the v1 streaming Jaccard>0.8 rule against the last record only."""
    out = []
    events = []
    for row in rows:
        name = row["name"]
        if not name.startswith("+"):
            continue
        component = old_component(name)
        sold = row["sold"]
        if "BIG" in name:
            sold *= 1.5
        if out and row["date_iso"] == out[-1]["date"] and \
                jaccard_ratio(component, out[-1]["component"]) > 0.8:
            events.append({
                "date": row["date_iso"],
                "first_name": out[-1]["first_name"],
                "name": name,
                "sold": sold,
            })
            out[-1]["sold"] += sold
        else:
            out.append({
                "date": row["date_iso"],
                "component": component,
                "first_name": name,
                "sold": sold,
            })
    return out, events


# --------------------------------------------------------------------------- #
# main pipeline
# --------------------------------------------------------------------------- #
def build(rows: list, tables: dict, veg_label_mode: str = "strict"):
    """Canonicalize ``rows`` into schema-v3 records.

    ``veg_label_mode`` selects the ``menu_context`` merge rule (see the module
    docstring): ``"strict"`` (default) is the rule where a unique
    non-null label wins; ``"first"`` restores the earlier rule that produced
    the standard canonical.
    """
    alias_hits_all = []
    rule_rows = Counter()          # raw rows per portion rule kind
    rule_names = defaultdict(set)  # distinct raw names per rule kind

    kept = []
    drop_rows = Counter()
    drop_names = defaultdict(set)
    raw_days = defaultdict(set)
    tk_rows = 0
    tk_names = set()
    piece_rows = 0
    piece_names = set()
    alias_entry_names = defaultdict(set)
    for row in rows:
        raw_days[row["year"]].add(row["date_iso"])
        reason, category = classify(row["name"], tables)
        if row["sold"] < 0:
            reason = "negative sold (refund)"
        if reason is not None:
            drop_rows[reason] += 1
            drop_names[reason].add(row["name"])
            continue

        unit_revenue = row["revenue"] / row["sold"] if row["sold"] else 0.0
        catering = unit_revenue > tables["catering_threshold"]
        if catering:
            category = "catering_event"

        # Residue-fix evidence (report only)
        if TK_RE.search(row["name"]):
            tk_rows += 1
            tk_names.add(row["name"])
        if PIECE_RE.search(row["name"]):
            piece_rows += 1
            piece_names.add(row["name"])

        hits = []
        analysis = analyze_name(row["name"], tables["alias_map"], hits)
        analysis["unit_revenue"] = unit_revenue
        analysis["catering"] = catering
        alias_hits_all.extend(hits)
        for key in set(hits):
            alias_entry_names[key].add(row["name"])
        for kind, _ in analysis["tokens"]:
            rule_rows[kind] += 1
            rule_names[kind].add(row["name"])
        kept.append((row, category, analysis))

    # pass 1: dataset-wide defaults per normalized base
    default_weight = {}
    default_count = {}
    for _row, _category, analysis in kept:
        base = analysis["base"]
        for kind, value in analysis["tokens"]:
            if kind == "weight":
                grams, dimension = value
                key = (base, dimension)
                if key not in default_weight or grams < default_weight[key]:
                    default_weight[key] = grams
            elif kind == "count":
                if base not in default_count or value < default_count[base]:
                    default_count[base] = value

    # pass 2: exact groupby (date, component)
    override_usage = Counter()
    groups = {}
    for row, category, analysis in kept:
        multiplier = resolve_multiplier(analysis, default_weight, default_count,
                                        tables, override_usage)
        key = (row["date_iso"], analysis["base"])
        group = groups.get(key)
        if group is None:
            group = {"rows": [], "categories": Counter(), "menus": Counter(),
                     "alias_keys": set()}
            groups[key] = group
        group["rows"].append((row, analysis, multiplier))
        group["categories"][category] += 1
        group["menus"][analysis["menu"]] += 1
        group["alias_keys"].update(analysis["alias_hits"])

    menu_audit = {
        "records_by_year": Counter(),
        "records_by_year_category": Counter(),
        "before_labeled_by_year": Counter(),
        "after_labeled_by_year": Counter(),
        "before_by_year_category": Counter(),
        "after_by_year_category": Counter(),
        "days_by_year": defaultdict(set),
        "before_days_by_year": defaultdict(set),
        "after_days_by_year": defaultdict(set),
        "resolution": Counter(),
        "gained_records": 0,
        "gained_rows": 0,
        "gain_by_year_category": Counter(),
        "gain_rows_by_year_category": Counter(),
        "gain_by_year_label": Counter(),
        "gain_components": Counter(),
        "gain_alias_keys": Counter(),
        "gain_with_unlabelled_slash": 0,
        "conflict_records": 0,
        "conflict_by_year": Counter(),
        "conflict_labels": Counter(),
        "conflict_examples": [],
    }

    records = []
    for (date_iso, component), group in groups.items():
        sold = 0.0
        variants = {}
        for row, analysis, multiplier in group["rows"]:
            sold += row["sold"] * multiplier
            variant = variants.setdefault(
                row["name"], {"raw_name": row["name"], "multiplier": multiplier, "rows": 0})
            variant["rows"] += 1
        categories = group["categories"]
        if any(name for name in categories if name == "catering_event"):
            category = "catering_event"
        else:
            category = sorted(categories.items(), key=lambda item: (-item[1], item[0]))[0][0]
        menus = group["menus"]
        old_menu = next(iter(menus)) if len(menus) == 1 else None
        non_null = {context for context in menus if context is not None}
        if veg_label_mode == "first":
            # earlier rule: keep the sole distinct menu_context value, so a
            # record mixing labelled and unlabelled variants stays null
            menu = old_menu
        else:  # "strict": a unique non-null label wins the merge
            menu = next(iter(non_null)) if len(non_null) == 1 else None

        year = date_iso[:4]
        raw_rows = sum(variant["rows"] for variant in variants.values())
        if non_null:
            if len(non_null) > 1:
                menu_audit["resolution"]["conflicting_labels"] += 1
            elif None in menus:
                menu_audit["resolution"]["label_wins_over_null"] += 1
            else:
                menu_audit["resolution"]["single_label"] += 1
        else:
            menu_audit["resolution"]["no_label"] += 1
        menu_audit["records_by_year"][year] += 1
        menu_audit["records_by_year_category"][(year, category)] += 1
        menu_audit["days_by_year"][year].add(date_iso)
        if old_menu is not None:
            menu_audit["before_labeled_by_year"][year] += 1
            menu_audit["before_by_year_category"][(year, category)] += 1
            menu_audit["before_days_by_year"][year].add(date_iso)
        if menu is not None:
            menu_audit["after_labeled_by_year"][year] += 1
            menu_audit["after_by_year_category"][(year, category)] += 1
            menu_audit["after_days_by_year"][year].add(date_iso)
        if menu != old_menu:
            menu_audit["gained_records"] += 1
            menu_audit["gained_rows"] += raw_rows
            menu_audit["gain_by_year_category"][(year, category)] += 1
            menu_audit["gain_rows_by_year_category"][(year, category)] += raw_rows
            menu_audit["gain_by_year_label"][(year, menu)] += 1
            menu_audit["gain_components"][component] += 1
            for alias_key in group["alias_keys"]:
                menu_audit["gain_alias_keys"][alias_key] += 1
            if any("/" in name and menu_context(name) is None
                   for name in variants):
                menu_audit["gain_with_unlabelled_slash"] += 1
        if len(non_null) > 1:
            menu_audit["conflict_records"] += 1
            menu_audit["conflict_by_year"][year] += 1
            menu_audit["conflict_labels"][tuple(sorted(non_null))] += 1
            if len(menu_audit["conflict_examples"]) < 20:
                menu_audit["conflict_examples"].append({
                    "date": date_iso,
                    "component": component,
                    "labels": sorted(non_null),
                    "raw_names": sorted(variants),
                })
        records.append({
            "location": LOCATION,
            "date": date_iso,
            "component": component,
            "category": category,
            "menu_context": menu,
            "sold": round(sold, 2),
            "provenance": {
                "raw_names": sorted(variants),
                "variants": [
                    {"raw_name": name,
                     "multiplier": round(variant["multiplier"], 6),
                     "rows": variant["rows"]}
                    for name, variant in sorted(variants.items())
                ],
            },
        })
    records.sort(key=lambda record: (record["date"], record["component"]))

    return {
        "records": records,
        "menu_audit": menu_audit,
        "veg_label_mode": veg_label_mode,
        "kept": kept,
        "drop_rows": drop_rows,
        "drop_names": drop_names,
        "raw_days": raw_days,
        "rule_rows": rule_rows,
        "rule_names": rule_names,
        "alias_hits_all": alias_hits_all,
        "alias_entry_names": alias_entry_names,
        "tk_rows": tk_rows,
        "tk_names": tk_names,
        "piece_rows": piece_rows,
        "piece_names": piece_names,
        "override_usage": override_usage,
        "default_weight": default_weight,
        "default_count": default_count,
    }


# --------------------------------------------------------------------------- #
# validation + report
# --------------------------------------------------------------------------- #
def validate(rows: list, result: dict, tables: dict):
    """Return (checks, issues). ``checks`` is a list of (label, ok, detail)."""
    checks = []
    issues = []
    records = result["records"]

    # 1. key uniqueness
    seen = set()
    duplicates = 0
    for record in records:
        key = (record["date"], record["component"])
        if key in seen:
            duplicates += 1
        seen.add(key)
    checks.append(("key uniqueness (date, component)", duplicates == 0,
                   f"{duplicates} duplicate keys" if duplicates else "all unique"))
    if duplicates:
        issues.append(f"{duplicates} duplicate (date, component) keys")

    # 2. no negative sold
    negatives = [r for r in records if r["sold"] < 0]
    checks.append(("non-negative sold", not negatives,
                   f"{len(negatives)} negative records" if negatives else "all non-negative"))
    if negatives:
        issues.append(f"{len(negatives)} output records with negative sold")

    # 3. dates valid and within the file's year; selling-day counts
    day_counts = {}
    for year in YEARS:
        raw = result["raw_days"][year]
        out = {record["date"] for record in records if record["date"][:4] == str(year)}
        day_counts[year] = (len(raw), len(out), raw - out)
        expected = EXPECTED_SELLING_DAYS[year]
        if len(raw) != expected:
            issues.append(f"{year}: raw selling days {len(raw)} != expected {expected}")
    bad_year = [record["date"] for record in records if record["date"][:4] not in
                {str(y) for y in YEARS}]
    missing_days = {year: value[2] for year, value in day_counts.items() if value[2]}
    day_ok = all(value[0] == EXPECTED_SELLING_DAYS[year] for year, value in day_counts.items()) \
        and not missing_days and not bad_year
    detail = "; ".join(f"{year}: raw {value[0]}, output {value[1]}"
                       for year, value in sorted(day_counts.items()))
    checks.append(("dates valid + selling-day counts 261/254/239/179", day_ok, detail))
    if missing_days:
        issues.append(f"output missing raw selling days: "
                      + "; ".join(f"{y}:{sorted(d)}" for y, d in missing_days.items()))
    if bad_year:
        issues.append(f"{len(bad_year)} output dates outside 2023-2026")

    return checks, issues, day_counts


def write_report(path: Path, rows: list, result: dict, tables: dict,
                 checks: list, issues: list, old_fuzzy: dict):
    lines = []
    add = lines.append

    add("# Mensa canonicalization — validation & merge report")
    add("")
    add("Generated by `src/data-processing/mensa/mensa_csv_to_json_conv.py` "
        "(schema v3). This file is a committed artifact; the data-layer decisions "
        "are fixed by the rules in this converter.")
    add("")

    add("## Validation summary")
    add("")
    add("| check | result | detail |")
    add("|---|---|---|")
    for label, ok, detail in checks:
        add(f"| {label} | {'PASS' if ok else 'FAIL'} | {detail} |")
    add("")
    if issues:
        add("**Issues:**")
        for issue in issues:
            add(f"- {issue}")
    else:
        add("All validation rules passed.")
    add("")

    dropped_rows = sum(result["drop_rows"].values())
    add("## Row accounting")
    add("")
    add(f"- raw rows: {len(rows)}")
    add(f"- dropped rows: {dropped_rows} "
        f"({dropped_rows / len(rows) * 100:.1f}% of raw)")
    add(f"- kept rows: {len(result['kept'])}")
    add(f"- output records: {len(result['records'])}")
    add(f"- distinct canonical components: {len({r['component'] for r in result['records']})}")
    add("")

    add("### Dropped rows by reason")
    add("")
    add("| reason | rows | distinct names |")
    add("|---|---|---|")
    for reason, count in result["drop_rows"].most_common():
        add(f"| {reason} | {count} | {len(result['drop_names'][reason])} |")
    add("")

    add("## Category distribution")
    add("")
    add("| category | records | distinct components |")
    add("|---|---|---|")
    cat_records = Counter(record["category"] for record in result["records"])
    cat_components = defaultdict(set)
    for record in result["records"]:
        cat_components[record["category"]].add(record["component"])
    for category, count in cat_records.most_common():
        add(f"| {category} | {count} | {len(cat_components[category])} |")
    add("")

    add("## Portion rules")
    add("")
    add("Raw rows to which each portion rule applied, and how many distinct raw "
        "names used it. Weights/counts fold via `value / default`, where the "
        "default is the smallest value observed for the same base dataset-wide.")
    add("")
    add("| rule | raw rows | distinct raw names |")
    add("|---|---|---|")
    for rule, count in result["rule_rows"].most_common():
        add(f"| {rule} | {count} | {len(result['rule_names'][rule])} |")
    add("")
    add("Default weights (grams/ml) and counts observed per base (only bases with "
        "more than one value are interesting; the full map is used for folding):")
    add("")
    add("| base | default weight g/ml |")
    add("|---|---|")
    for (base, dimension), value in sorted(result["default_weight"].items()):
        add(f"| `{base}` ({dimension}) | {value:g} |")
    add("")
    if result["default_count"]:
        add("| base | default count |")
        add("|---|---|")
        for base, value in sorted(result["default_count"].items()):
            add(f"| `{base}` | {value:g} |")
        add("")

    add("## Explicit overrides")
    add("")
    add("| base | kind | value | times applied |")
    add("|---|---|---|---|")
    for (base, kind, dimension, value), count in sorted(
            result["override_usage"].items(), key=lambda item: item[0]):
        add(f"| `{base}` | {kind} | {value:g} | {count} |")
    if not result["override_usage"]:
        add("| _(none)_ | | | |")
    add("")
    unused = [key for key in tables["overrides"] if key not in result["override_usage"]]
    if unused:
        add(f"Overrides defined but never applied: {unused}")
        add("")

    add("## Alias table")
    add("")
    add("Raw rows folded per alias-table entry (rows whose normalized component "
        "matched the variant). Entries with 0 hits are dead in this dataset — "
        "either generic normalization already unifies them or the raw form "
        "differs slightly; flagged for manual review.")
    add("")
    hit_counts = Counter(result["alias_hits_all"])
    add("| variant | canonical | raw rows | note |")
    add("|---|---|---|---|")
    for meta in tables["alias_meta"]:
        count = hit_counts.get(meta["key"], 0)
        add(f"| `{meta['variant']}` | `{meta['canonical']}` | {count} | {meta['note']} |")
    add("")

    audit = result["menu_audit"]
    if result.get("veg_label_mode", "strict") != "strict":
        add("**Note:** canonical generated with `--veg-label-mode first` "
            "(the earlier merge rule). The audit below describes the "
            "`strict` rule; the before/after label deltas are therefore zero "
            "by construction.")
        add("")
    add("## menu_context merge audit")
    add("")
    add("Rule: a unique non-null diet label wins the merge. `menu_context` "
        "stays `null` only when no variant carries a label or when distinct "
        "non-null labels conflict (e.g. `vegan` and `vegetarian`). This fixes "
        "portion variants such as `+Kartoffeln BIG`, which carry no `(vegan)` "
        "token and therefore used to null the merged record even though the "
        "sibling `+Kartoffeln (vegan)` row is labelled.")
    add("")
    add("Safety check: gaining records that contain a `/`-separated unlabelled "
        "raw name (a potential mixed-alternative row): "
        f"{audit['gain_with_unlabelled_slash']}. The catch-all rows therefore "
        "stay `null`.")
    add("")
    add("### Before/after: records and selling days with a label")
    add("")
    add("| year | records | labeled before | labeled after | days | "
        "days labeled before | days labeled after |")
    add("|---|---|---|---|---|---|---|")
    for year in YEARS:
        year_key = str(year)
        add(f"| {year} | {audit['records_by_year'][year_key]} | "
            f"{audit['before_labeled_by_year'][year_key]} | "
            f"{audit['after_labeled_by_year'][year_key]} | "
            f"{len(audit['days_by_year'][year_key])} | "
            f"{len(audit['before_days_by_year'][year_key])} | "
            f"{len(audit['after_days_by_year'][year_key])} |")
    all_days = set().union(*audit["days_by_year"].values())
    all_before = set().union(*audit["before_days_by_year"].values())
    all_after = set().union(*audit["after_days_by_year"].values())
    add(f"| **all** | {sum(audit['records_by_year'].values())} | "
        f"{sum(audit['before_labeled_by_year'].values())} | "
        f"{sum(audit['after_labeled_by_year'].values())} | {len(all_days)} | "
        f"{len(all_before)} | {len(all_after)} |")
    add("")
    add("### Labels gained, by year and category")
    add("")
    add("| year | category | records | labeled before | labeled after | "
        "gained records | gained raw rows |")
    add("|---|---|---|---|---|---|---|")
    for (year, category), gained in sorted(audit["gain_by_year_category"].items()):
        add(f"| {year} | {category} | "
            f"{audit['records_by_year_category'][(year, category)]} | "
            f"{audit['before_by_year_category'].get((year, category), 0)} | "
            f"{audit['after_by_year_category'][(year, category)]} | {gained} | "
            f"{audit['gain_rows_by_year_category'][(year, category)]} |")
    if not audit["gain_by_year_category"]:
        add("| _(none)_ | | | | | | |")
    add("")
    add("### Merge resolution classes")
    add("")
    add("| class | records | meaning |")
    add("|---|---|---|")
    resolution_notes = {
        "no_label": "no variant carries a diet label",
        "single_label": "all variants carry the same non-null label",
        "label_wins_over_null": "unique non-null label wins over unlabelled "
                                "variants (the strict-merge fix)",
        "conflicting_labels": "distinct non-null labels conflict -> stays null",
    }
    if result.get("veg_label_mode", "strict") != "strict":
        # the counters above are always accumulated with the `strict` rule, so
        # printing them here would misdescribe the `first` canonical
        add("| _(n/a — `--veg-label-mode=first`)_ | | the earlier rule keeps "
            "the sole distinct `menu_context` value including `null`, so the "
            "`strict` census below does not describe this canonical |")
    else:
        for key in ("no_label", "single_label", "label_wins_over_null",
                    "conflicting_labels"):
            add(f"| `{key}` | {audit['resolution'][key]} | {resolution_notes[key]} |")
    add("")
    add("### Top components gaining a label")
    add("")
    add("| component | records gained |")
    add("|---|---|")
    for component, count in audit["gain_components"].most_common(20):
        add(f"| `{component}` | {count} |")
    if not audit["gain_components"]:
        add("| _(none)_ | |")
    add("")
    add("### Alias entries feeding a label gain")
    add("")
    add("Alias-table merges among the records that gained a label (a record may "
        "involve several chained entries). Gains not listed here come from "
        "portion-token folds of exact-equal components.")
    add("")
    add("| alias variant | canonical | records gained |")
    add("|---|---|---|")
    alias_lookup = {meta["key"]: meta for meta in tables["alias_meta"]}
    if audit["gain_alias_keys"]:
        for key, count in audit["gain_alias_keys"].most_common():
            meta = alias_lookup.get(key, {"variant": key, "canonical": ""})
            add(f"| `{meta['variant']}` | `{meta['canonical']}` | {count} |")
    else:
        add("| _(none)_ | | |")
    add("")
    add("### Conflicting labels (stay null)")
    add("")
    add(f"- records with conflicting non-null labels: {audit['conflict_records']}")
    for labels, count in audit["conflict_labels"].most_common():
        add(f"- `{' + '.join(labels)}`: {count} records")
    if not audit["conflict_labels"]:
        add("- _(none)_")
    add("")
    if audit["conflict_examples"]:
        add("| date | component | labels | raw names |")
        add("|---|---|---|---|")
        for example in audit["conflict_examples"]:
            names = "<br>".join(f"`{name}`" for name in example["raw_names"])
            add(f"| {example['date']} | `{example['component']}` | "
                f"{' + '.join(example['labels'])} | {names} |")
        remaining = audit["conflict_records"] - len(audit["conflict_examples"])
        if remaining:
            add(f"| _(+{remaining} more records)_ | | | |")
        add("")

    def alias_names(key):
        return len(result["alias_entry_names"].get(key, set()))

    add("## Residue fixes from the first review pass")
    add("")
    add("Four reviewed fixes applied after the first run. All are "
        "mechanical token/alias rules — no fuzzy matching, no similarity threshold.")
    add("")
    add("| fix | mechanism | raw rows affected | distinct raw names |")
    add("|---|---|---|---|")
    brat_key = normalize("Bratkart.aus Garkart.")
    kart_key = normalize("Kartoffeltaschen gefüllt mit Frischkäse Beilage")
    spargel_key = normalize("Spargel-Kart.-Salat m.Radieschen")
    add(f"| `TK` procurement label | generic normalization: standalone ` TK` / "
        f"`(TK)` stripped | {result['tk_rows']} | {len(result['tk_names'])} |")
    add(f"| `Bratkart.aus Garkart.` | alias entry -> `Bratkartoffeln aus "
        f"Garkartoffeln` (then -> `Bratkartoffeln`) | "
        f"{hit_counts.get(brat_key, 0)} | {alias_names(brat_key)} |")
    add(f"| `<digit> Stück` count token | portion grammar: embedded / "
        f"parenthesised `N Stück` -> `value / default count` | "
        f"{result['piece_rows']} | {len(result['piece_names'])} |")
    add(f"| `Kartoffeltaschen` singular/plural | alias entry -> "
        f"`Kartoffeltasche gefüllt mit Frischkäse Beilage` (enables the x2 fold) | "
        f"{hit_counts.get(kart_key, 0)} | {alias_names(kart_key)} |")
    add(f"| `Spargel-Kart.-Salat m.Radieschen` | alias entry -> "
        f"`Spargel-Kartoffelsalat mit Radieschen` | "
        f"{hit_counts.get(spargel_key, 0)} | {alias_names(spargel_key)} |")
    add("")
    add("Raw names affected by the two non-alias rules:")
    add("")
    for label, names in (("TK strip", result["tk_names"]),
                         ("`<digit> Stück`", result["piece_names"])):
        add(f"- {label}: " + ", ".join(f"`{name}`" for name in sorted(names)))
    add("")

    add("## Catering flag")
    add("")
    add(f"Raw unit revenue (revenue/sold) > "
        f"{tables['catering_threshold']:g} € overrides the category to "
        "`catering_event`. Revenue is never emitted. This is the "
        "sanity check, not a curated event list.")
    add("")
    flagged = Counter()
    for row, _category, analysis in result["kept"]:
        if analysis["catering"]:
            flagged[row["name"]] += 1
    add(f"- flagged raw rows: {sum(flagged.values())}")
    add(f"- distinct flagged names: {len(flagged)}")
    add("")
    add("| raw name | rows |")
    add("|---|---|")
    for name, count in flagged.most_common(40):
        add(f"| `{name}` | {count} |")
    if len(flagged) > 40:
        add(f"| _(+{len(flagged) - 40} more)_ | |")
    add("")

    add("## Old fuzzy rule — would have merged, does not merge now")
    add("")
    add("Report-only reimplementation of the v1 streaming rule (same date, "
        "compared against the **last emitted record only**, char-set "
        "Jaccard > 0.8, only `+` rows). Every merge event where the two raw "
        "names now land in **different** canonical components is listed. This "
        "is material for manual review; the new pipeline merges only exact "
        "equality after normalization plus the curated alias table.")
    add("")
    add(f"- old-rule output records (simulated): {old_fuzzy['old_records']}")
    add(f"- old-rule merge events: {old_fuzzy['old_events']}")
    add(f"- merge events still merging now: {old_fuzzy['still']}")
    add(f"- merge events NOT merging now: {old_fuzzy['not_now']} across "
        f"{len(old_fuzzy['pairs'])} distinct name pairs")
    add("")
    add("### Aggregated by name pair")
    add("")
    add("| first (winner) name | folded name | rows | dates | date span |")
    add("|---|---|---|---|---|")
    for pair, info in sorted(old_fuzzy["pairs"].items(),
                             key=lambda item: (-item[1]["rows"], item[0])):
        add(f"| `{pair[0]}` | `{pair[1]}` | {info['rows']} | {len(info['dates'])} | "
            f"{min(info['dates'])}..{max(info['dates'])} |")
    add("")
    add("### Detail (date, name pair, rows)")
    add("")
    add("| date | first (winner) name | folded name | rows |")
    add("|---|---|---|---|")
    for event in old_fuzzy["detail"]:
        add(f"| {event['date']} | `{event['first_name']}` | `{event['name']}` | "
            f"{event['rows']} |")
    add("")

    add("## Default decisions applied")
    add("")
    add("- `mit Saucen` vs `mit Saucen und Salat`: separate products (no alias).")
    add("- unmatched food rows batch into `other_food`.")
    add("- alias entry `z.M. Milchreis Eimer mit Kirschen` -> "
        "`z.M. Milchreis TP mit Kirschen` as listed in the alias table.")
    add("- explicit portion overrides (see table above).")
    add("- **Residue fix:** `TK` / `(TK)` (Tiefkühl procurement label) stripped in "
        "generic normalization — standalone token only, so `Bandn.RucundKirschtTK` "
        "is untouched.")
    add("- **Residue fix:** count token `<digit> Stück` / `(N Stück)` recognized "
        "(digit required; spelled-out numbers and `Marmorkuchen Stück` are not).")
    add("- **Residue fix:** dedicated alias entries `Bratkart.aus Garkart.`, the "
        "`Kartoffeltaschen` singular/plural pair, and `Spargel-Kart.-Salat "
        "m.Radieschen` — no generic abbreviation, singular/plural or "
        "punctuation rule (to avoid over-triggering).")
    add("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def old_fuzzy_summary(result: dict, events: list):
    canonical = {}
    for record in result["records"]:
        for name in record["provenance"]["raw_names"]:
            canonical[name] = record["component"]
    not_now = []
    still = 0
    pairs = defaultdict(lambda: {"rows": 0, "dates": set()})
    detail = []
    for event in events:
        first = event["first_name"]
        name = event["name"]
        if canonical.get(first) == canonical.get(name):
            still += 1
            continue
        not_now.append(event)
        pair = (first, name)
        pairs[pair]["rows"] += 1
        pairs[pair]["dates"].add(event["date"])
        detail.append({"date": event["date"], "first_name": first,
                       "name": name, "rows": 1})
    # aggregate the detail table by (date, pair)
    aggregated = defaultdict(int)
    for event in not_now:
        aggregated[(event["date"], event["first_name"], event["name"])] += 1
    detail = [{"date": key[0], "first_name": key[1], "name": key[2], "rows": count}
              for key, count in sorted(aggregated.items())]
    return {
        "old_records": len(result["old_records"]),
        "old_events": len(events),
        "still": still,
        "not_now": len(not_now),
        "pairs": dict(pairs),
        "detail": detail,
    }


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-dir", type=Path, default=DEFAULT_CSV_DIR,
                        help="directory containing 2023.csv .. 2026.csv")
    parser.add_argument("--out", type=Path, default=Path("output.json"),
                        help="canonical JSON output (default: ./output.json)")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT,
                        help="validation/merge report (Markdown)")
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLES_DIR,
                        help="directory with the version-controlled data tables")
    parser.add_argument("--veg-label-mode", choices=("strict", "first"),
                        default="strict",
                        help="menu_context merge rule: 'strict' (default) "
                             "lets a unique non-null label win; 'first' "
                             "restores the earlier rule that produced the "
                             "standard canonical")
    args = parser.parse_args(argv)

    tables = load_tables(args.tables)
    rows = read_rows(args.csv_dir)
    result = build(rows, tables, args.veg_label_mode)

    _old_out, old_events = old_fuzzy_events(rows)
    result["old_records"] = _old_out

    checks, issues, day_counts = validate(rows, result, tables)
    summary = write_report(args.report, rows, result, tables, checks, issues,
                           old_fuzzy_summary(result, old_events))

    structure = {"schema_version": SCHEMA_VERSION, "data": result["records"]}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(structure, handle, ensure_ascii=False)
        handle.write("\n")

    print(f"wrote {args.out} ({len(result['records'])} records)")
    print(f"wrote {args.report} ({len(summary)} lines)")
    for label, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    if issues:
        for issue in issues:
            print(f"  ERROR: {issue}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
