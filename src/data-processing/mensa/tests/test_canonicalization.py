#!/usr/bin/env python3
"""Fixture tests for the mensa canonicalization pipeline.

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest::

    python3 tests/test_canonicalization.py

Covers:
- soup ``gross``/``klein`` folding (one record, klein units)
- ``Rühreier / Spiegeleier 2/3/4`` folding (one record, egg units)
- ``Pott Espresso doppelt`` vs ``Pott Espresso`` stay separate
- ``Kartoffelecken`` vs ``Kartoffeln`` stay separate
- ``Reis/-Curry/-Chili`` + ``Reis/Curryreis/Chilireis`` alias merge
- real-data fixture: 2025-06-13 ``Bratkartoffeln`` -> sold 192.5

Also covers the residue fixes from the first review pass:
- ``TK``/``(TK)`` procurement label stripped (but not inside ``…tTK``)
- ``Bratkart.aus Garkart.`` alias
- ``<digit> Stück`` count token + ``Kartoffeltaschen`` singular/plural fold
- ``Spargel-Kart.-Salat m.Radieschen`` alias
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from mensa_csv_to_json_conv import (  # noqa: E402
    DEFAULT_CSV_DIR,
    DEFAULT_TABLES_DIR,
    build,
    load_tables,
    menu_context,
    normalize,
    parse_date,
    read_rows,
    write_report,
)

DEFAULT_YEAR = 2025
TABLES = load_tables(DEFAULT_TABLES_DIR)


def make_rows(items, year=DEFAULT_YEAR):
    """items: iterable of (day, name, sold, revenue)."""
    rows = []
    for day, name, sold, revenue in items:
        parsed = parse_date(day, year)
        rows.append({
            "year": year,
            "date": parsed,
            "date_iso": parsed.isoformat(),
            "name": name,
            "sold": float(sold),
            "revenue": float(revenue),
        })
    return rows


def records_by_component(result):
    return {record["component"]: record for record in result["records"]}


# --------------------------------------------------------------------------- #
# normalization / menu_context unit tests
# --------------------------------------------------------------------------- #
def test_normalize_collapses_punctuation_and_expands_abbreviations():
    assert normalize("Kart.-Salat m.Radieschen") == "Kartoffel Salat m Radieschen"
    assert normalize("Tricolora-Gem.mischung") == "Tricolora Gemüsemischung"
    assert normalize("Mischgemüse, gebunden") == "Mischgemüse gebunden"
    assert normalize("Rotkohl / Apfelstücken") == "Rotkohl/Apfelstücken"
    assert normalize("Mini-Frühlingsrollen, gefüllt") == "Mini Frühlingsrollen gefüllt"
    assert normalize(normalize("Kohlr.-Möhrengem.Ost")) == normalize("Kohlr.-Möhrengem.Ost")


def test_menu_context_only_fires_on_exact_labels():
    assert menu_context("+Tomatensuppe (vegan)") == "vegan"
    assert menu_context("+Blumenkohl (vegetarisch)") == "vegetarian"
    assert menu_context("+Tomatensuppe") is None
    # mixed /-separated catch-all rows must NOT be labelled vegan by substring
    assert menu_context(
        "+Sauce Schweinebraten/.../vegane Majoransauce/ Rahmkräutersauce") is None
    assert menu_context("+vegane Frikadelle / vegane Bulette") is None
    # an explicit label wins even with slashes
    assert menu_context("+Sauce Kräuter/Senf-Dill/Kerbel/Dill (vegan)") == "vegan"


# --------------------------------------------------------------------------- #
# Core fixtures
# --------------------------------------------------------------------------- #
def test_soup_gross_klein_fold_into_one_klein_unit_record():
    rows = make_rows([
        ("Jan-7", "+Tomatensuppe klein (vegan)", 10, 15.0),
        ("Jan-7", "+Tomatensuppe gross (vegan)", 5, 15.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Tomatensuppe"
    assert record["sold"] == 20.0  # 10 * 1.0 + 5 * 2.0
    assert record["menu_context"] == "vegan"
    assert record["category"] == "lunch_component"


def test_ruehreier_egg_counts_fold_into_one_egg_unit_record():
    rows = make_rows([
        ("Jan-7", "+Rühreier / Spiegeleier 2,  natur", 4, 6.8),
        ("Jan-7", "+Rühreier / Spiegeleier 3,  natur", 1, 2.5),
        ("Jan-7", "+Rühreier / Spiegeleier 4,  natur", 2, 7.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Rühreier/Spiegeleier natur"
    assert record["sold"] == 4 * 2 + 1 * 3 + 2 * 4  # egg units
    assert record["category"] == "lunch_component"


def test_espresso_doppelt_and_espresso_stay_separate():
    rows = make_rows([
        ("Jan-7", "+Pott Espresso doppelt,Glas Wasser", 1, 2.3),
        ("Jan-7", "+Pott Espresso, Glas Wasser", 2, 4.0),
    ])
    result = build(rows, TABLES)
    components = {record["component"] for record in result["records"]}
    assert components == {"Pott Espresso doppelt Glas Wasser", "Pott Espresso Glas Wasser"}
    assert all(record["category"] == "cafe_bakery" for record in result["records"])


def test_kartoffelecken_and_kartoffeln_stay_separate():
    rows = make_rows([
        ("Jan-7", "+Kartoffelecken BIG", 10, 5.0),
        ("Jan-7", "+Kartoffeln BIG", 20, 10.0),
    ])
    result = build(rows, TABLES)
    by_component = records_by_component(result)
    assert set(by_component) == {"Kartoffelecken", "Kartoffeln"}
    assert by_component["Kartoffelecken"]["sold"] == 15.0
    assert by_component["Kartoffeln"]["sold"] == 30.0


def test_unique_non_null_menu_label_wins_portion_merge():
    # The BIG portion carries no diet token; the labelled sibling wins.
    rows = make_rows([
        ("Jan-7", "+Kartoffeln (vegan)", 10, 5.0),
        ("Jan-7", "+Kartoffeln BIG", 4, 3.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Kartoffeln"
    assert record["menu_context"] == "vegan"
    assert record["sold"] == 10 * 1.0 + 4 * 1.5
    assert result["menu_audit"]["gained_records"] == 1


def test_conflicting_menu_labels_stay_null():
    rows = make_rows([
        ("Jan-7", "+Tomatensuppe (vegan)", 1, 1.0),
        ("Jan-7", "+Tomatensuppe (vegetarisch)", 1, 1.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Tomatensuppe"
    assert record["menu_context"] is None
    assert result["menu_audit"]["conflict_records"] == 1


def test_all_unlabelled_menu_context_stays_null():
    rows = make_rows([
        ("Jan-7", "+Kartoffeln", 1, 1.0),
        ("Jan-7", "+Kartoffeln BIG", 1, 1.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    assert result["records"][0]["menu_context"] is None
    assert result["menu_audit"]["gained_records"] == 0


# --------------------------------------------------------------------------- #
# --veg-label-mode: strict vs first (earlier standard canonical)
# --------------------------------------------------------------------------- #
def test_veg_label_mode_default_equals_strict():
    rows = make_rows([
        ("Jan-7", "+Kartoffeln (vegan)", 10, 5.0),
        ("Jan-7", "+Kartoffeln BIG", 4, 3.0),
    ])
    default = build(rows, TABLES)
    strict = build(rows, TABLES, veg_label_mode="strict")
    assert default["veg_label_mode"] == "strict"
    assert default["records"] == strict["records"]


def test_strict_veg_label_unique_non_null_wins_over_unlabelled_variant():
    # Default (strict): the labelled sibling rescues the merged record.
    rows = make_rows([
        ("Jan-7", "+Kartoffeln (vegan)", 10, 5.0),
        ("Jan-7", "+Kartoffeln BIG", 4, 3.0),
    ])
    result = build(rows, TABLES, veg_label_mode="strict")
    assert len(result["records"]) == 1
    assert result["records"][0]["component"] == "Kartoffeln"
    assert result["records"][0]["menu_context"] == "vegan"


def test_first_veg_label_mixed_variants_keep_old_null():
    # first: a labelled variant merged with an unlabelled one -> null.
    rows = make_rows([
        ("Jan-7", "+Kartoffeln (vegan)", 10, 5.0),
        ("Jan-7", "+Kartoffeln BIG", 4, 3.0),
    ])
    result = build(rows, TABLES, veg_label_mode="first")
    assert len(result["records"]) == 1
    assert result["records"][0]["component"] == "Kartoffeln"
    assert result["records"][0]["menu_context"] is None
    # standard canonical has no label gains relative to itself
    assert result["menu_audit"]["gained_records"] == 0


def test_first_veg_label_all_variants_labelled_is_kept():
    rows = make_rows([
        ("Jan-7", "+Tomatensuppe (vegan)", 1, 1.0),
        ("Jan-7", "+Tomatensuppe klein (vegan)", 1, 2.0),
    ])
    result = build(rows, TABLES, veg_label_mode="first")
    assert len(result["records"]) == 1
    assert result["records"][0]["menu_context"] == "vegan"


def test_conflicting_veg_labels_stay_null_in_both_modes():
    rows = make_rows([
        ("Jan-7", "+Tomatensuppe (vegan)", 1, 1.0),
        ("Jan-7", "+Tomatensuppe (vegetarisch)", 1, 1.0),
    ])
    for mode in ("strict", "first"):
        result = build(rows, TABLES, veg_label_mode=mode)
        assert len(result["records"]) == 1
        assert result["records"][0]["menu_context"] is None


def _render_report(result, rows):
    out = Path(tempfile.mkdtemp(prefix="mensaf13-report-")) / "REPORT.md"
    old_fuzzy = {"old_records": 0, "old_events": 0, "still": 0,
                 "not_now": 0, "pairs": {}, "detail": []}
    write_report(out, rows, result, TABLES, [("all", True, "ok")], [], old_fuzzy)
    return out.read_text()


def test_first_mode_report_merge_resolution_table_is_na():
    """The strict census must not be printed for a ``first`` canonical.

    The resolution counters are always accumulated with the ``strict`` rule, so
    the ``first`` report must render the table as n/a instead of misdescribing
    the canonical.
    """
    rows = make_rows([
        ("Jan-7", "+Kartoffeln (vegan)", 10, 5.0),
        ("Jan-7", "+Kartoffeln BIG", 4, 3.0),
    ])

    strict_section = _render_report(
        build(rows, TABLES, veg_label_mode="strict"), rows
    ).split("### Merge resolution classes", 1)[1].split("###", 1)[0]
    assert "label_wins_over_null" in strict_section

    first_section = _render_report(
        build(rows, TABLES, veg_label_mode="first"), rows
    ).split("### Merge resolution classes", 1)[1].split("###", 1)[0]
    assert "n/a" in first_section
    assert "--veg-label-mode=first" in first_section
    assert "label_wins_over_null" not in first_section


def test_reis_alias_merges_variants():
    rows = make_rows([
        ("Jan-7", "+Reis/-Curry/-Chili BIG", 10, 5.0),
        ("Jan-7", "+Reis/Curryreis/Chilireis", 20, 10.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Reis/Curryreis/Chilireis"
    assert record["sold"] == 10 * 1.5 + 20.0


def test_weight_override_seelachsfilet():
    rows = make_rows([
        ("Jan-7", "+Seelachsfilet, paniert 100g", 2, 6.0),
        ("Jan-7", "+Seelachsfilet, paniert 150g", 2, 9.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Seelachsfilet paniert"
    assert record["sold"] == 2 * 1.0 + 2 * 1.5


# --------------------------------------------------------------------------- #
# key uniqueness is enforced by the grouping itself
# --------------------------------------------------------------------------- #
def test_output_keys_are_unique_and_sorted():
    rows = make_rows([
        ("Jan-8", "+Apfelmus", 3, 1.05),
        ("Jan-7", "+Apfelmus", 2, 0.7),
        ("Jan-7", "+Tomatensuppe klein (vegan)", 1, 0.5),
    ])
    result = build(rows, TABLES)
    keys = [(record["date"], record["component"]) for record in result["records"]]
    assert keys == sorted(keys)
    assert len(keys) == len(set(keys))


# --------------------------------------------------------------------------- #
# Residue fixes from the first review pass
# --------------------------------------------------------------------------- #
def test_tk_procurement_label_stripped_and_folded():
    rows = make_rows([
        ("Jan-7", "+Basmatireis (vegan)", 9, 9.0),
        ("Jan-7", "+Basmatireis TK (vegan)", 207, 200.0),
        ("Jan-7", "+Basmatireis TK BIG", 8, 8.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Basmatireis"
    assert record["sold"] == 9 + 207 + 8 * 1.5


def test_tk_strip_handles_parenthesised_form():
    rows = make_rows([
        ("Jan-7", "+Rotkohl (TK) mit Apfelwürfeln BIG (vegan)", 1, 1.0),
        ("Jan-7", "+Rotkohl TK mit Apfelwürfeln (vegan)", 1, 1.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Rotkohl mit Apfelwürfeln"
    assert record["sold"] == 1.5 + 1.0


def test_tk_is_not_stripped_inside_a_word():
    rows = make_rows([("Jan-7", "+Bandn.RucundKirschtTK (vegan)", 3, 3.0)])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    assert result["records"][0]["component"] == "Bandn RucundKirschtTK"


def test_bratkart_abbreviation_alias_folds():
    rows = make_rows([
        ("Jan-7", "+Bratkartoffeln (vegan)", 124, 176.3),
        ("Jan-7", "+Bratkartoffeln aus Garkartoffeln (vegan)", 1, 1.3),
        ("Jan-7", "+Bratkartoffeln BIG (vegan)", 45, 72.45),
        ("Jan-7", "+Bratkart.aus Garkart. BIG (vegan)", 2, 3.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Bratkartoffeln"
    assert record["sold"] == 124 + 1 + 45 * 1.5 + 2 * 1.5


def test_stueck_count_token_folds_kartoffeltaschen_pair():
    rows = make_rows([
        ("Jan-7", "+Kart.tasche gefüllt mit Frischkäse 1 Stück Beilage (vegetarisch)", 34, 34.0),
        ("Jan-7", "+Kart.taschen gefüllt mit Frischkäse 2 Stück Beilage (vegetarisch)", 18, 36.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Kartoffeltasche gefüllt mit Frischkäse Beilage"
    assert record["sold"] == 34 * 1.0 + 18 * 2.0


def test_stueck_requires_a_digit():
    rows = make_rows([
        ("Jan-7", "Marmorkuchen Stück 75g Classic TK", 168, 200.0),
        ("Jan-7", "+Wiener Würstchen Stück Imbiß", 13, 20.0),
    ])
    result = build(rows, TABLES)
    components = {record["component"] for record in result["records"]}
    assert "Marmorkuchen Stück Classic" in components
    assert "Wiener Würstchen Stück Imbiß" in components


def test_spargel_kart_salat_alias_folds_big_variant():
    rows = make_rows([
        ("Jan-7", "+Spargel-Kart.salat m.Radieschen (vegan)", 3, 5.0),
        ("Jan-7", "+Spargel-Kart.-Salat m.Radieschen (vegan) BIG", 1, 2.0),
    ])
    result = build(rows, TABLES)
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert record["component"] == "Spargel Kartoffelsalat mit Radieschen"
    assert record["sold"] == 3 * 1.0 + 1 * 1.5


# --------------------------------------------------------------------------- #
# real-data fixture (needs data/raw/mensa-csv, which is not redistributed)
# --------------------------------------------------------------------------- #
def test_real_data_bratkartoffeln_2025_06_13():
    if not (Path(DEFAULT_CSV_DIR) / "2025.csv").exists():
        try:
            import pytest
        except ImportError:  # standalone runner without pytest
            print("SKIP test_real_data_bratkartoffeln_2025_06_13: "
                  "non-redistributable mensa export not present")
            return
        pytest.skip("non-redistributable mensa export not present")
    rows = read_rows(Path(DEFAULT_CSV_DIR))
    result = build(rows, TABLES)
    matches = [record for record in result["records"]
               if record["date"] == "2025-06-13" and record["component"] == "Bratkartoffeln"]
    assert len(matches) == 1, [r["component"] for r in result["records"]
                               if r["date"] == "2025-06-13" and "Bratkartoffel" in r["component"]]
    assert matches[0]["sold"] == 192.5  # 124 + 1 + 45 * 1.5


# --------------------------------------------------------------------------- #
# standalone runner (no pytest required)
# --------------------------------------------------------------------------- #
def main() -> int:
    tests = [(name, value) for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    failures = 0
    for name, test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")
    print(f"{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
