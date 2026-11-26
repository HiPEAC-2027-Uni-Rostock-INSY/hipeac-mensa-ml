#!/usr/bin/env python3
"""Fixture tests for the structure-driven dish-role feature.

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    .venv/bin/python src/gradient-boosting/test_gbrole.py

All fixtures are **synthetic** (years 2099+, tiny hand-computable frames) — no
real mensa data and no CatBoost; one end-to-end test uses a synthetic
embeddings artifact and a synthetic canonical JSON envelope.

Covered:

- ``role_feature='none'`` (default) leaves the frozen iteration-1 table
  byte-identical and never adds a ``role`` column;
- ``static`` / ``day`` each add exactly one ``role`` column with a small,
  non-degenerate level set drawn from the documented tokens / rules;
- the static role is component-static, the day role is a deterministic,
  category-scoped quartile that is invariant to row order within a group and
  can take different values for one component on different dates;
- no NaN / empty-string role values (both modes);
- ``variant_columns()`` reports ``role`` only when its frame carries it, and
  ``build_iter12_superset`` / ``build_iter12_features`` / ``variant_frame``
  propagate it;
- ``load_mensa`` surfaces the canonical ``provenance`` portion multiplier as
  ``portion_max`` and the static rule consumes it;
- ``effective_feature_columns`` / ``effective_categorical_features`` add
  ``role`` only when the frame has it.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gbweekpattern  # noqa: E402
from gbdata import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ROLE_COMPOUND_TOKENS,
    ROLE_DAY_LEVELS,
    ROLE_FEATURE,
    ROLE_SIDE_TOKENS,
    ROLE_SOUP_TOKENS,
    _has_content_token,
    _has_marker_token,
    _head_segment,
    _static_category,
    build_features,
    derive_day_role,
    effective_categorical_features,
    effective_feature_columns,
    load_mensa,
    resolve_role_columns,
)
from gbembed import embedding_columns  # noqa: E402
from gbweekpattern import variant_columns  # noqa: E402

LOCATION = "synthetic-mensa"
D = pd.Timedelta(days=1)

# a Monday in 2099 (exact date irrelevant; all fixtures derive from it)
WS = pd.Timestamp("2099-01-05")
assert WS.dayofweek == 0


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
STATIC_ROWS = [
    # (component, category, portion_max, expected role)
    ("Tomatensuppe", "lunch_component", 1.0, "soup"),
    ("Schokoladenpudding", "lunch_component", 1.0, "dessert"),
    ("Cola", "snack_beverage", 1.0, "cafe"),
    ("Croissant", "cafe_bakery", 1.0, "cafe"),
    ("Kartoffeln", "lunch_component", 1.0, "side"),
    ("Portionssauce", "condiment", 1.0, "side"),
    ("Apfel", "fruit", 1.0, "side"),
    ("Schnitzel", "lunch_component", 2.0, "main"),
    ("Bratwurst mit Zwiebeln", "lunch_component", 1.0, "main"),
    ("Frikadelle", "lunch_component", 1.0, "side"),
    ("Catering-Buffet", "catering_event", 1.0, "other"),
]


def static_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "location": LOCATION,
                "date": WS,
                "component": comp,
                "category": cat,
                "sold": 1.0,
                "veg": None,
                "portion_max": pm,
            }
            for comp, cat, pm, _role in STATIC_ROWS
        ]
    )


def day_rows():
    """Two weeks, one location: week 1 seeds cutoff history for the lunch line
    (``C1=90 .. C9=10``); week 2 re-offers it so the category-day has a real
    rank spread (every quartile level), plus a second category on the same day."""
    rows = []
    # --- week 1 Mon: seeds lag_mean4_sold for the nine lunch components ------
    for i, sold in enumerate(range(90, 0, -10), start=1):  # C1=90 .. C9=10
        rows.append(("C%d" % i, "lunch_component", WS, sold))
    rows.append(("K1", "condiment", WS, 9))
    rows.append(("K2", "condiment", WS, 3))
    # --- week 2 ---------------------------------------------------------------
    w2 = WS + 7 * D
    for i in range(1, 10):  # Mon: 9 lunch components -> all four levels
        rows.append(("C%d" % i, "lunch_component", w2, 1.0))
    rows.append(("K1", "condiment", w2, 1.0))  # same-day second category
    rows.append(("K2", "condiment", w2, 1.0))
    for i in (7, 8, 9):  # Tue: 3 lunch components -> C7 tops a narrower day
        rows.append(("C%d" % i, "lunch_component", w2 + D, 1.0))
    return rows


def day_frame(shuffle: bool = False) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {
                "location": LOCATION,
                "date": date,
                "component": comp,
                "category": category,
                "sold": float(sold),
                "veg": None,
                "portion_max": 1.0,
            }
            for comp, category, date, sold in day_rows()
        ]
    )
    if shuffle:
        frame = frame.sample(frac=1, random_state=7).reset_index(drop=True)
    return frame


def roles_by_key(frame: pd.DataFrame) -> pd.Series:
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.set_index(["date", "component"])[ROLE_FEATURE].sort_index()


# --------------------------------------------------------------------------- #
# none == frozen
# --------------------------------------------------------------------------- #
def test_role_none_is_byte_identical_and_adds_no_column():
    mensa = static_frame()
    frozen = build_features(mensa)
    explicit = build_features(mensa, role_feature="none")
    assert ROLE_FEATURE not in frozen.columns
    assert list(frozen.columns) == list(explicit.columns)
    pd.testing.assert_frame_equal(frozen, explicit)


def test_unknown_role_feature_is_a_hard_error():
    try:
        build_features(static_frame(), role_feature="bogus")
    except SystemExit:
        pass
    else:  # pragma: no cover
        raise AssertionError("unknown role_feature must abort")


# --------------------------------------------------------------------------- #
# static
# --------------------------------------------------------------------------- #
def test_static_role_levels_and_rules():
    built = build_features(static_frame(), role_feature="static")
    assert list(built.columns)[-1] == ROLE_FEATURE
    assert list(built.columns).count(ROLE_FEATURE) == 1
    by_component = built.set_index("component")[ROLE_FEATURE].to_dict()
    for comp, _cat, _pm, expected in STATIC_ROWS:
        assert by_component[comp] == expected, comp
    # non-degenerate, small level set (the documented six)
    levels = set(built[ROLE_FEATURE])
    assert levels == {"soup", "dessert", "cafe", "side", "main", "other"}


def test_static_token_matching_respects_word_boundaries():
    """Regression: tokens must not be matched as raw substrings.

    ``reis`` used to match ``Preiselbeeren`` and ``mit`` matched
    ``Mittag``/``Mittelmeer``. Content tokens match a whole word or a word
    suffix (German compounds, ``Vollkornbrot``; plurals, ``Kartoffeln``);
    function markers match a whole word only.
    """
    # the named false positives
    assert not _has_content_token("preiselbeeren", ROLE_SIDE_TOKENS)
    assert not _has_marker_token("mittagessen", ROLE_COMPOUND_TOKENS)
    assert not _has_marker_token("mittelmeer", ROLE_COMPOUND_TOKENS)
    # intended hits still work: exact, German compound (head last), plural
    assert _has_content_token("reis", ROLE_SIDE_TOKENS)
    assert _has_content_token("vollkornbrot", ROLE_SIDE_TOKENS)
    assert _has_content_token("tomatensuppe", ROLE_SOUP_TOKENS)
    assert _has_content_token("kartoffeln", ROLE_SIDE_TOKENS)
    assert _has_marker_token("schnitzel mit pommes", ROLE_COMPOUND_TOKENS)


def test_static_role_false_positive_components():
    """The named substring false positives must not flip the static role."""
    frame = pd.DataFrame(
        [
            {  # a large portion is ``main`` unless "reis" wrongly matches
                "location": LOCATION, "date": WS, "component": "Preiselbeeren",
                "category": "lunch_component", "sold": 1.0, "veg": None,
                "portion_max": 2.0,
            },
            {  # plain and small -> side unless "mit" wrongly matches
                "location": LOCATION, "date": WS, "component": "Mittagessen",
                "category": "lunch_component", "sold": 1.0, "veg": None,
                "portion_max": 1.0,
            },
            {
                "location": LOCATION, "date": WS, "component": "Mittelmeer",
                "category": "lunch_component", "sold": 1.0, "veg": None,
                "portion_max": 1.0,
            },
        ]
    )
    roles = build_features(frame, role_feature="static").set_index(
        "component")[ROLE_FEATURE]
    assert roles["Preiselbeeren"] == "main"   # not side via "reis"
    assert roles["Mittagessen"] == "side"     # not main via "mit"
    assert roles["Mittelmeer"] == "side"      # not main via "mit"


def test_static_head_segment_decides_before_marker():
    """A content token in the accompaniment must not flip a head main to side.

    The head segment (before the first whole-word ``mit``/``dazu``) decides:
    menas main dishes with a side accompaniment (``Schnitzel mit Pommes``) are
    ``main``, while a side head with a meat accompaniment (``Salat mit
    Hähnchen``) stays ``side``. Names without a marker are unchanged.
    """
    # helper: the split is at the first marker and a marker-free name is kept
    assert _head_segment("schnitzel mit pommes").strip() == "schnitzel"
    assert _head_segment("hähnchen dazu reis").strip() == "hähnchen"
    # first marker wins; a later marker stays inside the tail segment
    assert _head_segment("hähnchen mit reis dazu salat").strip() == "hähnchen"
    # no marker (incl. words merely containing "mit") -> unchanged
    assert _head_segment("mittagessen") == "mittagessen"
    assert _head_segment("mittelmeer") == "mittelmeer"
    assert _head_segment("tomatensuppe") == "tomatensuppe"
    # a marker at index 0 has no head segment -> the full name is kept, so a
    # leading accompaniment (mit/dazu) is still classified by its content token
    assert _head_segment("mit gemüse") == "mit gemüse"
    assert _head_segment("dazu reis") == "dazu reis"

    rows = [
        ("Schnitzel mit Pommes", "lunch_component", 1.0, "main"),
        ("Hähnchen mit Reis", "lunch_component", 1.0, "main"),
        ("Currywurst mit Brötchen", "lunch_component", 1.0, "main"),
        ("Tomatensuppe mit Croutons", "lunch_component", 1.0, "soup"),
        ("Salat mit Hähnchen", "lunch_component", 1.0, "side"),
        ("Pommes mit Ketchup", "lunch_component", 1.0, "side"),
        ("Hähnchen mit Reis dazu Salat", "lunch_component", 1.0, "main"),
        # leading marker (no head): content token still decides -> side
        ("Mit Gemüse", "lunch_component", 1.0, "side"),
        ("Dazu Reis", "lunch_component", 1.0, "side"),
        # marker-free names keep the D1 behaviour exactly
        ("Vollkornbrot", "lunch_component", 1.0, "side"),
        ("Preiselbeeren", "lunch_component", 2.0, "main"),
        ("Mittagessen", "lunch_component", 1.0, "side"),
    ]
    frame = pd.DataFrame(
        [
            {
                "location": LOCATION, "date": WS, "component": comp,
                "category": cat, "sold": 1.0, "veg": None,
                "portion_max": pm,
            }
            for comp, cat, pm, _role in rows
        ]
    )
    roles = build_features(frame, role_feature="static").set_index(
        "component")[ROLE_FEATURE]
    for comp, _cat, _pm, expected in rows:
        assert roles[comp] == expected, comp


def test_static_side_fallback_is_pinned():
    """Pin the current fallback: a token-less small lunch row -> ``side``.

    D1 deliberately does not change the ``side`` fallback; this test makes the
    current behaviour explicit so a future change is a conscious one.
    """
    frame = pd.DataFrame(
        [
            {
                "location": LOCATION, "date": WS, "component": "Frikadelle",
                "category": "lunch_component", "sold": 1.0, "veg": None,
                "portion_max": 1.0,
            },
            {
                "location": LOCATION, "date": WS, "component": "Unbekanntes Gericht",
                "category": "other_food", "sold": 1.0, "veg": None,
                "portion_max": float("nan"),
            },
        ]
    )
    roles = build_features(frame, role_feature="static").set_index(
        "component")[ROLE_FEATURE]
    assert roles["Frikadelle"] == "side"
    assert roles["Unbekanntes Gericht"] == "side"


def test_static_category_uses_mode_and_ignores_catering_outlier():
    """One ``catering_event`` row must not flip a lunch component to ``other``."""
    # mode over the non-null values (old code picked the smallest lexically)
    assert _static_category(
        ["catering_event", "lunch_component", "lunch_component", "lunch_component"]
    ) == "lunch_component"
    # a genuine catering component still resolves when it is the only class
    assert _static_category(["catering_event", "catering_event"]) == "catering_event"
    # the mode beats a single minority class
    assert _static_category(
        ["lunch_component", "lunch_component", "condiment"]
    ) == "lunch_component"
    # deterministic tie-break: lexicographically smallest on equal counts
    assert _static_category(["fruit", "condiment"]) == "condiment"
    # no non-null value at all
    assert _static_category([None, float("nan")]) == "other_food"

    # end-to-end: the outlier no longer flips a large lunch component to other
    rows = []
    for offset, cat, portion in [(0, "lunch_component", 2.0),
                                 (1, "lunch_component", 2.0),
                                 (2, "lunch_component", 2.0),
                                 (3, "catering_event", 1.0)]:
        rows.append({
            "location": LOCATION, "date": WS + offset * D, "component": "Schnitzel",
            "category": cat, "sold": 1.0, "veg": None, "portion_max": portion,
        })
    built = build_features(pd.DataFrame(rows), role_feature="static")
    assert set(built[ROLE_FEATURE]) == {"main"}


def test_static_role_is_component_static():
    frame = pd.DataFrame(
        [
            {
                "location": LOCATION,
                "date": WS + offset * D,
                "component": "Schnitzel",
                "category": "lunch_component",
                "sold": 1.0,
                "veg": None,
                # the same component carries a small variant on one day and a
                # gross portion on the other; the component-static role must
                # be one value everywhere
                "portion_max": 1.0 if offset == 0 else 2.0,
            }
            for offset in (0, 1)
        ]
    )
    built = build_features(frame, role_feature="static")
    # one role per component: the frame-level max portion (2.0) wins everywhere
    assert built[ROLE_FEATURE].nunique() == 1
    assert built[ROLE_FEATURE].iloc[0] == "main"


# --------------------------------------------------------------------------- #
# day (category-scoped quartile, scheme 5c)
# --------------------------------------------------------------------------- #
def _role_frame(rows):
    """Direct ``derive_day_role`` input: ``(date, category, component, lag)``."""
    return pd.DataFrame(
        [
            {
                "location": LOCATION,
                "date": date,
                "category": category,
                "component": comp,
                "lag_mean4_sold": lag,
                "sold": 1.0,
            }
            for date, category, comp, lag in rows
        ]
    )


def test_day_role_quartile_rule_and_levels():
    """Pin the exact scheme-5c boundaries on a 9-wide category-day.

    ``ceil(9/4)=3`` -> q2 = dense ranks 2-3; ``ceil(9/2)=5`` -> q3 = ranks
    4-5; the rest is q4. Rank 1 is ``top``.
    """
    levels = [90, 80, 70, 60, 50, 40, 30, 20, 10]
    rows = [(WS, "lunch_component", "C%d" % i, lv)
            for i, lv in enumerate(levels, start=1)]
    role = derive_day_role(_role_frame(rows)).tolist()
    assert role == ["top", "q2", "q2", "q3", "q3", "q4", "q4", "q4", "q4"]
    assert set(role) == set(ROLE_DAY_LEVELS)


def test_day_role_dense_rank_shares_ties():
    """Equal expected volumes share a dense rank (ties stay in one level)."""
    rows = [
        (WS, "lunch_component", "A", 50),
        (WS, "lunch_component", "B", 50),  # tied max -> both ``top``
        (WS, "lunch_component", "C", 10),
        (WS, "lunch_component", "D", 10),  # tied rank 2 (n=4 -> q3)
    ]
    role = dict(zip("ABCD", derive_day_role(_role_frame(rows)).tolist()))
    assert role["A"] == role["B"] == "top"
    assert role["C"] == role["D"] == "q3"


def test_day_role_is_category_scoped():
    """The rank is per ``(location, date, category)``, not across the whole day."""
    rows = [
        (WS, "lunch_component", "M1", 100),
        (WS, "lunch_component", "M2", 90),
        (WS, "lunch_component", "M3", 80),
        (WS, "lunch_component", "M4", 70),
        (WS, "condiment", "K1", 5),  # globally lowest, but top of its line
        (WS, "condiment", "K2", 4),
        (WS, "condiment", "K3", 3),
        (WS, "condiment", "K4", 2),
    ]
    role = dict(zip(
        ["M1", "M2", "M3", "M4", "K1", "K2", "K3", "K4"],
        derive_day_role(_role_frame(rows)).tolist(),
    ))
    assert role["M1"] == "top"
    assert role["K1"] == "top"   # category-scoped: rank 1 of the condiments
    assert role["K2"] == "q3"    # n=4 -> ceil(4/4)=1, ceil(4/2)=2
    assert role["K4"] == "q4"


def test_day_role_is_invariant_to_row_order():
    # direct: the dense rank must not depend on row order within a group
    rows = [(WS, "lunch_component", "C%d" % i, lv)
            for i, lv in enumerate([90, 80, 70, 60, 50, 40, 30, 20, 10], 1)]
    frame = _role_frame(rows)
    shuffled_frame = frame.sample(frac=1, random_state=3).reset_index(drop=True)
    straight = dict(zip(frame["component"], derive_day_role(frame)))
    shuffled = dict(zip(
        shuffled_frame["component"], derive_day_role(shuffled_frame)))
    assert straight == shuffled
    # and the full builder stays order-invariant end-to-end
    roles = roles_by_key(build_features(day_frame(), role_feature="day"))
    reordered = roles_by_key(
        build_features(day_frame(shuffle=True), role_feature="day"))
    pd.testing.assert_series_equal(roles, reordered)


def test_day_role_is_deterministic():
    first = build_features(day_frame(), role_feature="day")
    second = build_features(day_frame(), role_feature="day")
    assert list(first.columns).count(ROLE_FEATURE) == 1
    pd.testing.assert_frame_equal(first, second)


def test_day_role_can_change_across_dates():
    """The property that makes the day-role arm meaningful: one component, two roles.

    ``C7`` has a fixed cutoff lag (30) but is ``q4`` on the 9-wide week-2
    Monday and ``top`` on the 3-wide Tuesday, i.e. the role is day-contextual.
    """
    roles = roles_by_key(build_features(day_frame(), role_feature="day"))
    w2 = WS + 7 * D
    assert roles[(w2, "C1")] == "top"
    assert roles[(w2, "C7")] == "q4"
    assert roles[(w2 + D, "C7")] == "top"


def test_day_role_all_zero_history_ties_are_top():
    """A category-day whose entire history is zero ties every row at rank 1."""
    rows = [
        (WS, "condiment", "A", float("nan")),
        (WS, "condiment", "B", 0.0),
        (WS, "condiment", "C", 0.0),
    ]
    role = derive_day_role(_role_frame(rows))
    assert set(role) == {"top"}
    assert role.notna().all()


def test_role_has_no_nan_or_empty_values():
    for mode in ("static", "day"):
        built = build_features(static_frame() if mode == "static" else day_frame(),
                               role_feature=mode)
        assert built[ROLE_FEATURE].notna().all()
        assert (built[ROLE_FEATURE].astype(str).str.len() > 0).all()
        assert set(built[ROLE_FEATURE].astype(str)) != {""}


# --------------------------------------------------------------------------- #
# dynamic column helpers
# --------------------------------------------------------------------------- #
def test_effective_column_helpers_track_role_presence():
    plain = build_features(static_frame())
    with_role = build_features(static_frame(), role_feature="static")
    assert effective_feature_columns(plain) == list(FEATURE_COLUMNS)
    assert effective_feature_columns(with_role) == list(FEATURE_COLUMNS) + [ROLE_FEATURE]
    assert effective_categorical_features(plain) == list(CATEGORICAL_FEATURES)
    assert effective_categorical_features(with_role) == (
        list(CATEGORICAL_FEATURES) + [ROLE_FEATURE]
    )
    # never mutates the module-level constants
    assert ROLE_FEATURE not in FEATURE_COLUMNS
    assert ROLE_FEATURE not in CATEGORICAL_FEATURES


def test_role_csv_resolves_same_columns_in_train_and_score():
    """A ``role``-bearing feature CSV resolves to the same feature list for the
    training and the serving consumer.

    Both ``train.py`` and ``score.py`` route column resolution through
    ``gbdata.resolve_role_columns``; this builds a role-bearing table,
    round-trips it through CSV, checks the resolver output, and asserts each
    consumer invokes that resolver (``score.py``/``train.py`` import CatBoost
    and are not importable in the fixture env, so the call is verified at the
    AST level).
    """
    table = build_features(static_frame(), role_feature="static")
    csv = Path(tempfile.mkdtemp(prefix="gbrole-resolve-")) / "iter2-role.csv"
    table.to_csv(csv, index=False)
    df = pd.read_csv(csv)

    feats, cats = resolve_role_columns(FEATURE_COLUMNS, CATEGORICAL_FEATURES, df)
    assert feats == list(FEATURE_COLUMNS) + [ROLE_FEATURE]
    assert cats == list(CATEGORICAL_FEATURES) + [ROLE_FEATURE]
    # normalized to CatBoost-safe strings; the frozen lists stay untouched
    assert df[ROLE_FEATURE].notna().all()
    assert (df[ROLE_FEATURE].astype(str).str.len() > 0).all()
    assert ROLE_FEATURE not in FEATURE_COLUMNS
    assert ROLE_FEATURE not in CATEGORICAL_FEATURES

    # a role-free frame resolves to the frozen lists, unchanged
    plain_feats, plain_cats = resolve_role_columns(
        FEATURE_COLUMNS, CATEGORICAL_FEATURES, build_features(static_frame())
    )
    assert plain_feats == list(FEATURE_COLUMNS)
    assert plain_cats == list(CATEGORICAL_FEATURES)

    # both consumers call the shared resolver (not a local copy of the rule)
    for name in ("train.py", "score.py"):
        tree = ast.parse((SCRIPT_DIR / name).read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (
                getattr(node.func, "id", None) == "resolve_role_columns"
                or getattr(node.func, "attr", None) == "resolve_role_columns"
            )
        ]
        assert calls, f"{name} does not call resolve_role_columns"


# --------------------------------------------------------------------------- #
# iter12 propagation
# --------------------------------------------------------------------------- #
def _synthetic_embeddings(components) -> Path:
    vec = [0.0] * 256
    vec[0] = 1.0
    payload = {
        "schema_version": "v1",
        "model": {
            "id": "synthetic-test-model",
            "truncate_dim": 256,
            "normalize": "l2",
            "dtype": "float32",
        },
        "components": {c: vec for c in components},
    }
    path = Path(tempfile.mkdtemp(prefix="gbrole-emb-")) / "emb.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_variant_columns_role_aware():
    plain = build_features(static_frame())
    with_role = build_features(static_frame(), role_feature="static")
    base = variant_columns("full")
    assert ROLE_FEATURE not in base
    aware = variant_columns("full", with_role)
    # inserted right after the frozen iter1 block, matching builder output
    assert aware[: len(FEATURE_COLUMNS)] == list(FEATURE_COLUMNS)
    assert aware[len(FEATURE_COLUMNS)] == ROLE_FEATURE
    assert aware == list(FEATURE_COLUMNS) + [ROLE_FEATURE] + base[len(FEATURE_COLUMNS):]
    # a frame without a role column keeps the frozen list
    assert variant_columns("full", plain) == base


def test_iter12_propagation_with_role():
    import gbembed

    components = sorted({comp for comp, _c, _p, _r in STATIC_ROWS} | {"C1", "C2"})
    emb_path = _synthetic_embeddings(components)
    mensa = static_frame()
    old = os.environ.get(gbembed.EMBEDDINGS_PATH_ENV)
    try:
        os.environ[gbembed.EMBEDDINGS_PATH_ENV] = str(emb_path)
        superset = gbweekpattern.build_iter12_superset(mensa, role_feature="static")
        built = gbweekpattern.build_iter12_features(mensa, role_feature="static")
        frozen = gbweekpattern.build_iter12_features(mensa)
    finally:
        if old is None:
            os.environ.pop(gbembed.EMBEDDINGS_PATH_ENV, None)
        else:
            os.environ[gbembed.EMBEDDINGS_PATH_ENV] = old

    assert ROLE_FEATURE in superset.columns
    assert built.columns.tolist().count(ROLE_FEATURE) == 1
    assert ROLE_FEATURE not in frozen.columns
    # every variant keeps the role column
    for tag in ("w", "hc", "hx", "whc", "full"):
        frame = gbweekpattern.variant_frame(superset, tag)
        assert ROLE_FEATURE in frame.columns, tag
    full = gbweekpattern.variant_frame(superset, "full")
    assert list(full.columns) == (
        ["location", "date", "cutoff", "component", "sold"]
        + [c for c in FEATURE_COLUMNS if c != "component"]
        + [ROLE_FEATURE]
        + embedding_columns()
        + gbweekpattern.ALL_FEATURES
    )


# --------------------------------------------------------------------------- #
# load_mensa portion signal
# --------------------------------------------------------------------------- #
def test_load_mensa_portion_max_and_static_consumes_it():
    payload = {
        "schema_version": "v3",
        "data": [
            {
                "location": LOCATION,
                "date": "2099-01-05",
                "component": "Schnitzel",
                "category": "lunch_component",
                "menu_context": None,
                "sold": 12.0,
                "provenance": {
                    "raw_names": ["+Schnitzel", "+Schnitzel gross"],
                    "variants": [
                        {"raw_name": "+Schnitzel", "multiplier": 1.0, "rows": 3},
                        {"raw_name": "+Schnitzel gross", "multiplier": 2.0, "rows": 1},
                    ],
                },
            },
            {
                "location": LOCATION,
                "date": "2099-01-05",
                "component": "Kartoffeln",
                "category": "lunch_component",
                "menu_context": "vegan",
                "sold": 5.0,
                "provenance": {
                    "raw_names": ["+Kartoffeln"],
                    "variants": [
                        {"raw_name": "+Kartoffeln", "multiplier": 1.5, "rows": 1}
                    ],
                },
            },
            {  # no provenance -> deterministic 1.0 fallback
                "location": LOCATION,
                "date": "2099-01-05",
                "component": "Frikadelle",
                "category": "lunch_component",
                "menu_context": None,
                "sold": 7.0,
            },
        ],
    }
    path = Path(tempfile.mkdtemp(prefix="gbrole-mensa-")) / "mensa.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    mensa = load_mensa(path)
    pmax = mensa.set_index("component")["portion_max"].to_dict()
    assert pmax == {"Schnitzel": 2.0, "Kartoffeln": 1.5, "Frikadelle": 1.0}

    built = build_features(mensa, role_feature="static").set_index("component")
    # large folded portion + no side token -> main
    assert built.loc["Schnitzel", ROLE_FEATURE] == "main"
    # side token wins over a (BIG) portion
    assert built.loc["Kartoffeln", ROLE_FEATURE] == "side"
    # missing portion signal -> plain component -> side
    assert built.loc["Frikadelle", ROLE_FEATURE] == "side"


def test_process_cli_role_feature_end_to_end():
    import subprocess

    import gbembed

    components = ["Schnitzel", "Kartoffeln", "Cola"]
    emb_path = _synthetic_embeddings(components)
    payload = {
        "schema_version": "v3",
        "data": [
            {
                "location": LOCATION,
                "date": "2099-01-05",
                "component": "Schnitzel",
                "category": "lunch_component",
                "menu_context": None,
                "sold": 5.0,
                "provenance": {
                    "raw_names": ["+Schnitzel gross"],
                    "variants": [
                        {"raw_name": "+Schnitzel gross", "multiplier": 2.0, "rows": 1}
                    ],
                },
            },
            {
                "location": LOCATION,
                "date": "2099-01-05",
                "component": "Kartoffeln",
                "category": "lunch_component",
                "menu_context": "vegan",
                "sold": 5.0,
            },
            {
                "location": LOCATION,
                "date": "2099-01-05",
                "component": "Cola",
                "category": "snack_beverage",
                "menu_context": None,
                "sold": 5.0,
            },
        ],
    }
    tmp = Path(tempfile.mkdtemp(prefix="gbrole-cli-"))
    mensa_path = tmp / "mensa.json"
    mensa_path.write_text(json.dumps(payload), encoding="utf-8")
    env = dict(os.environ, **{gbembed.EMBEDDINGS_PATH_ENV: str(emb_path)})

    def run(role: str, out: Path, iteration: str = "2", extra=()):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "process.py"),
                "--iteration", iteration,
                "--mensa", str(mensa_path),
                "--out", str(out),
                "--role-feature", role,
                *extra,
            ],
            env=env,
            capture_output=True,
            text=True,
        )

    role_out = tmp / "role.csv"
    result = run("static", role_out)
    assert result.returncode == 0, result.stderr
    frame = pd.read_csv(role_out)
    assert ROLE_FEATURE in frame.columns
    assert set(frame[ROLE_FEATURE]) == {"main", "side", "cafe"}

    none_out = tmp / "none.csv"
    assert run("none", none_out).returncode == 0
    assert ROLE_FEATURE not in pd.read_csv(none_out).columns

    # iteration-12 variant path: the superset + variant_frame derivation must
    # keep the role column too
    variant_out = tmp / "variant.csv"
    variant_result = run("static", variant_out, iteration="12", extra=("--variant", "full"))
    assert variant_result.returncode == 0, variant_result.stderr
    variant_frame = pd.read_csv(variant_out)
    assert variant_frame.columns.tolist().count(ROLE_FEATURE) == 1
    assert set(variant_frame[ROLE_FEATURE]) == {"main", "side", "cafe"}

    # registry gate: iteration 1 does not support the role feature
    blocked = run("static", tmp / "blocked.csv", iteration="1")
    assert blocked.returncode != 0
    assert "does not support" in blocked.stderr


def test_catboost_is_not_imported_by_this_layer():
    assert "catboost" not in sys.modules


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {test.__name__}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
