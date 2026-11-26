#!/usr/bin/env python3
"""Fixture tests for the iteration-12 feature layer (gbweekpattern).

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    .venv/bin/python src/gradient-boosting/test_gbweekpattern.py

All fixtures are **synthetic** (years 2099+, single or two locations, tiny
hand-computable frames) — no real mensa data, no embeddings artifact, no
CatBoost. Covered:

- the week-pattern group against hand-computed values (days per week, day
  index, consecutive-run length/position, adjacent-day offering, previous
  week's day count), including the run rules (runs never span a week) and
  the Mon/Fri edge guards;
- the conditional-history group against hand-computed values (same
  days-per-week mean, same run-position mean, last offered week per-day
  mean), including the NaN rule when no past occurrence matches;
- the history extras against hand-computed values (last-8 max/min, last-2
  mean, age since first occurrence, same-weekday all-time mean/count),
  including the block freeze (rows of one week share one history state);
- the **week-W leak test**: week-W sold quantities never enter any feature
  (week-pattern is schedule-class; conditional history only uses occurrences
  ``<= cutoff``), a truncation-at-cutoff equivalence for week-W rows, and
  a future/schedule row leaving the history features unchanged;
- multi-location semantics: week-pattern is per ``(location, component)``,
  conditional history pools locations;
- end-to-end ``build_iter12_superset`` / ``build_iter12_features`` with a
  synthetic embeddings artifact, the variant derivation, and registry
  invariants for entry 12;
- import hygiene (no CatBoost) and py_compile of the touched CLIs.
"""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gbweekpattern  # noqa: E402
from gbweekpattern import (  # noqa: E402
    ALL_FEATURES,
    CONDITIONAL_HISTORY_FEATURES,
    HISTORY_EXTRAS_FEATURES,
    VARIANT_TRANSFORMS,
    WEEK_PATTERN_FEATURES,
    compute_weekpattern_features,
    variant_columns,
    variant_frame,
)
from gbembed import embedding_columns  # noqa: E402
from gbdata import CATEGORICAL_FEATURES, FEATURE_COLUMNS  # noqa: E402

LOCATION = "synthetic-mensa"
LOCATION_B = "synthetic-mensa-b"


def first_monday_on_or_after(year: int, month: int, day: int) -> pd.Timestamp:
    t = pd.Timestamp(year, month, day)
    return t + pd.to_timedelta((7 - t.dayofweek) % 7, unit="D")


# a Monday in 2099 (exact date irrelevant; all fixtures derive from it)
WS = first_monday_on_or_after(2099, 1, 1)
assert WS.dayofweek == 0

D = pd.Timedelta(days=1)


def mensa_frame(rows, location=LOCATION) -> pd.DataFrame:
    """rows: (date, component, sold) -> canonical-like mensa frame."""
    return pd.DataFrame(
        [
            {"location": location, "date": date, "component": comp, "sold": float(sold)}
            for date, comp, sold in rows
        ]
    )


def wf_of(rows, location=LOCATION) -> pd.DataFrame:
    return compute_weekpattern_features(mensa_frame(rows, location))


def row_value(frame: pd.DataFrame, date, component, column):
    sel = frame[(frame["date"] == pd.Timestamp(date)) & (frame["component"] == component)]
    assert len(sel) == 1, f"row {date}/{component} not unique in frame"
    return sel.iloc[0][column]


def alpha_rows():
    """Alpha: W1 Mon/Tue/Wed, W2 Mon/Wed/Fri, W3 Tue/Wed (sold 10..80)."""
    rows = []
    for offset, sold in ((0, 10), (1, 20), (2, 30)):          # week 1
        rows.append((WS + offset * D, "Alpha", sold))
    for offset, sold in ((7, 40), (9, 50), (11, 60)):          # week 2
        rows.append((WS + offset * D, "Alpha", sold))
    for offset, sold in ((15, 70), (16, 80)):                  # week 3
        rows.append((WS + offset * D, "Alpha", sold))
    return rows


# --------------------------------------------------------------------------- #
# week pattern: hand-computed values on the Alpha fixture
# --------------------------------------------------------------------------- #
def test_week_pattern_values():
    wf = wf_of(alpha_rows())

    # --- week 1: one consecutive run, no previous week -----------------------
    for offset, day_index, run_pos, prev, nxt in (
        (0, 1, 1, 0, 1),
        (1, 2, 2, 1, 1),
        (2, 3, 3, 1, 0),
    ):
        date = WS + offset * D
        assert row_value(wf, date, "Alpha", "wp_days_week") == 3
        assert row_value(wf, date, "Alpha", "wp_day_index") == day_index
        assert row_value(wf, date, "Alpha", "wp_run_len") == 3
        assert row_value(wf, date, "Alpha", "wp_run_pos") == run_pos
        assert row_value(wf, date, "Alpha", "wp_prev_day") == prev
        assert row_value(wf, date, "Alpha", "wp_next_day") == nxt
        assert pd.isna(row_value(wf, date, "Alpha", "wp_last_days_week"))

    # --- week 2: three isolated one-day runs, previous week had 3 days -------
    for offset, day_index in ((7, 1), (9, 2), (11, 3)):
        date = WS + offset * D
        assert row_value(wf, date, "Alpha", "wp_days_week") == 3
        assert row_value(wf, date, "Alpha", "wp_day_index") == day_index
        assert row_value(wf, date, "Alpha", "wp_run_len") == 1
        assert row_value(wf, date, "Alpha", "wp_run_pos") == 1
        assert row_value(wf, date, "Alpha", "wp_prev_day") == 0
        assert row_value(wf, date, "Alpha", "wp_next_day") == 0
        assert row_value(wf, date, "Alpha", "wp_last_days_week") == 3

    # --- week 3: a two-day run, previous week had 3 days ---------------------
    assert row_value(wf, WS + 15 * D, "Alpha", "wp_days_week") == 2
    assert row_value(wf, WS + 15 * D, "Alpha", "wp_day_index") == 1
    assert row_value(wf, WS + 15 * D, "Alpha", "wp_run_len") == 2
    assert row_value(wf, WS + 15 * D, "Alpha", "wp_run_pos") == 1
    assert row_value(wf, WS + 15 * D, "Alpha", "wp_prev_day") == 0
    assert row_value(wf, WS + 15 * D, "Alpha", "wp_next_day") == 1
    assert row_value(wf, WS + 15 * D, "Alpha", "wp_last_days_week") == 3

    assert row_value(wf, WS + 16 * D, "Alpha", "wp_days_week") == 2
    assert row_value(wf, WS + 16 * D, "Alpha", "wp_day_index") == 2
    assert row_value(wf, WS + 16 * D, "Alpha", "wp_run_len") == 2
    assert row_value(wf, WS + 16 * D, "Alpha", "wp_run_pos") == 2
    assert row_value(wf, WS + 16 * D, "Alpha", "wp_prev_day") == 1
    assert row_value(wf, WS + 16 * D, "Alpha", "wp_next_day") == 0
    assert row_value(wf, WS + 16 * D, "Alpha", "wp_last_days_week") == 3


def test_run_never_spans_a_week():
    # same weekdays in two consecutive weeks are separate runs (the Monday of
    # week 2 is not the continuation of the Friday of week 1)
    friday = WS + 4 * D
    monday = WS + 7 * D
    wf = wf_of([(friday, "Gamma", 1.0), (monday, "Gamma", 2.0)])
    assert row_value(wf, friday, "Gamma", "wp_run_len") == 1
    assert row_value(wf, friday, "Gamma", "wp_run_pos") == 1
    assert row_value(wf, monday, "Gamma", "wp_run_len") == 1
    assert row_value(wf, monday, "Gamma", "wp_run_pos") == 1
    # ... but two adjacent weekdays in the same week are one run
    wf2 = wf_of([(monday, "Gamma", 1.0), (monday + D, "Gamma", 2.0)])
    assert row_value(wf2, monday, "Gamma", "wp_run_len") == 2
    assert row_value(wf2, monday + D, "Gamma", "wp_run_pos") == 2


# --------------------------------------------------------------------------- #
# conditional history: hand-computed values
# --------------------------------------------------------------------------- #
def test_conditional_history_values():
    wf = wf_of(alpha_rows())

    # week 1 has no cutoff history at all
    for col in CONDITIONAL_HISTORY_FEATURES:
        assert pd.isna(row_value(wf, WS, "Alpha", col)), col

    # week 2 cutoff sees week 1 (10, 20, 30)
    for offset in (7, 9, 11):
        date = WS + offset * D
        assert np.isclose(row_value(wf, date, "Alpha", "hc_same_days_mean"), 20.0)
        assert np.isclose(row_value(wf, date, "Alpha", "hc_same_runpos_mean"), 10.0)
        assert np.isclose(row_value(wf, date, "Alpha", "hc_lastweek_perday"), 20.0)

    # week 3 Tue: no past occurrence with days_week == 2 -> NaN;
    # run position 1 appeared four times before (10, 40, 50, 60)
    tue = WS + 15 * D
    assert pd.isna(row_value(wf, tue, "Alpha", "hc_same_days_mean"))
    assert np.isclose(row_value(wf, tue, "Alpha", "hc_same_runpos_mean"), 40.0)
    assert np.isclose(row_value(wf, tue, "Alpha", "hc_lastweek_perday"), 50.0)

    # week 3 Wed: run position 2 appeared once (20); last week mean is 50
    wed = WS + 16 * D
    assert pd.isna(row_value(wf, wed, "Alpha", "hc_same_days_mean"))
    assert np.isclose(row_value(wf, wed, "Alpha", "hc_same_runpos_mean"), 20.0)
    assert np.isclose(row_value(wf, wed, "Alpha", "hc_lastweek_perday"), 50.0)


def test_conditional_history_matches_its_own_condition():
    # a component offered five days in week 1 and again five days in week 2:
    # the target's days_week == 5 matches the five past occurrences
    rows = []
    for day in range(5):
        rows.append((WS + day * D, "Long", float(day + 1)))       # 1..5
    for day in range(5):
        rows.append((WS + (7 + day) * D, "Long", float(day + 11)))  # 11..15
    wf = wf_of(rows)
    target = WS + 9 * D
    assert row_value(wf, target, "Long", "wp_days_week") == 5
    # hc_same_days_mean = mean(1..5) = 3; hc_lastweek_perday = 3
    assert np.isclose(row_value(wf, target, "Long", "hc_same_days_mean"), 3.0)
    assert np.isclose(row_value(wf, target, "Long", "hc_lastweek_perday"), 3.0)
    # run positions: week 1 is one run of 5, so run_pos 1..5 each once
    assert np.isclose(row_value(wf, target, "Long", "hc_same_runpos_mean"),
                      float(9 - 7 + 1))  # target run_pos = 3 -> past occurrence 3.0


# --------------------------------------------------------------------------- #
# history extras: hand-computed values + block freeze
# --------------------------------------------------------------------------- #
def test_history_extras_values():
    wf = wf_of(alpha_rows())

    # week 1: no cutoff history -> NaN stats, h_sw_n == 0
    for col in ("h_max8", "h_min8", "h_last2_mean", "h_age_days", "h_sw_mean_all"):
        assert pd.isna(row_value(wf, WS, "Alpha", col)), col
    assert row_value(wf, WS, "Alpha", "h_sw_n") == 0.0

    # week 2: history = week 1 (10, 20, 30), frozen for the whole week block
    for offset in (7, 9, 11):
        date = WS + offset * D
        assert row_value(wf, date, "Alpha", "h_max8") == 30.0
        assert row_value(wf, date, "Alpha", "h_min8") == 10.0
        assert np.isclose(row_value(wf, date, "Alpha", "h_last2_mean"), 25.0)
    # h_age_days is not frozen: it is date(X) - first occurrence
    assert row_value(wf, WS + 7 * D, "Alpha", "h_age_days") == 7.0
    assert row_value(wf, WS + 9 * D, "Alpha", "h_age_days") == 9.0
    assert row_value(wf, WS + 11 * D, "Alpha", "h_age_days") == 11.0
    # same-weekday history: Mon sees W1 Mon (10), Wed sees W1 Wed (30), Fri none
    assert np.isclose(row_value(wf, WS + 7 * D, "Alpha", "h_sw_mean_all"), 10.0)
    assert row_value(wf, WS + 7 * D, "Alpha", "h_sw_n") == 1.0
    assert np.isclose(row_value(wf, WS + 9 * D, "Alpha", "h_sw_mean_all"), 30.0)
    assert pd.isna(row_value(wf, WS + 11 * D, "Alpha", "h_sw_mean_all"))
    assert row_value(wf, WS + 11 * D, "Alpha", "h_sw_n") == 0.0

    # week 3: history = 10, 20, 30, 40, 50, 60
    assert row_value(wf, WS + 15 * D, "Alpha", "h_max8") == 60.0
    assert row_value(wf, WS + 15 * D, "Alpha", "h_min8") == 10.0
    assert np.isclose(row_value(wf, WS + 15 * D, "Alpha", "h_last2_mean"), 55.0)
    assert row_value(wf, WS + 15 * D, "Alpha", "h_age_days") == 15.0
    assert row_value(wf, WS + 16 * D, "Alpha", "h_age_days") == 16.0
    # Tue: only W1 Tue (20); Wed: W1 Wed (30) and W2 Wed (50) -> 40
    assert np.isclose(row_value(wf, WS + 15 * D, "Alpha", "h_sw_mean_all"), 20.0)
    assert row_value(wf, WS + 15 * D, "Alpha", "h_sw_n") == 1.0
    assert np.isclose(row_value(wf, WS + 16 * D, "Alpha", "h_sw_mean_all"), 40.0)
    assert row_value(wf, WS + 16 * D, "Alpha", "h_sw_n") == 2.0


# --------------------------------------------------------------------------- #
# the week-W leak test
# --------------------------------------------------------------------------- #
def test_week_w_sold_never_enters_any_feature():
    base = alpha_rows()
    huge = [
        (d, c, s * 1000.0) if d >= WS + 14 * D else (d, c, s)
        for (d, c, s) in base
    ]
    wf_base = wf_of(base)
    wf_huge = wf_of(huge)
    # week-pattern is schedule-class and conditional history only uses
    # occurrences <= cutoff: NO feature changes when week-3 sold explodes
    pd.testing.assert_frame_equal(
        wf_base[ALL_FEATURES].reset_index(drop=True),
        wf_huge[ALL_FEATURES].reset_index(drop=True),
    )


def test_truncation_at_cutoff_equivalence():
    # week-3 rows' features are a pure function of rows dated <= cutoff(W3)
    # plus the week-3 schedule: rebuilding from the truncated frame (week-3
    # schedule kept with dummy sold) reproduces them exactly
    base = alpha_rows()
    cutoff_w3 = WS + 13 * D
    truncated = [
        (d, c, s) if d <= cutoff_w3 else (d, c, 0.0) for (d, c, s) in base
    ]
    wf_full = wf_of(base)
    wf_trunc = wf_of(truncated)
    full_w3 = wf_full[wf_full["date"] >= WS + 14 * D].reset_index(drop=True)
    trunc_w3 = wf_trunc[wf_trunc["date"] >= WS + 14 * D].reset_index(drop=True)
    pd.testing.assert_frame_equal(full_w3[ALL_FEATURES], trunc_w3[ALL_FEATURES])


def test_future_and_schedule_rows_do_not_leak_into_history():
    base = alpha_rows()
    wf_base = wf_of(base)
    w3 = wf_base[
        (wf_base["date"] >= WS + 14 * D) & (wf_base["date"] < WS + 21 * D)
    ].reset_index(drop=True)

    # (a) a future-week occurrence (week 4) changes nothing for week 3
    wf_future = wf_of(base + [(WS + 21 * D, "Alpha", 9_999.0)])
    w3_future = wf_future[
        (wf_future["date"] >= WS + 14 * D) & (wf_future["date"] < WS + 21 * D)
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        w3[ALL_FEATURES], w3_future[ALL_FEATURES]
    )

    # (b) extending the week-3 SCHEDULE changes the schedule-class
    # week-pattern (correct) and therefore the schedule *condition* the
    # conditional means match on — but the quantities a past occurrence
    # contributes never change, and hc_lastweek_perday / h_* (which do not
    # depend on the target's own condition) stay identical
    wf_sched = wf_of(base + [(WS + 17 * D, "Alpha", 9_999.0)])
    w3_sched = wf_sched[
        (wf_sched["date"] >= WS + 14 * D) & (wf_sched["date"] < WS + 21 * D)
    ].reset_index(drop=True)
    # the two pre-existing week-3 rows keep their history-only values
    pre = w3_sched[w3_sched["date"] < WS + 17 * D].reset_index(drop=True)
    for col in ("hc_lastweek_perday",) + tuple(HISTORY_EXTRAS_FEATURES):
        np.testing.assert_allclose(
            pre[col].to_numpy(dtype="float64"),
            w3[col].to_numpy(dtype="float64"),
            equal_nan=True,
        )
    # hc_same_runpos_mean is unchanged (run positions of Tue/Wed stay 1/2)
    np.testing.assert_allclose(
        pre["hc_same_runpos_mean"].to_numpy(dtype="float64"),
        w3["hc_same_runpos_mean"].to_numpy(dtype="float64"),
        equal_nan=True,
    )
    # ... while the schedule-class days-per-week grows from 2 to 3, so the
    # same-days condition now matches all six past occurrences (mean 35)
    assert (pre["wp_days_week"] == 3).all()
    assert (w3["wp_days_week"] == 2).all()
    assert np.isclose(pre["hc_same_days_mean"].iloc[0], 35.0)


# --------------------------------------------------------------------------- #
# multi-location semantics
# --------------------------------------------------------------------------- #
def test_week_pattern_per_location_history_pooled():
    # week 1: Alpha offered Monday at location A (10) and Monday at B (20);
    # week 2: Alpha offered Monday at A
    rows = [
        (WS + 0 * D, "Alpha", 10.0),
        (WS + 7 * D, "Alpha", 99.0),
    ]
    rows_b = [(WS + 0 * D, "Alpha", 20.0)]
    frame = pd.concat(
        [mensa_frame(rows, LOCATION), mensa_frame(rows_b, LOCATION_B)],
        ignore_index=True,
    )
    wf = compute_weekpattern_features(frame)

    # per (location, component): each location offered Alpha on one day
    for loc in (LOCATION, LOCATION_B):
        sel = wf[(wf["location"] == loc) & (wf["date"] == WS)]
        assert (sel["wp_days_week"] == 1).all()
        assert (sel["wp_day_index"] == 1).all()
    # week 2 at A sees A's week-1 day count (1), not the pooled 2
    assert row_value(
        wf[wf["location"] == LOCATION].reset_index(drop=True),
        WS + 7 * D,
        "Alpha",
        "wp_last_days_week",
    ) == 1

    # conditional history pools locations: target A week 2 has
    # wp_days_week == 1, and the two past occurrences with days_week == 1
    # (A and B) both contribute -> mean(10, 20) = 15; last week per-day mean
    # is also the pooled mean over the component's week-1 rows (15)
    target = wf[(wf["location"] == LOCATION) & (wf["date"] == WS + 7 * D)].iloc[0]
    assert target["wp_days_week"] == 1
    assert np.isclose(target["hc_same_days_mean"], 15.0)
    assert np.isclose(target["hc_lastweek_perday"], 15.0)


# --------------------------------------------------------------------------- #
# end-to-end builder with a synthetic embeddings artifact
# --------------------------------------------------------------------------- #
def test_build_iter12_end_to_end_synthetic():
    import gbembed

    components = ["Alpha", "Beta"]
    vec = [0.0] * 256
    vec[0] = 1.0
    emb_payload = {
        "schema_version": "v1",
        "model": {
            "id": "synthetic-test-model",
            "truncate_dim": 256,
            "normalize": "l2",
            "dtype": "float32",
        },
        "components": {c: vec for c in components},
    }
    emb_path = Path(tempfile.mkdtemp(prefix="gbweekpattern-emb-")) / "emb.json"
    emb_path.write_text(json.dumps(emb_payload), encoding="utf-8")

    rows = []
    for week in range(3):
        for day in range(5):
            rows.append({
                "location": LOCATION,
                "date": WS + pd.Timedelta(days=7 * week + day),
                "component": "Alpha",
                "category": "lunch_component",
                "sold": float(week * 5 + day + 1),
                "veg": None,
            })
    rows.append({
        "location": LOCATION,
        "date": WS + pd.Timedelta(days=9),
        "component": "Beta", "category": "lunch_component", "sold": 5.0,
        "veg": None,
    })
    # a weekend row: excluded from the whole table
    rows.append({
        "location": LOCATION,
        "date": WS + pd.Timedelta(days=5),
        "component": "Alpha", "category": "lunch_component", "sold": 99.0,
        "veg": None,
    })
    mensa = pd.DataFrame(rows)

    old_emb = os.environ.get(gbembed.EMBEDDINGS_PATH_ENV)
    try:
        os.environ[gbembed.EMBEDDINGS_PATH_ENV] = str(emb_path)
        superset = gbweekpattern.build_iter12_superset(mensa)
        built = gbweekpattern.build_iter12_features(mensa)
    finally:
        if old_emb is None:
            os.environ.pop(gbembed.EMBEDDINGS_PATH_ENV, None)
        else:
            os.environ[gbembed.EMBEDDINGS_PATH_ENV] = old_emb

    # column set: iter1 + embeddings + all candidate columns
    assert list(built.columns) == (
        ["location", "date", "cutoff", "component", "sold"]
        + [c for c in FEATURE_COLUMNS if c != "component"]
        + embedding_columns() + ALL_FEATURES
    )
    # weekend row excluded (16 rows = 3*5 Alpha + 1 Beta)
    assert len(built) == 16
    # the candidate block equals the pure recomputation on the same frame
    pure = compute_weekpattern_features(mensa)
    assert len(pure) == len(built)
    for col in ALL_FEATURES:
        pd.testing.assert_series_equal(
            built[col].reset_index(drop=True),
            pure[col].reset_index(drop=True),
            check_names=False,
        )
    # superset carries every candidate and the variant derivation is exact
    assert set(ALL_FEATURES) <= set(superset.columns)
    full = variant_frame(superset, "full")
    assert set(full.columns) - {"location", "date", "cutoff", "sold"} == set(
        variant_columns("full")
    )


# --------------------------------------------------------------------------- #
# variant + registry invariants
# --------------------------------------------------------------------------- #
def test_build_iter12_status_end_to_end_synthetic():
    """Combination row: entry-12 `full` columns + one status categorical.

    The semester calendar does not cover the synthetic 2099 fixtures, so the
    status resolver is monkeypatched at the module boundary — this test is
    about the join/column contract, not the calendar (which has its own
    suite).
    """
    import gbembed
    from gbsemester import STATUS_FEATURE

    vec = [0.0] * 256
    vec[0] = 1.0
    emb_path = Path(tempfile.mkdtemp(prefix="gbweekpattern-emb-")) / "emb.json"
    emb_path.write_text(
        json.dumps(
            {
                "schema_version": "v1",
                "model": {
                    "id": "synthetic-test-model",
                    "truncate_dim": 256,
                    "normalize": "l2",
                    "dtype": "float32",
                },
                "components": {"Alpha": vec},
            }
        ),
        encoding="utf-8",
    )
    rows = [
        (WS + offset * D, "Alpha", 10.0 + offset)
        for offset in range(5)
    ]
    mensa = mensa_frame(rows)
    # the iter2 base reads these optional canonical columns
    mensa = mensa.assign(category="lunch_component", veg=None)

    old_resolver = gbweekpattern.unified_status
    old_emb = os.environ.get(gbembed.EMBEDDINGS_PATH_ENV)
    try:
        gbweekpattern.unified_status = lambda dates, calendar=None: pd.Series(
            "teaching", index=pd.Series(dates).index, dtype="object"
        )
        os.environ[gbembed.EMBEDDINGS_PATH_ENV] = str(emb_path)
        built = gbweekpattern.build_iter12_status_features(mensa)
        plain = gbweekpattern.build_iter12_features(mensa)
    finally:
        gbweekpattern.unified_status = old_resolver
        if old_emb is None:
            os.environ.pop(gbembed.EMBEDDINGS_PATH_ENV, None)
        else:
            os.environ[gbembed.EMBEDDINGS_PATH_ENV] = old_emb

    # exactly the iter12 table plus the appended status column
    assert list(built.columns) == list(plain.columns) + [STATUS_FEATURE]
    assert built[STATUS_FEATURE].tolist() == ["teaching"] * len(built)
    assert not built[STATUS_FEATURE].isna().any()
    # the iter12 values are untouched by the join
    for col in ALL_FEATURES:
        pd.testing.assert_series_equal(
            built[col].reset_index(drop=True),
            plain[col].reset_index(drop=True),
            check_names=False,
        )
    # registry column declaration matches the builder's output order
    declared = gbweekpattern.iter12_status_columns()
    assert [c for c in built.columns if c in declared] == declared
    assert declared == variant_columns("full") + [STATUS_FEATURE]


def test_variant_tables_keep_exactly_their_groups():
    assert set(VARIANT_TRANSFORMS) == {"w", "hc", "hx", "whc", "full"}
    groups = {
        "w": set(WEEK_PATTERN_FEATURES),
        "hc": set(CONDITIONAL_HISTORY_FEATURES),
        "hx": set(HISTORY_EXTRAS_FEATURES),
        "whc": set(WEEK_PATTERN_FEATURES) | set(CONDITIONAL_HISTORY_FEATURES),
        "full": set(ALL_FEATURES),
    }
    base = list(FEATURE_COLUMNS) + embedding_columns()
    for tag, expected in groups.items():
        assert variant_columns(tag) == base + [
            c for c in ALL_FEATURES if c in expected
        ], tag
        assert not (expected - set(ALL_FEATURES)), tag
    # 'whc' + 'hx' partition 'full'; the groups are disjoint
    assert set(WEEK_PATTERN_FEATURES) & set(CONDITIONAL_HISTORY_FEATURES) == set()
    assert (
        set(WEEK_PATTERN_FEATURES) | set(CONDITIONAL_HISTORY_FEATURES)
    ) & set(HISTORY_EXTRAS_FEATURES) == set()


def test_registry_entry_12_and_earlier_untouched():
    import features
    from gbdata import build_features
    from gbembed import build_iter2_features, build_iter3_features

    sets = features.FEATURE_SETS
    assert set(sets) == {1, 2, 3, 4, "4-v2", 5, 10, 11, 12, "12-status"}

    # frozen entries unchanged
    assert sets[1]["build"] is build_features
    assert sets[2]["build"] is build_iter2_features
    assert sets[3]["build"] is build_iter3_features
    assert sets[5]["build"] is build_iter3_features
    # Follow-up: the calibration layer declares iter3's embeddings artifact
    assert sets[5]["artifacts"] == {
        "component_embeddings": "data/canonical/mensa/component_embeddings.json"
    }
    assert sets[5]["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }

    # entry 12: iter2 columns + all candidate groups
    entry = sets[12]
    assert entry["columns"] == variant_columns("full")
    assert entry["categorical"] == list(CATEGORICAL_FEATURES)
    assert entry["build"] is gbweekpattern.build_iter12_features
    assert entry["superset_build"] is gbweekpattern.build_iter12_superset
    assert entry["variant_frame"] is gbweekpattern.variant_frame
    assert sorted(entry["variants"]) == ["full", "hc", "hx", "w", "whc"]
    canonical = entry["columns"]
    for tag, spec in entry["variants"].items():
        assert spec["columns"] == variant_columns(tag), tag
        assert spec["categorical"] == entry["categorical"], tag
        assert set(spec["columns"]) <= set(canonical), tag
    assert entry["variants"]["full"].get("canonical_table") is True
    assert all(
        spec.get("canonical_table") is not True
        for tag, spec in entry["variants"].items()
        if tag != "full"
    )
    # Follow-up: the iter2 base joins the embeddings artifact
    assert entry["artifacts"] == {
        "component_embeddings": "data/canonical/mensa/component_embeddings.json"
    }
    assert entry["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }
    assert len(set(canonical)) == len(canonical)

    # combination row: entry 12's canonical columns + semester_status only
    from gbsemester import STATUS_FEATURE

    combo = sets["12-status"]
    assert combo["columns"] == gbweekpattern.iter12_status_columns()
    assert combo["columns"] == canonical + [STATUS_FEATURE]
    assert combo["categorical"] == list(CATEGORICAL_FEATURES) + [STATUS_FEATURE]
    assert combo["build"] is gbweekpattern.build_iter12_status_features
    assert combo["config"] == "v2"
    assert combo["artifacts"] == {
        "semesterstatus": "data/canonical/semesterstatus.json",
        "component_embeddings": "data/canonical/mensa/component_embeddings.json",
    }
    assert combo["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }
    assert len(set(combo["columns"])) == len(combo["columns"])
    assert "variants" not in combo  # a combination row, not an ablation entry


# --------------------------------------------------------------------------- #
# import hygiene + compilation
# --------------------------------------------------------------------------- #
def test_catboost_is_not_imported_by_this_layer():
    assert "catboost" not in sys.modules, (
        "gbweekpattern/features must not import catboost at module import time"
    )


def test_touched_clis_compile():
    for name in ("process.py", "train.py", "spotcheck.py"):
        py_compile.compile(str(SCRIPT_DIR / name), doraise=True)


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
