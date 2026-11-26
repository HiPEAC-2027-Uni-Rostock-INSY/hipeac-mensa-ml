#!/usr/bin/env python3
"""Fixture tests for the component-history feature study history/demand feature layer (gbhistory).

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    python3 src/gradient-boosting/test_gbhistory.py

All fixtures are **synthetic** (years 2099+, tiny hand-computable frames) —
no real mensa data, no embeddings artifact, no CatBoost. Covered:

- E1 occurrence statistics (hist_n / mean_all / median8 / std8 / ewm / trend)
  against hand-computed closed forms, incl. the <2-std and <5-trend NaN
  rules and the zero-baseline trend guard;
- the plan-mandated **3-week leak unit test**: week W's totals are huge and
  must not appear in any week-W row (E features of week-W rows are proven
  invariant to week-W sales, and equal to the values from a frame truncated
  at the cutoff);
- E2 offset joins: last-week totals, same-weekday totals, the W-52 / W-51
  year-over-year week totals, the W-4..W-1 / W-56..W-53 ratio, the week's
  component count, and hist_share;
- the observed-days denominator of hist_offer_rate8w (closed days do not
  dilute the rate);
- first-occurrence rows (hist_n == 0, NaN statistics, defined demand lookups);
- the block freeze (rows of one component-week share one history state);
- end-to-end build_iter_E_features with a synthetic embeddings artifact;
- registry invariants (entry 10; entries 1-5 untouched);
- that this layer imports no CatBoost + py_compile of the touched CLIs.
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

import gbhistory  # noqa: E402
from gbhistory import (  # noqa: E402
    E_FEATURES,
    E1_FEATURES,
    E2_FEATURES,
    compute_E_features,
)
from gbembed import embedding_columns  # noqa: E402
from gbdata import CATEGORICAL_FEATURES, FEATURE_COLUMNS  # noqa: E402

LOCATION = "synthetic-mensa"


def first_monday_on_or_after(year: int, month: int, day: int) -> pd.Timestamp:
    t = pd.Timestamp(year, month, day)
    return t + pd.to_timedelta((7 - t.dayofweek) % 7, unit="D")


# a Monday in 2099 (exact date irrelevant; all fixtures derive from it)
WS = first_monday_on_or_after(2099, 1, 1)
assert WS.dayofweek == 0


def weekdays(week_start: pd.Timestamp, offsets=(0, 1, 2, 3, 4)) -> list:
    """Weekday Timestamps of the ISO week starting at ``week_start``."""
    return [week_start + pd.Timedelta(days=d) for d in offsets]


def mensa_frame(rows) -> pd.DataFrame:
    """rows: (date, component, sold) -> canonical-like mensa frame."""
    return pd.DataFrame(
        [
            {"location": LOCATION, "date": date, "component": comp, "sold": float(sold)}
            for date, comp, sold in rows
        ]
    )


def e_of(rows) -> pd.DataFrame:
    return compute_E_features(mensa_frame(rows))


def row_value(frame: pd.DataFrame, date, component, column):
    sel = frame[(frame["date"] == pd.Timestamp(date)) & (frame["component"] == component)]
    assert len(sel) == 1, f"row {date}/{component} not unique in frame"
    return sel.iloc[0][column]


def ewm_closed_form(values, halflife=4) -> float:
    """adjust=True EWMA: sum(decay^(n-1-i) * x_i) / sum(weights)."""
    decay = 2.0 ** (-1.0 / halflife)
    x = np.asarray(values, dtype="float64")
    w = decay ** np.arange(len(x) - 1, -1, -1)
    return float((w * x).sum() / w.sum())


def expect_systemexit(fn, needle):
    try:
        fn()
    except SystemExit as exc:
        assert needle in str(exc), f"expected {needle!r} in {str(exc)!r}"
        return
    raise AssertionError(f"expected SystemExit containing {needle!r}")


# --------------------------------------------------------------------------- #
# E1: occurrence statistics on a 4-week single-component fixture
# --------------------------------------------------------------------------- #
def test_e1_occurrence_statistics():
    # component C sold 1..20 over four full ISO weeks (Mon-Fri x 4);
    # component W sold 1..6 on six Wednesdays (one occurrence per week, so
    # its per-week blocks expose the exact hist_n and the NaN rules)
    rows = []
    for week in range(4):
        for day in range(5):
            rows.append((WS + pd.Timedelta(days=7 * week + day), "C", week * 5 + day + 1))
    for week in range(6):
        rows.append((WS + pd.Timedelta(days=7 * week + 2), "W", week + 1))
    e = e_of(rows)

    # week 1 of C: the cutoff precedes all data -> hist_n == 0 for every
    # row of the block (block freeze), all statistics NaN, no observed days
    # in the 8-week window -> offer rate NaN
    assert row_value(e, WS, "C", "hist_n") == 0.0
    assert row_value(e, WS + pd.Timedelta(days=1), "C", "hist_n") == 0.0
    for col in ("hist_mean_all", "hist_median8", "hist_std8", "hist_ewm",
                "hist_trend", "hist_share", "hist_offer_rate8w"):
        assert pd.isna(row_value(e, WS, "C", col)), col

    # week-2 rows of C: 5 earlier occurrences (frozen for the whole block)
    v6 = WS + pd.Timedelta(days=7)
    assert row_value(e, v6, "C", "hist_n") == 5.0
    assert row_value(e, v6, "C", "hist_mean_all") == 3.0
    assert row_value(e, v6, "C", "hist_median8") == 3.0
    assert np.isclose(row_value(e, v6, "C", "hist_std8"), np.sqrt(2.5))  # std of 1..5
    # trend = mean(v2..v5) / mean(occ 5.. -> only v1) = 3.5 / 1.0
    assert np.isclose(row_value(e, v6, "C", "hist_trend"), 3.5)
    assert np.isclose(row_value(e, v6, "C", "hist_ewm"), ewm_closed_form(range(1, 6)))
    for day in range(5):
        assert row_value(e, WS + pd.Timedelta(days=7 + day), "C", "hist_n") == 5.0

    # week-4 rows of C: 15 earlier — full trend baseline (occ 5..12 exist)
    v16 = WS + pd.Timedelta(days=21)
    assert row_value(e, v16, "C", "hist_n") == 15.0
    assert row_value(e, v16, "C", "hist_mean_all") == 8.0
    assert row_value(e, v16, "C", "hist_median8") == 11.5  # median of v8..v15
    assert np.isclose(row_value(e, v16, "C", "hist_std8"), np.sqrt(6.0))  # std 8..15
    # trend = mean(v12..v15) / mean(v4..v11) = 13.5 / 7.5
    assert np.isclose(row_value(e, v16, "C", "hist_trend"), 13.5 / 7.5)
    assert np.isclose(row_value(e, v16, "C", "hist_ewm"), ewm_closed_form(range(1, 16)))
    # offer rate: window weeks W-8..W-1 = the fixture's weeks 1-3, all five
    # weekdays observed, C occurred on every one -> 15/15
    assert np.isclose(row_value(e, v16, "C", "hist_offer_rate8w"), 1.0)

    # W (one occurrence per week): exact partial-baseline behaviour
    w2 = WS + pd.Timedelta(days=9)   # 2nd occurrence: 1 earlier
    assert row_value(e, w2, "W", "hist_n") == 1.0
    assert row_value(e, w2, "W", "hist_mean_all") == 1.0
    assert row_value(e, w2, "W", "hist_median8") == 1.0
    assert pd.isna(row_value(e, w2, "W", "hist_std8"))     # < 2 earlier
    assert pd.isna(row_value(e, w2, "W", "hist_trend"))   # < 5 earlier
    w3 = WS + pd.Timedelta(days=16)  # 3rd occurrence: 2 earlier
    assert row_value(e, w3, "W", "hist_n") == 2.0
    assert np.isclose(row_value(e, w3, "W", "hist_std8"), np.std([1.0, 2.0], ddof=1))
    assert pd.isna(row_value(e, w3, "W", "hist_trend"))   # still < 5
    w6 = WS + pd.Timedelta(days=37)  # 6th occurrence: 5 earlier
    assert row_value(e, w6, "W", "hist_n") == 5.0
    # trend = mean(v2..v5) / mean(occ 5.. -> only v1) = 3.5 / 1.0
    assert np.isclose(row_value(e, w6, "W", "hist_trend"), 3.5)


def test_hist_trend_zero_baseline_is_nan():
    # component Z sold 0 five times, then a 6th occurrence: the occ-5..12
    # baseline mean is 0 -> trend NaN, not inf
    rows = [(d, "Z", 0.0) for d in weekdays(WS)]
    rows += [(d, "Z", 7.0) for d in weekdays(WS + pd.Timedelta(days=7))]
    e = e_of(rows)
    sixth = WS + pd.Timedelta(days=7)  # 6th occurrence (week-2 block start)
    assert row_value(e, sixth, "Z", "hist_n") == 5.0
    assert pd.isna(row_value(e, sixth, "Z", "hist_trend"))


# --------------------------------------------------------------------------- #
# the plan-mandated 3-week leak test
# --------------------------------------------------------------------------- #
def test_three_week_no_leakage():
    # weeks: A = WS-14d, B = WS-7d, W = WS. Week W's totals are HUGE
    # (sold = 1000 per row); they must not appear in any week-W row.
    staple_a = list(zip(weekdays(WS - pd.Timedelta(days=14)), ["Staple"] * 5, [10, 20, 30, 40, 50]))
    staple_b = list(zip(weekdays(WS - pd.Timedelta(days=7)), ["Staple"] * 5, [11, 21, 31, 41, 51]))
    rare_b = [(WS - pd.Timedelta(days=7) + pd.Timedelta(days=2), "Rare", 5)]
    week_w_huge = (
        list(zip(weekdays(WS), ["Staple"] * 5, [1000] * 5))
        + [(WS, "Rare", 1000)]
    )
    week_w_small = (
        list(zip(weekdays(WS), ["Staple"] * 5, [7] * 5))
        + [(WS, "Rare", 7)]
    )

    e_huge = e_of(staple_a + staple_b + rare_b + week_w_huge)
    e_small = e_of(staple_a + staple_b + rare_b + week_w_small)
    # the truncated frame: only data <= cutoff(W) (weeks A + B)
    e_truncated = e_of(staple_a + staple_b + rare_b)

    # 1) no week-W value enters any week-W row: the week-W rows' E features
    #    are identical under both week-W sales variants
    w_rows_huge = e_huge[e_huge["date"] >= WS].reset_index(drop=True)
    w_rows_small = e_small[e_small["date"] >= WS].reset_index(drop=True)
    pd.testing.assert_frame_equal(w_rows_huge, w_rows_small)

    # 2) (see 4) below: the truncated frame has no week-W rows, so the
    #    equality is asserted on the explicit hand-computed values)

    # 3) week-B rows: identical in the 3-week and truncated frames (no
    #    future leakage into earlier weeks either)
    b_huge = e_huge[e_huge["date"] < WS].reset_index(drop=True)
    b_trunc = e_truncated[e_truncated["date"] < WS].reset_index(drop=True)
    pd.testing.assert_frame_equal(b_huge, b_trunc)

    # 4) explicit hand-computed values for the week-W rows (week-B data only)
    staple_w = WS  # Monday of week W
    assert row_value(e_huge, staple_w, "Staple", "hist_n") == 10.0
    assert np.isclose(row_value(e_huge, staple_w, "Staple", "hist_mean_all"), 30.5)
    # last <= 8 of 10: v3..v10 = 30,40,50,11,21,31,41,51 -> median 35.5
    assert np.isclose(row_value(e_huge, staple_w, "Staple", "hist_median8"), 35.5)
    # EWMA over all 10 earlier occurrences (closed form)
    earlier = [10, 20, 30, 40, 50, 11, 21, 31, 41, 51]
    assert np.isclose(row_value(e_huge, staple_w, "Staple", "hist_ewm"),
                      ewm_closed_form(earlier))
    # week-B total = 155 (Staple) + 5 (Rare) = 160 — NOT week W's 5000+
    assert np.isclose(row_value(e_huge, staple_w, "Staple", "mensa_total_w1"), 160.0)
    # same-weekday lookup: week-B Monday total = 11
    assert np.isclose(row_value(e_huge, staple_w, "Staple", "mensa_total_sw1"), 11.0)
    assert row_value(e_huge, staple_w, "Staple", "mensa_n_components_w1") == 2.0
    # no year-ago weeks in the fixture -> all year-over-year features NaN
    for col in ("mensa_total_yoy_w", "mensa_total_yoy_next", "mensa_yoy_ratio4",
                "hist_yoy_sold"):
        assert pd.isna(row_value(e_huge, staple_w, "Staple", col)), col
    # offer rate: window weeks W-8..W-1 -> weeks A and B observed (5 + 5
    # days), Staple appeared on all 10 -> 1.0; Rare on 1 of 10 -> 0.1
    assert np.isclose(row_value(e_huge, staple_w, "Staple", "hist_offer_rate8w"), 1.0)
    assert np.isclose(row_value(e_huge, staple_w, "Rare", "hist_offer_rate8w"), 0.1)
    # hist_share over Staple's last 8 occurrences: day shares are 1.0 except
    # week-B Wednesday (31 of 36)
    expected_share = (7.0 + 31.0 / 36.0) / 8.0
    assert np.isclose(row_value(e_huge, staple_w, "Staple", "hist_share"), expected_share)
    # Rare's single earlier occurrence: share 5/36
    assert np.isclose(row_value(e_huge, staple_w, "Rare", "hist_share"), 5.0 / 36.0)
    assert row_value(e_huge, staple_w, "Rare", "hist_n") == 1.0
    assert pd.isna(row_value(e_huge, staple_w, "Rare", "hist_std8"))


# --------------------------------------------------------------------------- #
# E2: year-over-year offset joins on a sparse multi-week fixture
# --------------------------------------------------------------------------- #
def test_e2_yoy_offset_joins():
    d = pd.Timedelta(days=1)
    week = lambda back: WS - pd.Timedelta(days=7 * back)  # noqa: E731
    rows = [
        # week W: Cake + Soup on Monday (the scored rows)
        (WS, "Cake", 10.0), (WS, "Soup", 20.0),
        # week W-1: three components, three distinct days
        (week(1) + 0 * d, "Extra", 50.0),
        (week(1) + 3 * d, "Cake", 30.0),
        (week(1) + 4 * d, "Soup", 40.0),
        # weeks W-53 / W-52 / W-51 (hist_yoy_sold and yoy totals windows)
        (week(53) + 0 * d, "Cake", 100.0), (week(53) + 0 * d, "Soup", 50.0),
        (week(52) + 1 * d, "Cake", 200.0), (week(52) + 1 * d, "Soup", 60.0),
        (week(51) + 2 * d, "Cake", 300.0), (week(51) + 2 * d, "Soup", 70.0),
    ]
    e = e_of(rows)

    # week-W rows
    assert np.isclose(row_value(e, WS, "Cake", "mensa_total_w1"), 120.0)  # 50+30+40
    assert row_value(e, WS, "Cake", "mensa_n_components_w1") == 3.0
    # same-weekday (Monday) total of week W-1 = Extra's 50
    assert np.isclose(row_value(e, WS, "Cake", "mensa_total_sw1"), 50.0)
    # year-over-year week totals: W-52 = 260, W-51 = 370
    assert np.isclose(row_value(e, WS, "Cake", "mensa_total_yoy_w"), 260.0)
    assert np.isclose(row_value(e, WS, "Cake", "mensa_total_yoy_next"), 370.0)
    # ratio: (W-4..W-1) = 120 over (W-56..W-53) = 150 (only W-53 present)
    assert np.isclose(row_value(e, WS, "Cake", "mensa_yoy_ratio4"), 120.0 / 150.0)
    # hist_yoy_sold: mean over the component's occurrences in W-53..W-51
    assert np.isclose(row_value(e, WS, "Cake", "hist_yoy_sold"), 200.0)
    assert np.isclose(row_value(e, WS, "Soup", "hist_yoy_sold"), 60.0)
    # Extra lives only in week W-1; its own row's yoy window is empty -> NaN
    assert pd.isna(row_value(e, week(1), "Extra", "hist_yoy_sold"))
    # offer rate: only week W-1 observed in the 8-week window (3 days);
    # Cake and Soup each appeared once there
    for comp in ("Cake", "Soup"):
        v = row_value(e, WS, comp, "hist_offer_rate8w")
        assert np.isclose(v, 1.0 / 3.0), (comp, v)
    # hist_share (Cake): shares 100/150, 200/260, 300/370, 30/30 (Soup's 40
    # is on Friday — Cake is alone on W-1's Thursday)
    expected = np.mean([100.0 / 150.0, 200.0 / 260.0, 300.0 / 370.0, 1.0])
    assert np.isclose(row_value(e, WS, "Cake", "hist_share"), expected)
    assert row_value(e, WS, "Cake", "hist_n") == 4.0

    # week W-1 rows: cutoff-relative windows shift back one week too
    cake_b = week(1) + 3 * d  # Cake's Thursday row in week W-1
    assert row_value(e, cake_b, "Cake", "hist_n") == 3.0
    # its yoy window is (W-1)-53..(W-1)-51 -> weeks W-54..W-52; W-53 (100)
    # and W-52 (200) are present -> mean 150 (W-54 is absent)
    assert np.isclose(row_value(e, cake_b, "Cake", "hist_yoy_sold"), 150.0)
    # its yoy week total is (W-1)-52 = W-53's total (150)
    assert np.isclose(row_value(e, cake_b, "Cake", "mensa_total_yoy_w"), 150.0)
    # its "last week" is week W-2: absent -> NaN, never 0
    assert pd.isna(row_value(e, cake_b, "Cake", "mensa_total_w1"))
    assert pd.isna(row_value(e, cake_b, "Cake", "mensa_total_sw1"))
    assert pd.isna(row_value(e, cake_b, "Cake", "mensa_n_components_w1"))
    # ratio: numerator weeks absent entirely -> 0; denominator week W-54..W-57
    # absent -> NaN (den_present == 0)
    assert pd.isna(row_value(e, cake_b, "Cake", "mensa_yoy_ratio4"))


# --------------------------------------------------------------------------- #
# offer-rate denominator: observed days only
# --------------------------------------------------------------------------- #
def test_offer_rate_observed_days_denominator():
    # week B (W-1) has rows only on Mon/Wed (Tue/Thu/Fri = closed);
    # week A (W-2) is fully observed; component X appears on B-Mon and B-Wed
    b = WS - pd.Timedelta(days=7)
    a = WS - pd.Timedelta(days=14)
    rows = (
        list(zip(weekdays(a), ["Full"] * 5, [1.0] * 5))       # week A fully open
        + [(b, "X", 1.0), (b + pd.Timedelta(days=2), "X", 1.0)]  # X on 2 of B's 3 open days
        + [(b, "Other", 1.0), (b + pd.Timedelta(days=2), "Other", 1.0),
           (b + pd.Timedelta(days=4), "Other", 1.0)]         # Other keeps B open Mon/Wed/Fri
        + [(WS, "X", 1.0)]                                    # the scored row
    )
    e = e_of(rows)
    # window weeks W-8..W-1: A (5 observed days) + B (3 observed days) = 8
    # X occurred on 2 of them -> 0.25. ("Other" has no week-W row; its own
    # week-B row sees only week A in the window -> 0 of 5 -> 0.0.)
    assert np.isclose(row_value(e, WS, "X", "hist_offer_rate8w"), 2.0 / 8.0)
    assert np.isclose(row_value(e, b, "Other", "hist_offer_rate8w"), 0.0)


# --------------------------------------------------------------------------- #
# end-to-end builder with a synthetic embeddings artifact
# --------------------------------------------------------------------------- #
def test_build_iter_E_features_end_to_end_synthetic():
    import gbembed

    components = ["Staple", "Rare"]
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
    emb_path = Path(tempfile.mkdtemp(prefix="gbhistory-emb-")) / "emb.json"
    emb_path.write_text(json.dumps(emb_payload), encoding="utf-8")

    rows = []
    for week in range(3):
        for day in range(5):
            rows.append({
                "location": LOCATION,
                "date": WS + pd.Timedelta(days=7 * week + day),
                "component": "Staple",
                "category": "lunch_component",
                "sold": float(week * 5 + day + 1),
                "veg": None,
            })
    rows.append({
        "location": LOCATION,
        "date": WS + pd.Timedelta(days=9),
        "component": "Rare", "category": "lunch_component", "sold": 5.0,
        "veg": None,
    })
    # a weekend row: excluded from the whole table
    rows.append({
        "location": LOCATION,
        "date": WS + pd.Timedelta(days=5),
        "component": "Staple", "category": "lunch_component", "sold": 99.0,
        "veg": None,
    })
    mensa = pd.DataFrame(rows)

    old_emb = os.environ.get(gbembed.EMBEDDINGS_PATH_ENV)
    try:
        os.environ[gbembed.EMBEDDINGS_PATH_ENV] = str(emb_path)
        built = gbhistory.build_iter_E_features(mensa)
    finally:
        if old_emb is None:
            os.environ.pop(gbembed.EMBEDDINGS_PATH_ENV, None)
        else:
            os.environ[gbembed.EMBEDDINGS_PATH_ENV] = old_emb

    # column set: iter1 + embeddings + E, in registry order (component is
    # part of FEATURE_COLUMNS and deduped by gbdata's dict.fromkeys)
    assert list(built.columns) == (
        ["location", "date", "cutoff", "component", "sold"]
        + [c for c in FEATURE_COLUMNS if c != "component"]
        + embedding_columns() + E_FEATURES
    )
    # weekend row excluded (16 rows = 3*5 Staple + 1 Rare)
    assert len(built) == 16
    # the E block equals the pure recomputation on the same frame
    pure = compute_E_features(mensa)
    assert len(pure) == len(built)
    for col in E_FEATURES:
        pd.testing.assert_series_equal(
            built[col].reset_index(drop=True),
            pure[col].reset_index(drop=True),
            check_names=False,
        )
    # spotcheck-style truncation equivalence: week-3 rows' E values from the
    # full frame equal those from the frame cut at the week-3 cutoff
    cutoff = WS + pd.Timedelta(days=14) - pd.Timedelta(days=1)
    truncated = mensa[mensa["date"] <= cutoff]
    w3 = mensa[(mensa["date"] >= WS + pd.Timedelta(days=14))
               & (mensa["date"].dt.dayofweek < 5)]
    pure_trunc = compute_E_features(pd.concat([truncated, w3], ignore_index=True))
    full_w3 = built[built["date"].astype(str) >= str((WS + pd.Timedelta(days=14)).date())]
    trunc_w3 = pure_trunc[pure_trunc["date"] >= WS + pd.Timedelta(days=14)]
    assert len(full_w3) == len(trunc_w3) == 5
    for col in E_FEATURES:
        np.testing.assert_allclose(
            full_w3[col].to_numpy(dtype="float64"),
            trunc_w3[col].to_numpy(dtype="float64"),
        )


# --------------------------------------------------------------------------- #
# registry invariants
# --------------------------------------------------------------------------- #
def test_registry_entry_10_and_entries_1_to_5_untouched():
    import features
    from gbembed import build_iter2_features, build_iter3_features
    from gbdata import build_features

    sets = features.FEATURE_SETS
    assert set(sets) == {1, 2, 3, 4, "4-v2", 5, 10, 11, 12, "12-status"}

    # frozen entries unchanged (1-3 verified in detail by test_gbcalendar;
    # here: builders + column sets are exactly the frozen ones)
    assert sets[1]["build"] is build_features
    assert sets[2]["build"] is build_iter2_features
    assert sets[3]["build"] is build_iter3_features
    assert sets[5]["build"] is build_iter3_features
    assert sets[5]["columns"] == list(FEATURE_COLUMNS) + embedding_columns()
    assert sets[5]["categorical"] == list(CATEGORICAL_FEATURES)
    # Follow-up: the calibration layer declares iter3's embeddings artifact
    assert sets[5]["artifacts"] == {
        "component_embeddings": "data/canonical/mensa/component_embeddings.json"
    }
    assert sets[5]["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }

    # entry 10 (component-history feature study): iter3 columns + the E group, no new categoricals
    entry = sets[10]
    assert entry["columns"] == (
        list(FEATURE_COLUMNS) + embedding_columns() + list(E_FEATURES)
    )
    assert entry["categorical"] == list(CATEGORICAL_FEATURES)
    assert entry["build"] is gbhistory.build_iter_E_features
    # Follow-up: component-history feature study joins the iter3 embedding basis, so the
    # canonical embeddings artifact is declared as an input artifact
    assert entry["artifacts"] == {
        "component_embeddings": "data/canonical/mensa/component_embeddings.json"
    }
    assert entry["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }
    # the description states the open ladder-slot decision (TASK requirement)
    assert "open user decision" in entry["description"]
    assert "registry key 10" in entry["description"]
    # no overlap between the E groups; column lists unique
    assert not (set(E1_FEATURES) & set(E2_FEATURES))
    assert len(set(entry["columns"])) == len(entry["columns"])


def test_variant_tables_drop_exactly_one_group():
    # unified registry-driven variants (component-history and embedding-prior studies): entry 10's variants map
    # encodes the column sets; full keeps both groups and shares the
    # canonical table, e1 drops E2, e2 drops E1
    import features

    entry = features.FEATURE_SETS[10]
    variants = entry["variants"]
    assert sorted(variants) == ["e1", "e2", "full"]
    canonical = entry["columns"]
    assert variants["full"]["columns"] == canonical
    assert variants["full"].get("canonical_table") is True
    assert variants["e1"]["columns"] == [
        c for c in canonical if c not in E2_FEATURES
    ]
    assert variants["e2"]["columns"] == [
        c for c in canonical if c not in E1_FEATURES
    ]
    assert not (set(variants["e1"]["columns"]) & set(E2_FEATURES))
    assert not (set(variants["e2"]["columns"]) & set(E1_FEATURES))
    # every variant's columns are a subset of the canonical set, in order
    for spec in variants.values():
        assert set(spec["columns"]) <= set(canonical)
        assert spec["categorical"] == entry["categorical"]


# --------------------------------------------------------------------------- #
# import hygiene + compilation
# --------------------------------------------------------------------------- #
def test_catboost_is_not_imported_by_this_layer():
    assert "catboost" not in sys.modules, (
        "gbhistory/features must not import catboost at module import time"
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
