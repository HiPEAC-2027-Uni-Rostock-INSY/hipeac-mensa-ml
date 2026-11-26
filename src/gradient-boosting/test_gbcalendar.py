#!/usr/bin/env python3
"""Fixture tests for the iteration-4 calendar feature layer (gbcalendar).

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    .venv/bin/python src/gradient-boosting/test_gbcalendar.py

The fixture is a **synthetic** calendar (years 2099+) built only to exercise
the code paths — it is deliberately NOT an approximation of the real academic
calendar (official-date verification is a separate assignment). Covered:

- raw-code collapse incl. the no-interval default to ``break``;
- phase-run splitting by a special week inside a lecture block and merging of
  Lehramt exam intervals;
- phase-run start/end positions;
- holiday distances incl. the 14-day cap and ISO-week-boundary handling;
- ``holiday_in_week`` across an ISO-week boundary;
- coverage hard-error behaviour (out of range, unknown schema, missing raw
  code, malformed interval);
- env-var / argument path resolution;
- registry invariants (entries 1-3 structurally unchanged, entry 4 consistent,
  canonical iters 1–4 pinned to config ``v1``);
- that this layer imports no CatBoost + py_compile of train.py/spotcheck.py.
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

import gbcalendar  # noqa: E402
from gbcalendar import (  # noqa: E402
    CALENDAR_FEATURES,
    DEFAULT_SEMESTERSTATUS_REL,
    SEMESTERSTATUS_PATH_ENV,
    compute_calendar_features,
    load_semesterstatus,
    resolve_semesterstatus_path,
)

REPO_ROOT = SCRIPT_DIR.parents[1]

# --- synthetic fixture ------------------------------------------------------- #
# coverage: 2099-01-05 .. 2099-03-31 (max interval end; holiday max 03-20)
#   lecture 01-05..02-20, split by a special week 01-25..01-27
#   default break 02-21..02-28 (no interval -> break)
#   exam 03-01..03-15, with a Lehramt exam interval 03-08..03-12 merged in
#   break 03-16..03-31
FIXTURE = {
    "schema_version": "v1",
    "data": {
        "semesterstatus": [
            {"code": 0, "label": "vorlesungszeit",
             "intervals": [["2099-01-05", "2099-02-20"]]},
            {"code": 1, "label": "pruefungszeit",
             "intervals": [["2099-03-01", "2099-03-15"]]},
            {"code": 2, "label": "lehramtsfrei",
             "intervals": [["2099-03-08", "2099-03-12"]]},
            {"code": 3, "label": "ferien",
             "intervals": [["2099-03-16", "2099-03-31"]]},
            {"code": 4, "label": "projektwoche",
             "intervals": [["2099-01-25", "2099-01-27"]]},
            {"code": 5, "label": "vorlesungsfrei", "intervals": []},
            {"code": 6, "label": "einfuehrungswoche", "intervals": []},
        ],
        "feiertage": [
            {"date": "2099-01-10", "weekday": "Samstag", "occasion": "synthetic-a"},
            {"date": "2099-01-11", "weekday": "Sonntag", "occasion": "synthetic-b"},
            {"date": "2099-02-11", "weekday": "Mittwoch", "occasion": "synthetic-c"},
            {"date": "2099-03-20", "weekday": "Freitag", "occasion": "synthetic-d"},
        ],
    },
    "provenance": {"note": "synthetic test fixture — not a real calendar"},
}


def _write_fixture(payload=None) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="gbcalendar-test-"))
    path = tmp / "semesterstatus.json"
    path.write_text(json.dumps(payload if payload is not None else FIXTURE),
                    encoding="utf-8")
    return path


FIXTURE_PATH = _write_fixture()
CALENDAR = load_semesterstatus(FIXTURE_PATH)


def features(dates):
    return compute_calendar_features(dates, CALENDAR)


def expect_systemexit(fn, needle):
    try:
        fn()
    except SystemExit as exc:
        assert needle in str(exc), f"expected {needle!r} in {str(exc)!r}"
        return
    raise AssertionError(f"expected SystemExit containing {needle!r}")


# --------------------------------------------------------------------------- #
# collapse mapping + default-to-break
# --------------------------------------------------------------------------- #
def test_collapse_mapping_and_default_break():
    dates = [
        "2099-01-05",  # lecture start
        "2099-01-24",  # lecture, day before special
        "2099-01-25",  # special (projektwoche) inside lecture
        "2099-01-27",  # special end
        "2099-01-28",  # lecture resumes
        "2099-02-21",  # no interval -> break (default)
        "2099-03-01",  # exam (pruefungszeit)
        "2099-03-08",  # exam (lehramtsfrei, merged)
        "2099-03-12",  # exam (lehramtsfrei end)
        "2099-03-15",  # exam end
        "2099-03-16",  # break (ferien)
    ]
    got = features(dates)["semester_phase"].tolist()
    expected = [
        "lecture", "lecture", "special", "special", "lecture", "break",
        "exam", "exam", "exam", "exam", "break",
    ]
    assert got == expected, got


# --------------------------------------------------------------------------- #
# phase runs
# --------------------------------------------------------------------------- #
def test_phase_run_splitting_and_positions():
    dates = [
        "2099-01-05", "2099-01-24", "2099-01-25", "2099-01-27", "2099-01-28",
        "2099-02-20", "2099-02-21", "2099-02-28", "2099-03-01", "2099-03-15",
        "2099-03-16",
    ]
    f = features(dates)
    since = f["phase_days_since_start"].tolist()
    to_end = f["phase_days_to_end"].tolist()
    # lecture run 01-05..01-24 (20 days)
    # special run 01-25..01-27 (3 days)
    # lecture run 01-28..02-20 (24 days)
    # break run 02-21..02-28 (8 days, default)
    # exam run 03-01..03-15 (15 days, merged)
    # break run 03-16..03-31 (16 days)
    assert since == [0, 19, 0, 2, 0, 23, 0, 7, 0, 14, 0], since
    assert to_end == [19, 0, 2, 0, 23, 0, 7, 0, 14, 0, 15], to_end


# --------------------------------------------------------------------------- #
# holiday distances
# --------------------------------------------------------------------------- #
def test_holiday_distances_cap_and_direction():
    dates = [
        "2099-01-05",  # before first holiday
        "2099-01-10",  # holiday itself
        "2099-01-11",  # holiday itself
        "2099-01-12",  # just after a holiday
        "2099-02-01",  # gaps > 14 on both sides -> cap
        "2099-02-11",  # holiday itself
        "2099-03-19",  # day before 03-20
        "2099-03-20",  # last holiday
        "2099-03-31",  # after last holiday
    ]
    f = features(dates)
    since = f["days_since_prev_holiday"].tolist()
    to_next = f["days_to_next_holiday"].tolist()
    # 03-19/03-20 sit >14 days after the 02-11 holiday, so both sides cap
    assert since == [14, 14, 1, 1, 14, 14, 14, 14, 11], since
    assert to_next == [5, 1, 14, 14, 10, 14, 1, 14, 14], to_next
    # every value is within [0, cap]
    assert f["days_since_prev_holiday"].between(0, 14).all()
    assert f["days_to_next_holiday"].between(0, 14).all()


def test_holiday_in_week_across_iso_boundary():
    dates = [
        "2099-01-10",  # Saturday, ISO week 2 -> 1 holiday
        "2099-01-11",  # Sunday, ISO week 2 -> 1 holiday
        "2099-01-12",  # Monday, ISO week 3 -> 0 holidays
        "2099-02-11",  # ISO week 7 -> 1 holiday
        "2099-03-15",  # ISO week 11 -> 0 holidays
        "2099-03-19",  # ISO week 12 -> 1 holiday (03-20)
    ]
    # 2099-01-10 and 2099-01-11 are both in ISO week 2 -> count 2
    got = features(dates)["holiday_in_week"].tolist()
    assert got == [2, 2, 0, 1, 0, 1], got


def test_calendar_features_no_missing_values_and_index_preserved():
    dates = pd.Series(pd.to_datetime(["2099-01-05", "2099-02-11", "2099-03-31"]),
                      index=[10, 20, 30])
    f = compute_calendar_features(dates, CALENDAR)
    assert list(f.columns) == CALENDAR_FEATURES
    assert list(f.index) == [10, 20, 30]
    assert not f.isna().any().any()
    # pandas 3 may infer a ``str`` dtype; the contract is just string values
    assert f["semester_phase"].map(type).eq(str).all()
    assert f.dtypes["phase_days_since_start"] == np.int64


# --------------------------------------------------------------------------- #
# coverage + validation hard errors
# --------------------------------------------------------------------------- #
def test_out_of_coverage_dates_hard_error():
    expect_systemexit(
        lambda: compute_calendar_features(["2099-01-04"], CALENDAR), "outside"
    )
    expect_systemexit(
        lambda: compute_calendar_features(["2099-04-01"], CALENDAR), "outside"
    )


def test_unparseable_date_hard_error():
    expect_systemexit(
        lambda: compute_calendar_features(["not-a-date"], CALENDAR),
        "unparseable",
    )


def test_unknown_schema_version_hard_error():
    payload = json.loads(json.dumps(FIXTURE))
    payload["schema_version"] = "v0"
    expect_systemexit(
        lambda: load_semesterstatus(_write_fixture(payload)), "schema_version"
    )


def test_missing_raw_code_hard_error():
    payload = json.loads(json.dumps(FIXTURE))
    payload["data"]["semesterstatus"] = [
        e for e in payload["data"]["semesterstatus"] if e["code"] != 5
    ]
    expect_systemexit(
        lambda: load_semesterstatus(_write_fixture(payload)), "missing raw code"
    )


def test_malformed_interval_hard_error():
    payload = json.loads(json.dumps(FIXTURE))
    payload["data"]["semesterstatus"][0]["intervals"] = [["2099-02-01", "2099-01-01"]]
    expect_systemexit(
        lambda: load_semesterstatus(_write_fixture(payload)), "after end"
    )
    payload2 = json.loads(json.dumps(FIXTURE))
    payload2["data"]["semesterstatus"][0]["intervals"] = [["2099-01-01"]]
    expect_systemexit(
        lambda: load_semesterstatus(_write_fixture(payload2)), "start, end"
    )


def test_missing_artifact_hard_error():
    expect_systemexit(
        lambda: load_semesterstatus(Path(tempfile.mkdtemp()) / "nope.json"),
        "not found",
    )


# --------------------------------------------------------------------------- #
# path resolution
# --------------------------------------------------------------------------- #
def test_path_resolution_argument_env_default():
    assert resolve_semesterstatus_path(FIXTURE_PATH) == FIXTURE_PATH
    old = os.environ.get(SEMESTERSTATUS_PATH_ENV)
    try:
        os.environ[SEMESTERSTATUS_PATH_ENV] = str(FIXTURE_PATH)
        assert resolve_semesterstatus_path() == FIXTURE_PATH
        assert load_semesterstatus().coverage_start == CALENDAR.coverage_start
        # explicit argument beats the env override
        assert resolve_semesterstatus_path("/explicit.json") == Path("/explicit.json")
    finally:
        if old is None:
            os.environ.pop(SEMESTERSTATUS_PATH_ENV, None)
        else:
            os.environ[SEMESTERSTATUS_PATH_ENV] = old
    assert resolve_semesterstatus_path() == gbcalendar.DEFAULT_SEMESTERSTATUS_PATH


def test_default_rel_path():
    assert gbcalendar.DEFAULT_SEMESTERSTATUS_PATH == REPO_ROOT / DEFAULT_SEMESTERSTATUS_REL
    assert DEFAULT_SEMESTERSTATUS_REL == "data/canonical/semesterstatus.json"


# --------------------------------------------------------------------------- #
# registry invariants
# --------------------------------------------------------------------------- #
def test_registry_entries_1_to_3_feature_semantics_and_entry_4_consistent():
    import features
    from gbdata import CATEGORICAL_FEATURES, FEATURE_COLUMNS, build_features
    from gbembed import (
        DEFAULT_EMBEDDINGS_REL,
        build_iter2_features,
        build_iter3_features,
        embedding_columns,
    )

    sets = features.FEATURE_SETS
    # append-only registry growth: 5 = scoring-layer calibration entry,
    # 10 = component-history feature study history/demand entry, 11 = embedding-prior study kNN/PCA entry,
    # "4-v2" = the v2-ladder semester-status re-attempt (string key: the
    # int key 4 is frozen for the v1 calendar group; its invariants live in
    # test_gbsemester.py)
    # (their invariants live in test_gbhistory.py / test_gbknn.py; this
    # test pins the frozen entries 1-4 only, not the roster)
    assert set(sets) >= {1, 2, 3, 4}
    # "12-status" = combination row (entry 12 + semester_status), invariant
    # pinned in test_gbweekpattern.py
    assert set(sets) == {1, 2, 3, 4, "4-v2", 5, 10, 11, 12, "12-status"}

    # canonical iters 1–4 pin the config their frozen artifacts were fit
    # under (the registry default became v2; an explicit --config
    # always wins)
    for key in (1, 2, 3, 4):
        assert sets[key]["config"] == "v1"

    # entries 1-3: frozen feature semantics (columns/categorical/builders/
    # descriptions) unchanged. Input-artifact provenance wiring is added to
    # entries 2-3 (the embeddings artifact), which never touches the feature
    # table — only run.json gains the artifact sha256 + provenance block.
    assert "artifacts" not in sets[1]
    assert sets[2]["artifacts"] == {
        "component_embeddings": DEFAULT_EMBEDDINGS_REL
    }
    assert sets[3]["artifacts"] == {
        "component_embeddings": DEFAULT_EMBEDDINGS_REL
    }
    assert sets[2]["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }
    assert sets[3]["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }
    assert sets[1]["build"] is build_features
    assert sets[2]["build"] is build_iter2_features
    assert sets[3]["build"] is build_iter3_features
    assert sets[1]["columns"] == list(FEATURE_COLUMNS)
    assert sets[2]["columns"] == list(FEATURE_COLUMNS) + embedding_columns()
    assert sets[3]["columns"] == list(FEATURE_COLUMNS) + embedding_columns()
    assert sets[1]["categorical"] == list(CATEGORICAL_FEATURES)
    assert sets[2]["categorical"] == list(CATEGORICAL_FEATURES)
    assert sets[3]["categorical"] == list(CATEGORICAL_FEATURES)
    assert sets[1]["description"] == (
        "naive foundation: calendar features, cutoff-relative occurrence "
        "lags, same-weekday statistics"
    )
    assert sets[3]["description"] == (
        "gated component embeddings: embeddings active only on first "
        "occurrences (emb x (1 - has_history))"
    )

    # entry 4: iter3 columns + the 6 calendar columns; phase categorical
    entry4 = sets[4]
    assert entry4["columns"] == (
        list(FEATURE_COLUMNS) + embedding_columns() + CALENDAR_FEATURES
    )
    assert entry4["categorical"] == list(CATEGORICAL_FEATURES) + ["semester_phase"]
    assert entry4["build"] is gbcalendar.build_iter4_features
    assert entry4["artifacts"] == {
        "semesterstatus": DEFAULT_SEMESTERSTATUS_REL,
        "component_embeddings": DEFAULT_EMBEDDINGS_REL,
    }
    assert entry4["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }
    assert entry4["description"] == (
        "semester phase + holiday distance: academic-calendar phase, "
        "phase-run position, holiday distances and in-week holiday "
        "count (pure calendar derivations)"
    )
    # every non-categorical column is a declared column; cats are a subset
    assert set(entry4["categorical"]).issubset(entry4["columns"])
    assert len(set(entry4["columns"])) == len(entry4["columns"])


# --------------------------------------------------------------------------- #
# import hygiene + compilation
# --------------------------------------------------------------------------- #
def test_build_iter4_features_end_to_end_synthetic():
    """Wires synthetic mensa + embeddings + calendar through the builder.

    Exercises the join path (embeddings via MENSA_COMPONENT_EMBEDDINGS,
    calendar via SEMESTERSTATUS_JSON) without any real artifact or CatBoost.
    """
    import gbembed

    # synthetic embeddings artifact (contract v1, 256-dim L2-normalized)
    components = ["Synthetic A", "Synthetic B"]
    vec = [0.0] * 256
    vec[0] = 1.0  # already L2-normalized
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
    emb_path = Path(tempfile.mkdtemp(prefix="gbcalendar-emb-")) / "emb.json"
    emb_path.write_text(json.dumps(emb_payload), encoding="utf-8")

    # synthetic mensa: two components over two ISO weeks (Mon-Fri)
    dates = pd.to_datetime([
        "2099-01-05", "2099-01-06", "2099-01-07", "2099-01-08", "2099-01-09",
        "2099-01-12", "2099-01-13", "2099-01-14", "2099-01-15", "2099-01-16",
    ])
    rows = []
    for date in dates:
        for component in components:
            rows.append({
                "location": "synthetic-mensa", "date": date,
                "component": component, "category": "lunch_component",
                "sold": 10.0, "veg": None,
            })
    mensa = pd.DataFrame(rows)

    old_emb = os.environ.get(gbembed.EMBEDDINGS_PATH_ENV)
    old_cal = os.environ.get(SEMESTERSTATUS_PATH_ENV)
    try:
        os.environ[gbembed.EMBEDDINGS_PATH_ENV] = str(emb_path)
        os.environ[SEMESTERSTATUS_PATH_ENV] = str(FIXTURE_PATH)
        built = gbcalendar.build_iter4_features(mensa)
    finally:
        for env, old in ((gbembed.EMBEDDINGS_PATH_ENV, old_emb),
                         (SEMESTERSTATUS_PATH_ENV, old_cal)):
            if old is None:
                os.environ.pop(env, None)
            else:
                os.environ[env] = old

    for col in CALENDAR_FEATURES:
        assert col in built.columns
        assert not built[col].isna().any()
    for col in gbembed.embedding_columns():
        assert col in built.columns
    # calendar values equal the pure recomputation on the same dates
    direct = compute_calendar_features(built["date"], CALENDAR)
    assert built["semester_phase"].tolist() == direct["semester_phase"].tolist()
    assert built["days_to_next_holiday"].tolist() == direct["days_to_next_holiday"].tolist()
    # day 2099-01-25..27 lies outside these rows; sanity on a known row
    jan05 = built[built["date"].astype(str) == "2099-01-05"]
    assert (jan05["semester_phase"] == "lecture").all()
    assert (jan05["days_to_next_holiday"] == 5).all()


def test_catboost_is_not_imported_by_this_layer():
    assert "catboost" not in sys.modules, (
        "gbcalendar/features must not import catboost at module import time"
    )


def test_train_and_spotcheck_compile():
    for name in ("train.py", "spotcheck.py"):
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
