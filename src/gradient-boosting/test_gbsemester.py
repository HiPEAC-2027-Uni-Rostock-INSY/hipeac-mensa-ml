#!/usr/bin/env python3
"""Fixture tests for the iter4-v2 semester-status feature layer (gbsemester).

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    .venv/bin/python src/gradient-boosting/test_gbsemester.py

The fixture is the **synthetic** calendar from ``test_gbcalendar.py`` (years
2099+, deliberately NOT the real academic calendar). Covered:

- raw-code resolution with the pinned priority (Ferien beats Projektwoche
  beats Vorlesungszeit; Lehramt beats Prüfungszeit) and the unmapped
  default (code 5);
- the unification map: all raw codes 0-6 present, levels ⊆ STATUS_LEVELS,
  the pinned teaching/break/special assignment;
- the builder: iter2 base + the single ``semester_status`` column, joined
  on the target day, no missing values, hard error outside coverage
  (the iter2 builder is patched — it is frozen and tested elsewhere; the
  test pins the *join*, not gbembed);
- registry invariants for the string-keyed entry ``"4-v2"`` (columns,
  categorical, artifacts, pinned config) and the CLI ``iteration_key``
  parsing;
- that this layer imports no CatBoost + py_compile of the touched modules.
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

import pandas as pd  # noqa: E402

import gbsemester  # noqa: E402
from gbsemester import (  # noqa: E402
    STATUS_FEATURE,
    STATUS_LEVELS,
    STATUS_UNIFY,
    RAW_STATUS_PRIORITY,
    UNMAPPED_CODE,
    build_iter4v2_features,
    resolve_status_codes,
    unified_status,
)

from test_gbcalendar import FIXTURE, _write_fixture  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parents[1]


def _fixture_calendar():
    import gbcalendar

    path = _write_fixture()
    return gbcalendar.load_semesterstatus(path)


# --- raw-code resolution ------------------------------------------------------ #

def test_resolve_priority_and_default():
    cal = _fixture_calendar()
    dates = pd.Series(pd.to_datetime([
        # lecture block
        "2099-01-05", "2099-02-20",
        # projektwoche inside the lecture block (4 beats 0)
        "2099-01-25", "2099-01-27",
        # unmapped gap between lecture end and exam start -> default 5
        "2099-02-21", "2099-02-28",
        # exam block, with the Lehramt interval winning (2 beats 1)
        "2099-03-01", "2099-03-08", "2099-03-12", "2099-03-15",
        # ferien (3 beats everything on overlap days — none here)
        "2099-03-16", "2099-03-31",
    ]))
    codes = resolve_status_codes(dates, cal)
    expected = [0, 0, 4, 4, 5, 5, 1, 2, 2, 1, 3, 3]
    assert codes.tolist() == expected, codes.tolist()
    # the priority tuple is the pinned one (mirrors gbcalendar/raw module)
    assert RAW_STATUS_PRIORITY == (3, 4, 0, 2, 1, 6)
    assert UNMAPPED_CODE == 5


def test_resolve_out_of_coverage_is_fatal():
    cal = _fixture_calendar()
    try:
        resolve_status_codes(pd.Series(pd.to_datetime(["2098-12-31"])), cal)
    except SystemExit as exc:
        assert "covered range" in str(exc)
    else:
        raise AssertionError("out-of-coverage date must be a hard error")
    try:
        resolve_status_codes(pd.Series(["not-a-date"]), cal)
    except SystemExit as exc:
        assert "unparseable" in str(exc)
    else:
        raise AssertionError("unparseable date must be a hard error")


# --- the unification map ------------------------------------------------------ #

def test_status_unify_map():
    # every raw code the resolver can emit has exactly one level
    assert set(STATUS_UNIFY) == set(range(7))
    assert set(STATUS_UNIFY.values()) <= set(STATUS_LEVELS)
    # the pinned assignment
    assert STATUS_UNIFY == {
        0: "teaching", 1: "teaching", 2: "teaching",
        3: "break", 5: "break",
        4: "special", 6: "special",
    }
    assert STATUS_LEVELS == ("teaching", "break", "special")


def test_unified_status():
    cal = _fixture_calendar()
    dates = pd.Series(pd.to_datetime([
        "2099-01-10",   # lecture -> teaching
        "2099-01-26",   # projektwoche -> special
        "2099-02-25",   # unmapped -> break
        "2099-03-05",   # exam -> teaching
        "2099-03-10",   # lehramt -> teaching
        "2099-03-20",   # ferien -> break
    ]))
    status = unified_status(dates, cal)
    assert status.tolist() == [
        "teaching", "special", "break", "teaching", "teaching", "break",
    ]
    assert not status.isna().any()


# --- the builder --------------------------------------------------------------- #

def _patched_base(dates):
    """A minimal stand-in for build_iter2_features' output (date + noise)."""
    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "component": ["synthetic"] * len(dates),
        "sold": [1.0] * len(dates),
    })


def test_builder_joins_status(monkeypatch=None):
    # patch the frozen iter2 builder out (it is tested by its own layer);
    # the test pins the join, not gbembed
    dates = ["2099-01-05", "2099-01-26", "2099-02-25", "2099-03-10",
             "2099-03-20"]
    original = gbsemester.build_iter2_features
    gbsemester.build_iter2_features = lambda mensa: _patched_base(dates)
    try:
        path = _write_fixture()
        os.environ["SEMESTERSTATUS_JSON"] = str(path)
        joined = build_iter4v2_features(pd.DataFrame())
    finally:
        gbsemester.build_iter2_features = original
        os.environ.pop("SEMESTERSTATUS_JSON", None)
    assert STATUS_FEATURE in joined.columns
    assert joined[STATUS_FEATURE].tolist() == [
        "teaching", "special", "break", "teaching", "break",
    ]
    assert not joined[STATUS_FEATURE].isna().any()
    # the base columns ride along untouched
    assert joined["component"].tolist() == ["synthetic"] * len(dates)


def test_builder_coverage_error():
    original = gbsemester.build_iter2_features
    gbsemester.build_iter2_features = lambda mensa: _patched_base(["2098-06-01"])
    try:
        path = _write_fixture()
        os.environ["SEMESTERSTATUS_JSON"] = str(path)
        try:
            build_iter4v2_features(pd.DataFrame())
        except SystemExit as exc:
            assert "covered range" in str(exc)
        else:
            raise AssertionError("out-of-coverage target day must abort")
    finally:
        gbsemester.build_iter2_features = original
        os.environ.pop("SEMESTERSTATUS_JSON", None)


# --- registry invariants ------------------------------------------------------- #

def test_registry_entry_4v2():
    import features
    from gbdata import CATEGORICAL_FEATURES, FEATURE_COLUMNS
    from gbembed import embedding_columns

    entry = features.FEATURE_SETS["4-v2"]
    assert entry["build"] is build_iter4v2_features
    assert entry["columns"] == (
        list(FEATURE_COLUMNS) + embedding_columns() + [STATUS_FEATURE]
    )
    assert entry["categorical"] == list(CATEGORICAL_FEATURES) + [STATUS_FEATURE]
    # provenance of the canonical calendar + embeddings artifacts
    assert entry["artifacts"] == {
        "semesterstatus": "data/canonical/semesterstatus.json",
        "component_embeddings": "data/canonical/mensa/component_embeddings.json",
    }
    assert entry["artifact_provenance"] == {
        "component_embeddings": ["model", "library_versions"]
    }
    # the entry pins its ladder config (ADR 0001: v2-ladder rows train v2)
    assert entry["config"] == "v2"
    # the frozen int entry 4 is untouched
    assert 4 in features.FEATURE_SETS
    assert "semester_phase" in features.FEATURE_SETS[4]["categorical"]


def test_iteration_key_and_lookup():
    import features

    assert features.iteration_key("4") == 4
    assert isinstance(features.iteration_key("4"), int)
    assert features.iteration_key("4-v2") == "4-v2"
    assert features.get_feature_set("4-v2") is features.FEATURE_SETS["4-v2"]
    try:
        features.get_feature_set("9-v9")
    except SystemExit as exc:
        assert "no feature set registered" in str(exc)
    else:
        raise AssertionError("unknown iteration key must abort")


# --- hygiene ------------------------------------------------------------------- #

def test_no_catboost_import_and_py_compile():
    import subprocess

    probe = (
        "import sys; sys.path.insert(0, '.'); import gbsemester; "
        "import importlib.util as u; "
        "assert u.find_spec('catboost') not in sys.modules.values() or "
        "'catboost' not in sys.modules"
    )
    # simpler direct check: the module source must not import catboost
    src = (SCRIPT_DIR / "gbsemester.py").read_text()
    assert "import catboost" not in src.lower()
    assert "from catboost" not in src.lower()
    # the touched pipeline modules must still compile
    for name in ("train.py", "score.py", "compare.py", "seeds.py",
                 "spotcheck.py", "process.py", "report.py", "viz.py",
                 "features.py"):
        py_compile.compile(str(SCRIPT_DIR / name), doraise=True)
    del probe, subprocess


def main() -> None:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
