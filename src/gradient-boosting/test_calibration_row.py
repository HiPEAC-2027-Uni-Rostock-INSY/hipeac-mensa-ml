#!/usr/bin/env python3
"""Tests for the calibration scoring-layer row wiring (ADR 0002).

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    python3 src/gradient-boosting/test_calibration_row.py

Stdlib-only by design: score.py pulls in numpy / pandas / catboost, so the
heavy imports (plus the sibling modules it imports at load time) are replaced
by synthetic modules in ``sys.modules`` before score.py / compare.py are
imported — the same approach as ``test_gbmatrix.py``.

Covers ADR 0002's scoring-layer rules:

- the completed iter5 rows are frozen to the iter5 form (bases 3 and
  2 keep the uncapped form, so a rescore stays reproducible);
- every future candidate base (iter6+) uses the pre-registered form v2
  (window 6, K = 10, cap [0.5, 2.0]);
- the default output row of a refit never collides with a frozen row
  (``iter5`` for base 3, ``iter5-v2`` for base 2, ``iter<base>-calibrated``
  otherwise);
- a ``-calibrated`` ladder suffix maps to the ladder holding its paired base
  row (``-calibrated`` -> canonical, ``-v2-calibrated`` -> ``-v2``).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

ITER5_FORM = {"window_months": 6, "k": 10, "cap": None}
FORM_V2 = {"window_months": 6, "k": 10, "cap": (0.5, 2.0)}


def _module(name):
    module = types.ModuleType(name)
    sys.modules[name] = module
    return module


def _install_fakes():
    """Synthetic modules so score.py imports without numpy/pandas/catboost."""
    for name in ("numpy", "pandas"):
        _module(name)
    catboost = _module("catboost")
    catboost.CatBoostRegressor = type("CatBoostRegressor", (), {})
    catboost.Pool = type("Pool", (), {})

    features = _module("features")
    features.get_feature_set = lambda iteration: {}
    features.iteration_key = lambda value: value

    gbcal = _module("gbcal")
    gbcal.BASE_ITERATION = 3
    gbcal.CALIBRATION_ITERATION = 5
    gbcal.WINDOW_MONTHS = ITER5_FORM["window_months"]
    gbcal.SHRINKAGE_K = ITER5_FORM["k"]
    gbcal.FACTOR_CAP = FORM_V2["cap"]
    gbcal.apply_factors = lambda *a, **kw: None
    gbcal.compute_calibration = lambda *a, **kw: None

    gbdata = _module("gbdata")
    gbdata.REPO_ROOT = SCRIPT_DIR.parents[1]
    gbdata.TARGET = "sold"
    gbdata.resolve_role_columns = lambda feats, cats, df: (list(feats), list(cats))

    gbquant = _module("gbquant")
    gbquant.is_multiquantile = lambda loss: False
    gbquant.parse_alphas = lambda loss: ()
    gbquant.quantile_column_name = lambda alpha: f"q{alpha}"
    gbquant.rearrange_rows = lambda *a, **kw: None

    features.FEATURE_SETS = {}
    slices = _module("slices")
    slices.seen_unseen_masks = lambda df: {}


_install_fakes()

import score  # noqa: E402
import compare  # noqa: E402


# ------------------------------------------------------------ calibration form
def test_frozen_bases_keep_the_pinned_iter5_form():
    # iter5 (base 3) and iter5-v2 (base 2) are completed ladder rows: they
    # keep the uncapped form so a rescore stays bit-identical
    for base in (3, 2):
        assert score.calibration_form_for_base(base) == ITER5_FORM


def test_future_bases_get_the_pre_registered_form_v2():
    for base in (6, "4-v2", 10):
        form = score.calibration_form_for_base(base)
        assert form == FORM_V2
        assert form["cap"] == (0.5, 2.0)
        assert form["k"] == 10
        assert form["window_months"] == 6


def test_form_selection_returns_a_copy():
    form = score.calibration_form_for_base(3)
    form["cap"] = (0.1, 10.0)
    assert score.calibration_form_for_base(3) == ITER5_FORM


def test_form_v2_is_gbcals_pre_registered_module_default():
    import gbcal

    assert score.FORM_V2 == {
        "window_months": gbcal.WINDOW_MONTHS,
        "k": gbcal.SHRINKAGE_K,
        "cap": gbcal.FACTOR_CAP,
    }


# ------------------------------------------------------------ default row name
def test_default_row_for_frozen_bases():
    assert score.default_calibration_row(5, 3) == "iter5"
    assert score.default_calibration_row(5, 2) == "iter5-v2"


def test_default_row_for_a_future_refit():
    assert score.default_calibration_row(5, 6) == "iter6-calibrated"
    # a v2-suffixed candidate row composes with the suffix (a later change may pick
    # that labelling; the calibrated row follows the base row's name)
    assert score.default_calibration_row(5, "4-v2") == "iter4-v2-calibrated"


def test_default_refit_row_never_targets_a_frozen_row():
    # the refit default must not resolve to a frozen dir (iter5 / iter5-v2),
    # so a run without --out-dir cannot overwrite executed artifacts
    for base in (6, 7, 8):
        assert score.default_calibration_row(5, base) not in ("iter5", "iter5-v2")


# ------------------------------------------------- scoring-layer ladder suffix
def test_plain_suffixes_are_not_scoring_layer_ladders():
    assert compare.scoring_layer_base_suffix("") is None
    assert compare.scoring_layer_base_suffix("-v2") is None


def test_calibrated_suffix_maps_to_its_base_ladder():
    # iter6-calibrated pairs against the canonical iter6 row
    assert compare.scoring_layer_base_suffix("-calibrated") == ""
    # a v2 candidate's refit pairs against the same row under -v2
    assert compare.scoring_layer_base_suffix("-v2-calibrated") == "-v2"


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