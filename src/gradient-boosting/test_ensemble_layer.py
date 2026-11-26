#!/usr/bin/env python3
"""Tests for the ensemble serving layer core.

Pytest-compatible (plain ``test_*`` functions with asserts) and also
runnable without pytest from the repo root::

    python3 src/gradient-boosting/test_ensemble_layer.py

Stdlib-only by design: :mod:`gbensemble` is a pure-stdlib module (the
heavy pandas / catboost work lives in ``ensemble.py``, which these tests
do not import), so the weight-fitting rule, the N selection and the
combination arithmetic are tested directly.

Covers the layer contract:

- fitted weights are non-negative and sum to 1 (simplex by construction);
- N=1 is the exact identity (weight 1.0, combined == member);
- the coordinate search is deterministic (no RNG — identical inputs give
  bit-identical weights, the provenance/reproducibility requirement);
- fitting never increases the validation MAE vs the equal-weight start;
- ``select_best_n`` takes the argmin with ties broken towards smaller N;
- ``normalize_weights`` removes float drift and rejects real negatives.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from gbensemble import (  # noqa: E402
    combine,
    fit_weights,
    mae,
    normalize_weights,
    select_best_n,
)


def test_n1_is_identity():
    preds = [3.0, 1.5, 2.25, 0.0]
    y = [2.9, 1.7, 2.0, 0.4]
    w, m = fit_weights([preds], y)
    assert w == [1.0], w
    assert m == mae(preds, y)
    assert combine([preds], w) == preds  # exact identity, no arithmetic drift


def test_weights_on_simplex():
    # two members: A close to y, B offset — the fit must stay on the simplex
    y = [1.0, 2.0, 3.0, 4.0]
    a = [1.1, 2.2, 2.8, 4.3]
    b = [1.5, 1.5, 3.5, 3.5]
    w, m = fit_weights([a, b], y)
    assert all(x >= 0 for x in w), w
    assert abs(sum(w) - 1.0) < 1e-9, w
    assert abs(m - mae(combine([a, b], w), y)) < 1e-12


def test_fit_never_worse_than_equal_weights():
    y = [0.0, 5.0, 1.0, 3.0, 2.5, 4.5]
    members = [
        [0.5, 4.0, 1.5, 3.5, 2.0, 4.0],
        [1.0, 5.5, 0.5, 2.5, 3.0, 5.0],
        [0.0, 4.5, 1.2, 3.2, 2.6, 4.2],
    ]
    equal = [1.0 / 3] * 3
    _, m_fit = fit_weights(members, y)
    m_equal = mae(combine(members, equal), y)
    assert m_fit <= m_equal + 1e-12, (m_fit, m_equal)


def test_perfect_member_gets_full_weight():
    y = [1.0, 2.0, 3.0, 4.0]
    perfect = list(y)
    noisy = [v + 1.0 for v in y]
    w, m = fit_weights([perfect, noisy], y)
    # the noisy member is (nearly) dropped: the coordinate search walks the
    # weight onto the perfect member in eps steps — identical to the lab's
    # fit_blend, whose float drift (0.010000...-0.01 < eps) can stop one eps
    # short of the exact vertex; the fit must still beat equal weights
    assert w[0] > 0.95, w
    equal = mae(combine([perfect, noisy], [0.5, 0.5]), y)
    assert m < equal, (m, equal)


def test_determinism():
    y = [3.0, 1.0, 2.0, 5.0, 4.0, 0.5]
    members = [
        [2.8, 1.4, 2.2, 4.8, 4.1, 0.9],
        [3.3, 0.7, 1.8, 5.2, 3.8, 0.2],
        [2.9, 1.1, 2.4, 4.9, 4.3, 0.6],
    ]
    r1 = fit_weights(members, y)
    r2 = fit_weights(members, y)
    assert r1[0] == r2[0]  # bit-identical weights
    assert r1[1] == r2[1]  # bit-identical MAE


def test_select_best_n_tie_prefers_smaller():
    assert select_best_n({1: 14.0, 2: 13.5, 3: 13.5, 5: 13.9}) == 2
    assert select_best_n({1: 14.0, 2: 14.0}) == 1
    assert select_best_n({7: 13.0}) == 7


def test_combine_weighted_average():
    a = [2.0, 4.0]
    b = [1.0, 0.0]
    assert combine([a, b], [0.75, 0.25]) == [1.75, 3.0]
    # zero-weight members contribute exactly nothing
    assert combine([a, b], [1.0, 0.0]) == a


def test_combine_rejects_bad_weights():
    a, b = [1.0], [2.0]
    for bad in ([0.5, 0.6], [-0.5, 1.5], [1.0], []):
        try:
            combine([a, b], bad)
        except ValueError:
            continue
        raise AssertionError(f"combine accepted invalid weights {bad}")


def test_normalize_weights():
    out = normalize_weights([0.3 + 1e-12, 0.7 - 1e-12])
    assert abs(sum(out) - 1.0) < 1e-12 and abs(out[0] - 0.3) < 1e-9
    assert normalize_weights([1.0e-15, 0.5, 0.5]) == [0.0, 0.5, 0.5]
    try:
        normalize_weights([1.5, -0.5])
    except ValueError:
        pass
    else:
        raise AssertionError("normalize_weights accepted a real negative")


def test_mae_basics():
    assert mae([1.0, 2.0], [2.0, 2.0]) == 0.5
    try:
        mae([1.0], [])
    except ValueError:
        pass
    else:
        raise AssertionError("mae accepted an empty target")


def test_ensemble_cli_imports():
    """Smoke test: ensemble.py's import surface resolves (test_calibration_row
    pattern — heavy numpy/pandas/catboost plus the sibling modules faked, the
    real score.py and the real ensemble.py imported). Catches drifted import
    names (e.g. FORM_V2 lives in score, not gbcal) before the training-host run."""
    import types

    saved = {name: sys.modules.get(name) for name in
             ("numpy", "pandas", "catboost", "features", "gbcal", "gbdata",
              "gbquant", "score", "slices", "ensemble")}

    def _module(name):
        module = types.ModuleType(name)
        sys.modules[name] = module
        return module

    try:
        pandas = _module("pandas")
        # score.py's annotations evaluate pd.DataFrame/pd.Series at import
        pandas.DataFrame = type("DataFrame", (), {})
        pandas.Series = type("Series", (), {})
        catboost = _module("catboost")
        catboost.CatBoostRegressor = type("CatBoostRegressor", (), {})
        catboost.Pool = type("Pool", (), {})
        features = _module("features")
        features.get_feature_set = lambda iteration: {
            "columns": [], "categorical": []}
        features.iteration_key = lambda value: value
        gbcal = _module("gbcal")
        gbcal.BASE_ITERATION = 3
        gbcal.CALIBRATION_ITERATION = 5
        gbcal.WINDOW_MONTHS = 6
        gbcal.SHRINKAGE_K = 10
        gbcal.FACTOR_CAP = (0.5, 2.0)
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
        slices = _module("slices")
        slices.seen_unseen_masks = lambda df: {}
        sys.modules.pop("score", None)
        sys.modules.pop("ensemble", None)
        import score  # noqa: F401 — the real module, heavy imports faked
        import ensemble  # noqa: F401 — the real CLI module
        assert callable(ensemble.main)
        assert ensemble.FORM_V2["cap"] == (0.5, 2.0)
        assert ensemble.WEIGHT_FIT_STEPS == 200
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"OK   {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    if failures:
        raise SystemExit(f"{failures} test(s) failed")
    print("all ensemble-layer tests passed")
