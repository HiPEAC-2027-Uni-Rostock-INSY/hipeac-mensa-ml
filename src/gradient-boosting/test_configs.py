#!/usr/bin/env python3
"""Tests for the config registry (default promotion).

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    python3 src/gradient-boosting/test_configs.py

Stdlib-only by design (the registry imports nothing), so the promotion
semantics stay checkable anywhere. Covered:

- the registry default is ``v2`` (ADR 0001) and registered;
- the frozen ``v1`` package and the pinned ``v2`` package are unchanged
  (append-only registry: once used to train a model, an entry never changes);
- ``select_config_name`` precedence: explicit flag > feature-set entry pin >
  registry default, incl. the "pin equals the default" case that a naive
  default comparison would silently drop;
- an unregistered name aborts instead of falling back to a default.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import configs  # noqa: E402


def test_default_is_v2_and_registered():
    # v2 promoted (ADR 0001: the pinned config for iteration 5+); a new
    # registry row trains it when nobody passes --config
    assert configs.DEFAULT_CONFIG == "v2"
    assert configs.DEFAULT_CONFIG in configs.CONFIGS


def test_v1_package_unchanged():
    # the frozen protocol package canonical iters 1–4 were fit under; it must
    # stay bit-reproducible via --config v1
    v1 = configs.get_config("v1")
    assert v1["loss_function"] == "RMSE"
    assert v1["target_transform"] == "none"
    assert v1["eval_metric"] is None
    assert v1["iterations"] == 1500
    assert v1["early_stopping_rounds"] == 100
    assert v1["learning_rate"] == 0.05
    assert v1["depth"] == 6
    assert v1["random_seed"] == 42
    # v1 pins only what the protocol always pinned
    assert "l2_leaf_reg" not in v1
    assert "bootstrap_type" not in v1


def test_v2_package_pinned_as_one_loss_hyperparameter_bundle():
    v2 = configs.get_config("v2")
    assert v2["loss_function"] == "RMSE"
    assert v2["target_transform"] == "log1p"
    assert v2["eval_metric"] == "MAE"
    assert v2["iterations"] == 5000
    assert v2["early_stopping_rounds"] == 200
    assert v2["depth"] == 7
    assert v2["bootstrap_type"] == "Bayesian"
    assert v2["one_hot_max_size"] == 4
    assert v2["border_count"] == 254
    assert v2["grow_policy"] == "SymmetricTree"
    assert v2["random_seed"] == 42
    # hyperparameter re-baseline tuned the loss and the hyperparameters as ONE package
    assert v2["learning_rate"] == 0.06987381263238443
    assert v2["l2_leaf_reg"] == 28.769012895127663
    assert v2["random_seed"] == configs.get_config("v1")["random_seed"]


def test_no_known_config_disappears():
    # append-only: existing names stay registered (new ones may be appended)
    assert set(configs.CONFIGS) >= {"v1", "v2"}


def test_select_config_name_precedence():
    select = configs.select_config_name
    # --config omitted, no entry pin: the registry default (v2)
    assert select(None, None) == "v2"
    # --config omitted, entry pin: the pin (canonical iters 1–4 pin v1)
    assert select(None, "v1") == "v1"
    assert select(None, "v2") == "v2"
    # explicit flag always wins, even against a differing pin
    assert select("v1", None) == "v1"
    assert select("v1", "v2") == "v1"
    assert select("v2", "v1") == "v2"
    # the case a default comparison would drop: explicit == default, with a
    # pin that differs (e.g. a v1-pinned canonical row re-run as --config v2)
    assert select(configs.DEFAULT_CONFIG, "v1") == "v2"


def test_unregistered_config_aborts():
    try:
        configs.get_config("v9")
    except SystemExit as exc:
        assert "no config registered under 'v9'" in str(exc)
        assert "v1" in str(exc) and "v2" in str(exc)
    else:
        raise AssertionError("an unknown config name must abort")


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