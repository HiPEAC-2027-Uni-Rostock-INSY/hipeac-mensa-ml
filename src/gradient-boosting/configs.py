"""Append-only hyperparameter-config registry (hyperparameter re-baseline, model improvements).

One entry per frozen config, exactly like the feature-set registry in
``features.py``: append-only — once a config has been used to train a model,
its entry never changes, so every older run stays reproducible as
``train.py --config <name>`` at any time. Adding a config never changes an
existing one.

Entry keys (all resolved by ``train.py`` into the CatBoost model params):

- ``loss_function`` / ``target_transform`` / ``eval_metric`` — the loss ablation's
  training-time semantics (``log1p`` fits on ``log1p(sold)`` and is
  back-transformed by ``score.py``; ``eval_metric`` early-stops on a metric
  other than the loss);
- ``iterations`` / ``early_stopping_rounds`` — the iteration cap and the
  early-stopping patience;
- ``learning_rate``, ``depth``, ``l2_leaf_reg``, ``random_strength``,
  ``bootstrap_type`` (+ ``bagging_temperature`` for Bayesian /
  ``subsample`` for Bernoulli), ``one_hot_max_size``, ``border_count``,
  ``grow_policy`` (+ ``min_data_in_leaf`` for Depthwise) — the CatBoost
  hyperparameters;
- ``random_seed`` — the fixed training seed (ablation-overridable via
  ``train.py --seed``).

Keys absent from an entry keep CatBoost 1.2.10's defaults — ``v1`` pins only
what the protocol always fixed, so ``--config v1`` reproduces the canonical
iters 1–4 runs bit-identically.

``DEFAULT_CONFIG`` is the registry default (``v2`` since its promotion; ADR 0001 pins
v2 for iteration 5+, so new rows inherit it without passing a flag).
Canonical iters 1–4 stay reachable as ``--config v1``, and their feature-set
entries pin ``config: v1`` — a bare ``train.py --iteration 1..4`` therefore
still resolves to v1; an explicit ``--config`` always wins. ``train.py``
records the resolved config in every ``run.json`` (its top-level ``config``
block: name + full dict), so a run's package never has to be inferred from
the default of the day.

- **v1** — the frozen protocol config (iteration 1, never tuned): the
  exact values ``train.py`` hardcoded before this registry existed. Canonical
  iters 1–4 were fit under it; their feature-set entries pin ``v1``, so a
  bare re-run of those rows reproduces them unchanged.
- **v2** — appended once the hyperparameter re-baseline had been executed and
  the config fixed (tuned on the winning loss from the loss ablation, RMSE on ``log1p(sold)``
  with uniform early stopping on ``eval_metric=MAE``; selection data = two
  temporal folds, both fully <= 2025, test window untouched). Promoted to the
  registry default for iteration 5+ by ADR 0001.

Provenance: ``train.py`` records the config name and its full dict in every
``run.json`` since the default promotion (which made "missing = the default"
ambiguous). Pre-promotion ``run.json`` files have no ``config`` block — they were
trained under the then-default ``v1`` and stay readable that way.
"""

# the hyperparameter re-baseline tuning loss presets share these exact semantics (see tune.py);
# kept here so the registry documents what v2 was tuned under
PLAN_C_TUNING_LOSS = {
    "loss_function": "RMSE",
    "target_transform": "log1p",
    "eval_metric": "MAE",
}

# the registry default (ADR 0001): canonical iters 1–4 were fit under
# v1 and their feature-set entries pin it; new registry rows inherit v2.
DEFAULT_CONFIG = "v2"

CONFIGS = {
    # --- v1: the frozen protocol config (never tuned; the pre-registry
    # hardcoded values, kept verbatim so canonical iters 1–4 stay
    # bit-identical — their feature-set entries pin v1; pass `--config v1`
    # for any other archival re-run).
    # Everything not listed stays at CatBoost 1.2.10 defaults (l2_leaf_reg 3,
    # random_strength 1, Bayesian bootstrap / bagging_temperature 1,
    # one_hot_max_size 2, border_count 254, SymmetricTree, min_data_in_leaf 1).
    "v1": {
        "loss_function": "RMSE",
        "target_transform": "none",
        "eval_metric": None,  # unset: early stopping on the loss
        "iterations": 1500,
        "early_stopping_rounds": 100,
        "learning_rate": 0.05,
        "depth": 6,
        "random_seed": 42,
    },
    # --- v2: the hyperparameter re-baseline (tuned 2026-11-02/03 on the training host;
    # study data/tuning/v2.sqlite, 80 Optuna-TPE trials, sampler seed 42,
    # trial seed 42; objective = mean of the two temporal fold MAEs — F1
    # fit 2023-07-01..2024-12-31 / score 2025-01-01..2025-06-30, F2 = the
    # protocol train -> validation pair; both fully <= 2025, test window
    # untouched). Selected as the most seed-stable of the top-3 by the
    # top-5 x 3-seed (42/1/2) F2 refits: trial 23, F2 MAE 17.4738 ± 0.0267
    # (vs trial 65 17.4861 ± 0.0286, trial 53 17.5550 ± 0.0270); beats the
    # v1 package on BOTH folds individually (F1 17.6085 vs 17.6948 pinned /
    # 17.6758 with the study's 5000/200 iteration policy; F2 17.5041 vs
    # 17.6124 / 17.5915). Tuned under the winning loss from the loss ablation — RMSE on
    # log1p(sold) with uniform early stopping on eval_metric=MAE — so the
    # loss and the hyperparameters are fixed as ONE package.
    # v2 is the registry default since its promotion (ADR 0001 pins v2 for
    # iteration 5+); canonical iters 1–4 keep v1 via their entry pins.
    "v2": {
        "loss_function": "RMSE",
        "target_transform": "log1p",
        "eval_metric": "MAE",
        "iterations": 5000,
        "early_stopping_rounds": 200,
        "learning_rate": 0.06987381263238443,
        "depth": 7,
        "l2_leaf_reg": 28.769012895127663,
        "random_strength": 9.967516291405111,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.336337650877625,
        "one_hot_max_size": 4,
        "border_count": 254,
        "grow_policy": "SymmetricTree",
        "random_seed": 42,
    },
}


def get_config(name: str) -> dict:
    """Registry entry for ``name`` (SystemExit if not registered)."""
    try:
        return CONFIGS[name]
    except KeyError:
        raise SystemExit(
            f"no config registered under {name!r}; "
            f"known configs: {sorted(CONFIGS)}"
        )


def select_config_name(explicit: str | None, pinned: str | None) -> str:
    """Effective config name for one run: flag > entry pin > registry default.

    ``explicit`` must be ``None`` when ``--config`` was omitted: comparing a
    resolved default value against :data:`DEFAULT_CONFIG` would silently drop
    an entry pin whose config equals the default.
    """
    if explicit is not None:
        return explicit
    return pinned or DEFAULT_CONFIG
