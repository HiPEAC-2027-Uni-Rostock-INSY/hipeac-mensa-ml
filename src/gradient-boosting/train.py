#!/usr/bin/env python3
"""Train the iteration-N CatBoost model on the iteration-N feature table (frozen protocol).

Usage (from the repo root):

    python3 src/gradient-boosting/train.py --iteration 1
    python3 src/gradient-boosting/train.py --iteration 2 \\
        --features data/features/gradient-boosting/iter2.csv \\
        --model-dir data/models/gradient-boosting/iter2

Ablation-only knobs (protocol policy: the resolved
config reproduces the row's recorded run exactly, so a canonical row stays
bit-identical and every override lands in ``run.json``):

- ``--iterations N`` raises the 1500-tree cap (tree-cap ablation);
- ``--seed S`` overrides the default ``random_seed=42`` (seed-variance runs;
  e.g. ``iterN-seedS`` model dirs);
- ``--loss {rmse,mae,q50,tweedie,poisson,huber,multiquantile}`` swaps the
  RMSE loss (loss/target-transform ablation, loss ablation; ``huber``
  additionally needs ``--huber-delta`` — p90 of |residual|, computed
  by the caller); ``multiquantile`` is the quantile-forecast study serving loss (one model,
  k quantile outputs via ``--alphas``);
- ``--alphas A,B,C`` sets the quantile levels of ``--loss multiquantile``
  (quantile-forecast study; default 0.1,0.5,0.9; must be strictly ascending, in (0, 1), and
  contain 0.5 — ``predictions.csv`` pins ``pred`` to the P50 column, so
  report.py/compare.py work unchanged; the quantiles go to the sidecar
  ``quantiles.csv`` with their CQR-calibrated variants);
- ``--eval-metric M`` early-stops on M instead of the loss (loss ablation runs all
  variants with ``--eval-metric MAE`` so tree selection is uniform);
- ``--target-transform {none,log1p,sqrt}`` fits on a transformed target
  (``log1p(sold)``, ``sqrt(sold)``; the response
  scale is restored by ``score.py`` before any error column is computed;
  composes with ``multiquantile`` — ``expm1`` is monotone, so the quantiles
  map exactly);
- ``--config v1|v2`` selects the frozen hyperparameter config from the
  append-only registry in ``configs.py`` (hyperparameter re-baseline;
  registry default ``v2`` since ADR 0001 pins v2 for iteration 5+,
  so a new row trains it without a flag). The config carries the full package
  — loss, target transform, eval metric, iteration cap, early-stopping
  patience and the tuned CatBoost hyperparameters; explicit ablation flags
  override it (e.g. ``--config v1 --seed 7`` fits v1 with seed 7).

Each feature-set registry entry may pin the config its canonical row trains
under when ``--config`` is omitted (canonical iters 1–4 pin ``v1``, the
v2-ladder row ``4-v2`` pins ``v2``), so a bare ``--iteration 1..4`` still
reproduces the v1 artifacts bit-identically. For an archival re-run of any
other v1-era row pass ``--config v1``; write the outputs of that (or any
other override) to a separate model dir so the recorded ladder artifacts
stay untouched.

Second ablation-only knob (model-improvements track, refit and rolling-retraining study stage 1 — refit
and rolling retraining): ``--refit {none,trainval,trainval-scaled}``. After
the standard selection fit (early stopping on validation), ``trainval``
fits a fresh model on train ∪ validation with ``best_iteration + 1`` trees
(no early stopping, same config and seed) and saves *that* model as
``model.cbm``; ``trainval-scaled`` scales the tree count by the
trainval/train row ratio instead. ``run.json`` records both fits
(``training.selection_fit`` / ``training.refit``), and ``seen_in_fit``
(train ∪ validation components) is written to a ``seen_in_fit.csv`` sidecar
— not a predictions.csv column, because report.py enforces the output
column contract. Default ``none`` keeps the canonical single-fit protocol
and is bit-identical; refit runs are ablations that belong in their own
model dir.

Ablation-only knob: ``--variant TAG`` (embedding-prior study) trains a registry entry's
ablation variant — the same builder restricted to the variant's column set
(feature table ``iterN-<TAG>.csv``; the canonical variant ``f23`` reuses the
canonical ``iterN.csv``). Outputs default to the separate model dir
``iterN-<TAG>/`` so canonical ladder artifacts stay untouched; the override
is recorded in ``run.json`` as ``variant``. Canonical runs never pass it and
stay bit-identical.

The iteration selects the feature set from the append-only registry in
``features.py``; features default to
``data/features/gradient-boosting/iterN.csv`` and outputs go to
``data/models/gradient-boosting/iterN/``.

Protocol (frozen, no tuning knobs):

- seed       2023-01-10 .. 2023-06-30  never training rows (history seeding only;
  the feature table is already cutoff-relative)
- train      2023-07-01 .. 2025-06-30  fitting
- validation 2025-07-01 .. 2025-12-24  early stopping only
- test       2026-01-05 .. 2026-09-30  scored exactly once, after the model is
  frozen

Rows outside these windows are excluded from fitting/early stopping/scoring
but remain legal history for the cutoff-relative features and cutoff-known
means (everything dated <= cutoff is known at prediction time).

Hyperparameters are set by the config registry (``configs.py``, hyperparameter re-baseline):
the registry default ``v2`` (ADR 0001) is RMSE on ``log1p(sold)``,
``eval_metric=MAE``, 5000 iterations, learning rate 0.0699, depth 7, patience
200. Canonical iters 1–4 were fit under ``v1`` — the frozen protocol package,
CatBoostRegressor, RMSE loss, 1500 iterations, learning rate 0.05, depth 6,
random_seed 42 (overridable only by the ablation-only ``--seed`` flag),
early_stopping_rounds=100 on the validation pool, allow_writing_files=False.
CPU only; thread_count=10 pins training to the 10 P-cores of the training host
(catboost#3126: mixed-core-Arm deadlock workaround for catboost 1.2.10 on
GB10) and keeps runs deterministic.

Writes under the model dir (decisions
2/3/5): ``model.cbm`` (frozen), ``run.json`` (provenance + training count +
timing + feature importance — everything that needs the model object or the
training run), and ``predictions.csv`` (the canonical raw artifact, built by
score.py's test-frame builder). All aggregates are derived from
``predictions.csv`` afterwards by report.py/compare.py and can be regenerated
freely without retraining.
"""

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from configs import CONFIGS, DEFAULT_CONFIG, get_config, select_config_name
from features import get_feature_set, iteration_key
from gbcal import CALIBRATION_ITERATION
from gbdata import REPO_ROOT, TARGET, resolve_role_columns
from gbembed import (
    load_component_embeddings,
    pca_basis_provenance,
    pca_columns,
)
from gbquant import (
    DEFAULT_ALPHAS,
    is_multiquantile,
    loss_string,
    parse_alphas,
    resolve_alphas,
)
from input_artifacts import collect as collect_input_artifacts
from score import (
    SPLITS,
    assign_split,
    build_quantile_test_frame,
    build_test_frame,
    dump_predictions,
    load_feature_table,
    predict_sold_scale,
)

# loss-function presets for the loss/target-transform ablation.
# The default "rmse" is the
# exact protocol call; canonical runs never pass --loss.
LOSS_SPECS = {
    "rmse": "RMSE",
    "mae": "MAE",
    "q50": "Quantile:alpha=0.5",
    "tweedie": "Tweedie:variance_power=1.5",
    "poisson": "Poisson",
    # quantile-forecast study serving loss: one model, k quantile outputs; the alpha set
    # comes from --alphas (default 0.1,0.5,0.9) via gbquant.loss_string
    "multiquantile": None,
    # robust mean; the delta is the p90 of |residual| and must be
    # passed explicitly via --huber-delta (it comes from a control fit)
    "huber": "Huber:delta={delta}",
}


def resolve_loss_function(
    loss: str, huber_delta: float | None, alphas: tuple | None
) -> str:
    """CatBoost ``loss_function`` string for the ``--loss`` preset.

    Default ``rmse`` -> "RMSE", the exact protocol value, so a
    canonical run's run.json is unchanged.
    """
    if loss == "multiquantile":
        return loss_string(alphas if alphas is not None else DEFAULT_ALPHAS)
    if loss == "huber":
        if huber_delta is None or huber_delta <= 0:
            raise SystemExit(
                "--loss huber requires --huber-delta > 0 "
                "(loss ablation: p90 of |residual|, computed from a control fit)"
            )
        return LOSS_SPECS["huber"].format(delta=huber_delta)
    return LOSS_SPECS[loss]


# refit and rolling-retraining study stage 1 (model-improvements track): refit-on-train∪validation modes
REFIT_CHOICES = ("none", "trainval", "trainval-scaled")


def resolve_config(name: str) -> tuple:
    """(config name, full dict) from the append-only registry (hyperparameter re-baseline).

    ``v1`` is the exact pre-registry package, so a canonical iters 1–4
    re-run's model params and predictions are unchanged; ``v2`` (the registry
    default) is the package. A missing registry entry
    aborts (a typo must never silently fall back to a default).
    """
    if name not in CONFIGS:
        raise SystemExit(
            f"no config registered under {name!r}; "
            f"known configs: {sorted(CONFIGS)}"
        )
    return name, get_config(name)


def resolve_iterations(requested: int | None, config: dict) -> int:
    """Effective iteration cap: the config's value unless --iterations overrides.

    The override is an ablation knob only (e.g. testing whether the ladder's
    capped runs underfit); canonical ladder runs must never pass it.
    """
    iterations = config["iterations"] if requested is None else requested
    if iterations < 1:
        raise SystemExit("--iterations must be >= 1")
    return iterations


def resolve_seed(seed: int | None, config: dict) -> int:
    """Effective random seed: the config's value unless --seed overrides.

    The override is an ablation knob only (seed-variance runs, seed-variance study of the
    model-improvements track); canonical ladder runs must never pass it.
    """
    random_seed = config["random_seed"] if seed is None else seed
    if random_seed < 0:
        raise SystemExit("--seed must be >= 0")
    return random_seed


def build_model(
    iterations: int,
    early_stopping_rounds: int | None = 100,
    loss_function: str = "RMSE",
    eval_metric: str | None = None,
    random_seed: int = 42,
    config: dict | None = None,
) -> CatBoostRegressor:
    """CatBoostRegressor with the protocol hyperparameters.

    Single source of truth for every fit in this pipeline — train.py's
    selection fit, the refit and rolling-retraining study refit fit, and rolling.py's per-fold fits —
    so the training regimes cannot drift apart. Hyperparameters are frozen
    (protocol): RMSE loss, learning rate 0.05, depth 6, random_seed 42,
    CPU, ``thread_count=10`` (the training host's 10 P-cores; catboost#3126
    mixed-core-Arm deadlock workaround, and deterministic fits),
    ``allow_writing_files=False``. The seed-variance study/B ablation knobs (loss preset,
    uniform early-stopping metric, seed override) pass through explicitly
    so every regime composes with them. ``early_stopping_rounds=None``
    fits the full ``iterations`` count (used by the refit and rolling
    folds, which have no hold-out).
    """
    params = dict(
        loss_function=loss_function,
        iterations=iterations,
        learning_rate=0.05,
        depth=6,
        random_seed=random_seed,
        early_stopping_rounds=early_stopping_rounds,
        allow_writing_files=False,
        thread_count=10,  # P-cores of the training host (catboost#3126); deterministic
        verbose=200,
    )
    if config is not None:
        # hyperparameter re-baseline: a config may pin further CatBoost hyperparameters (v2 does;
        # v1 pins none beyond the protocol values, keeping canonical runs
        # identical)
        params["learning_rate"] = config["learning_rate"]
        params["depth"] = config["depth"]
        for key in (
            "l2_leaf_reg", "random_strength", "bootstrap_type",
            "bagging_temperature", "subsample", "one_hot_max_size",
            "border_count", "grow_policy", "min_data_in_leaf",
        ):
            if key in config:
                params[key] = config[key]
    if eval_metric is not None:
        # loss ablation: uniform early-stopping criterion across loss variants
        params["eval_metric"] = eval_metric
    return CatBoostRegressor(**params)


def repo_rel(path: Path) -> str:
    """Path relative to the repo root, or the absolute path if outside it."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def git_info() -> tuple:
    """(commit, dirty) of the worktree, or (None, None) if git is unavailable.

    Provenance only — a missing git binary or a detached worktree must never
    crash training, hence the broad fallback.
    """

    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ("git", "-C", str(REPO_ROOT)) + args,
                capture_output=True,
                text=True,
                check=True,
            )
            return out.stdout
        except Exception:
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return (
        commit.strip() if commit is not None else None,
        None if status is None else bool(status.strip()),
    )


def validation_mae_sold_scale(
    model: CatBoostRegressor,
    valid: pd.DataFrame,
    feature_columns: list,
    categorical_features: list,
    loss_function: str,
    target_transform: str,
) -> float:
    """Validation MAE on the original (sold) scale at the best iteration.

    Selection metric of the loss ablation (loss ablation): comparable across loss
    and transform variants, unlike CatBoost's own best-score entry, which is
    computed on the fitting scale (log1p targets early-stop on log-scale
    MAE). Uses score.py's postprocessing so the scale semantics are exactly
    those of the stored predictions.csv.
    """
    pool = Pool(
        valid[feature_columns], valid[TARGET], cat_features=categorical_features
    )
    y_pred = predict_sold_scale(
        model, pool, valid[TARGET], loss_function, target_transform
    )
    y_pred = np.asarray(y_pred, dtype="float64")
    if y_pred.ndim == 2:
        # quantile-forecast study: the P50 output is the point-accuracy selection metric
        y_pred = y_pred[:, parse_alphas(loss_function).index(0.5)]
    y_true = valid[TARGET].to_numpy(dtype="float64")
    return float(np.abs(y_pred - y_true).mean())


def validation_rmse(model: CatBoostRegressor) -> float | None:
    """RMSE on the validation pool at the best iteration (robust to key drift).

    get_best_score() nests per-metric scores under eval-set names whose exact
    keys have shifted across catboost releases, so scan for an RMSE entry
    instead of hardcoding the path.
    """
    try:
        best = model.get_best_score()
    except Exception:
        return None
    for scores in best.values():
        for key, value in scores.items():
            if key.upper() == "RMSE":
                return float(value)
    return None


def main() -> None:
    started_utc = datetime.now(timezone.utc)  # run-block provenance
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--iteration",
        type=iteration_key,
        default=1,
        help="ladder iteration (feature-set registry key); default: 1",
    )
    ap.add_argument(
        "--features",
        default=None,
        help="feature table CSV "
        "(default: data/features/gradient-boosting/iter<iteration>.csv)",
    )
    ap.add_argument(
        "--model-dir",
        default=None,
        help="output model dir "
        "(default: data/models/gradient-boosting/iter<iteration>)",
    )
    ap.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="override the 1500-iteration cap (ablation only; "
             "default: the protocol value 1500)",
    )
    ap.add_argument(
        "--loss",
        choices=sorted(LOSS_SPECS),
        default="rmse",
        help="loss-function preset (ablation only, loss ablation / serving, quantile-forecast study "
             "for multiquantile; default: rmse = the protocol RMSE "
             "call, output bit-identical)",
    )
    ap.add_argument(
        "--alphas",
        default=None,
        help="comma-separated quantile levels for --loss multiquantile "
             "(quantile-forecast study; default: 0.1,0.5,0.9; strictly ascending, in (0, 1), "
             "must contain 0.5 — pred = P50)",
    )
    ap.add_argument(
        "--eval-metric",
        default=None,
        help="early-stopping metric instead of the loss (ablation only; "
             "loss ablation runs all variants with MAE so tree selection is "
             "uniform; default: unset = current behaviour)",
    )
    ap.add_argument(
        "--target-transform",
        choices=["none", "log1p", "sqrt"],
        default="none",
        help="fit on a transformed target instead of sold (ablation only; "
             "'log1p' = the log transform, 'sqrt' = local-lab revalidation; "
             "score.py restores the response scale; default: none)",
    )
    ap.add_argument(
        "--huber-delta",
        type=float,
        default=None,
        help="Huber delta for --loss huber (required with that preset)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override the config's random_seed (ablation only, e.g. "
             "seed-variance runs; default: the config value 42 for v1; write "
             "outputs to a separate model dir, e.g. iterN-seedS)",
    )
    ap.add_argument(
        "--refit",
        choices=REFIT_CHOICES,
        default="none",
        help="ablation only (refit and rolling-retraining study stage 1): after the selection fit, fit a "
             "fresh model on train ∪ validation and save/score that instead; "
             "'trainval' keeps best_iteration+1 trees, 'trainval-scaled' "
             "scales the count by the trainval/train row ratio; default "
             "'none' keeps the canonical single-fit protocol (bit-identical)",
    )
    ap.add_argument(
        "--variant",
        default=None,
        help="ablation variant of the registry entry (component-history and embedding-prior studies): "
             "validated against the entry's 'variants' map; trains on the "
             "variant's column set; features default to "
             "iter<iteration>-<variant>.csv (a variant marked "
             "canonical_table reads the canonical iter<iteration>.csv) and "
             "outputs default to the separate model dir "
             "iter<iteration>-<variant> — canonical ladder artifacts stay "
             "untouched. Without the flag the entry's canonical run is "
             "bit-identical to before",
    )
    ap.add_argument(
        "--config",
        choices=sorted(CONFIGS),
        default=None,
        help=f"frozen hyperparameter config from the append-only registry "
             f"(hyperparameter re-baseline; default: {DEFAULT_CONFIG} = the package for "
             "iteration 5+, ADR 0001 — a feature-set entry pin applies when "
             "omitted, e.g. canonical iters 1–4 resolve to v1; pass "
             "--config v1 for archival re-runs)",
    )
    args = ap.parse_args()

    iteration = args.iteration
    if iteration == CALIBRATION_ITERATION:
        # scoring-layer iteration: no model inputs change and the frozen
        # base model is reused as-is (the
        # overprediction-calibration iteration) — a retrain with
        # the same seed would only waste compute on a bit-identical model
        raise SystemExit(
            f"iteration {CALIBRATION_ITERATION} is the scoring-layer "
            "calibration iteration — nothing to train; run "
            f"score.py --iteration {CALIBRATION_ITERATION} instead "
            "(it reuses the frozen base-iteration model)"
        )
    # registry-entry config (canonical iters 1–4 pin v1, the
    # v2-ladder row "4-v2" pins v2): --config always wins, then the entry's
    # pin, then the registry default (v2, ADR 0001). `--config`
    # defaults to None so "omitted" stays distinguishable from "explicitly
    # passed the default" — otherwise a pin that equals the default would be
    # silently ignored. The resolved config lands in run.json either way.
    feature_set = get_feature_set(iteration)
    requested_config = select_config_name(args.config, feature_set.get("config"))
    config_name, config = resolve_config(requested_config)
    iterations_requested = resolve_iterations(args.iterations, config)
    if args.alphas is not None and args.loss != "multiquantile":
        raise SystemExit("--alphas is only valid with --loss multiquantile")
    alphas = resolve_alphas(args.alphas) if args.loss == "multiquantile" else None
    # hyperparameter re-baseline: the config is the base package; an explicit non-default
    # ablation flag overrides it (default flag values never override, so a
    # canonical iters 1–4 run and a bare `--config v1` run are both
    # bit-identical)
    loss_function = (
        resolve_loss_function(args.loss, args.huber_delta, alphas)
        if args.loss != "rmse" else config["loss_function"]
    )
    target_transform = (
        args.target_transform if args.target_transform != "none"
        else config["target_transform"]
    )
    eval_metric = (
        args.eval_metric if args.eval_metric is not None
        else config.get("eval_metric")
    )
    random_seed = resolve_seed(args.seed, config)
    if args.variant is not None:
        variants = feature_set.get("variants")
        if not variants or args.variant not in variants:
            raise SystemExit(
                f"iteration {iteration} has no variant {args.variant!r}; "
                f"registered variants: {sorted(variants or {})}"
            )
        variant_spec = variants[args.variant]
        feature_columns = variant_spec["columns"]
        categorical_features = variant_spec["categorical"]
    else:
        variant_spec = None
        feature_columns = feature_set["columns"]
        categorical_features = feature_set["categorical"]

    # variant-scoped defaults (the component-history and embedding-prior studies, unified): a variant marked
    # canonical_table shares the entry's canonical feature table; every
    # other variant reads its own iterN-<variant>.csv — and every explicit
    # --variant writes to its own iterN-<variant>/ model dir, so ablation
    # artifacts never land in the canonical dirs
    if args.variant is None or variant_spec.get("canonical_table"):
        features_default = (
            REPO_ROOT / f"data/features/gradient-boosting/iter{iteration}.csv"
        )
    else:
        features_default = (
            REPO_ROOT
            / f"data/features/gradient-boosting/iter{iteration}-{args.variant}.csv"
        )
    features_path = (
        Path(args.features) if args.features is not None else features_default
    )
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path
    model_dir = (
        Path(args.model_dir)
        if args.model_dir is not None
        else (
            REPO_ROOT
            / f"data/models/gradient-boosting/iter{iteration}-{args.variant}"
            if args.variant is not None
            else REPO_ROOT / f"data/models/gradient-boosting/iter{iteration}"
        )
    )
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir

    # --- declared input-artifact provenance (opt-in per registry entry) ---------
    # Iterations whose feature layer joins a canonical artifact declare it in
    # FEATURE_SETS[N]["artifacts"]; its sha256 lands in run.json. An entry may
    # additionally declare FEATURE_SETS[N]["artifact_provenance"] to copy the
    # artifact's own provenance keys (e.g. the embeddings artifact's model
    # id/revision + library versions) into run.json. Entries without a
    # declaration keep their previous run.json output unchanged.
    input_artifacts, artifact_paths = collect_input_artifacts(feature_set, iteration)

    df = load_feature_table(features_path, categorical_features)
    # a table built with --role-feature static|day carries the
    # categorical ``role`` column, which the role-free registry lists cannot
    # know about. Detect it on the loaded frame and register it as a
    # categorical feature (CatBoost would otherwise treat it as numeric); a
    # table without it is left byte-for-byte untouched. ``resolve_role_columns``
    # is the same path ``score.py`` uses, so train-time and served feature
    # lists cannot drift.
    feature_columns, categorical_features = resolve_role_columns(
        feature_columns, categorical_features, df
    )
    df["split"] = assign_split(df)

    # --- embedding-prior study: PCA-basis provenance (opt-in per registry entry) ---------------
    # The 16-component PCA basis is a deterministic function of the declared
    # embeddings artifact and the feature table's per-component first
    # occurrence. For variants that keep the pca_* columns, record the
    # construction parameters + a fingerprint so run.json pins the exact
    # projection the table was built with.
    pca_spec = feature_set.get("pca_basis")
    if pca_spec and set(pca_columns()) & set(feature_columns):
        source = pca_spec["source"]
        if source not in artifact_paths:
            raise SystemExit(
                f"registry entry for iteration {iteration} declares a "
                f"pca_basis sourced from {source!r}, which is not a declared "
                "input artifact"
            )
        first_occurrence = df.groupby("component")["date"].min()
        input_artifacts["pca_basis_provenance"] = pca_basis_provenance(
            load_component_embeddings(artifact_paths[source]),
            first_occurrence,
            source=source,
        )

    # --- protocol splits --------------------------------------------------------
    splits = {}
    for name, _lo, _hi in SPLITS:
        s = df[df["split"] == name]
        if s.empty:
            raise SystemExit(f"empty split: {name}")
        splits[name] = s
    excluded = df[df["split"] == "none"]

    train = splits["train"]
    valid = splits["validation"]

    # target transform: fit on log1p(sold) or sqrt(sold);
    # the response scale is restored by score.py's prediction postprocessing
    # (run.json records it)
    if target_transform == "log1p":
        train_label = np.log1p(train[TARGET])
        valid_label = np.log1p(valid[TARGET])
    elif target_transform == "sqrt":
        # local-lab revalidation: fit on sqrt(sold); the response
        # scale is restored by score.py's prediction postprocessing (run.json
        # records it). Same opt-in ablation pattern as log1p.
        train_label = np.sqrt(train[TARGET])
        valid_label = np.sqrt(valid[TARGET])
    else:
        train_label = train[TARGET]
        valid_label = valid[TARGET]

    train_pool = Pool(
        train[feature_columns], train_label, cat_features=categorical_features
    )
    valid_pool = Pool(
        valid[feature_columns], valid_label, cat_features=categorical_features
    )

    model = build_model(
        iterations_requested,
        early_stopping_rounds=config["early_stopping_rounds"],
        loss_function=loss_function,
        eval_metric=eval_metric,
        random_seed=random_seed,
        config=config,
    )
    fit_started = time.monotonic()
    model.fit(train_pool, eval_set=valid_pool)
    fit_duration_seconds = time.monotonic() - fit_started

    # --- training count (decision 5) ---------------------------------------------
    trees_trained = int(model.tree_count_)
    best_iteration = int(model.get_best_iteration())

    # --- refit and rolling-retraining study stage 1: optional refit on train ∪ validation --------------------
    # A fresh model on train ∪ validation (no hold-out) with the selection
    # fit's tree count — everything the validation half-year taught the
    # selection fit about *when to stop* is reused as a count, and its rows
    # enter the fit. Default 'none' skips this entirely (bit-identical).
    refit_model = None
    refit_block = None
    if args.refit != "none":
        trainval = pd.concat([train, valid]).sort_values("date", kind="stable")
        base_trees = best_iteration + 1
        if args.refit == "trainval-scaled":
            refit_trees = max(1, round(base_trees * len(trainval) / len(train)))
        else:
            refit_trees = base_trees
        refit_model = build_model(
            refit_trees,
            early_stopping_rounds=None,
            loss_function=loss_function,
            eval_metric=args.eval_metric,
            random_seed=random_seed,
        )
        # loss ablation composition: the refit fits the same label scale as the
        # selection fit (transformed target when --target-transform is set)
        if target_transform == "log1p":
            trainval_label = np.log1p(trainval[TARGET])
        elif target_transform == "sqrt":
            trainval_label = np.sqrt(trainval[TARGET])
        else:
            trainval_label = trainval[TARGET]
        refit_pool = Pool(
            trainval[feature_columns],
            trainval_label,
            cat_features=categorical_features,
        )
        refit_started = time.monotonic()
        refit_model.fit(refit_pool)
        refit_duration_seconds = time.monotonic() - refit_started
        refit_block = {
            "mode": args.refit,
            "rows": int(len(trainval)),
            "range": [
                str(trainval["date"].min().date()),
                str(trainval["date"].max().date()),
            ],
            "iterations": int(refit_trees),
            "iterations_rule": (
                "round((best_iteration + 1) * n_trainval / n_train)"
                if args.refit == "trainval-scaled"
                else "best_iteration + 1"
            ),
            "early_stopping_rounds": None,
            "fit_duration_seconds": refit_duration_seconds,
            "saved_model": "model.cbm",
        }
        fit_components = set(trainval["component"].unique())

    # the scored/saved model is the refit when one was requested, else the
    # selection fit (identical to the canonical protocol)
    scored_model = refit_model if refit_model is not None else model

    # --- one-shot test scoring after the model is frozen ---------------------------
    # score.py's builder (shared with the serving path) computes the
    # week-ahead-legal baselines and all error columns on the test rows;
    # loss/transform postprocessing (loss ablation) restores the sold scale first;
    # the scored model is the refit when one was requested, else the
    # selection fit (refit and rolling-retraining study). quantile-forecast study: a multi-output (MultiQuantile) model
    # additionally gets the CQR calibration columns (train.py writes the
    # quantiles.csv sidecar so the serving run needs no separate
    # score.py invocation; a rescore regenerates both files deterministically).
    q_table = None
    cqr_stats = None
    if is_multiquantile(loss_function):
        t, q_table, cqr_stats = build_quantile_test_frame(
            df,
            scored_model,
            feature_columns,
            categorical_features,
            loss_function=loss_function,
            target_transform=target_transform,
        )
    else:
        t = build_test_frame(
            df,
            scored_model,
            feature_columns,
            categorical_features,
            loss_function=loss_function,
            target_transform=target_transform,
        )

    # --- outputs -------------------------------------------------------------------
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.cbm"
    scored_model.save_model(str(model_path))

    pred_path = model_dir / "predictions.csv"
    dump_predictions(t, pred_path)
    quantiles_path = None
    if q_table is not None:
        from gbquant import dump_cqr_q, dump_quantiles

        quantiles_path = model_dir / "quantiles.csv"
        dump_quantiles(t, quantiles_path, parse_alphas(loss_function))
        dump_cqr_q(q_table, model_dir / "cqr_q.csv")

    # seen_in_fit sidecar (train ∪ validation components) — refit and rolling-retraining study stage 1.
    # A predictions.csv *column* would break report.py's fixed column
    # contract, so this rides along as a sidecar keyed by the same join
    # columns. Only refit runs write it (canonical dirs stay untouched).
    if refit_block is not None:
        side = t[["date", "location", "component"]].copy()
        side["seen_in_fit"] = t["component"].isin(fit_components)
        side = side.sort_values(["date", "location", "component"], kind="stable")
        side["date"] = side["date"].dt.strftime("%Y-%m-%d")
        side.to_csv(model_dir / "seen_in_fit.csv", index=False)

    # --- run.json: provenance + training count + timing + feature importance ------
    finished_utc = datetime.now(timezone.utc)
    commit, dirty = git_info()
    importances = scored_model.get_feature_importance()
    feat_imp = sorted(zip(feature_columns, importances.tolist()), key=lambda kv: -kv[1])

    run_block = {
        "started_utc": started_utc.isoformat(),
        "finished_utc": finished_utc.isoformat(),
        "duration_seconds": (finished_utc - started_utc).total_seconds(),
    }
    run = {
        "iteration": iteration,
        # ablation-only knob (component-history and embedding-prior studies): recorded only when passed, so
        # canonical runs keep a bit-identical run.json
        **({"variant": args.variant} if args.variant is not None else {}),
        "features_path": repo_rel(features_path),
        # opt-in: omitted entirely when the registry declares no artifacts
        # (iterations without an artifact join), so their run.json output is
        # unchanged
        **({"input_artifacts": input_artifacts} if input_artifacts else {}),
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "protocol": {
            "splits": {
                name: {
                    "window": [lo, hi],
                    "rows": int(len(splits[name])),
                    "range": [
                        str(splits[name]["date"].min().date()),
                        str(splits[name]["date"].max().date()),
                    ],
                }
                for name, lo, hi in SPLITS
            },
            "rows_outside_windows": int(len(excluded)),
            "rows_outside_windows_range": (
                [
                    str(excluded["date"].min().date()),
                    str(excluded["date"].max().date()),
                ]
                if not excluded.empty
                else None
            ),
        },
        "hyperparameters": {
            "loss_function": loss_function,
            "iterations": iterations_requested,
            "learning_rate": config["learning_rate"],
            "depth": config["depth"],
            "random_seed": random_seed,
            "early_stopping_rounds": config["early_stopping_rounds"],
            "task_type": "CPU",
            "thread_count": 10,
            "allow_writing_files": False,
            # loss ablation/C overrides (recorded only when non-default, so canonical
            # run.json files stay bit-identical; missing key = default):
            # eval_metric / target_transform come from the effective package
            # (config or flag), further tuned keys from the config
            **({"eval_metric": eval_metric} if eval_metric is not None else {}),
            **({"target_transform": target_transform}
               if target_transform != "none" else {}),
            # quantile-forecast study: the alpha set of the MultiQuantile loss (explicit list;
            # the loss_function string above encodes it as well)
            **({"alphas": [float(a) for a in alphas]}
               if alphas is not None else {}),
        },
        # quantile-forecast study: quantile/CQR provenance (multiquantile runs only)
        **({
            "quantiles": {
                "alphas": [float(a) for a in alphas],
                "rearrangement": "per-row ascending sort (monotone); "
                                 "crossed rows counted in the sidecar",
                "sidecar": "quantiles.csv (date, location, component, p10, "
                           "p50, p90, p10_cqr, p90_cqr, + stratified CQR "
                           "and crossed flag)",
                "cqr": cqr_stats,
            }
        } if cqr_stats is not None else {}),
        # the resolved config name + its full dict, recorded
        # for every run — since the default promotion a missing block can no
        # longer identify the default (artifacts from before the v2 promotion without a block
        # were trained under the then-default v1 and stay readable that way)
        "config": {"name": config_name, "params": config},
        "training": {
            # top-level keys keep their canonical meaning: they describe the
            # selection fit. Refit runs add the two sub-blocks below so both
            # fits (and their row counts) are recorded — refit and rolling-retraining study stage 1.
            "iterations_requested": iterations_requested,
            "trees_trained": trees_trained,
            "best_iteration": best_iteration,
            "best_iteration_trees": best_iteration + 1,
            "early_stopping_used": trees_trained < iterations_requested,
            **(
                {
                    "selection_fit": {
                        "rows": int(len(train)),
                        "range": [
                            str(train["date"].min().date()),
                            str(train["date"].max().date()),
                        ],
                        "iterations_requested": iterations_requested,
                        "trees_trained": trees_trained,
                        "best_iteration": best_iteration,
                        "best_iteration_trees": best_iteration + 1,
                        "early_stopping_used": trees_trained < iterations_requested,
                        "fit_duration_seconds": fit_duration_seconds,
                    },
                    "refit": refit_block,
                }
                if refit_block is not None
                else {}
            ),
        },
        "timing": {
            "fit_duration_seconds": fit_duration_seconds,
            "trees_per_second": trees_trained / fit_duration_seconds
            if fit_duration_seconds > 0
            else None,
            "run": run_block,
        },
        "validation": {
            "rows": int(len(valid)),
            "best_iteration_rmse": validation_rmse(model),
            # loss ablation: selection metric — original-scale validation MAE at the
            # best iteration (added only when an ablation override is active,
            # so canonical run.json files stay bit-identical)
            **({"best_iteration_validation_mae": round(
                    validation_mae_sold_scale(
                        model, valid, feature_columns, categorical_features,
                        loss_function, target_transform,
                    ), 6)
               } if (eval_metric is not None
                     or target_transform != "none") else {}),
        },
        "feature_importance": {name: round(val, 4) for name, val in feat_imp},
        "model_size_bytes": int(model_path.stat().st_size),
        "model_path": repo_rel(model_path),
        "predictions_path": repo_rel(pred_path),
        # quantile-forecast study: sidecar path (multiquantile runs only)
        **({"quantiles_path": repo_rel(quantiles_path)}
           if quantiles_path is not None else {}),
        "provenance": {
            "git_commit": commit,
            "git_dirty": dirty,
            "python_version": platform.python_version(),
            "catboost_version": getattr(catboost, "__version__", None),
            "platform": platform.platform(),
        },
    }
    run_path = model_dir / "run.json"
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)

    print(f"\nmodel:        {model_path}")
    print(f"run:          {run_path}")
    print(f"predictions:  {pred_path}")
    if quantiles_path is not None:
        print(f"quantiles:    {quantiles_path}")
        print(
            f"crossing rate: {t['crossed'].mean():.2%}; CQR q level "
            f"{cqr_stats['q_level']}, {cqr_stats['empty_stratum_fallbacks']} "
            "empty-stratum fallbacks"
        )
    print(f"best iteration: {best_iteration}; trees trained: {trees_trained} "
          f"of {iterations_requested}")
    print(f"fit duration: {fit_duration_seconds:.1f}s "
          f"({run['timing']['trees_per_second']:.1f} trees/s)")
    if refit_block is not None:
        print(f"refit:         {refit_block['mode']} — {refit_block['rows']} rows, "
              f"{refit_block['iterations']} trees, "
              f"{refit_block['fit_duration_seconds']:.1f}s "
              f"(saved as model.cbm; seen_in_fit sidecar written)")
    print(f"test rows: {len(t)} ({t['component'].nunique()} components)")


if __name__ == "__main__":
    main()
