#!/usr/bin/env python3
"""Score a frozen gradient-boosting model on the protocol test split (serving path).

Usage (from the repo root):

    python3 src/gradient-boosting/score.py --iteration 1
    python3 src/gradient-boosting/score.py --iteration 2 \\
        --features data/features/gradient-boosting/iter2.csv \\
        --model-dir data/models/gradient-boosting/iter2

Loads the frozen ``model.cbm`` from the iteration's model dir plus the
iteration's feature table, scores the protocol test split, and (re)writes
``predictions.csv`` next to the model — no retraining. ``train.py`` calls the
same builders (:func:`build_test_frame`, :func:`dump_predictions`) after
fitting, so a train-time and a regenerated ``predictions.csv`` are identical
for the same model and feature table.

Ablation models (loss ablation):
run.json in the model dir records the training overrides ``loss_function`` /
``target_transform``; this script reads them so the served predictions are on
the sold scale — ``log1p`` models are back-transformed with ``expm1``,
``sqrt`` models with ``y²``, and
Poisson/Tweedie predictions are verified to be on the response scale (with an
assertion: predictions >= 0 and the mean prediction within x2 of the mean of
``sold``). Old model dirs without these keys mean the default settings
(RMSE, no transform) and keep working.

**Iteration 5** (the scoring-layer calibration iteration) is special: it reuses
iter3's frozen feature table and ``model.cbm`` (no retrain, no new model
inputs) and applies the per-component multiplicative calibration
(:mod:`gbcal`) to the model's predictions before writing
``data/models/gradient-boosting/iter5/predictions.csv`` — same column
contract, same test rows, B1/B2 baselines bit-identical to iter3's (they
stay uncalibrated by decision). Extra artifacts: ``calibration_factors.csv``
(per cutoff x component) and a calibration ``run.json`` (provenance; no
training block). The ladder therefore treats iteration 5 like any other row.

The same scoring layer produces a **future candidate model's calibration
refit as its own scoring-layer ladder row** (ADR 0002): the trained row keeps
its raw ``predictions.csv``, and ``score.py --iteration 5 --base-iteration N``
writes the calibrated scoring to ``iterN-calibrated/`` with the
pre-registered form v2 (frozen iter5 rows keep the uncapped form).
The row pairs against its base model ``iterN`` (``compare.py --suffix
-calibrated``), so the paired delta isolates the calibration on identical
test rows — no retraining, no second test scoring of any model.

``predictions.csv`` is the canonical raw artifact of the ladder: one row per test prediction,
including the week-ahead-legal baselines B1 (naive same-weekday, cutoff-mean
fallback) and B2 (component cutoff-mean) and all derived error columns.
Every report/aggregate (report.py, compare.py) is a pure function of this
file — the model itself never needs to be loaded again.

Protocol (frozen split windows, see ``SPLITS``): only rows in the test
window are scored; rows outside the windows remain legal history for the
cutoff-known means (everything dated <= cutoff is known at prediction time).
"""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from features import get_feature_set, iteration_key, iteration_key
from gbcal import (
    BASE_ITERATION,
    CALIBRATION_ITERATION,
    FACTOR_CAP,
    SHRINKAGE_K,
    WINDOW_MONTHS,
    apply_factors,
    compute_calibration,
)
from gbdata import REPO_ROOT, TARGET, resolve_role_columns
from gbquant import (
    is_multiquantile,
    parse_alphas,
    quantile_column_name,
    rearrange_rows,
)

# the frozen iteration-5 ladder row's calibration form, set explicitly:
# whatever the gbcal form defaults become for iteration 6+
# calibration refits, a rescore of
# iteration 5 reproduces its stored artifacts bit-identically — the ladder row
# is frozen (decided after execution)
ITER5_CALIBRATION_FORM = {"window_months": 6, "k": 10, "cap": None}

# frozen split windows (inclusive date ranges) — identical to the protocol in
# the naive-foundation iteration; train.py imports this
SPLITS = [
    ("seed", "2023-01-10", "2023-06-30"),
    ("train", "2023-07-01", "2025-06-30"),
    ("validation", "2025-07-01", "2025-12-24"),
    ("test", "2026-01-05", "2026-09-30"),
]

# week-ahead-legal baselines are evaluated on the same test rows:
# B1 naive same-weekday: same component on the same weekday in week W-1,
#    fallback component cutoff-mean -> global cutoff-mean;
# B2 component cutoff-mean: component's mean sold over data <= cutoff,
#    fallback global cutoff-mean.

# one row per test prediction; predictions.csv is the on-disk input for the
# derived report/compare layers — this column order is the contract
PREDICTION_COLUMNS = [
    "date", "cutoff", "location", "component", "weekday", "veg",
    "sold", "pred", "b1", "b2", "norm", "has_history", "seen_in_training",
    "err", "abs_err", "sq_err", "rel_err",
    "err_b1", "abs_err_b1", "sq_err_b1",
    "err_b2", "abs_err_b2", "sq_err_b2",
]


def assign_split(df: pd.DataFrame) -> pd.Series:
    """Assign each row to its protocol split ('none' for out-of-window rows)."""
    split = pd.Series("none", index=df.index, dtype="object")
    for name, lo, hi in SPLITS:
        mask = (df["date"] >= pd.Timestamp(lo)) & (df["date"] <= pd.Timestamp(hi))
        if split[mask].ne("none").any():
            raise SystemExit(f"split windows overlap at '{name}'")
        split[mask] = name
    return split


def cutoff_known_means(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row mean sold as of the row's knowledge cutoff (week-ahead legal).

    component_mean_asof — mean sold of the row's component over all rows
    dated <= cutoff(row); NaN if the component has no such history.
    global_mean_asof — mean sold over all rows dated <= cutoff(row).

    Rows sharing one cutoff share one "as of" state; the per-row "strictly
    earlier" statistics are frozen at the first row of each cutoff block and
    broadcast within it.
    """
    out = pd.DataFrame(index=df.index)

    # component level: block per (location, component, cutoff)
    d = df.sort_values(["location", "component", "date"], kind="stable")
    cutoff = d["cutoff"]
    group_change = pd.Series(False, index=d.index)
    for key in ("location", "component"):
        group_change |= d[key].ne(d[key].shift())
    starts = group_change | cutoff.ne(cutoff.shift())
    block = starts.cumsum()
    grp = d.groupby(["location", "component"], sort=False)
    sum_before = grp["sold"].cumsum() - d["sold"]
    cnt_before = grp.cumcount().astype("float64")

    def frozen(series: pd.Series) -> pd.Series:
        return series.where(starts).groupby(block).ffill()

    comp_mean = frozen(sum_before) / frozen(cnt_before)
    out["component_mean_asof"] = comp_mean

    # global level: block per cutoff
    d2 = df.sort_values("date", kind="stable")
    cutoff2 = d2["cutoff"]
    starts2 = cutoff2.ne(cutoff2.shift())
    block2 = starts2.cumsum()
    sum_before2 = d2["sold"].cumsum() - d2["sold"]
    cnt_before2 = pd.Series(np.arange(len(d2), dtype="float64"), index=d2.index)

    def frozen2(series: pd.Series) -> pd.Series:
        return series.where(starts2).groupby(block2).ffill()

    out["global_mean_asof"] = frozen2(sum_before2) / frozen2(cnt_before2)
    return out


def _response_scale_ok(y_pred, sold) -> bool:
    """Loss ablation scale check for log-link losses (Poisson/Tweedie):
    predictions >= 0 and the mean prediction within x2 of the mean of sold."""
    y = np.asarray(y_pred, dtype="float64")
    s = np.asarray(sold, dtype="float64")
    if (y < 0).any():
        return False
    if len(y) == 0 or s.mean() <= 0:
        return False
    ratio = y.mean() / s.mean()
    return 0.5 <= ratio <= 2.0


def predict_sold_scale(
    model,
    pool: Pool,
    sold,
    loss_function: str = "RMSE",
    target_transform: str = "none",
):
    """Model predictions on the sold (response) scale (loss ablation).

    - ``log1p`` models: back-transform with ``expm1`` (the fitting scale was
      ``log1p(sold)``);
    - ``sqrt`` models: back-transform with ``y²`` (the fitting scale
      was ``sqrt(sold)``; the model output is non-negative);
    - Poisson/Tweedie: verify ``model.predict()`` returns the response scale
      (catboost 1.2.10; see loss ablation step 2) — non-negative predictions with a
      mean within x2 of the mean of sold. If not, re-predict with
      ``prediction_type="Exponent"`` and re-verify; a hard abort if neither
      passes (an unexplained scale would silently corrupt every error column).
    - MultiQuantile (quantile-forecast study): the raw (n, k) predict matrix, columns in alpha
      order (verified shape); a ``log1p`` transform back-transforms the whole
      matrix — ``expm1`` is monotone, so quantiles map exactly;
    - everything else (RMSE/MAE/Quantile/Huber): the raw prediction.

    Defaults reproduce the previous behaviour exactly (bit-identical for
    canonical models).
    """
    if is_multiquantile(loss_function):
        y = np.asarray(model.predict(pool), dtype="float64")
        alphas = parse_alphas(loss_function)
        if y.ndim != 2 or y.shape[1] != len(alphas):
            raise SystemExit(
                f"MultiQuantile predict returned shape {y.shape}, expected "
                f"(n, {len(alphas)}) for {loss_function!r}"
            )
        if target_transform == "log1p":
            y = np.expm1(y)
        elif target_transform == "sqrt":
            # Fitting scale was sqrt(sold); the square is monotone on
            # the model's non-negative output, so quantiles map exactly
            y = np.square(y)
        return y
    if target_transform == "log1p":
        return np.expm1(np.asarray(model.predict(pool), dtype="float64"))
    if target_transform == "sqrt":
        return np.square(np.asarray(model.predict(pool), dtype="float64"))
    if loss_function.startswith(("Poisson", "Tweedie")):
        y_pred = np.asarray(model.predict(pool), dtype="float64")
        if _response_scale_ok(y_pred, sold):
            return y_pred
        # catboost may expose the raw log link score from predict(); the
        # documented response-scale prediction type is "Exponent"
        y_pred = np.asarray(
            model.predict(pool, prediction_type="Exponent"), dtype="float64"
        )
        if not _response_scale_ok(y_pred, sold):
            raise SystemExit(
                "Poisson/Tweedie prediction scale verification failed even "
                "with prediction_type='Exponent' (predictions not on the "
                "response scale: negative values or mean prediction outside "
                "x2 of the mean of sold) — refusing to score on a wrong scale"
            )
        return y_pred
    return model.predict(pool)


def build_test_frame(
    df: pd.DataFrame,
    model: CatBoostRegressor,
    feature_columns: list,
    categorical_features: list,
    loss_function: str = "RMSE",
    target_transform: str = "none",
) -> pd.DataFrame:
    """Score the protocol test split and return the enriched test frame.

    ``loss_function`` / ``target_transform`` (loss ablation, default = the
    protocol values) drive the prediction postprocessing in
    :func:`predict_sold_scale`; defaults reproduce the previous behaviour
    exactly.

    Takes the full feature-table ``df`` (dates parsed, categorical columns
    cast to str — see :func:`load_feature_table`) plus a fitted or loaded
    model, and returns the test rows with ``pred``/``b1``/``b2``/``norm``,
    all error columns, and ``seen_in_training`` (train components are the
    components of the train split). Baseline/fallback semantics are exactly
    those of the iteration-1 trainer: B1 = same-weekday lag with
    component-cutoff-mean -> global-cutoff-mean fallback, B2 = component
    cutoff-mean with the same fallback, norm = component cutoff-mean with
    the same fallback.
    """
    if "split" not in df.columns:
        df = df.copy()
        df["split"] = assign_split(df)

    test = df[df["split"] == "test"]
    if test.empty:
        raise SystemExit("empty split: test")

    test_pool = Pool(
        test[feature_columns], test[TARGET], cat_features=categorical_features
    )
    y_pred = predict_sold_scale(
        model, test_pool, test[TARGET], loss_function, target_transform
    )

    # quantile-forecast study: a multi-output (MultiQuantile) model predicts an (n, k) matrix;
    # pred = the P50 column (the contract), the sorted quantile columns and
    # the crossing flag ride along on the frame for the quantiles.csv sidecar
    # (dump_predictions drops everything outside PREDICTION_COLUMNS)
    test_quantiles = {}
    if np.asarray(y_pred).ndim == 2:
        alphas = parse_alphas(loss_function)
        sorted_m, crossed = rearrange_rows(y_pred)
        for j, alpha in enumerate(alphas):
            test_quantiles[quantile_column_name(alpha)] = sorted_m[:, j]
        test_quantiles["crossed"] = crossed
        y_pred = sorted_m[:, alphas.index(0.5)]

    # week-ahead-legal cutoff-known means (all data <= cutoff, incl. earlier
    # 2026 weeks for later test rows — known at prediction time)
    means = cutoff_known_means(df)
    normalizer = means["component_mean_asof"].fillna(means["global_mean_asof"])
    b1 = (
        df["sw_last_sold"]
        .fillna(means["component_mean_asof"])
        .fillna(means["global_mean_asof"])
    )
    b2 = means["component_mean_asof"].fillna(means["global_mean_asof"])

    t = test.copy()
    if test_quantiles:
        for col, values in test_quantiles.items():
            t[col] = values
    t["pred"] = y_pred
    t["b1"] = b1.loc[test.index]
    t["b2"] = b2.loc[test.index]
    t["norm"] = normalizer.loc[test.index]
    for name, col in (("pred", "err"), ("b1", "err_b1"), ("b2", "err_b2")):
        t[col] = t[name] - t[TARGET]
        t["abs_" + col] = t[col].abs()
        t["sq_" + col] = t[col] ** 2
    t["rel_err"] = t["abs_err"] / t["norm"]
    # same membership test as the seen/unseen reporting in report.py —
    # kept as a column for predictions.csv
    train_components = set(df.loc[df["split"] == "train", "component"].unique())
    t["seen_in_training"] = t["component"].isin(train_components)
    return t


def build_calibrated_test_frame(
    df: pd.DataFrame,
    model: CatBoostRegressor,
    feature_columns: list,
    categorical_features: list,
    form: dict = ITER5_CALIBRATION_FORM,
    loss_function: str = "RMSE",
    target_transform: str = "none",
) -> tuple:
    """Iteration-5 path: :func:`build_test_frame` + the calibration transform.

    The frozen model's raw test predictions are calibrated with the
    per-component factors fitted on the trailing 6-month windows
    (:mod:`gbcal` — closed form, cutoff-legal by construction, guarded by
    :func:`gbcal.assert_window_legal`), and the model's error columns are
    recomputed on the calibrated ``pred``. B1/B2/norm and the baseline error
    columns are untouched — bit-identical to the base iteration's
    ``predictions.csv`` (baselines stay uncalibrated by decision).

    Returns ``(t, factors, globals, stats)``; ``t`` carries an extra
    ``pred_raw`` column (the uncalibrated prediction) which
    :func:`dump_predictions` drops — it is not part of the output contract.
    """
    t = build_test_frame(
        df, model, feature_columns, categorical_features,
        loss_function=loss_function, target_transform=target_transform,
    )
    cutoffs = sorted(t["cutoff"].unique())
    if loss_function == "RMSE" and target_transform == "none":
        # canonical path (iter3 base): unchanged call, bit-identical rescore
        # (the form is passed explicitly so gbcal's iter6+ module defaults —
        # in particular the factor cap — can never touch an iter5 rescore)
        factors, globals_, stats = compute_calibration(
            df, model, feature_columns, categorical_features, cutoffs, **form
        )
    else:
        # loss ablation: the window predictions must be on the sold scale before the
        # sold/pred ratios are formed (log1p back-transform / log-link
        # verification — same postprocessing as the test frame)
        def _predict_sold_scale(frame: pd.DataFrame) -> np.ndarray:
            pool = Pool(
                frame[feature_columns], cat_features=categorical_features
            )
            return predict_sold_scale(
                model, pool, frame[TARGET], loss_function, target_transform
            )

        factors, globals_, stats = compute_calibration(
            df, model, feature_columns, categorical_features, cutoffs,
            predict=_predict_sold_scale, **form,
        )
    c = apply_factors(t, factors, globals_)
    t["pred_raw"] = t["pred"]
    t["pred"] = t["pred"] * c
    t["err"] = t["pred"] - t[TARGET]
    t["abs_err"] = t["err"].abs()
    t["sq_err"] = t["err"] ** 2
    t["rel_err"] = t["abs_err"] / t["norm"]
    return t, factors, globals_, stats


def build_quantile_test_frame(
    df: pd.DataFrame,
    model: CatBoostRegressor,
    feature_columns: list,
    categorical_features: list,
    loss_function: str,
    target_transform: str = "none",
) -> tuple:
    """Quantile-forecast study path: :func:`build_test_frame` (``pred`` = P50) + CQR columns.

    ``build_test_frame`` handles the (n, k) MultiQuantile matrix (P50 becomes
    ``pred``, the sorted quantile columns and the crossing flag ride along);
    this adds the CQR calibration (:mod:`gbquant`): the plain (global-q) and
    stratified (per-protocol-stratum) widened intervals as extra frame
    columns. ``dump_predictions`` keeps ``predictions.csv`` on the
    output contract; :func:`gbquant.dump_quantiles` writes the sidecar from the
    extras.

    Returns ``(t, q_table, stats)``.
    """
    from gbquant import attach_cqr, compute_cqr  # local: gbquant imports gbcal

    alphas = parse_alphas(loss_function)
    if "split" not in df.columns:
        df = df.copy()
        df["split"] = assign_split(df)
    t = build_test_frame(
        df, model, feature_columns, categorical_features,
        loss_function=loss_function, target_transform=target_transform,
    )

    def _predict_sold_scale(frame: pd.DataFrame) -> np.ndarray:
        pool = Pool(frame[feature_columns], cat_features=categorical_features)
        return predict_sold_scale(
            model, pool, frame[TARGET], loss_function, target_transform
        )

    q_table, stats = compute_cqr(
        df, model, feature_columns, categorical_features, alphas,
        sorted(t["cutoff"].unique()), predict=_predict_sold_scale,
    )
    t = attach_cqr(t, q_table, alphas)
    return t, q_table, stats


def dump_predictions(t: pd.DataFrame, path: Path) -> None:
    """Write one row per test prediction, sorted by (date, location, component).

    compare.py joins these files across iterations on
    (date, location, component), so the sort key is the join key. Floats are
    rounded to 6 decimals purely for file-size sanity.
    """
    out = t[PREDICTION_COLUMNS].sort_values(
        ["date", "location", "component"], kind="stable"
    ).copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["cutoff"] = out["cutoff"].dt.strftime("%Y-%m-%d")
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(6)
    out.to_csv(path, index=False)


def git_info() -> tuple:
    """(commit, dirty) of the worktree, or (None, None) if git is unavailable.

    Provenance only (same fallback semantics as train.py — a missing git
    binary must never crash scoring; train.py cannot be imported from here
    without a circular import).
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


def sha256_of(path: Path) -> str:
    """sha256 of a file (input-artifact provenance for run.json)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_rel(path: Path) -> str:
    """Path relative to the repo root, or the absolute path if outside it
    (same convention as train.py)."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_calibration_run(
    out_dir: Path,
    features_path: Path,
    model_path: Path,
    feature_columns: list,
    categorical_features: list,
    globals_: dict,
    stats: dict,
    form: dict = ITER5_CALIBRATION_FORM,
    base_iteration: int = BASE_ITERATION,
    ladder_row: str = "",
) -> Path:
    """run.json for the calibration iteration (provenance; no training).

    compare.py tolerates the absent ``training`` / ``timing`` blocks (the
    ladder's provenance cells stay empty) — iteration 5 has no training run
    by construction: the frozen base model is reused as-is.

    ``ladder_row`` is the model-dir name the row landed in (``iter5``,
    ``iter5-v2``, or a future refit's ``iter<N>-calibrated``); ``iteration``
    stays the calibration scoring-layer registry key (5) either way.
    """
    started = datetime.now(timezone.utc)
    commit, dirty = git_info()
    import catboost

    # the base model's config provenance: every run trained
    # since the config block was added records its resolved config in the base run.json's
    # top-level "config" block; a missing block is an older canonical
    # artifact trained under the then-default config v1
    base_config_name = "v1"
    base_run_path = model_path.parent / "run.json"
    if base_run_path.is_file():
        try:
            with open(base_run_path, encoding="utf-8") as f:
                base_run = json.load(f)
            name = (base_run.get("config") or {}).get("name")
            if name:
                base_config_name = str(name)
        except (OSError, json.JSONDecodeError):
            pass

    run = {
        "iteration": CALIBRATION_ITERATION,
        "ladder_row": ladder_row or out_dir.name,
        "kind": "scoring-layer calibration (no training: the frozen "
                "base-iteration model is reused as-is)",
        "base_iteration": base_iteration,
        "base_config": base_config_name,
        "features_path": repo_rel(features_path),
        "model_path": repo_rel(model_path),
        "input_artifacts": {
            "features_sha256": sha256_of(features_path),
            "model_sha256": sha256_of(model_path),
        },
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "calibration": {
            "form": "per-component multiplicative factor c_k: weighted "
                    "median of sold/pred with weights pred, shrunk toward the "
                    "global factor",
            "shrinkage_k": form["k"],
            "shrinkage_form": "s = n/(n+K); c_k = s*c_raw + (1-s)*c_global",
            "factor_cap": list(form["cap"]) if form["cap"] else None,
            "window_months": form["window_months"],
            "window_rule": f"per distinct test cutoff: cutoff - "
                           f"{form['window_months']} months < date <= cutoff "
                           "(trailing refit; fitting rows are "
                           "the frozen model's own predictions on those rows)",
            "factor_cap_note": "cap applied to the shrunk per-component "
                               "factor after shrinkage; the global factor / "
                               "fallback path is never capped",
            "fallback": "components without support in a cutoff's window "
                        "use that cutoff's global factor",
            "guard": "assert_window_legal: no fitting row dated after its "
                     "cutoff — never fitted on test targets",
            "global_factors": {
                cutoff.date().isoformat(): round(float(c), 6)
                for cutoff, c in sorted(globals_.items())
            },
            "stats": stats,
        },
        "provenance": {
            "git_commit": commit,
            "git_dirty": dirty,
            "python_version": platform.python_version(),
            "catboost_version": getattr(catboost, "__version__", None),
            "platform": platform.platform(),
            "written_utc": started.isoformat(),
        },
    }
    run_path = out_dir / "run.json"
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)
    return run_path


def load_run_hyperparameters(model_dir: Path) -> dict:
    """hyperparameters block of a model dir's run.json ({} if absent).

    Loss ablation serving semantics: a missing file (old model dirs) or missing
    keys mean the default settings — RMSE loss, no target transform — so
    every existing model dir keeps scoring exactly as before.
    """
    run_path = model_dir / "run.json"
    if not run_path.is_file():
        return {}
    try:
        with open(run_path, encoding="utf-8") as f:
            run = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read {run_path}: {exc}")
    hp = run.get("hyperparameters")
    return hp if isinstance(hp, dict) else {}


# the calibration form for iter6+ refits = gbcal's module
# defaults: trailing 6-month window,
# K = 10, shrunk factor capped to [0.5, 2.0]. A self-calibrated trained row
# (score.py --calibrate, e.g. iter4-v2) scores with THIS form — unlike the
# frozen iter5 rows, which use ITER5_CALIBRATION_FORM (no cap).
FORM_V2 = {"window_months": WINDOW_MONTHS, "k": SHRINKAGE_K, "cap": FACTOR_CAP}

# bases whose calibration ladder row is already frozen and never re-graded:
# 3 = iter5 (v1 ladder), 2 = iter5-v2 (v2 ladder). Both keep the iter5
# form so a rescore stays bit-identical; every other base is a future refit
# (iter6+) and scores with form v2 (ADR 0002).
FROZEN_CALIBRATION_BASES = (BASE_ITERATION, 2)


def calibration_form_for_base(base) -> dict:
    """Calibration form of a scoring-layer row on top of ``base``.

    The completed iter5 rows are frozen to the iter5 form (uncapped);
    a future candidate model gets its own refit under
    form v2. ADR 0002: calibration lands as its own scoring-layer ladder
    row, never inside the trained row's canonical scoring.
    """
    if base in FROZEN_CALIBRATION_BASES:
        return dict(ITER5_CALIBRATION_FORM)
    return dict(FORM_V2)


def default_calibration_row(iteration, base) -> str:
    """Default ladder-row dir name of a calibration scoring of ``base``.

    - base 3 (iter5, v1 ladder)      -> ``iter<iteration>`` (``iter5``);
    - base 2 (iter5-v2, v2 ladder)   -> ``iter<iteration>-v2``;
    - any future base (iter6+)       -> ``iter<base>-calibrated`` (ADR 0002).

    A frozen base maps to its historical dir on purpose (a rescore
    reproduces the executed row bit-identically); a **future** base never
    defaults into a frozen row — a refit invoked without ``--out-dir`` must
    not destroy executed artifacts.
    """
    if base == BASE_ITERATION:
        return f"iter{iteration}"
    if base == 2:
        return f"iter{iteration}-v2"
    return f"iter{base}-calibrated"


def self_calibrate(args, model_dir: Path, features_path: Path, df: pd.DataFrame,
                   model, feature_set: dict, loss_function: str,
                   target_transform: str, pred_path: Path) -> None:
    """Self-calibrated scoring of a trained iteration (``--calibrate``).

    For a ladder row whose canonical scoring is calibrated on top of its
    own trained model (iter4-v2 — user decision: calibrated-as-canonical, form v2): scores the
    frozen model on its own feature table, preserves the raw scoring as the
    ``predictions_raw.csv`` sidecar (the uncalibrated attribution pair),
    then applies the model's own calibration refit (form v2 = gbcal module
    defaults) and rewrites ``predictions.csv`` calibrated. The existing
    run.json gains a ``calibration`` block and ``calibrated: true`` (all
    training provenance keys are preserved); optionally records
    ``ladder_paired_base`` — the ladder row the canonical scoring is paired
    against in compare.py (e.g. 5 for iter4-v2, which is based on iter5-v2).

    Deterministic: closed-form factors + frozen model — a re-run
    reproduces predictions.csv / predictions_raw.csv /
    calibration_factors.csv bit-identically.
    """
    if is_multiquantile(loss_function):
        raise SystemExit(
            "--calibrate is not defined for multiquantile models (the "
            "calibration multiplies a scalar pred)"
        )

    # Role-aware column lists for this served frame (same resolver as
    # train.py), so a role-bearing table is scored with the trained features.
    feature_columns, categorical_features = resolve_role_columns(
        feature_set["columns"], feature_set["categorical"], df
    )

    # the raw scoring first: the uncalibrated attribution sidecar
    t_raw = build_test_frame(
        df, model, feature_columns, categorical_features,
        loss_function=loss_function, target_transform=target_transform,
    )
    raw_path = model_dir / "predictions_raw.csv"
    dump_predictions(t_raw, raw_path)

    t, factors, globals_, stats = build_calibrated_test_frame(
        df, model, feature_columns, categorical_features,
        form=dict(FORM_V2),
        loss_function=loss_function, target_transform=target_transform,
    )
    dump_predictions(t, pred_path)

    factors_path = model_dir / "calibration_factors.csv"
    out_factors = factors.copy()
    out_factors["cutoff"] = out_factors["cutoff"].dt.strftime("%Y-%m-%d")
    for col in ("c_raw", "c_shrunk"):
        out_factors[col] = out_factors[col].round(6)
    out_factors.to_csv(factors_path, index=False)

    # update (not replace) the training run.json: provenance of the
    # canonical calibrated scoring, pairing base for compare.py
    run_path = model_dir / "run.json"
    with open(run_path, encoding="utf-8") as f:
        run = json.load(f)
    run["calibrated"] = True
    run["calibration"] = {
        "form": "per-component multiplicative factor c_k: weighted median "
                "of sold/pred with weights pred, shrunk toward the global "
                "factor (self-calibrated scoring of this iteration's own "
                "model; form v2 — the pre-registered iter6+ refit form)",
        "shrinkage_k": FORM_V2["k"],
        "shrinkage_form": "s = n/(n+K); c_k = s*c_raw + (1-s)*c_global",
        "factor_cap": list(FORM_V2["cap"]),
        "window_months": FORM_V2["window_months"],
        "window_rule": f"per distinct test cutoff: cutoff - "
                       f"{FORM_V2['window_months']} months < date <= cutoff "
                       "(fitting rows are this model's own cutoff-relative "
                       "predictions on those rows)",
        "fallback": "components without support in a cutoff's window use "
                    "that cutoff's global factor",
        "raw_sidecar": "predictions_raw.csv (the uncalibrated scoring; "
                       "pairs against the uncalibrated base rows)",
        "stats": stats,
        "global_factors": {
            cutoff.date().isoformat(): round(float(c), 6)
            for cutoff, c in sorted(globals_.items())
        },
        "written_utc": datetime.now(timezone.utc).isoformat(),
    }
    if getattr(args, "ladder_paired_base", None) is not None:
        run["ladder_paired_base"] = args.ladder_paired_base
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)

    raw = t["pred_raw"].to_numpy(dtype="float64")
    cal = t["pred"].to_numpy(dtype="float64")
    print(f"model:        {model_dir / 'model.cbm'}")
    print(f"features:     {features_path}")
    print(f"predictions:  {pred_path} (calibrated, form v2: window "
          f"{FORM_V2['window_months']}, K {FORM_V2['k']}, cap "
          f"{list(FORM_V2['cap'])})")
    print(f"raw sidecar:  {raw_path}")
    print(f"factors:      {factors_path}")
    print(f"run:          {run_path} (calibration block added)")
    print(
        f"calibration:  {stats['n_factors']} component factors over "
        f"{stats['n_cutoffs']} cutoffs, {stats['excluded_pred_leq0_rows']} "
        "rows excluded (pred <= 0)"
    )
    print(
        f"test rows:    {len(t)} ({t['component'].nunique()} components); "
        f"pred mean {raw.mean():.3f} -> {cal.mean():.3f}"
    )


def score_calibration(args, feature_set: dict) -> None:
    """Iteration-5 main: frozen base model + calibrated test predictions.

    Paths default to the frozen base iteration (feature table + model.cbm);
    outputs go to the calibration iteration's own model dir so report.py /
    compare.py treat it like any ladder row. ``--base-iteration`` re-points
    the calibration at another frozen base (its feature-set registry entry,
    feature table and model dir) — e.g. base 2 + the config-v2 model dir
    iter2-v2 for the re-based calibration row; the base iteration is
    recorded in run.json and drives compare.py's paired delta.
    """
    iteration = args.iteration
    base = getattr(args, "base_iteration", None) or BASE_ITERATION
    features_path = (
        Path(args.features)
        if args.features is not None
        else REPO_ROOT / f"data/features/gradient-boosting/iter{base}.csv"
    )
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path
    model_dir = (
        Path(args.model_dir)
        if args.model_dir is not None
        else REPO_ROOT / f"data/models/gradient-boosting/iter{base}"
    )
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else REPO_ROOT
        / "data/models/gradient-boosting"
        / default_calibration_row(iteration, base)
    )
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    model_path = model_dir / "model.cbm"
    model = CatBoostRegressor()
    model.load_model(str(model_path))

    # loss ablation: the base model may be a loss/target-transform ablation model —
    # its run.json records the overrides that restore the sold scale (missing
    # keys = default settings, so the canonical iter3 base stays bit-identical)
    hp = load_run_hyperparameters(model_dir)
    loss_function = hp.get("loss_function", "RMSE")
    target_transform = hp.get("target_transform", "none")

    df = load_feature_table(features_path, feature_set["categorical"])
    # Same role-aware resolution as train.py / the plain scoring path.
    feature_columns, categorical_features = resolve_role_columns(
        feature_set["columns"], feature_set["categorical"], df
    )
    # frozen iter5 rows keep the iter5 form; a future refit (iter6+)
    # scores with form v2 (ADR 0002)
    form = calibration_form_for_base(base)
    t, factors, globals_, stats = build_calibrated_test_frame(
        df, model, feature_columns, categorical_features, form,
        loss_function=loss_function, target_transform=target_transform,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"
    dump_predictions(t, pred_path)

    factors_path = out_dir / "calibration_factors.csv"
    out_factors = factors.copy()
    out_factors["cutoff"] = out_factors["cutoff"].dt.strftime("%Y-%m-%d")
    for col in ("c_raw", "c_shrunk"):
        out_factors[col] = out_factors[col].round(6)
    out_factors.to_csv(factors_path, index=False)

    run_path = write_calibration_run(
        out_dir,
        features_path,
        model_path,
        feature_columns,
        categorical_features,
        globals_,
        stats,
        form,
        base_iteration=base,
        ladder_row=out_dir.name,
    )

    raw = t["pred_raw"].to_numpy(dtype="float64")
    cal = t["pred"].to_numpy(dtype="float64")
    print(f"model:        {model_path} (frozen iter{base})")
    print(f"features:     {features_path}")
    print(f"predictions:  {pred_path}")
    print(f"factors:      {factors_path}")
    print(f"run:          {run_path}")
    print(
        f"form:         window {form['window_months']} months, K "
        f"{form['k']}, cap {list(form['cap']) if form['cap'] else None}"
    )
    print(
        f"calibration:  {stats['n_factors']} component factors over "
        f"{stats['n_cutoffs']} cutoffs, {stats['excluded_pred_leq0_rows']} "
        "rows excluded (pred <= 0)"
    )
    print(
        f"test rows:    {len(t)} ({t['component'].nunique()} components); "
        f"pred mean {raw.mean():.3f} -> {cal.mean():.3f}"
    )


def load_feature_table(path: Path, categorical_features: list) -> pd.DataFrame:
    """Load a feature table CSV with dates parsed and cats cast to str."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["cutoff"] = pd.to_datetime(df["cutoff"])
    # pandas 3 keeps NaN in the new str dtype; CatBoost requires string cats.
    for col in categorical_features:
        df[col] = df[col].fillna("").astype("object").astype(str)
    return df


def main() -> None:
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
        help="model dir holding model.cbm; predictions.csv is written there "
        "(default: data/models/gradient-boosting/iter<iteration>; for the "
        "calibration iteration: the frozen base iteration's dir)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="calibration iteration only: output dir for predictions.csv / "
        "calibration_factors.csv / run.json. Default by base iteration: "
        "iter5 (base 3), iter5-v2 (base 2), iter<base>-calibrated for a "
        "future refit (ADR 0002) — never overwrites a frozen row",
    )
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="self-calibrated canonical scoring of a trained iteration "
             "(e.g. iter4-v2): scores the frozen model on its own feature "
             "table, writes the raw scoring to predictions_raw.csv, then "
             "applies the model's own calibration refit (form v2 = gbcal "
             "module defaults) and rewrites predictions.csv calibrated; the "
             "training run.json gains a calibration block",
    )
    ap.add_argument(
        "--ladder-paired-base",
        type=iteration_key,
        default=None,
        help="with --calibrate: record the ladder row this iteration's "
             "canonical scoring is paired against in compare.py (recorded "
             "in run.json as ladder_paired_base; e.g. 5 for iter4-v2, "
             "which is based on iter5-v2)",
    )
    ap.add_argument(
        "--base-iteration",
        type=int,
        default=None,
        help="calibration iteration only: the frozen base iteration whose "
        "feature-set entry / feature table / model.cbm are reused "
        "(default: 3, the canonical iter5 base; e.g. 2 re-bases the "
        "calibration onto iter2 — pair with --model-dir/--features/--out-dir "
        "overrides, recorded in run.json as base_iteration). Bases 3 and 2 "
        "are the frozen iter5 rows (iter5 form); any other base is "
        "a future refit (iter6+) scored with form v2 "
        "into iter<base>-calibrated (ADR 0002)",
    )
    args = ap.parse_args()

    iteration = args.iteration

    if iteration == CALIBRATION_ITERATION:
        # the calibration reuses the frozen BASE iteration's feature table
        # and model, so the feature-set registry entry must be the base's
        # (entry 5 merely mirrors it for the canonical base 3)
        base = args.base_iteration or BASE_ITERATION
        score_calibration(args, get_feature_set(base))
        return

    feature_set = get_feature_set(iteration)

    features_path = (
        Path(args.features)
        if args.features is not None
        else REPO_ROOT / f"data/features/gradient-boosting/iter{iteration}.csv"
    )
    if not features_path.is_absolute():
        features_path = REPO_ROOT / features_path
    model_dir = (
        Path(args.model_dir)
        if args.model_dir is not None
        else REPO_ROOT / f"data/models/gradient-boosting/iter{iteration}"
    )
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir

    model_path = model_dir / "model.cbm"
    model = CatBoostRegressor()
    model.load_model(str(model_path))

    # loss ablation: apply the run.json-recorded target semantics (log1p -> expm1,
    # log-link scale verification); missing keys = default settings, so old
    # model dirs keep working unchanged
    hp = load_run_hyperparameters(model_dir)
    loss_function = hp.get("loss_function", "RMSE")
    target_transform = hp.get("target_transform", "none")

    df = load_feature_table(features_path, feature_set["categorical"])
    # Detect the optional ``role`` column on the served frame and append
    # it to the feature/categorical lists — the same resolver train.py uses, so
    # an arm (c)/(d) model is scored with exactly the features it trained on.
    feature_columns, categorical_features = resolve_role_columns(
        feature_set["columns"], feature_set["categorical"], df
    )
    pred_path = model_dir / "predictions.csv"
    if is_multiquantile(loss_function):
        # quantile-forecast study: multi-output model — contract predictions.csv (pred = P50)
        # plus the quantiles.csv sidecar and the cqr_q.csv provenance
        from gbquant import dump_cqr_q, dump_quantiles

        t, q_table, cqr_stats = build_quantile_test_frame(
            df, model, feature_columns, categorical_features,
            loss_function=loss_function, target_transform=target_transform,
        )
        dump_predictions(t, pred_path)
        quantiles_path = model_dir / "quantiles.csv"
        dump_quantiles(t, quantiles_path, parse_alphas(loss_function))
        dump_cqr_q(q_table, model_dir / "cqr_q.csv")

        print(f"model:        {model_path}")
        print(f"features:     {features_path}")
        print(f"predictions:  {pred_path}")
        print(f"quantiles:    {quantiles_path}")
        print(f"cqr_q:        {model_dir / 'cqr_q.csv'}")
        print(
            f"test rows:    {len(t)} ({t['component'].nunique()} components); "
            f"crossing rate {t['crossed'].mean():.2%}; "
            f"CQR q level {cqr_stats['q_level']}, "
            f"{cqr_stats['empty_stratum_fallbacks']} empty-stratum fallbacks"
        )
        return

    if args.calibrate:
        self_calibrate(
            args, model_dir, features_path, df, model, feature_set,
            loss_function, target_transform, pred_path,
        )
        return

    t = build_test_frame(
        df, model, feature_columns, categorical_features,
        loss_function=loss_function, target_transform=target_transform,
    )

    dump_predictions(t, pred_path)

    print(f"model:        {model_path}")
    print(f"features:     {features_path}")
    print(f"predictions:  {pred_path}")
    print(f"test rows:    {len(t)} ({t['component'].nunique()} components)")


if __name__ == "__main__":
    main()
