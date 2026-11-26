#!/usr/bin/env python3
"""Hyperparameter search for config v2 (ablation tool, NOT a ladder row).

Usage (from the repo root, on the training host; this
is the catboost#3126 deadlock reproducer, so run it under
``taskset -c 5-9,15-19`` and the shared fit lock):

    taskset -c 5-9,15-19 .venv/bin/python src/gradient-boosting/tune.py \\
        --iteration 3 --loss log1p --trials 80 --study data/tuning/v2.sqlite

    # stability refits after the study:
    taskset -c 5-9,15-19 .venv/bin/python src/gradient-boosting/tune.py \\
        --refit-stability --study data/tuning/v2.sqlite --top 5 --seeds 42 1 2

Tunes the CatBoost hyperparameters of the frozen protocol on the iteration-3
feature set (ladder reference) under **the winning loss from the loss ablation** (RMSE on
``log1p(sold)``, uniform early stopping on ``eval_metric=MAE``), producing
the values fixed as config **v2** in ``configs.py``.

Selection data — two temporal folds, never the test window (both are fully
<= 2025; the 2026 test window is scored only later, once, by the accepted
candidate):

| fold | fit                        | early stopping + score        |
|------|----------------------------|--------------------------------|
| F1   | 2023-07-01 .. 2024-12-31   | 2025-01-01 .. 2025-06-30       |
| F2   | 2023-07-01 .. 2025-06-30   | 2025-07-01 .. 2025-12-24       |

(F2 fit/score = the protocol train/validation windows.) Fold MAEs are
computed on the **original sold scale** (``expm1`` for log1p) — the same
selection metric as loss ablation. Objective = mean of the two fold MAEs. The
optional 0.5 x |F1-F2| stability penalty is **not** included
by default (``--stability-penalty`` enables it): with only two folds the
gap conflates genuine temporal drift (F2 scores a later, shifted window)
with config instability, the both-folds acceptance rule (the winner must
beat v1 on F1 *and* F2 individually) already guards against fold-specific
winners, and seed stability is judged separately by the top-trial refits.
The gap is logged for every trial either way.

Search space (exactly the hyperparameter re-baseline table): depth 4-10, learning_rate
0.02-0.2 (log), l2_leaf_reg 1-30 (log), random_strength 0.1-10 (log),
bootstrap Bayesian (bagging_temperature 0-3) or Bernoulli (subsample
0.6-1.0), one_hot_max_size {2,4,16,255}, border_count {128,254}, grow
policy SymmetricTree or Depthwise (min_data_in_leaf 1-100, log), iterations
capped at 5000 with early_stopping_rounds=200. Optuna TPE, fixed sampler
seed (42), ``n_jobs=1`` — one trial at a time.

Deadlock containment (catboost#3126, reproduced in exactly this kind of
tuning loop): every trial runs in a **forked child process** with a
per-trial timeout watchdog — a hang kills only that trial (marked TIMEOUT
in the CSV / FAIL in the study), never the study. The study state lives in
an SQLite storage under ``data/tuning/`` so an interrupted study resumes
where it stopped; every trial (and both v1 baselines) is also appended to a
CSV log with params, fold MAEs, best iteration and fit time.

Baselines: before the search, the v1 config is evaluated on both folds
under the tuning loss, twice — as in the v1 package (1500 iterations, early stopping
100) and with the study's iteration policy (5000/200) — so the acceptance
rule ("the winner beats v1 on both folds individually") can be checked from
the same run. Both land in the CSV with ``kind=baseline``.
"""

import argparse
import json
import multiprocessing as mp
import queue
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from configs import PLAN_C_TUNING_LOSS
from features import get_feature_set
from gbdata import REPO_ROOT, TARGET
from score import SPLITS, load_feature_table, predict_sold_scale

# the two temporal folds (hyperparameter re-baseline; both fully <= 2025 — the test window is
# never touched here). F2's windows equal the protocol train/validation
# windows (asserted against SPLITS at fold-build time).
FOLDS = {
    "F1": {
        "fit": ("2023-07-01", "2024-12-31"),
        "score": ("2025-01-01", "2025-06-30"),
    },
    "F2": {
        "fit": ("2023-07-01", "2025-06-30"),
        "score": ("2025-07-01", "2025-12-24"),
    },
}

# loss presets (loss ablation semantics; "log1p" is the confirmed winner and the
# hyperparameter re-baseline tuning loss). The eval metric is uniform across presets so tree
# selection never differs between loss variants.
LOSS_PRESETS = {
    "log1p": dict(PLAN_C_TUNING_LOSS),  # RMSE on log1p(sold), eval_metric=MAE
    "mae": {"loss_function": "MAE", "target_transform": "none",
            "eval_metric": "MAE"},  # the loss ablation's conservative fallback
    "rmse": {"loss_function": "RMSE", "target_transform": "none",
             "eval_metric": "MAE"},  # the loss ablation's control (eval-metric change only)
}

# study protocol
TRIAL_ITERATIONS = 5000       # iteration cap for every trial (hyperparameter re-baseline table)
TRIAL_EARLY_STOPPING = 200    # early_stopping_rounds for every trial
TRIAL_SEED = 42               # deterministic trials; seed stability is judged
                              # separately by the --refit-stability mode
SAMPLER_SEED = 42             # Optuna TPE sampler seed (fixed, reproducible)
STUDY_NAME = "plan-c-v2"
THREAD_COUNT = 10             # P-cores of the training host (catboost#3126); deterministic
WATCHDOG_TIMEOUT_S = 1800     # per-trial watchdog; kills a hung trial only

TRIALS_CSV_COLUMNS = [
    "kind", "trial", "seed", "datetime_utc", "state",
    "f1_mae", "f2_mae", "objective", "f1_f2_gap",
    "f1_best_iteration", "f2_best_iteration",
    "f1_fit_seconds", "f2_fit_seconds",
    "params",
]

# module-level fold data: built once in the parent, inherited read-only by
# every forked trial child (never pickled — the fork shares the pages)
_FOLD_DATA = None


# ---------------------------------------------------------------- folds ----
def build_folds(df: pd.DataFrame) -> dict:
    """F1/F2 fit+score frames from the feature table (date-window masks).

    The protocol windows are asserted against ``score.SPLITS`` so the F2 fold
    is provably the protocol train/validation pair, and every fold date is
    asserted <= 2025-12-24 — the test window can never leak into the search.
    """
    train_window = dict((name, (lo, hi)) for name, lo, hi in SPLITS)["train"]
    validation_window = dict((name, (lo, hi)) for name, lo, hi in SPLITS)["validation"]
    assert FOLDS["F2"]["fit"] == train_window, "F2 fit window must equal the protocol train window"
    assert FOLDS["F2"]["score"] == validation_window, "F2 score window must equal the protocol validation window"
    folds = {}
    for name, spec in FOLDS.items():
        fit_lo, fit_hi = (pd.Timestamp(x) for x in spec["fit"])
        score_lo, score_hi = (pd.Timestamp(x) for x in spec["score"])
        fit = df[(df["date"] >= fit_lo) & (df["date"] <= fit_hi)]
        score = df[(df["date"] >= score_lo) & (df["date"] <= score_hi)]
        if fit.empty or score.empty:
            raise SystemExit(f"empty fold split: {name}")
        if not (fit["date"] < score_lo).all():
            raise SystemExit(f"fold {name}: score window must lie after the fit window")
        # the folds must never see the test window (hyperparameter re-baseline: tuning data is
        # fully <= 2025; the 2026 rows in the table are excluded by the masks)
        for part, frame in (("fit", fit), ("score", score)):
            if (frame["date"] > pd.Timestamp("2025-12-24")).any():
                raise SystemExit(
                    f"fold {name} {part} window leaks rows after 2025-12-24 "
                    "— the hyperparameter re-baseline folds must never see the test window"
                )
        folds[name] = {"fit": fit, "score": score}
    return folds


# ------------------------------------------------------------- fits --------
def catboost_params(search_params: dict, loss_preset: dict,
                    iterations: int, early_stopping_rounds: int,
                    random_seed: int) -> dict:
    """Full CatBoostRegressor params for one (search params, loss) fit."""
    p = {
        "loss_function": loss_preset["loss_function"],
        "eval_metric": loss_preset["eval_metric"],
        "iterations": iterations,
        "early_stopping_rounds": early_stopping_rounds,
        "random_seed": random_seed,
        "thread_count": THREAD_COUNT,
        "allow_writing_files": False,
        "verbose": False,
        "depth": search_params["depth"],
        "learning_rate": search_params["learning_rate"],
        "l2_leaf_reg": search_params["l2_leaf_reg"],
        "random_strength": search_params["random_strength"],
        "bootstrap_type": search_params["bootstrap_type"],
        "one_hot_max_size": search_params["one_hot_max_size"],
        "border_count": search_params["border_count"],
        "grow_policy": search_params["grow_policy"],
    }
    if search_params["bootstrap_type"] == "Bayesian":
        p["bagging_temperature"] = search_params["bagging_temperature"]
    else:
        p["subsample"] = search_params["subsample"]
    if search_params["grow_policy"] == "Depthwise":
        p["min_data_in_leaf"] = search_params["min_data_in_leaf"]
    return p


def fit_fold(model_params: dict, fold: dict, feature_columns: list,
             categorical_features: list, loss_preset: dict) -> dict:
    """One fit on a fold; returns sold-scale score MAE + best iteration + time.

    The score MAE uses ``score.predict_sold_scale`` postprocessing (expm1 for
    log1p) — the same selection metric as loss ablation / train.py's validation MAE,
    so fold numbers are comparable with the recorded ablation results.
    """
    from catboost import CatBoostRegressor, Pool

    transform = loss_preset["target_transform"]
    fit_label = (np.log1p(fold["fit"][TARGET]) if transform == "log1p"
                 else fold["fit"][TARGET])
    score_label = (np.log1p(fold["score"][TARGET]) if transform == "log1p"
                   else fold["score"][TARGET])
    fit_pool = Pool(fold["fit"][feature_columns], fit_label,
                    cat_features=categorical_features)
    score_pool = Pool(fold["score"][feature_columns], score_label,
                      cat_features=categorical_features)

    model = CatBoostRegressor(**model_params)
    started = time.monotonic()
    model.fit(fit_pool, eval_set=score_pool)
    fit_seconds = time.monotonic() - started

    y_pred = predict_sold_scale(
        model, score_pool, fold["score"][TARGET],
        model_params["loss_function"], transform,
    )
    y_true = fold["score"][TARGET].to_numpy(dtype="float64")
    mae = float(np.abs(np.asarray(y_pred, dtype="float64") - y_true).mean())
    return {
        "mae": mae,
        "best_iteration": int(model.get_best_iteration()),
        "trees_trained": int(model.tree_count_),
        "fit_seconds": fit_seconds,
    }


def evaluate_params(search_params: dict, loss_preset: dict, fold_names: list,
                    iterations: int, early_stopping_rounds: int,
                    random_seed: int) -> dict:
    """Fit + score the requested folds sequentially; returns per-fold results.

    Runs inside a forked child (see ``run_with_watchdog``): a hang here kills
    only the current trial, never the study.
    """
    fd = _FOLD_DATA
    out = {}
    for name in fold_names:
        res = fit_fold(
            catboost_params(search_params, loss_preset,
                            iterations, early_stopping_rounds, random_seed),
            fd[name], fd["feature_columns"], fd["categorical_features"],
            loss_preset,
        )
        out[f"{name.lower()}_mae"] = res["mae"]
        out[f"{name.lower()}_best_iteration"] = res["best_iteration"]
        out[f"{name.lower()}_fit_seconds"] = res["fit_seconds"]
        out[f"{name.lower()}_trees_trained"] = res["trees_trained"]
    return out


def _worker(search_params, loss_preset, fold_names, iterations,
            early_stopping_rounds, random_seed, result_queue):
    """Forked trial worker: reports ("ok", results) or ("error", message)."""
    try:
        result = evaluate_params(search_params, loss_preset, fold_names,
                                 iterations, early_stopping_rounds,
                                 random_seed)
        result_queue.put(("ok", result))
    except BaseException as exc:  # noqa: BLE001 — the parent decides the fate
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def run_with_watchdog(search_params: dict, loss_preset: dict, fold_names: list,
                      iterations: int, early_stopping_rounds: int,
                      random_seed: int, timeout_s: float) -> tuple:
    """Run one evaluation in a forked child under a per-trial timeout.

    Returns ("ok", results) | ("timeout", None) | ("error"/"crash", message).
    A deadlock (catboost#3126) or an over-long trial is terminated here and
    only that trial is lost.
    """
    global _FOLD_DATA
    if _FOLD_DATA is None:
        raise SystemExit("internal: fold data not built before forking")
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    child = ctx.Process(
        target=_worker,
        args=(search_params, loss_preset, fold_names, iterations,
              early_stopping_rounds, random_seed, q),
    )
    child.start()
    child.join(timeout_s)
    if child.is_alive():
        child.terminate()
        child.join(15)
        if child.is_alive():
            child.kill()
            child.join(5)
        return "timeout", None
    try:
        return q.get_nowait()
    except queue.Empty:
        return "crash", "child died without reporting (exit code " \
                        f"{child.exitcode})"


# --------------------------------------------------------------- logging ---
def append_csv_row(csv_path: Path, row: dict) -> None:
    """Append one trial/baseline row to the CSV log (header on first write)."""
    import csv as _csv

    new_file = not csv_path.exists()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=TRIALS_CSV_COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in TRIALS_CSV_COLUMNS})


def trial_csv_row(kind: str, trial_no, state: str, params: dict,
                  result: dict | None, note: str = "") -> dict:
    row = {
        "kind": kind,
        "trial": trial_no,
        "datetime_utc": datetime.now(timezone.utc).isoformat(),
        "state": state,
        "params": json.dumps(params, sort_keys=True),
    }
    if result:
        for key in ("f1_mae", "f2_mae", "f1_best_iteration",
                    "f2_best_iteration", "f1_fit_seconds", "f2_fit_seconds"):
            if key in result:
                row[key] = round(result[key], 4) if key.endswith("_mae") \
                    else round(result[key], 2)
        if "f1_mae" in result and "f2_mae" in result:
            row["objective"] = round((result["f1_mae"] + result["f2_mae"]) / 2, 4)
            row["f1_f2_gap"] = round(abs(result["f1_mae"] - result["f2_mae"]), 4)
    if note:
        row["state"] = f"{state} ({note})" if state else note
    return row


# ------------------------------------------------------------- baselines ---
V1_SEARCH_PARAMS = {
    # the v1 hyperparameters (configs.py "v1"); everything else at
    # CatBoost defaults — used for the fold baselines under the tuning loss
    "depth": 6,
    "learning_rate": 0.05,
    "l2_leaf_reg": 3.0,
    "random_strength": 1.0,
    "bootstrap_type": "Bayesian",
    "bagging_temperature": 1.0,
    "one_hot_max_size": 2,
    "border_count": 254,
    "grow_policy": "SymmetricTree",
}


def run_baseline(name: str, iterations: int, early_stopping_rounds: int,
                 loss_preset: dict, timeout_s: float, csv_path: Path) -> dict:
    """Evaluate the v1 hyperparameters on both folds under the tuning loss."""
    status, result = run_with_watchdog(
        V1_SEARCH_PARAMS, loss_preset, ["F1", "F2"],
        iterations, early_stopping_rounds, TRIAL_SEED, timeout_s,
    )
    if status != "ok":
        append_csv_row(csv_path, trial_csv_row(
            "baseline", -1, status, V1_SEARCH_PARAMS, None,
            note=f"v1-{name}"))
        raise SystemExit(f"baseline v1-{name} failed: {status} {result}")
    append_csv_row(csv_path, trial_csv_row(
        "baseline", -1, "COMPLETE", V1_SEARCH_PARAMS, result, note=f"v1-{name}"))
    print(f"baseline v1-{name}: F1 MAE {result['f1_mae']:.4f}, "
          f"F2 MAE {result['f2_mae']:.4f} "
          f"(best iters {result['f1_best_iteration']}/{result['f2_best_iteration']})",
          flush=True)
    return result


# ----------------------------------------------------------------- study ---
def suggest_search_params(trial) -> dict:
    """The hyperparameter re-baseline search space (as listed in the module docstring)."""
    params = {
        "depth": trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.02, 0.2, log=True),
        "l2_leaf_reg": trial.suggest_float(
            "l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": trial.suggest_float(
            "random_strength", 0.1, 10.0, log=True),
        "bootstrap_type": trial.suggest_categorical(
            "bootstrap_type", ["Bayesian", "Bernoulli"]),
        "one_hot_max_size": trial.suggest_categorical(
            "one_hot_max_size", [2, 4, 16, 255]),
        "border_count": trial.suggest_categorical(
            "border_count", [128, 254]),
        "grow_policy": trial.suggest_categorical(
            "grow_policy", ["SymmetricTree", "Depthwise"]),
    }
    if params["bootstrap_type"] == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float(
            "bagging_temperature", 0.0, 3.0)
    else:
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
    if params["grow_policy"] == "Depthwise":
        params["min_data_in_leaf"] = trial.suggest_int(
            "min_data_in_leaf", 1, 100, log=True)
    return params


def load_or_create_study(study_path: Path, sampler_seed: int):
    """SQLite-backed Optuna study at ``study_path`` (resumable by re-running)."""
    import optuna
    from optuna.samplers import TPESampler

    storage = f"sqlite:///{study_path}"
    study_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        study = optuna.load_study(study_name=STUDY_NAME, storage=storage,
                                  sampler=TPESampler(seed=sampler_seed))
        print(f"resuming study {STUDY_NAME} at {study_path} "
              f"({len([t for t in study.trials if t.state.is_finished()])} "
              f"finished trials)", flush=True)
    except KeyError:
        study = optuna.create_study(
            study_name=STUDY_NAME, storage=storage, direction="minimize",
            sampler=TPESampler(seed=sampler_seed),
        )
        print(f"created study {STUDY_NAME} at {study_path}", flush=True)
    return study


def run_study(args, loss_preset: dict, csv_path: Path) -> None:
    """The Optuna search loop (n_jobs=1; every trial in a watched child)."""
    import optuna

    study = load_or_create_study(Path(args.study), args.sampler_seed)
    study.set_user_attr("loss_preset", args.loss)
    study.set_user_attr("objective", (
        "mean(F1, F2) + 0.5*|F1-F2|" if args.stability_penalty
        else "mean(F1, F2)"))
    study.set_user_attr("fold_score_metric",
                        "sold-scale MAE at the best iteration (expm1 for log1p)")
    study.set_user_attr("search_space", "hyperparameter re-baseline table (see tune.py docstring)")

    n_before = len(study.trials)
    for _ in range(args.trials):
        # one trial at a time: n_jobs=1 by construction (sequential loop,
        # each fit set to thread_count=10)
        def objective(trial):
            params = suggest_search_params(trial)
            status, payload = run_with_watchdog(
                params, loss_preset, ["F1", "F2"],
                TRIAL_ITERATIONS, TRIAL_EARLY_STOPPING, TRIAL_SEED,
                args.timeout,
            )
            if status != "ok":
                append_csv_row(csv_path, trial_csv_row(
                    "trial", trial.number, status.upper(), params, None))
                raise RuntimeError(f"trial failed: {status} {payload or ''}")
            objective_value = (payload["f1_mae"] + payload["f2_mae"]) / 2
            if args.stability_penalty:
                objective_value += 0.5 * abs(payload["f1_mae"]
                                            - payload["f2_mae"])
            trial.set_user_attr("f1_mae", payload["f1_mae"])
            trial.set_user_attr("f2_mae", payload["f2_mae"])
            trial.set_user_attr("f1_f2_gap", abs(payload["f1_mae"]
                                                - payload["f2_mae"]))
            append_csv_row(csv_path, trial_csv_row(
                "trial", trial.number, "COMPLETE", params, payload))
            print(f"trial {trial.number}: F1 {payload['f1_mae']:.4f}, "
                  f"F2 {payload['f2_mae']:.4f}, "
                  f"objective {objective_value:.4f} "
                  f"({payload['f1_fit_seconds'] + payload['f2_fit_seconds']:.0f}s)",
                  flush=True)
            return objective_value

        try:
            study.optimize(objective, n_trials=1, catch=(RuntimeError,))
        except sqlite3.OperationalError as exc:  # transient sqlite locks
            print(f"warning: sqlite hiccup ({exc}); continuing", flush=True)

    done = len(study.trials) - n_before
    print(f"study loop finished: {done} new trials "
          f"({len(study.trials)} total)", flush=True)
    best = study.best_trial
    print(f"best trial {best.number}: objective {best.value:.4f} "
          f"(F1 {best.user_attrs['f1_mae']:.4f}, "
          f"F2 {best.user_attrs['f2_mae']:.4f}) "
          f"params {json.dumps(best.params, sort_keys=True)}", flush=True)


# ----------------------------------------------------- stability refits ----
def run_refit_stability(args, loss_preset: dict, csv_path: Path) -> None:
    """Top-trial seed-stability refits on F2.

    Refits the top ``--top`` completed trials on fold F2 (the protocol
    train -> validation fit) with each of ``--seeds`` seeds, so the ranking
    can be judged beyond seed noise (seed-variance study: the seed std of overall MAE is
    0.03-0.12, not tiny). Writes one CSV row per (trial, seed) plus a
    summary JSON next to it, and prints the most stable of the top-3 —
    the recommended v2 pin.
    """
    import optuna

    study = load_or_create_study(Path(args.study), args.sampler_seed)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise SystemExit("no completed trials in the study — run the search first")
    completed.sort(key=lambda t: t.value)
    top = completed[:args.top]
    print(f"refitting top {len(top)} trials on F2 with seeds {args.seeds}",
          flush=True)

    refits_path = Path(args.refits_csv)
    if not refits_path.is_absolute():
        refits_path = REPO_ROOT / refits_path
    summary = {"seeds": args.seeds, "trials": []}
    for t in top:
        params = dict(t.params)  # exactly the recorded trial suggestions
        per_seed = {}
        for seed in args.seeds:
            status, payload = run_with_watchdog(
                params, loss_preset, ["F2"],
                TRIAL_ITERATIONS, TRIAL_EARLY_STOPPING, seed, args.timeout,
            )
            if status != "ok":
                append_csv_row(refits_path, {
                    "kind": "refit", "trial": t.number, "state": status,
                    "params": json.dumps(params, sort_keys=True),
                    "datetime_utc": datetime.now(timezone.utc).isoformat(),
                    "seed": seed,
                })
                print(f"trial {t.number} seed {seed}: FAILED ({status})",
                      flush=True)
                continue
            f2 = payload["f2_mae"]
            per_seed[seed] = f2
            row = trial_csv_row("refit", t.number, "COMPLETE", params, payload)
            row["seed"] = seed
            append_csv_row(refits_path, row)
            print(f"trial {t.number} seed {seed}: F2 MAE {f2:.4f} "
                  f"(best iter {payload['f2_best_iteration']}, "
                  f"{payload['f2_fit_seconds']:.0f}s)", flush=True)
        summary["trials"].append({
            "trial": t.number,
            "objective": t.value,
            "f1_mae": t.user_attrs.get("f1_mae"),
            "f2_mae": t.user_attrs.get("f2_mae"),
            "params": params,
            "f2_mae_per_seed": {str(s): v for s, v in per_seed.items()},
            "f2_mae_mean": (float(np.mean(list(per_seed.values())))
                            if per_seed else None),
            "f2_mae_std": (float(np.std(list(per_seed.values()), ddof=1))
                           if len(per_seed) > 1 else None),
        })

    # recommendation: the most seed-stable of the top-3 (lowest F2 seed std,
    # tie-break the lower mean; hyperparameter re-baseline step 4)
    with_stability = [t for t in summary["trials"][:3]
                      if t["f2_mae_std"] is not None]
    if with_stability:
        rec = min(with_stability,
                  key=lambda t: (t["f2_mae_std"], t["f2_mae_mean"]))
        summary["recommended_v2"] = {
            "rule": "most stable of the top-3 (lowest F2 seed std, "
                    "tie-break lower mean)",
            "trial": rec["trial"],
            "params": rec["params"],
            "f2_mae_mean": rec["f2_mae_mean"],
            "f2_mae_std": rec["f2_mae_std"],
        }
        print(f"\nrecommended v2 = trial {rec['trial']} "
              f"(F2 MAE {rec['f2_mae_mean']:.4f} ± {rec['f2_mae_std']:.4f} "
              f"over seeds): {json.dumps(rec['params'], sort_keys=True)}",
              flush=True)

    out_path = refits_path.with_suffix(".json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"refits:   {refits_path}\nsummary:  {out_path}", flush=True)


# ----------------------------------------------------------------- main ----
def main() -> None:
    global _FOLD_DATA
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--iteration", type=int, default=3,
        help="feature-set registry key / feature table to tune on "
             "(hyperparameter re-baseline: the ladder reference 3; default: 3)",
    )
    ap.add_argument(
        "--loss", choices=sorted(LOSS_PRESETS), default="log1p",
        help="loss preset to tune under (default: log1p = the loss ablation's confirmed "
             "winner: RMSE on log1p(sold), eval_metric=MAE)",
    )
    ap.add_argument(
        "--trials", type=int, default=80,
        help="number of NEW trials to run this invocation (the study itself "
             "is resumable; default: 80)",
    )
    ap.add_argument(
        "--study", default="data/tuning/v2.sqlite",
        help="SQLite study file (resumable; default: data/tuning/v2.sqlite)",
    )
    ap.add_argument(
        "--csv", default=None,
        help="per-trial CSV log (default: next to the study, "
             "<study stem>_trials.csv)",
    )
    ap.add_argument(
        "--timeout", type=float, default=WATCHDOG_TIMEOUT_S,
        help=f"per-trial watchdog timeout in seconds (default: "
             f"{WATCHDOG_TIMEOUT_S})",
    )
    ap.add_argument(
        "--sampler-seed", type=int, default=SAMPLER_SEED,
        help=f"Optuna TPE sampler seed (default: {SAMPLER_SEED})",
    )
    ap.add_argument(
        "--stability-penalty", action="store_true",
        help="add 0.5 x |F1-F2| to the objective (NOT the default — see the "
             "module docstring for why; record which objective a study used "
             "in its user attrs before mixing)",
    )
    ap.add_argument(
        "--skip-baselines", action="store_true",
        help="skip the v1 fold baselines (e.g. when resuming a study that "
             "already recorded them)",
    )
    ap.add_argument(
        "--refit-stability", action="store_true",
        help="stability-refit mode: refit the top trials on F2 over --seeds "
             "seeds instead of running the search",
    )
    ap.add_argument(
        "--top", type=int, default=5,
        help="refit-stability mode: number of top trials to refit "
             "(default: 5)",
    )
    ap.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="refit-stability mode: seeds per trial (default: 42 1 2)",
    )
    ap.add_argument(
        "--refits-csv", default=None,
        help="refit-stability mode: output CSV (default: "
             "<study stem>_refits.csv)",
    )
    args = ap.parse_args()

    if args.refit_stability:
        if args.seeds is None:
            args.seeds = [42, 1, 2]
        if args.refits_csv is None:
            args.refits_csv = str(
                Path(args.study).with_suffix("")) + "_refits.csv"

    study_path = Path(args.study)
    if not study_path.is_absolute():
        study_path = REPO_ROOT / study_path
    csv_path = (Path(args.csv) if args.csv is not None
                else study_path.parent / (study_path.stem + "_trials.csv"))
    if not csv_path.is_absolute():
        csv_path = REPO_ROOT / csv_path
    loss_preset = LOSS_PRESETS[args.loss]

    # --- load the feature table once; fold frames are fork-shared ------
    feature_set = get_feature_set(args.iteration)
    features_path = REPO_ROOT / f"data/features/gradient-boosting/iter{args.iteration}.csv"
    if not features_path.is_file():
        raise SystemExit(f"missing {features_path} (process.py writes it)")
    print(f"loading {features_path} ...", flush=True)
    df = load_feature_table(features_path, feature_set["categorical"])
    _FOLD_DATA = {
        **build_folds(df),
        "feature_columns": feature_set["columns"],
        "categorical_features": feature_set["categorical"],
    }
    for name in FOLDS:
        print(f"fold {name}: fit rows {len(_FOLD_DATA[name]['fit'])}, "
              f"score rows {len(_FOLD_DATA[name]['score'])} "
              f"({FOLDS[name]['fit'][0]}..{FOLDS[name]['fit'][1]} -> "
              f"{FOLDS[name]['score'][0]}..{FOLDS[name]['score'][1]})",
              flush=True)

    if args.refit_stability:
        run_refit_stability(args, loss_preset, csv_path)
        return

    if not args.skip_baselines:
        # v1 as fixed (the package the acceptance rule compares against) …
        v1_pinned = run_baseline("pinned", 1500, 100, loss_preset,
                                 args.timeout, csv_path)
        # … and v1 with the study's iteration policy (isolates the tuned
        # hyperparameters from the 5000/200 policy change)
        v1_study = run_baseline("study-iters", TRIAL_ITERATIONS,
                                TRIAL_EARLY_STOPPING, loss_preset,
                                args.timeout, csv_path)
        baseline_path = study_path.parent / (study_path.stem + "_baseline.json")
        with open(baseline_path, "w", encoding="utf-8") as f:
            json.dump({
                "loss_preset": args.loss,
                "folds": FOLDS,
                "v1_pinned": v1_pinned,
                "v1_study_iters": v1_study,
            }, f, indent=2)
        print(f"baselines: {baseline_path}", flush=True)

    run_study(args, loss_preset, csv_path)


if __name__ == "__main__":
    main()
