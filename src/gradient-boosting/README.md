# Gradient Boosting — iteration ladder (CatBoost)

Beginner-friendly explanation of the pipeline, the ML vocabulary, and every
output artifact: [`docs/gradient-boosting-guide.md`](../../docs/gradient-boosting-guide.md).
This README is the protocol reference.

CatBoost models predicting mensa consumption per prediction unit
`(location, component, day)` — see `docs/architecture.md` (layers 4–5).
Each ladder iteration N has its own feature table and its own model
directory; nothing is shared between iterations on disk.

## Status

**Canonical row: `iter12-status`** (iter12 plus the `semester_status` column,
config `v2`): raw 3-seed test MAE **14.083 ± 0.013**, calibrated serving
**13.7329**. It is the comparison base for feature-group rows
([ADR 0004](../../docs/adr/0004-rebaseline-on-iter12-status.md)).

**Serving row: `iter12-ensemble`** (7-member weighted ensemble, calibration
Form v2 served): calibrated test MAE **13.6832** (raw 13.9733); see
[ADR 0003](../../docs/adr/0003-ensemble-serving-layer.md).

Every ladder row, with its status and gain, is summarised in
[`docs/iteration-ladder.md`](../../docs/iteration-ladder.md).

## Setup

```bash
python3 -m venv .venv                # repo root
.venv/bin/pip install -r src/gradient-boosting/requirements.txt
```

**CPU only** —
CatBoost GPU training is broken on the training machine in all released
versions and would change training semantics. `train.py` pins
`thread_count=10` (the training machine's 10 performance cores): catboost 1.2.10 has a known
mixed-core-Arm deadlock on that machine (catboost#3126). If a hang still
occurs, additionally run python under `taskset -c 5-9,15-19`.

## Usage

Per-iteration stages, run from the repo root (heavy steps run on the
training machine — see the CPU-only note above). `N` is the ladder iteration:

```bash
# 0. regenerate the canonical mensa JSON (converter uses system python3)
bash src/data-processing/mensa/generate_mensa_json.sh        # no -e needed until iteration 2

# 1. process: canonical mensa JSON -> data/features/gradient-boosting/iterN.csv
.venv/bin/python src/gradient-boosting/process.py --iteration N

# 2. train: iterN.csv -> iterN/{model.cbm, run.json, predictions.csv}
.venv/bin/python src/gradient-boosting/train.py --iteration N

# 3. score (serving path): frozen model.cbm + iterN.csv -> predictions.csv,
#    regenerate predictions without retraining
.venv/bin/python src/gradient-boosting/score.py --iteration N

# 4. report (derived): predictions.csv -> metrics.json + per_component.csv
.venv/bin/python src/gradient-boosting/report.py --iteration N

# 5. compare (derived): join predictions across iterations -> ladder.csv/ladder.json
.venv/bin/python src/gradient-boosting/compare.py --iterations 1 2 ...

# 5b. seeds (derived): seed-variance aggregation over iterN/ + iterN-seedS/
#     runs -> seeds.csv/seeds.json (seed-variance track; needs train.py --seed runs)
.venv/bin/python src/gradient-boosting/seeds.py --iterations 1 2 3 4 --seeds 42 1 2 3 4

# 5c. report_quantiles (derived, quantile-serving dirs): predictions.csv + quantiles.csv
#     -> quantile_metrics.json (pinball vs naive, coverage, widths, crossings)
.venv/bin/python src/gradient-boosting/report_quantiles.py \
    --model-dir data/models/gradient-boosting/iter3-quantiles

# 6. viz (derived): predictions.csv -> figures for analysis + the paper
.venv/bin/python src/gradient-boosting/viz.py --iteration 1

# optional: rolling-origin retraining (serving-regime evaluation mode,
#    refit/rolling stage 2 — one fit per fold, training machine only; separate iterN-rolling-* dirs)
.venv/bin/python src/gradient-boosting/rolling.py --iteration 3

# optional: cutoff-legality spot check (rebuilds sampled rows from data <= cutoff)
.venv/bin/python src/gradient-boosting/spotcheck.py

# 7. batch variant sweeps: the named "smart variant" runs of
#    gbmatrix_runs.py as ONE batch on the training hosts, one sweep table out
.venv/bin/python src/gradient-boosting/gbmatrix.py list            # inspect the matrix
.venv/bin/python src/gradient-boosting/gbmatrix.py validate        # guardrail checks
.venv/bin/python src/gradient-boosting/gbmatrix.py dry-run --sweep main --units 2
# emit the entry-point script (run it by hand on the primary training
# host, which fans shard 1 out to the peer over ssh):
.venv/bin/python src/gradient-boosting/gbmatrix.py emit-script --sweep main --out /tmp/gbmatrix-scripts
# on the primary training host (what the emitted run-<sweep>.sh does per unit):
.venv/bin/python src/gradient-boosting/gbmatrix.py run --sweep main --shard 0/2 --cpuset 5-9,15-19
.venv/bin/python src/gradient-boosting/gbmatrix.py collect --sweep main   # -> data/sweeps/main.csv/.json
```

Environment variables read by the script that `emit-script` writes (set them on
the primary training host):

- `GBMATRIX_PEER`: ssh alias of the peer training host, as configured in the
  primary host's `~/.ssh/config`. Needed only for `--units 2`; the emitted
  script ships with a built-in default alias, so set this to your own.
- `GBMATRIX_PEER_REPO`: repo path on the peer host. Defaults to the local repo path.
- `GBMATRIX_CPUSET`: CPU set passed to `taskset`. Defaults to `5-9,15-19`, the
  training machine's performance cores.

Ablation-only knobs on `train.py` (canonical runs never pass them and stay
bit-identical; every override is recorded in `run.json`): `--iterations N`
(tree-cap ablation), `--refit {none,trainval,trainval-scaled}` (refit/rolling stage 1:
refit on train ∪ validation, separate model dir).

All scripts accept `--iteration N` plus path overrides (`--mensa`, `--out`,
`--features`, `--model-dir`, `--models-root`, `--predictions` as applicable);
hyperparameters are set by the config registry (`configs.py`): **`v2`**
is the training config for iteration 5+ (ADR 0001) and the registry
default, so a new row trains it without a flag. Canonical iters
1–4 were fit under `v1`: their feature-set entries pin `v1`, so a bare
`train.py --iteration 1..4` still reproduces them bit-identically, and
`--config v1` covers archival re-runs of any other v1-era row (iter10/iter11).
`run.json` records the resolved config name + full dict for every run since
the config registry was added. Train-time artifacts
(`model.cbm`, `run.json`) are written once by `train.py`; everything in steps
4–5 is derived from `predictions.csv` and regenerable without retraining.
The v2 tuning pass itself is `tune.py` (Optuna study on two ≤ 2025
temporal folds, never the test window).

## Layout

| File | Purpose |
|---|---|
| `gbdata.py` | loading (mensa) + cutoff-relative feature building per `(location, component, day)` — **frozen after iter1** |
| `features.py` | append-only registry `FEATURE_SETS {iteration → entry}` (columns, categorical, builder, description; int keys for the canonical rows, string keys for named v2-ladder rows like `"4-v2"`; entries may pin their ladder `config`) |
| `gbsemester.py` | iter4-v2 feature layer: raw-code resolver (fixed priority + vorlesungsfrei default) + the data-driven `STATUS_UNIFY` map (teaching/break/special) + the iter2-based builder |
| `configs.py` | append-only registry `CONFIGS {name → frozen hyperparameter package}` (v1 = the frozen protocol config for canonical iters 1–4; v2 = the hyperparameter re-baseline, adopted for iteration 5+ by ADR 0001 and the registry default; feature-set entries pin their canonical row's config — iters 1–4 pin `v1`, `4-v2` pins `v2`) |
| `process.py` | CLI: canonical mensa JSON → `data/features/gradient-boosting/iterN.csv` |
| `train.py` | CLI: iterN.csv → `model.cbm` + `run.json` (provenance, training count, timing, feature importance, declared input-artifact provenance incl. the embeddings artifact's sha256/model/library block and the PCA-basis fingerprint) + `predictions.csv`; owns `build_model(config)` (the hyperparameters, shared with rolling.py so the regimes cannot drift) |
| `rolling.py` | CLI (serving-regime evaluation mode, refit/rolling stage 2): rolling-origin retraining per test month/week, fixed tree count from the frozen selection fit, stitched `predictions.csv` + `folds.json` + `run.json` under `iterN-rolling-<cadence>/` |
| `score.py` | CLI (serving path): frozen `model.cbm` + iterN.csv → `predictions.csv`; owns the protocol splits and prediction semantics; `--calibrate` self-calibrates a trained row (form v2, raw `predictions_raw.csv` sidecar, `calibration` block in run.json) — iter4-v2's legacy canonical path; `--iteration 5 --base-iteration N` writes a candidate model's calibration refit as its **own scoring-layer row** (`iterN-calibrated/`, form v2 — ADR 0002) |
| `report.py` | CLI (derived): `predictions.csv` → `metrics.json` + `per_component.csv` |
| `compare.py` | CLI (derived): join `predictions.csv` across iterations → `ladder.csv` / `ladder.json` + paired per-component deltas; `--suffix -calibrated` reads the scoring-layer rows (`iterN-calibrated/`), each paired against its canonical base row |
| `slices.py` | shared protocol slice masks over `predictions.csv` (seen/unseen-first/unseen-later, semester phase, holiday ±1/±3 d, project week) — single source for `compare.py`, `seeds.py` and later analyses (lifted from iter4's `slice_analysis.py`) |
| `gbquant.py` | quantile serving: MultiQuantile loss/alphas helpers, monotone rearrangement + crossing count, CQR and stratified CQR (trailing-6-month windows), the `quantiles.csv` sidecar contract |
| `seeds.py` | CLI (derived): seed-variance aggregation → `seeds.csv` / `seeds.json` (per-iteration seed stats, seed-paired pair deltas with two-level bootstrap CIs, seed-averaged ensemble; `--suffix` reads a parallel config ladder, e.g. `-v2`) |
| `seeds_compare.py` | CLI (derived): seed-robust two-level-CI comparison of two model dirs (each + its `-seedS` runs), e.g. iter3 vs iter3-v2 — the v2 acceptance driver |
| `tune.py` | CLI: the v2 hyperparameter search (Optuna TPE, two ≤ 2025 temporal folds, per-trial fork watchdog for catboost#3126, resumable SQLite study + CSV trial log, top-trial seed-stability refits) — ablation tool, not part of the ladder |
| `gbmatrix.py` + `gbmatrix_runs.py` | CLI + append-only run matrix: batch-executes named variant runs (`train.py`/`rolling.py`/`tune.py`/... argv with explicit tagged outputs) as one sweep and logs every run's values to `data/sweeps/<sweep>.csv`; `emit-script` writes the entry-point script (shard 0 on the primary training host, shard 1 on the peer via ssh from the primary; one fit per unit at a time, CPU only, `thread_count=10`) |
| `test_gbmatrix.py` | synthetic tests for the matrix runner (stdlib-only; `features` faked, `LOSS_SPECS` read via ast) |
| `test_calibration_row.py` | synthetic tests for the calibration scoring-layer row wiring (ADR 0002: form selection by base, safe default row, `-calibrated` suffix pairing; stdlib-only, heavy imports faked) |
| `viz.py` | CLI (derived): `predictions.csv` → figures (PNG + SVG) under `data/viz/gradient-boosting/iterN/` — reuses report.py's metric code so figures match metrics.json; light enough to run anywhere after scp of the model dir |
| `report_quantiles.py` | CLI (derived, quantile serving): `predictions.csv` + `quantiles.csv` → `quantile_metrics.json` (pinball per α with day-block CI vs the naive empirical-quantile baseline, coverage of [P10, P90] overall / by month / by slice before and after CQR, interval widths, crossing rate) |
| `spotcheck.py` | cutoff-legality spot check: sampled rows rebuilt from data ≤ cutoff must match (families: iter1 recompute, iter4 calendar, iter4-v2 `semester_status`, E and F feature groups; `--calibration`: end-to-end calibration recompute, form read from the target run.json) |
| `semester_effect_analysis.py` | research CLI: per-status demand effects on train+validation rows only (pre-registered unification rule; refuses rows dated after 2025-12-24) — iter4-v2's design evidence |
| `gbcal.py` | iter5 scoring-layer calibration (weighted-median factors, shrinkage, cap/window/K form parameters; defaults = form used for iter6+ refits) |
| `gbcal_sweep.py` | research CLI: calibration-form grid sweep on pre-2026 evaluation windows (never reads the test window) |
| `gbcal_ablation.py` | post-hoc ablation CLI: capped form on iter5's test window (`iter5-calibcap/`, paper footnote, **not a ladder row**) |
| `requirements.txt` | pinned deps (venv is at repo root `.venv`, gitignored) |

Outputs (all gitignored under `data/`):

- `data/features/gradient-boosting/iterN.csv` — per-iteration feature table (with `cutoff` column)
- `data/models/gradient-boosting/iterN/model.cbm` — frozen model (train-time only)
- `data/models/gradient-boosting/iterN/run.json` — provenance: protocol splits, hyperparameters, trees trained / best iteration / early stopping, fit + run timing, validation RMSE, feature importance, and (for iterations whose feature layer joins a canonical artifact) `input_artifacts`: the artifact sha256 plus the declared provenance keys (the embeddings artifact's `model` id/revision + `library_versions`, and the PCA-basis fingerprint) (train-time only)
- `data/models/gradient-boosting/iterN/predictions.csv` — raw per-test-row predictions incl. B1/B2 baselines (canonical artifact; everything below derives from it)
- `data/models/gradient-boosting/iterN/metrics.json` — test metrics, seen/unseen slices, bootstrap CIs (derived)
- `data/models/gradient-boosting/iterN/per_component.csv` — per-component report (seen/unseen, first-occurrence split, baseline deltas) (derived)
- `data/models/gradient-boosting/ladder.csv` + `ladder.json` — one row per iteration (the paper's Table 1), with paired ΔMAE CIs vs the previous iteration (derived)
- `data/models/gradient-boosting/iterN-calibrated/` — a candidate model's calibration refit as its own scoring-layer row (ADR 0002: `predictions.csv` + `calibration_factors.csv` + `run.json`, base model untouched; derived artifacts `ladder-calibrated.*` next to the canonical ones)
- `data/models/gradient-boosting/iterN-v2/` — the config-v2 re-baseline ladder (canonical reruns of iters 1–4 under `--config v2`, plus `iterN-v2-seedS/` seed runs; derived artifacts `ladder-v2.*`, `seeds-v2.*` next to the canonical ones)
- `data/tuning/` — the v2 study: `v2.sqlite` (Optuna study, resumable), `v2_trials.csv` (full trial log incl. the v1 fold baselines), `v2_baseline.json`, `v2_refits.csv` / `v2_refits.json` (top-trial seed-stability refits)
- `data/sweeps/` — batch variant sweeps (`gbmatrix.py`): per-shard logs `<sweep>.shard<i>.csv` appended after each run, merged by `collect` into `<sweep>.csv` / `<sweep>.json` — one row per run with the full resolved hyperparameters (from `run.json`), commands, wall time, and headline test metrics (from `metrics.json`)
- `data/viz/gradient-boosting/iterN/*.png|svg` — result figures (headline vs baselines, error distribution/residual bias, pred-vs-actual, example time series, MAE by month/weekday, seen/unseen split, per-component scatter, rel-MAE distribution) (derived)

## Batch variant sweeps

`gbmatrix.py` + the append-only `gbmatrix_runs.py` matrix batch-execute the
named "smart variant" runs (config × loss × seed × feature-variant × refit —
the combinations under study) as ONE job and log every run's
values into a single sweep table, instead of hand-written command sequences.
Unlike `tune.py` (the Optuna *search* for a new config, with its own SQLite
study + trial CSV), the matrix runner *executes a fixed list of variants*.

- Guardrails (`gbmatrix.py validate` enforces): every `train.py` step passes
  `--config` explicitly (never the default) and a **tagged**
  `--model-dir` under `data/models/gradient-boosting/` — canonical `iterN`
  dirs are rejected; `--loss`/`--iteration`/`--variant` must exist in the
  registries; `process.py`/`rolling.py` pass tagged outputs. Runs are
  idempotent: a completed entry (output dir with `run.json` +
  `predictions.csv`, or the entry's `done_marker`) is skipped on re-run.
- Execution: `emit-script` writes `run-<sweep>.sh`, which
  is run ON the primary training host (`ssh <primary-alias> "bash ..."`):
  shard 0 locally, shard 1 on the peer training host via `ssh "$PEER"` **from
  the primary host** (peer alias in the primary's `~/.ssh/config`; the address
  stays out of the repo). Job-level fan-out
  only — no multi-node CatBoost; one fit
  at a time per unit, `taskset -c 5-9,15-19` + `thread_count=10` (the
  catboost#3126 workaround), CPU only. Shard assignment is deterministic
  greedy longest-first (LPT) on the entries' `est_minutes` hints
  (round-robin without hints); `dry-run` prints per-shard loads and the
  estimated wall clock. `run --shard i/n` executes a shard, `collect` merges
  the shard logs into `data/sweeps/<sweep>.csv`/`.json`. Entries that build
  a feature table write their OWN tagged CSV (never shared between entries)
  so shards on a shared filesystem cannot race each other.
- Sweeps on record: `main` (the 20-entry initial batch, 2026-11-09/10 — the
  feature-group variants under v2 closed as nulls, left refit-trainval-scaled
  −0.25 as the one candidate) and `revalidate` (3-seed refit + the
  local-lab sqrt target scale under v2 hypers; entries appended after `main`,
  so a `revalidate` run skips everything already done).
- Sweep-log columns: `run_id, sweep, shard, status, started_utc,
  finished_utc, wall_seconds, out_dir, done_marker, commands, config_name,
  hyperparameters (full resolved dict from run.json), best_iteration,
  trees_trained, test_mae, test_rmse, test_volume_weighted_mae,
  test_overall_mae_ci95, error` — the same shape as `data/tuning/v2_trials.csv`.
- Selection never reads the test window (report-only).

## Features (iteration 1)

Prediction unit `(location, component, day X)`; `H` = the component's
occurrence history dated `≤ cutoff(X)`.

- **categorical**: `component` (high-cardinality, ~1.2k levels), `weekday`
  (ISO 1–7), `month`, `veg` (vegan / vegetarian / none, from `menu_context`; null on
  mixed-alternative rows → `none`)
- **numeric**: `day_of_year`, `week_of_year`,
  `lag_last_sold` (sold at most recent occurrence in `H`),
  `lag_mean4_sold` (mean over ≤4 most recent occurrences in `H`),
  `lag_gap_days` (days from most recent occurrence in `H` to `X`),
  `has_history` (1 if `H` non-empty),
  `sw_last_sold` (same weekday, week `W−1`; NaN if absent),
  `sw_mean4_sold` (mean over same-weekday occurrences in weeks `W−1..W−4`)
- **target**: `sold` (float; portion-normalized klein-equivalent units)

Dropped vs. the earlier prototype: `year` (extrapolation risk), `price_proxy`
(placeholder), all weather columns, and the as-of-X lags
`prev_sold`/`prev_mean4`/`days_since_prev` — illegal under the week-ahead
contract (they would peek at week-W sales).

## Evaluation setup (frozen protocol)

The ladder rests on the **week-ahead contract**: every feature is computable
from data dated on or before the knowledge cutoff: for a target day `X` in
ISO week `W`, the cutoff is the Sunday ending week `W−1`
(`cutoff(X) = monday(W) − 1 day`, kept as the `cutoff` column of the feature
table). No feature depends on anything that only becomes known during week `W`.

Inputs are the **canonical mensa JSON (schema v3)** from
`src/data-processing/mensa`:
rule-based row classification with `category` (deposits/card accounting
dropped upstream — no `+`-prefix filter), alias merges, and portion-normalized
`sold` in klein-equivalent units (floats kept). Iteration 1 was **re-baselined**
on this basis (2026-10-29): same feature set, same protocol, only the input
basis changed. The previous v1b-prototype-basis run is archived as
`iter1-v1b-basis/` next to the iteration's model dir; cross-basis MAE/RMSE
are **not directly comparable** (population and portion units differ).
`category` is loaded but is not an iteration-1 feature.

Weather is **not** used in iteration 1 (lands in iteration 8).

Prediction population: **ISO weekdays (Mon–Fri) only** (decided 2026-10-29). Saturday rows are event/bar sales (mensa
disco: `Longdrink`, `Bier in der Flasche`, `Wodka`, …) — unknowable
week-ahead without an event calendar — and Sundays are a handful of
one-offs; weekend occurrences are excluded from targets, lag history, and
cutoff means alike. An event-calendar feature remains a later candidate if
event-day planning ever becomes a goal.

| Split | Window | Purpose |
|---|---|---|
| seed | 2023-01-10 … 2023-06-30 | never training rows; only seeds cutoff-relative features |
| train | 2023-07-01 … 2025-06-30 | fitting |
| validation | 2025-07-01 … 2025-12-24 | early stopping only (`early_stopping_rounds=100` under v1, `200` under v2) |
| test | 2026-01-05 … 2026-09-30 | scored exactly once, after the model is frozen |

Hyperparameters: **config `v2`** of the append-only registry
(`configs.py`, hyperparameter re-baseline; promoted by
[ADR 0001](../../docs/adr/0001-promote-config-v2.md)) — CatBoostRegressor,
RMSE loss on `log1p(sold)`, 5000 iterations, `early_stopping_rounds=200`,
depth 7, lr 0.0699, `l2_leaf_reg` 28.77, Bayesian bootstrap
(`bagging_temperature` 0.336), `one_hot_max_size` 4, `border_count` 254,
`SymmetricTree`, `random_seed=42`, CPU, `allow_writing_files=False`. The
previously used `v1` (RMSE, 1500 iterations, lr 0.05, depth 6) stays
registered — canonical iters 1–4 artifacts were fit under it; ladder-v2
files (`ladder-v2.*`, `seeds-v2.*`) carry the v2 re-fits.

Week-ahead-legal baselines on the same test rows:

- **B1 naive same-weekday** — same component, same weekday, week `W−1`;
  fallback component cutoff-mean → global cutoff-mean.
- **B2 component cutoff-mean** — component's mean sold over data `≤ cutoff`;
  fallback global cutoff-mean.

Relative MAE normalizes per-component MAE by the component's cutoff-known
mean sold (global-mean fallback for history-less components) — computable at
prediction time, no test leakage. Aggregates: unweighted mean relative MAE
across components, volume-weighted MAE (test rows weighted by their actual
`sold`), win fractions vs. B1/B2 over components with ≥10 test rows, a
bootstrap over test days (1000 resamples, seed 42) for CI95 on the aggregates,
and a seen/unseen-in-training row split (unseen components further split into
first occurrences — no cutoff history — vs. later occurrences).

Which relative metric to use in which context — and why MAPE is not one of
them — is documented in
[`docs/evaluation-metrics.md`](../../docs/evaluation-metrics.md).

## Licence

Licensed under GPL-3.0.
