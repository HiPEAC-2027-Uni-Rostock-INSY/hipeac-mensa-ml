# Gradient Boosting — a plain-language guide

**What the words mean and why the pipeline is built this way.** Running it —
commands, hyperparameters, output files, iteration results — is the contract
in [`src/gradient-boosting/README.md`](../src/gradient-boosting/README.md).
Executed ladder rows: [`iteration-ladder.md`](iteration-ladder.md).

## What we predict

The question is how many portions of each dish a university canteen will sell a
week ahead, so that production can be planned.

Portions sold per meal component per day, one week in advance (e.g. `Pommes
frites` on 2026-03-17).

## The week-ahead contract

- Unit: `(location, component, day X)`. **Knowledge cutoff**: the Sunday
  ending the ISO week before `X`. Every feature must be computable from data
  ≤ cutoff; no feature may peek at week `X`. The model leans on **history**:
- **cutoff-relative lags** (`lag_last_sold`, `lag_mean4_sold`,
  `lag_gap_days`) — sales at the component's most recent occurrences before
  the cutoff;
- **same-weekday stats** (`sw_last_sold`, `sw_mean4_sold`) — same component,
  same weekday, previous 1–4 weeks;
- `has_history = 0` — first occurrence ever, no history to compute lags from.
  Known cold-start blind spot; the embedding iterations and the calibration
  layer target it.

Source: the **canonical mensa JSON (schema v3)**, the single cleaned and normalized
table that all features are built from — rule-classified rows
(`lunch_component`, `cafe_bakery`, `snack_beverage`, …), deposits and
card-accounting dropped upstream, portion variants folded into normalized
(klein-equivalent) units. Predictions cover **ISO weekdays (Mon–Fri)** only:
Saturday event/bar sales are unknowable week-ahead without an event calendar.
Iteration-1 example:

| date | component | sold | weekday | month | veg | lag_last_sold | lag_mean4_sold | sw_mean4_sold | … |
|---|---|---|---|---|---|---|---|---|---|
| 2026-03-17 | Pommes frites Wellenschnitt | 227 | 2 | 3 | vegan | 214 | 220.5 | 218.25 | … |

`sold` is the **target** (normalized portions); everything else is a feature.
Canonical column list, input basis, weekdays-only decision: the README's
[Features](../src/gradient-boosting/README.md#features-iteration-1) section.

## The pipeline, stage by stage

```
raw POS CSVs (2023–2026)                        data/raw/mensa-csv/
   │  converter — keep food rows, merge BIG/duplicates
   ▼
canonical mensa JSON                            data/canonical/mensa.json
   │  process.py --iteration N — build one feature row per
   │  (location, component, day) from history ≤ cutoff
   ▼
feature table                                   data/features/gradient-boosting/iterN.csv
   │  train.py --iteration N — fit CatBoost on the pinned protocol
   ▼  (heavy step: run on the training machine)
model dir                                       data/models/gradient-boosting/iterN/
   │  report.py / compare.py / viz.py — pure functions of predictions.csv,
   ▼  regenerable without the model
metrics, per-component report, ladder (the cross-iteration comparison, see
below), figures
```

The sales export behind the raw CSVs is private and not redistributed; everything
under `data/` is gitignored and produced locally from it.

- Heavy steps — feature building, training, bootstrap and cross-iteration
  reports — run on the training machine (setup:
  [`README.md`](../src/gradient-boosting/README.md#setup)); lightweight views (`viz.py`
  etc.) run anywhere once the model dir is copied off.
- Everything downstream reads the single canonical artifact
  `predictions.csv`.
- Commands, script inventory, training setup: the README's
  [Usage](../src/gradient-boosting/README.md#usage) and
  [Layout](../src/gradient-boosting/README.md#layout) sections.

## The words, in plain language

**Gradient boosting / CatBoost** — a sequence of small decision trees; each
tree predicts the mistake left by the trees before it; final prediction =
base + sum of corrections. CatBoost (beside XGBoost, LightGBM) handles
categorical columns (`component`) natively.

- **`depth`** — max yes/no questions per tree in a row ("is
  `lag_mean4_sold` < 40?"). Deeper = more interactions, more overfitting
  risk.
- **`learning_rate`** — trust per tree correction. Small value + many trees
  = smooth, robust learning.
- **The loss and the target transform** — the pinned package minimizes RMSE
  (punishes big misses) on `log1p(sold)`: the log damps the right-skewed
  target so the fit tracks the reported MAE, and serving maps back via
  `expm1`. Deliberate trade of some large-volume tail accuracy for overall
  MAE (the loss ablation; config `v2` is a named
  entry in the append-only training-settings registry, see
  [ADR 0001](adr/0001-promote-config-v2.md)); the README records the cost.
- **`iterations`** — max tree count.
- **`random_seed`** — fixed dice; same data + seed = bit-identical model,
  exact reruns.
- **Early stopping** — continuous scoring on the **validation** window (not
  fitted against); enough non-improving trees in a row → stop at the best
  tree count. Answers "how many trees?" without manual tuning.

Pinned values: the append-only registry
`src/gradient-boosting/configs.py`; the README's
[Evaluation setup](../src/gradient-boosting/README.md#evaluation-setup-frozen-protocol)
records them and each iteration's config.

**Which config runs.** `v2` is the registry default, so `train.py` uses it
unless told otherwise. Iterations 1–4 pin `v1` in their feature-set entries and
stay reproducible under it; `--config v1` reproduces them explicitly. An
explicit `--config` flag always wins over an entry's pin. The config name and
its full values are recorded in every `run.json`
([ADR 0001](adr/0001-promote-config-v2.md)).

## What comes out of one iteration

A model dir `data/models/gradient-boosting/iterN/` (gitignored; `scp` it off
the training machine). **Canonical artifact: `predictions.csv`** — every
metric, per-component report, ladder row and figure is a pure function of
it, regenerable without the model. File inventory (incl. `run.json`
provenance, derived artifacts): the README's
[Outputs](../src/gradient-boosting/README.md#layout) section.

`run.json`'s **feature importance** reads like permutation importance:
`"lag_mean4_sold": 32.5` means shuffling that column degrades accuracy ~31 %
(relative). Iteration 1 is dominated by the two history averages — recent
sales are the most predictive week-ahead-legal signal, as expected for the
naive foundation.

## How quality is measured

Metric contract: the README's [Evaluation
setup](../src/gradient-boosting/README.md#evaluation-setup-frozen-protocol)
section. Concepts:

- **MAE** — average portions off; the most intuitive metric.
- **RMSE** — same unit, big misses count extra; RMSE > MAE means a few big
  misses exist.
- **Baselines B1/B2** — dumb rules the model must beat or it is worthless:
  B1 "same as last week, same weekday", B2 "component's average so far".
- **relative MAE** — MAE ÷ the component's typical volume; MAE 20 is
  terrible at volume 5, fine at 200.
- **CI95 (bootstrap)** — a metric's ± range under resampling; the wobble
  across test years.
- **bias / rel_bias** (`per_component.csv`) — the *signed* miss:
  `rel_bias` = mean(pred − sold) / mean(sold) × 100; positive =
  overprediction, negative = underprediction. Read percentages with absolute
  `bias`: at ~2 portions sold, "+1500 %" is a ~20-portion miss, not a
  catastrophe. RMSE on the raw target systematically overpredicted low-volume
  components — the motivation for the log target and the calibration layer.
- **seen/unseen split** — known vs never-before-seen components; unseen
  rows split into first occurrences (no cutoff history) and later
  occurrences. The embedding iterations and the calibration layer target
  them.

Valid and invalid relative metrics, the MAPE ban, the ~20× aggregation-level
effect, internal vs external reporting:
[`evaluation-metrics.md`](evaluation-metrics.md). Per-iteration values and
the current reference: the README, not here.

## How iterations work

- The ladder adds **exactly one change per iteration** — normally one
  feature group (exception: the calibration iteration, a scoring-layer
  correction that does not touch the model) — against a *frozen* protocol
  (same splits, hyperparameters, seed).
- Everything else identical, two iterations' test-MAE difference measures
  *exactly what the change is worth* ("embedding value = iter2 − iter1").
  `compare.py` produces `ladder.csv` plus per-component deltas with CIs.
- From iter6 on, [ADR 0002](adr/0002-calibration-as-scoring-layer-row.md)
  separates the two: a trained iteration's row is its raw model output; its
  calibration is a separate scoring-layer row (`iterN-calibrated`).
- Feature sets: `src/gradient-boosting/features.py`; hyperparameters:
  `configs.py`. Both append-only — a trained iteration's entry never changes,
  so old runs stay reproducible.
- `process.py --iteration N` builds the feature table; `train.py --iteration
  N` trains. Iterations share nothing on disk: own `iterN.csv`, own model
  dir.
- Ladder status, reference iteration, per-iteration results: the README's
  [Status](../src/gradient-boosting/README.md#status) section and
  [`iteration-ladder.md`](iteration-ladder.md).

## Do we train only once?

Yes, by design: one fit per iteration; early stopping picks the tree count;
the frozen model scores the 2026 test window exactly once. Repeated test
scoring turns the test set into feedback — the numbers drift silently.
Improvement between runs comes from ladder features, not re-fitting.
Continual retraining on new weeks is a *serving-time* question (the README's
rolling-origin retraining mode); prediction intervals are a separate serving
layer. Both need their own evaluation protocol before anyone builds
them into the default path.

## Improving results without touching the raw CSVs

Ordered by impact. Each is a deliberate decision — the protocol is frozen
for comparability.

1. **Better canonicalization** — done 2026-10-29: the current pipeline (schema
   v3) replaced the `+`-prefix row filter with a category classifier
   (`lunch_component`, `cafe_bakery`, …) and folded portion sizes by
   weight/count; iteration 1 was re-baselined on it. Same-day follow-up: the
   prediction population is ISO weekdays only (Mon–Fri) — Saturday event/bar
   sales are out of scope.
2. **New feature groups** — the ladder; that's what iterations are for.
3. **Protocol-level changes** (loss function, log-target, interactions,
   hyperparameter tuning) — pinned in the append-only config registry.
   Mid-ladder changes corrupt the iteration deltas, so they land as explicit
   re-baselines: the `log1p` loss and tuned hyperparameters became config
   `v2` ([ADR 0001](adr/0001-promote-config-v2.md); `train.py` registry
   default).
