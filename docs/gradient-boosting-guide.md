# Gradient Boosting — a plain-language guide

**What the words mean and why the model is built this way.** Running the
pipeline (commands, hyperparameters, output files) is documented in
[`src/gradient-boosting/README.md`](../src/gradient-boosting/README.md).
Executed ladder rows: [`iteration-ladder.md`](iteration-ladder.md).

## What we predict

The question is how many portions of each dish a university canteen will sell a
week ahead, so that production can be planned.

Portions sold per meal component per day, one week in advance (e.g. `Pommes
frites` on 2026-03-17).

## How the pipeline fits together

Raw point-of-sale and external data are cleaned into canonical datasets. From
those, one feature row is built per prediction unit, a gradient-boosting model
is trained on the features, and its raw predictions are then calibrated,
scored and reported. The stages, their data flow and their storage are
described in [architecture.md](architecture.md#data-flow); the commands that
run them are in the gradient-boosting README.

## The week-ahead contract

- Unit: `(location, component, day X)`. **Knowledge cutoff**: the Sunday
  ending the ISO week before `X`. Every feature must be computable from data
  ≤ cutoff; no feature may peek at week `X`.
- Predictions cover **ISO weekdays (Mon–Fri)** only: Saturday event and bar
  sales cannot be known a week ahead without an event calendar.
- The canonical mensa dataset is the single cleaned table that all features
  are built from. Its format is described in
  [`docs/schemas/mensa.md`](schemas/mensa.md).

### Feature concepts

The model leans on **history**:

- **Cutoff-relative lags** (`lag_last_sold`, `lag_mean4_sold`,
  `lag_gap_days`): sales at the component's most recent occurrences before
  the cutoff.
- **Same-weekday statistics** (`sw_last_sold`, `sw_mean4_sold`): same
  component, same weekday, previous 1–4 weeks.
- **`has_history = 0`**: first occurrence ever, so there is no history to
  compute lags from. This is a known cold-start limitation of history-based
  features.

`sold` is the **target** (normalized portions); everything else is a feature.
Iteration 1 example:

| date | component | sold | weekday | month | veg | lag_last_sold | lag_mean4_sold | sw_mean4_sold | … |
|---|---|---|---|---|---|---|---|---|---|
| 2026-03-17 | Pommes frites Wellenschnitt | 227 | 2 | 3 | vegan | 214 | 220.5 | 218.25 | … |

The full column list and the input basis are in the
[gradient-boosting README](../src/gradient-boosting/README.md#features-iteration-1).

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
  `expm1`. This trades some large-volume tail accuracy for overall MAE. The
  default config that uses it is `v2` ([ADR 0001](adr/0001-promote-config-v2.md)).
- **`iterations`** — max tree count.
- **`random_seed`** — fixed dice; same data + seed = bit-identical model,
  exact reruns.
- **Early stopping** — continuous scoring on the **validation** window (not
  fitted against); enough non-improving trees in a row → stop at the best
  tree count. Answers "how many trees?" without manual tuning.

Pinned values and the config registry are described in the README's
[Evaluation setup](../src/gradient-boosting/README.md#evaluation-setup-frozen-protocol).

## What comes out of one iteration

The model's raw output is `predictions.csv`. Every metric, per-component
report, ladder row and figure is computed from it, so they can be regenerated
without the model. The file inventory is in the README's
[Layout](../src/gradient-boosting/README.md#layout) section.

The provenance record also reports **feature importance**, which works like
permutation importance: shuffling a column and measuring how much accuracy
drops. A column with high importance is one the model relies on heavily.

## How quality is measured

Metric contract: the README's [Evaluation
setup](../src/gradient-boosting/README.md#evaluation-setup-frozen-protocol)
section. Concepts:

- **MAE** — average portions off; the most intuitive metric.
- **RMSE** — same unit, big misses count extra; RMSE > MAE means a few big
  misses exist.
- **Baselines B1/B2** — simple rules the model must beat or it is not worth
  using: B1 "same as last week, same weekday", B2 "component's average so far".
- **relative MAE** — MAE ÷ the component's typical volume; MAE 20 is
  terrible at volume 5, fine at 200.
- **CI95 (bootstrap)** — a metric's ± range under resampling; the wobble
  across test years.
- **bias / rel_bias** (`per_component.csv`) — the *signed* miss:
  `rel_bias` = mean(pred − sold) / mean(sold) × 100; positive =
  overprediction, negative = underprediction. Read percentages together with
  the absolute `bias`: at ~2 portions sold, "+1500 %" is a ~20-portion miss,
  not a catastrophe. Plain RMSE on the raw target systematically overpredicts
  low-volume components, which is the motivation for the log target and the
  calibration layer.
- **seen/unseen split** — known vs never-before-seen components; unseen
  rows split into first occurrences (no cutoff history) and later
  occurrences. History features cannot cover them, so they are reported
  separately.

Valid and invalid relative metrics, the MAPE ban, the aggregation-level
effect, and internal vs external reporting are in
[`evaluation-metrics.md`](evaluation-metrics.md).

## How iterations work

- The ladder adds **exactly one change per iteration** — normally one
  feature group (exception: the calibration iteration, a scoring-layer
  correction that does not touch the model) — against a *frozen* protocol
  (same splits, hyperparameters, seed).
- Everything else identical, two iterations' test-MAE difference measures
  *exactly what the change is worth* (e.g. "embedding value = iter2 − iter1").
- Calibration is a separate scoring-layer row (`iterN-calibrated`), not part
  of the model's own row ([ADR 0002](adr/0002-calibration-as-scoring-layer-row.md)).
  How the calibration factor is computed: [calibration factor](calibration-factor.md).
- Feature sets and hyperparameter configs are append-only registries. A trained
  iteration's entry never changes, so old runs stay reproducible.
- Protocol-level changes (loss, log target, hyperparameters) are never made
  in the middle of the ladder: they become a new named config and an explicit
  re-baseline ([ADR 0001](adr/0001-promote-config-v2.md)). Otherwise the
  iteration deltas would be corrupted.
- Iterations share nothing on disk: each has its own feature table and model
  directory.
- Ladder status and per-iteration results: [`iteration-ladder.md`](iteration-ladder.md).

## Do we train only once?

Yes, by design: one fit per iteration; early stopping picks the tree count;
the frozen model scores the test window once. Repeated test scoring turns the
test set into feedback, and the numbers drift silently. Improvement between
runs comes from new feature groups, not from re-fitting.

Continual retraining on new weeks is a *serving-time* question (the rolling-origin
mode in the [gradient-boosting README](../src/gradient-boosting/README.md#usage));
prediction intervals are a separate serving layer. Both need their own
evaluation protocol before they become part of the default path.
