# Evaluation metrics — which ones are valid, and what we report

Relative-metric policy for this target: which are valid, which are traps, how
the aggregation level moves a number, what we report internally vs externally.
The metric contract (definitions, aggregates, bootstrap setup) is
[`src/gradient-boosting/README.md#evaluation-setup-frozen-protocol`](../src/gradient-boosting/README.md#evaluation-setup-frozen-protocol);
the concepts (MAE, RMSE, b1/b2, relative MAE, CI95, bias) are
[`gradient-boosting-guide.md#how-quality-is-measured`](gradient-boosting-guide.md#how-quality-is-measured).
How much tail damage is acceptable is not decided here — that trade-off is a
project policy decision.

## The three questions a metric must answer

A metric answers at most one. Report one per question, or the number is
unreadable:

1. **Magnitude**, portions off → `MAE`.
2. **Relative**, miss vs the dish's own volume → `rel_err` / `MAAPE` /
   `WAPE`.
3. **Against a dumb rule**, worth anything at all → `b1`/`b2` and metrics
   normalized by them (`MASE`).

## Metric catalogue

`y` = `sold`, `ŷ` = `pred`, `e = ŷ − y`. All computed on the frozen test rows.

| metric | definition | answers | valid here? |
|---|---|---|---|
| `MAE` | `mean(|e|)` | magnitude, in portions | **yes — headline** |
| `RMSE` | `sqrt(mean(e²))` | magnitude, big misses weighted | yes, as a declared cost |
| `rel_err` | `e / norm`, `norm` = component cutoff-mean | per-row relative miss, signed | yes, with the signed mean |
| `rel-MAE` | `mean(|rel_err|)` | relative miss, volume-normalized | yes |
| `vw-MAE` | volume-weighted MAE | magnitude, weighted by dish importance | yes, as a declared cost |
| `WAPE` | `Σ|e| / Σy` | total relative error, volume-weighted | **yes — the external headline** |
| `MAAPE` | `mean(arctan(|e|/y))` | relative error, bounded per row | yes — the fair per-row relative |
| `MASE` | `MAE / MAE(b1)` | lift over the naive baseline | **yes — the robust claim** |
| `median APE` | `median(|e|/y)` | typical row, outlier-insensitive | yes, as a companion to WAPE |
| `sMAPE` | `mean(2|e| / (|ŷ|+|y|))` | symmetric relative error | yes, but rarely informative |
| `MAPE` | `mean(|e|/y)` | — | **no — see below** |
| `R²` | 1 − SS_res/SS_tot | variance explained | no — meaningless on this target |

## Why MAPE is invalid here

MAPE divides by the observed value: a row selling **1 portion** scores 100 %
for a one-portion miss, 300 % for a three-portion miss. On our test window:

- all 21,468 rows: MAPE **91.2 %**;
- `sold == 1` — 3,373 rows, 15.7 % — carries **50.2 %** of the entire MAPE
  mass;
- the same forecasts read 53.8 % above `sold > 1`, 42.6 % above `sold > 5`,
  38.1 % above `sold > 10`.

A denominator artefact, not a statement about the model — and it moves by
tens of points with a threshold nobody pre-registered. Posch et al. (2022)
refuse MAPE for exactly this reason ("can not deal with zero values"). **Do
not report MAPE — not internally as a headline, not externally at all.**

## The aggregation trap

Same model, same days, different aggregation level, wildly different relative
error. Published canteen numbers:

| level | published | ours |
|---|---|---|
| daily total per menu type, 13,000/day | MAPE 3.6 % (Bento 2023) | — |
| site-day covers, ~190/day | MAPE 8.3 % (Aydın 2025) | — |
| **component × day** | **WAPE 0.736** (Posch 2022) | **WAPE 0.320** |

A ~20× top-to-bottom gap, from aggregation alone. **Every relative number
must carry its granularity and horizon** — otherwise it is a mood, not a
number.

### The ladder, measured on one model

Identical forecasts, identical 21,468 rows, identical days; only the level
changes:

| level | n | MAPE | WAPE |
|---|---|---|---|
| component × day (published granularity) | 21,468 | **91.18 %** | 0.320 |
| site-day total | 173 | **8.94 %** | 0.090 |
| location-week total | 36 | **6.70 %** | 0.070 |

A 13× MAPE drop, zero model change. Comparisons across granularities that do
not fix this axis are meaningless.

## The counting noise floor

Counts are noisy, so MAPE has an irreducible floor. A perfect model that
knows the true rate `λ` scores `E|X − λ|/λ ≈ sqrt(2/πλ)`:

| true rate | floor MAPE |
|---|---|
| 1 portion | **79.8 %** |
| 43 portions (our row mean) | 12.2 % |
| 192 portions | 5.8 % |
| 5,308 portions (our site-day) | 1.1 % |

Row-level MAPE is 91.2 % and always will be: **15.7 % of rows sell exactly
one portion**, where even a perfect model scores ~80 %. The floor over our
volume mix is **34.1 %** — 91.2 % is **2.67×** irreducible noise, not 91
points of model failure.

| bucket | n | MAPE | floor | ratio |
|---|---|---|---|---|
| `sold = 1` | 3,378 | 296.9 % | 79.8 % | 3.72× |
| 2–4 | 4,805 | 76.7 % | 49.5 % | 1.55× |
| 5–9 | 2,937 | 62.0 % | 31.5 % | 1.97× |
| 10–24 | 3,316 | 51.7 % | 20.8 % | 2.49× |
| 25–49 | 1,853 | 44.7 % | 13.7 % | 3.26× |
| 50–99 | 1,917 | 35.3 % | 9.5 % | 3.74× |
| 100+ | 3,262 | 25.1 % | 6.1 % | 4.10× |

**`MAPE ÷ floor` is the portable version of the metric** — the forecastable
share of the error; the only form in which a MAPE compares across datasets
with different volume mixes.

## The same floor applies to sMAPE

sMAPE has the same problem, and it is the metric other canteen papers quote
most. For a perfect model that knows the true rate `λ`, the floor is
`E[2|X − λ|/(X + λ)]`, `X ~ Poisson(λ)`:

| true rate `λ` | floor sMAPE |
|---|---|
| 1 portion | **94.3 %** |
| 2 | 63.2 % |
| 5 | 37.5 % |
| 10 | 25.9 % |
| 20 | 18.1 % |
| 43 (our row mean) | 12.2 % |
| 100 | 8.0 % |
| 192 (our `sold >= 100` mean) | 5.8 % |

The floor over our mix is **35.6 %** (at the model's predicted rate; 37.8 % at
realised `sold`); our sMAPE is **40.95 %**. **≈87 % of our sMAPE is counting
noise**, the remaining ~5 points forecastable: we sit at **1.08–1.18× the
floor**, not at 41 points of model failure.

The ratio is a sanity check on this dataset, not a cross-dataset normaliser —
and it cuts both ways: it flatters a low-volume mix (the floor swallows
everything; ours reads 1.15× only for that reason) and punishes a high-volume
one (small error ÷ tiny floor = large multiple). To compare models on
different mixes, **match the volume first**: on our own `pred >= 100` slice
(3,107 rows, mean 182 portions/prediction), sMAPE **27.6 %** vs floor
**6.25 %** — **4.4×** — staying 4.4–4.8× up to `pred >= 200`. That is the
number to put next to a high-volume published figure, not the 1.15×.

Per bucket (floor at the bucket's mean predicted rate; `n` read from
`predictions.csv` — the MAPE table above carries an `n` column from an earlier
pass, off by ≤ 6 rows per bucket):

| bucket | n | sMAPE | floor | ratio |
|---|---|---|---|---|
| `sold = 1` | 3,373 | 56.7 % | 71.3 % | 0.80× |
| 2–4 | 4,804 | 41.2 % | 56.7 % | 0.73× |
| 5–9 | 2,936 | 42.2 % | 36.1 % | 1.17× |
| 10–24 | 3,313 | 39.6 % | 22.5 % | 1.76× |
| 25–49 | 1,847 | 38.2 % | 14.8 % | 2.58× |
| 50–99 | 1,912 | 34.9 % | 10.3 % | 3.38× |
| 100+ | 3,262 | 29.4 % | 6.9 % | 4.24× |

Ratios below 1 in the two smallest buckets are a selection artefact, not
model skill: a row that *realised* `sold = 1` is disproportionately a low draw
from a rate of ~4 (the model's mean prediction on those rows is 3.9), so its
bucket floor — computed at that mean rate — overstates what is achievable on
exactly those rows. Use the aggregate and the `λ` table above; do not quote a
per-bucket ratio below 1.

Reading published numbers:

- **Horizon is not the explanation.** sMAPE by lead time on identical rows:
  h = 1 **39.84 %**, h = 2 40.26 %, h = 3 40.14 %, h = 4 41.92 %, h = 5
  42.75 % (h = 6–7 have no rows — the mensa is closed). A 1-day-ahead
  evaluation of our model would still read ~40 %: volume mix, not horizon,
  explains the distance to a paper's 20 % figure.
- **A published sMAPE implies a volume level.** `sMAPE <= 20 %` requires a
  mean of **≳17 portions per prediction**, `<= 15 %` of **≳29**. Our median
  is **8** portions per row; 38.1 % of rows sit at `sold <= 4` and carry
  44.4 % of the sMAPE mass. Ask for the mean volume per prediction before
  comparing two sMAPEs — the same question as the granularity column in
  [the aggregation trap](#the-aggregation-trap).

### The floor does not apply to aggregates

Site-day volume is not Poisson, so the Poisson floor does not apply: floor
**1.1 %** vs our **8.94 %** is an 8.2× ratio that means nothing. Our daily
totals have CV **18.1 %** against a Poisson CV of 1.4 % — the variance is
structural (menu, attendance, weekday), not counting noise. The honest floor
for an aggregate is **the constant forecast**:

| | MAPE | constant-mean floor | ratio to constant |
|---|---|---|---|
| ours, site-day | 8.94 % | 16.41 % | **0.54×** |
| Aydın 2025, site-day covers | 8.32 % | ~9.9 % (their CV 12.4 %) | 0.84× |

Raw MAPE puts us slightly behind Aydın (8.94 % vs 8.32 %); normalized to the
achievable, we cut the constant forecast's error by 46 % where they cut it by
16 %. **Use the floor that matches the target: Poisson for near-count series,
constant-forecast for aggregates with structural variance.**

## What we report

### Internal (ladder, iteration decisions)

**`MAE`** is primary; the ladder is built on it. **`RMSE`**, **`vw-MAE`**,
**`rel-MAE`** ride alongside as declared costs (the volume-tail policy governs
how they are judged). Every step is compared against b1/b2 on identical rows; every
metric carries its CI95 from the day-block bootstrap.

### External (README headline, papers, vendor conversations)

In this order:

1. **`WAPE`** — total relative error, volume-weighted, immune to the
   small-denominator explosion.
2. **`MAE` in portions** — the unit the kitchen thinks in.
3. **`MASE`** / lift over b1 and b2 — the claim that survives dataset
   differences best.
4. **`median APE`** — the typical row, so one bad staple cannot hide.
5. **the high-volume bucket (`sold >= 100`)** — where the money is and where
   the denominators are honest.

Never: `MAPE`, `R²`, or any relative number without its granularity, horizon
and row count.

### Current reference values

`iter12-ensemble`, calibrated, 21,468 test rows (2026-01-05 … 2026-09-30),
771 components. Provenance is recorded with the run artifacts.

| metric | all rows | `sold >= 50` | `sold >= 100` |
|---|---|---|---|
| n | 21,468 | 5,179 | 3,262 |
| MAE | 13.68 | 39.90 | 48.35 |
| WAPE | 0.320 | 0.270 | 0.252 |
| MAAPE | 0.382 | 0.262 | 0.234 |
| MASE (vs b1) | 0.665 | 0.799 | 0.819 |
| median APE | 30.1 % | — | — |
| sMAPE | 41.0 % | — | — |

Baselines, all rows: b1 `MAE` 20.58, b2 `MAE` 20.26 — 33.5 % / 32.5 % better.
`sold >= 100`: b1 59.04, b2 54.17 — 18.1 % / 10.7 % better. Lift shrinks with
volume while volume-weighted error improves; both are true, both are
reported.

## Comparability checklist

Before any external number is compared with ours, confirm:

- [ ] **same metric formula** — a "90 % accuracy" is not a metric until the
      formula is named;
- [ ] **same target** — guest count ≠ portions per component ≠ daily total;
- [ ] **same granularity and aggregation** — rows scored; averaged over
      dishes or over days;
- [ ] **same horizon** — 1–7 days is not 6 weeks;
- [ ] **same evaluation discipline** — held-out vs in-sample;
      rolling-origin vs single split;
- [ ] **a named baseline with its value on the same rows** — and, for a
      relative metric, **the achievable floor** (Poisson for counts,
      constant-forecast for aggregates).

If any box is unchecked, the comparison is not made: describe it as
incomparable, naming the missing item.
