# Calibration factor

The gradient-boosting model tends to overpredict sales for most components.
The calibration layer rescales each component's prediction by a factor
`c_k` before scoring, so `pred' = c_k * pred`. This note describes how the
factor is computed, how its settings were chosen, and why the shrinkage
constant K takes the value it does.

For where calibration sits in the pipeline, see
[ADR 0002](adr/0002-calibration-as-scoring-layer-row.md).

## How the factor is computed

For a component `k`, the factor is fitted on a trailing window of recent
days, using the frozen model's predictions on those rows and the sales that
were known at prediction time.

1. **Closed-form raw factor.** The factor that minimises the sum of absolute
   errors `sum_i |y_i - c * p_i|` is the weighted median of the ratios
   `y_i / p_i`, with weights `p_i`. The fit is closed form, so it is
   deterministic and needs no seed.
2. **Shrinkage toward a global factor.** With `n` fitting rows for the
   component, `c_k = s * c_k_raw + (1 - s) * c_global`, where
   `s = n / (n + K)`. Components with few rows lean on the global factor.
3. **Cap.** The shrunk factor is clipped to `[0.5, 2.0]`. The global factor
   and the fallback path are never capped.
4. **Fallback.** A component with no rows in the window uses the global
   factor.

The three settings are the window length (6 months), the shrinkage constant
(K = 10), and the cap (`[0.5, 2.0]`).

## How the settings were chosen

- **Only data before 2026 was used.** The 2026 test window is reserved for
  scoring each model once. The sweep filters it out and asserts that every
  fitting window ends before its cutoff.
- **Grid.** Window length (3, 6, 12 months), shrinkage K (10, 25, 50), and cap
  (none, `[0.5, 2]`, `[1/3, 3]`, `[0.25, 4]`) were evaluated on a validation
  split (2025-07-01 to 2025-12-24) and on a late 2024 to early 2025 window.
  The second window is inside the base model's training data, so it serves
  only to check the ranking of settings.
- **Metrics.** The primary metric is the paired change in mean absolute error
  (calibrated minus raw), with a day-block bootstrap confidence interval
  (1000 resamples, fixed seed). Guards cover the worst-row damage, the mean of
  the 50 worst rows, the count of rows that get more than 50 units worse, the
  largest absolute log factor, and the fraction of components made worse.
- **Selection rule, fixed before running.** Choose the simplest setting whose
  MAE is within one confidence interval of the best and whose tail guards
  clearly beat the uncalibrated reference. Ties go to fewer changed settings.

The rule selects a cap of `[0.5, 2.0]` with K = 10 and a 6-month window. The
cap keeps the MAE gain of the uncapped form and cuts the worst-row damage.

## Is K = 10 the best value?

K = 10 is not the MAE-optimal value. A wider check over K from 0 to 1000,
with the same window length and cap, found the following on the validation
split:

- **Small K is clearly worse.** K = 0 (no shrinkage) makes the calibrated
  predictions worse than raw, and a small K such as 5 gives back a
  substantial part of the gain.
- **K of roughly 25 to 50 is the MAE-optimal region.** It gives a lower MAE
  than K = 10 and better tail guards with the same cap.
- **Large K trades MAE for tail safety.** K of 250 or 1000 gives up a large
  part of the best MAE gain, though it removes the rows that get more than
  50 units worse.

K = 10 was chosen by the selection rule's tie-break, not by an optimality
criterion. The rule counts a changed K as an extra setting, so the cap-only
form won over the cap-plus-K form. That is a feature of the rule, not
evidence that K = 10 is optimal.

Restricted to components of the `lunch_component` category (components
categorised by their modal menu category), with factors still fitted on all
components, the picture is clearer. K = 50 is the best value for lunch
components on both windows, and K = 10 is clearly weaker: on the secondary
window its confidence interval crosses zero. The best raw-MAE cell for lunch
components, a 12-month window with K = 25 and cap `[0.25, 4.0]`, fails the
tail check the selection rule uses (its largest absolute log factor and its
worst-50 mean are both worse than the 6-month, K = 50 setting). Window length
was not part of this check.

Neither evaluation window is clean. The validation split was used for early
stopping of the base model, and the late 2024 to early 2025 window lies in
the base model's training data. No window is both untouched by training and
out of sample, and the 2026 test window is reserved. These comparisons are
therefore weaker evidence than a clean out-of-sample check would be.

## Pre-registration status

K = 10 is the pre-registered value for calibration refits of later models.
Changing it requires a new pre-registration before the refit is scored on its
test window.

Reproduce the wider check with:

    python3 src/gradient-boosting/gbcal_sweep.py --k-grid 0,5,10,25,50,100,250,1000

The script reads only data before 2026 and writes a table of all cells.
