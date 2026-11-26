# ADR 0002 — Calibration is an explicit scoring-layer row, not the default serving path

- **Status:** Accepted (2026-11-13)
- **Deciders:** Project lead, on the recommendation recorded for iteration 6.
- **Closes:** the "calibrated scoring default" question (the last open question of
  the iteration-5 decision)
- **Related:** ADR 0001 (config v2 / reference `iter2-v2`), the serving
  regime default (still open), the `train.py` default config (orthogonal)

## Context

Iteration 5 (overprediction calibration) is a *scoring-layer* iteration: the
feature table, model and hyperparameters are iter3's, and the per-component
multiplicative correction is applied when scoring.
It delivered the
largest ladder step on the v1 base (−0.780 [−0.907, −0.648] vs iter3) and,
re-based, −0.305 [−0.428, −0.182] vs the v2 reference `iter2-v2` (`iter5-v2`,
14.63 — since passed by `iter4-v2`'s 14.49). Two things were left explicitly
open after iteration 5:

1. the **form** of future calibration refits — resolved by a
   validation-window sweep and **pre-registered 2026-11-02** (trailing
   6-month window, K = 10, shrunk factor capped to [0.5, 2.0]; iter5 itself
   stays frozen, never retro-tuned), and
2. whether **calibrated scoring becomes the default serving path** from
   iter6 on, and how a calibrated iteration enters the ladder.

Facts that bound the decision:

- **iter6 must be scored exactly once** (frozen protocol), so the scoring
  path has to be fixed *before* its test window is touched.
- Two scored precedents exist, with different shapes: the **iter5 pattern**
  (frozen base model + its own row `iter5` / `iter5-v2`, paired against the
  base model) and the **iter4-v2 pattern** (a trained row whose *canonical*
  `predictions.csv` is calibrated, with `predictions_raw.csv` as the
  attribution sidecar and `ladder_paired_base` recorded).
- Under v2 the calibration gain is **real but modest** (−0.305) and already
  partially built into the log1p/v2 scale; iter5's v1 gain came with recorded
  honest costs (RMSE +0.50, vw-MAE +2.70 on the v1 base; the capped form
  removes the pathological tail without touching the MAE gain — post-hoc
  ablation `iter5-calibcap`, ΔMAE +0.0154 n.s. vs iter5).
- **Rolling/refit is not settled**: under v2 rolling is null, the
  trainval-scaled refit is a gain but its promotion is a serving-regime
  decision. Calibration has to be measured *on top of* whatever
  serving regime lands, not assumed additive with it.

## Decision

1. **Calibrated scoring does not become the default serving path from iter6
   on.** Every trained/refit candidate model keeps its raw model output as
   the canonical `predictions.csv` of its ladder row. The **feature-group
   delta attributes on raw scoring** against the ladder reference
   (`iter2-v2`, ADR 0001 decision 2).
2. **Calibration lands as its own scoring-layer ladder row per candidate
   model** (the iter5 pattern), never inside the trained row:
   - a frozen `iterN` model is scored by `score.py --iteration 5
     --base-iteration N` into its own dir
     `data/models/gradient-boosting/iterN-calibrated/` with the
     **pre-registered form v2** (window 6, K = 10, cap [0.5, 2.0]) and the
     canonical `iterN` artifacts untouched; the row label follows the base
     row's dir name (`iterN-v2` -> `iterN-v2-calibrated`), so a later
     row-labelling decision carries over without re-scoring;
   - the row pairs against **its base model `iterN`**, so the paired ΔMAE
     isolates the calibration refit on identical test rows; it is reported
     in the parallel `ladder-calibrated.*` (`compare.py --suffix
     -calibrated`), and the cross-reference comparison (calibrated row vs
     `iter2-v2`) is reported in the README analysis like `iter5-v2`'s.
   - B1/B2 stay uncalibrated, as in iter5.
3. **The calibration effect is measured per model on top of the serving
   regime.** The serving-regime decision (frozen vs rolling/refit) is separate; whichever lands,
   the calibration row is refit on that regime's own predictions. This ADR
   only fixes the *layering* (training artifact vs scoring artifact), not the
   serving regime.
4. **Executed rows stay exactly as scored.** `iter5`, `iter5-v2` and
   `iter4-v2` (the one trained row with calibrated-as-canonical scoring, an
   explicit pre-ADR decision) are never re-graded or re-written; `iter5` /
   `iter5-v2` pin the frozen iter5 form (`ITER5_CALIBRATION_FORM`).
   `iter4-v2`'s style is not continued.

## Alternatives considered

- **(b) Calibrated scoring as the default serving path**, uncalibrated
  numbers kept for attribution (the iter4-v2 shape). Rejected as the future
  default: it couples a trained row's canonical artifact to a scoring
  transform, makes every ladder row's MAE depend on the calibration *form*
  (and invites retro-fitting it), and blurs the feature-group attribution
  the ladder exists for. The attribution sidecar does preserve the raw
  numbers, but the canonical paper row would no longer be the model's own
  output.
- **(c) Drop calibration from the ladder, serve it operationally only.**
  Rejected: the calibration effect must stay measurable (paired ΔMAE + CI on
  identical rows) per candidate model, and the paper's serving scenario needs
  the number. It is also how iter5's gain and costs were established.
- **Default serving path via a `--calibrate`-by-default flag** — rejected for
  the same reason as (b): a default that silently rewrites the trained row's
  predictions.

## Consequences

- **iter6 procedure** (scored once): `train.py --iteration 6` → raw
  `iter6/predictions.csv` (attribution row, `iter6` − `iter2-v2` raw); then
  `score.py --iteration 5 --base-iteration 6` → `iter6-calibrated/`
  (form v2, paired against `iter6`). `compare.py` (canonical ladder) and
  `compare.py --suffix -calibrated` (scoring-layer ladder) produce
  `ladder.*` and `ladder-calibrated.*` respectively.
- **Code defaults**: `score.py` selects the calibration form by base
  iteration — frozen bases 3 / 2 keep the iter5 form, every other base gets
  form v2 — and defaults a refit's output dir to `iterN-calibrated`, so a
  future refit can never overwrite a frozen row. `spotcheck.py
  --calibration` reads the form from the target row's `run.json`, so the
  refit rows are checked with the form they were scored with.
- **Presentation**: the canonical ladder stays the attribution ladder; the
  ladder's serving-quality number for iteration 6+ is its `-calibrated` row.
  Frozen rows keep their headline numbers (`iter5-v2` 14.63, `iter4-v2`
  14.49) — they were scored under earlier decisions and are not comparable
  apples-to-apples with future raw rows; the README says so.
- **Serving-regime interaction**: if serving moves to rolling/refit (rolling is
  null under v2, refit a gain), the calibration row is refit on that
  regime's predictions — the layering decision survives either serving
  regime.
- **Default-config interaction**: `train.py`'s default config only affects how the
  trained row is fit; the calibration row reads the frozen model and the
  recorded hyperparameters, so it follows the base row's config either way.

## Implementation status (2026-11-13)

- `score.py`: form selection by base (`calibration_form_for_base`), safe
  default out-dir per base, `ladder_row` recorded in the calibration
  `run.json`.
- `compare.py`: `--suffix -calibrated` (and `-v2-calibrated`) reads the
  scoring-layer row and pairs it against its base row under the ladder's
  prefix suffix for the paired delta; no change for existing canonical /
  `-v2` runs. `spotcheck.py` documents that a refit row is checked with the
  form recorded in its own `run.json`.
- `test_calibration_row.py`: stdlib-only tests for the form selection, the
  safe default row and the suffix mapping (heavy imports faked, the
  `test_gbmatrix.py` pattern).
- Docs: `src/gradient-boosting/README.md` updated to describe the layering.
- Not yet run: any `score.py`/`compare.py`/`spotcheck.py` execution needs
  the training machine (pandas/catboost); the iter6 row itself is produced
  when iteration 6 is executed.