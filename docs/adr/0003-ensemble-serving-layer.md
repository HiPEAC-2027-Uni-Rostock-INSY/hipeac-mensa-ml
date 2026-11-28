# ADR 0003 — Ensemble serving layer: weighted N-member blend as the serving default path

- **Status:** Accepted (2026-11-15)
- **Deciders:** Project lead, on the recorded ensemble sweep
- **Resolves:** how the serving layer combines several members (member count
  and weights), selected on validation data only.
- **Related:** ADR 0002 (calibration as an explicit scoring-layer row — the
  ensemble is a derived scoring-layer row in exactly that sense); the
  canonical iter12 row and its calibrated serving (the ensemble's base); the
  `run.json` provenance pattern; the serving regime (untouched by this ADR).

## Context

An exploratory ensemble (3 members × 2–3 seeds, validation-fitted weights)
reached 13.36 on the test window. That number is inflated by peeking and is
not a target. Its features, ported protocol-clean to the canonical **iter12**
row, give **14.138** raw and **13.8191** calibrated (Form v2) on the same test
window. The remaining gap to the exploratory number (about 0.32) is what a
serving-side ensemble is meant to close.

No serving layer combined multiple members with validation-fitted weights,
and the member count had never been swept (the exploratory run fixed N = 3).

## Protocol

The member count N and the weights are chosen on **validation only**
(2025-07-01…2025-12-24, the frozen-protocol definition). The test window
(2026-01-05…2026-09-30, 21,468 rows, B7 method) is evaluated **exactly once**,
for the single configuration chosen on validation. Members are the iter12
recipe with seeds 42, 1, 2, 3, 4 (reused from the canonical iter12 row) plus
newly fit seeds 5 and 6.

## Findings

- **Member sweep** (validation window; weights fitted per N, non-negative,
  Σ = 1, MAE-minimising deterministic coordinate search — 1:1 port of the
  exploratory `fit_blend`):

  | N | Validation-MAE | Weights (seeds 42,1,2,3,4,5,6) |
  |---|---|---|
  | 1 | 16.3863 | [1.0] |
  | 2 | 16.3131 | [0.58, 0.42] |
  | 3 | 16.2946 | [0.4133, 0.2933, 0.2933] |
  | 5 | 16.2727 | [0.29, 0.15, 0.16, 0.14, 0.26] |
  | **7** | **16.2596** | [0.2429, 0.1029, 0.1029, 0.0629, 0.1929, 0.2029, 0.0929] |

  **N\* = 7**: validation MAE falls monotonically in N, with no ties.

- **Single test evaluation (N\* = 7, test window above):** raw **13.9733**;
  calibrated (Form v2: window 6, K = 10, cap [0.5, 2.0]; self-calibration of
  the ensemble's own window predictions, 25,755 factors over 36 cutoffs, 0
  rows excluded, the iter12 pattern) **13.6832**.
- **vs. baseline iter12 calibrated 13.8191:** Δ **−0.1359**, CI95
  **[−0.1926, −0.0736]** (day-block bootstrap, n = 1000, seed 42, same
  21,468 rows), significant. Raw pair: −0.1835 [−0.2357, −0.1306], also
  significant.
- **Calibration on the ensemble is not redundant:** −0.2901 raw →
  calibrated, unlike the peeking-contaminated exploratory result (+0.04).
- Checks: all 21,468 test rows agree across members; fresh scoring matches
  the stored member predictions (max |Δ| ≤ 1e-6).
- **Serving cost:** ×7 CatBoost predicts plus a linear combination per
  request.

## Decision

1. **The ensemble serving layer is the serving default path** on the iter12
   recipe: a weighted average of N = 7 members (seeds 42, 1, 2, 3, 4, 5, 6)
   with the validation-fitted weights above, **followed by calibration Form
   v2**. Served test MAE: 13.6832.
2. **The ensemble is a derived scoring-layer row in the ADR-0002 sense**:
   member model dirs are strictly read-only, the ensemble row is derived
   scoring, and the canonical `iter12` ladder row is untouched. Member
   predictions are combined on the **raw scale** (a calibrated member row's
   `predictions.csv` is its calibrated output; the raw sidecar
   `predictions_raw.csv` is the combination source).
3. **Member count N is chosen by validation-only sweep, never fixed by
   default**: `select_best_n` takes the argmin of validation MAE, with ties
   resolved to the smaller N. The chosen N\* and weights are recorded in the
   row's `run.json` (member dirs, seeds, weight-fit rule and parameters,
   `validation_mae_by_n`, `weights_by_n`, `chosen_n`, calibration block,
   metrics, protocol note).
4. **The anti-peeking guardrail is part of the protocol**: the test window is
   evaluated exactly once per promotion, for the single configuration
   selected on validation. No iterative test evaluation and no post-hoc
   adjustment after test contact.

## Alternatives considered

- **N as a fixed default without a sweep** (the exploratory approach, N = 3).
  Rejected: validation MAE improves monotonically up to N = 7 (16.2946 →
  16.2596). Fixing N = 3 would leave measurable validation improvement
  unused, and fixing any N without the sweep would be an unexamined choice.
- **Ensemble without calibration.** Rejected: calibration on the ensemble is
  not redundant (−0.2901 raw → calibrated). The exploratory +0.04 redundancy
  finding was peeking-contaminated. Serving the raw ensemble would give up
  0.29 MAE.

## Consequences

- Serving costs ×7 CatBoost predicts plus a linear combination. This is
  accepted for the significant −0.1359 gain.
- The exploratory 13.36 is peeking-inflated and is not a target. The
  protocol-clean served number is 13.6832.
- New ensemble rows follow the same selection rule (validation-only N and
  weights, single test evaluation) with fresh member fits. Existing scored
  rows (iter12 and its seeds) stay exactly as scored.
- The serving regime is untouched: this ADR fixes the *combination* layer on
  the iter12 recipe, not the refit/rolling question.
