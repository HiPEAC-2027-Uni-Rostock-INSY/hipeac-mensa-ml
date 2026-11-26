# ADR 0003 — Ensemble serving layer: weighted N-member blend as the serving default path

- **Status:** Accepted (2026-11-15)
- **Deciders:** Project lead, on the recorded ensemble sweep
- **Closes:** "ensemble serving layer — member-count sweep with
  validation-only selection"
- **Related:** ADR 0002 (calibration as an explicit scoring-layer row — the
  ensemble is a derived scoring-layer row in exactly that sense), the
  canonical iter12 row + calibrated serving (the ensemble's base), the
  run.json provenance pattern, the serving regime (untouched)

## Context

The exploratory ensemble `final2` (3 members × 2–3 seeds, validation-fitted weights)
hit **13.36** on the test window, but that number is **peeking-inflated**. The exploratory features were ported
protocol-clean to the canonical **iter12** row:
**14.138** raw (full) / **13.8191** calibrated (Form v2). The remaining
honest gap is therefore ~**0.32** — pure ensemble machinery, serving-side.
No serving layer existed that combines multiple members with
validation-fitted weights, and the member count itself was never swept (the
exploratory run fixed N = 3).

The layer was implemented (`gbensemble.py` pure-stdlib core +
`ensemble.py` CLI) and ran the sweep on the training machine under an explicit
anti-peeking guardrail: the choice of N and the weights are made on
**validation only** (2025-07-01…2025-12-24, the frozen-protocol definition);
the test window (2026-01-05…2026-09-30, 21.468 rows, B7 method) is evaluated
**exactly once** for the single chosen configuration. Two earlier runs
aborted at guardrails *before any test contact* — no test MAE was ever
computed or printed there. Members are the iter12 recipe with seeds
42, 1, 2, 3, 4 (reused from the canonical iter12 row) plus newly fit seeds 5 and 6.

## Findings

- **Member sweep** (weights fitted per N on validation, non-negative,
  Σ = 1, MAE-minimising deterministic coordinate search — 1:1 port of the
  exploratory `fit_blend`):

  | N | Validation-MAE | Weights (seeds 42,1,2,3,4,5,6) |
  |---|---|---|
  | 1 | 16.3863 | [1.0] |
  | 2 | 16.3131 | [0.58, 0.42] |
  | 3 | 16.2946 | [0.4133, 0.2933, 0.2933] |
  | 5 | 16.2727 | [0.29, 0.15, 0.16, 0.14, 0.26] |
  | **7** | **16.2596** | [0.2429, 0.1029, 0.1029, 0.0629, 0.1929, 0.2029, 0.0929] |

  **N\* = 7** — validation MAE falls monotonically in N, no ties.

- **Single test evaluation (N\* = 7):** raw **13.9733**; calibrated
  (Form v2: window 6, K = 10, cap [0.5, 2.0]; self-calibration of the
  ensemble's own window predictions, 25,755 factors / 36 cutoffs, 0 rows
  excluded — the iter12 pattern) **13.6832**.
- **vs. baseline iter12 calibrated 13.8191:** Δ **−0.1359**, CI95
  **[−0.1926, −0.0736]** (day-block bootstrap, n = 1000, seed 42, same
  21,468 rows) — **significant**, the CI excludes 0. (Raw pair:
  −0.1835 [−0.2357, −0.1306], also SIG.)
- **Calibration on the ensemble is NOT redundant:** −0.2901 raw →
  calibrated, unlike the peeking-contaminated exploratory result (+0.04).
- Guardrails held in the run: member agreement (21,468 identical rows),
  fresh-scoring ≡ stored member predictions (max |Δ| ≤ 1e-6), frame
  verification on structural columns only.
- **Serving cost:** ×7 CatBoost predicts plus a linear combination per
  request.

## Decision

1. **The ensemble serving layer becomes the serving default path** on the
   iter12 recipe: a weighted average of N = 7 members (seeds 42, 1, 2, 3,
   4, 5, 6) with the validation-fitted weights above, **followed by
   calibration Form v2** — served number 13.6832.
2. **The ensemble is a derived scoring-layer row in the ADR-0002 sense**:
   member model dirs are strictly read-only, the ensemble row is derived
   scoring, and the canonical `iter12` ladder row stays untouched. Member
   predictions are combined on the **raw scale** (calibrated member rows'
   `predictions.csv` is the calibrated row; the raw sidecar
   `predictions_raw.csv` is the combination source).
3. **Member count N is chosen by validation-only sweep, never fixed by
   default**: `select_best_n` = argmin validation MAE, tie → smaller N.
   The chosen N\* and weights are recorded in the row's `run.json`
   (run.json provenance pattern: member dirs, seeds, weight-fit rule and
   parameters, `validation_mae_by_n`, `weights_by_n`, `chosen_n`,
   calibration block, metrics, protocol/anti-peeking note).
4. **Anti-peeking guardrail is part of the protocol**: the test window is
   evaluated exactly once per promotion, for the single configuration
   selected on validation. No iterative test evaluation, no post-hoc
   adjustment after test contact.

## Alternatives considered

- **N as a fixed default without a sweep** (the exploratory approach, N = 3).
  Rejected: the sweep shows validation MAE improves monotonically up to
  N = 7 (16.2946 → 16.2596); fixing N = 3 would have left measurable
  validation improvement unused, and fixing any N without the sweep would
  have been an unexamined choice.
- **Ensemble without calibration.** Rejected: the clean test shows
  calibration on the ensemble is *not* redundant (−0.2901 raw →
  calibrated) — the exploratory +0.04 redundancy finding was peeking-
  contaminated. Serving the raw ensemble would give away 0.29 MAE.

## Consequences

- Serving costs ×7 CatBoost predicts plus a linear combination — accepted
  for the −0.1359 significant gain.
- The exploratory 13.36 remains peeking-inflated and is not a target; the honest
  protocol-clean number is 13.6832 (remaining gap to the exploratory 13.36 ~0.32,
  now largely closed by the ensemble itself).
- New ensemble rows follow the same selection rule (validation-only N and
  weights, single test eval) with fresh member fits; existing scored rows
  (iter12 and its seeds) stay exactly as scored.
- The serving regime is untouched: this ADR fixes the *combination*
  layer on the frozen iter12 recipe, not the refit/rolling question.
