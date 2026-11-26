# ADR 0004 — Re-baseline the ladder on `iter12-status` (iter12 + semester status)

- **Status:** Accepted (2026-11-21)
- **Deciders:** Project lead, on the recorded run
- **Closes:** "iter12 + semester_status combination row; re-baseline
  the ladder"
- **Supersedes (reference only):** the *reference row* choice of
  [ADR 0001](0001-promote-config-v2.md) — config `v2` stays the registry
  default; only the row future Δs are paired against changes
- **Related:** the iter12 canonical row, iter4-v2 definition,
  ADR 0002 (calibration as a scoring-layer row), ADR 0003 (ensemble serving
  layer — untouched by this decision)

## Context

Since ADR 0001 the ladder's reference for feature-group attribution has been
**`iter2-v2`** (plain embeddings under config `v2`, test MAE 14.94 SIG). Two
feature gains accumulated on top of it, on **separate** rows:

- **iter12**: week-pattern `wp_*` + conditional history `hc_*` +
  history extras `hx_*`, 268 → 284 columns, **−0.781 SIG**. Its one honest
  cost: **break weeks +0.71 SIG worse** than the reference.
- **iter4-v2**: the single categorical `semester_status`, 268 → 269 columns,
  **−0.166 SIG** against `iter5-v2`.

The combination was never fit: iter4-v2 sits on the iter5-v2 (calibrated)
basis, iter12 on the plain iter2 basis. Because iter12's regression landed
exactly in break weeks — the regime `semester_status` encodes — the open
question was whether the status column *recovers* that regression or is
*redundant* with `hc_*` (which already conditions on the offering pattern).

A registry entry was added **`"12-status"`** (append-only: entry 12's 284
columns + `semester_status` = 285) and ran it on the training machine under the frozen
protocol, 3 seeds, with the identical calibration form for both rows
(Form v2: window 6, K = 10, cap [0.5, 2.0]).

## Findings

| row | 3-seed MAE | spread |
|---|---|---|
| `iter2-v2` (current reference) | 14.922 ± 0.025 | 14.89–14.94 |
| `iter12` (284 cols) | 14.141 ± 0.129 | 14.00–14.26 |
| **`12-status`** (285 cols) | **14.083 ± 0.013** | 14.070–14.096 |

- **vs `iter12`: −0.058 [−0.188, +0.078] n.s.** — the combination is a level
  gain, not a measurable second feature gain. `semester_status` is largely
  redundant with `hc_*`.
- **vs `iter2-v2`: −0.839 [−1.030, −0.655] SIG.**
- **Break weeks: −0.809 [−1.677, +0.113]** n.s. under the fixed rule, but
  negative in all three seeds (−0.76 / −1.05 / −0.61) and it removes the
  regression: `iter12` was **+0.71 SIG worse** than `iter2-v2` on break
  weeks, `12-status` is **−0.10 n.s.**
- **Seed stability: ±0.013 vs ±0.129** — a 10× tighter spread than iter12.
- Slices vs `iter12` improving under the fixed rule: `unseen_first`
  −1.979 [−3.762, −0.231] SIG, `project_week` −0.518 [−0.992, −0.045] SIG.
- **Calibrated serving (seed 42): 13.7329** vs `iter12` 13.8191 — the best
  single-model row on record (the 7-member ensemble of ADR 0003 remains
  ahead at 13.6832).

## Decision

1. **`iter12-status` becomes the ladder reference** for future feature-group
   rows: new rows pair against its raw 3-seed MAE (**14.083**), replacing
   `iter2-v2` as the comparison base.
2. **It is recorded as a combination row, not a feature group.** Its +1
   column carries no significant head-to-head gain; the ladder attribution
   stays with `iter12` (the `wp_*`/`hc_*`/`hx_*` groups) and iter4-v2
   (`semester_status`). No claim of a new feature group is made.
3. **`iter2-v2` stays the historical anchor** for the already-scored rows
   1–12 and for the figure: existing ΔMAEs are **not** recomputed, and no
   frozen row is re-scored. Re-baselining changes future comparisons only.
4. **`iter12-status` is the canonical single-model serving row** (calibrated
   13.7329). The ADR-0003 ensemble path remains the serving default at
   13.6832 until it is re-derived on the new baseline; the two are separate
   decisions (combination layer vs feature set).
5. The row keeps the standard scoring-layer discipline of ADR 0002: raw
   scoring is the stored `predictions.csv` companion `predictions_raw.csv`,
   and calibration is applied as its own form-v2 refit (recorded in
   `run.json`), never as the trained row's default.

## Alternatives considered

- **Keep `iter2-v2` as the reference.** Rejected: future rows would have to
  carry down iter12's known break-week regression *and* its seed noise
  (±0.129) inside every Δ, making small gains undistinguishable. A
  reference should be the best stable model, not the historical one.
- **Promote `12-status` as a new feature group ("iter13").** Rejected: the
  head-to-head against its base is n.s. — calling a redundant column a
  feature gain would overstate the record and double-count the iter12
  result.
- **Re-baseline on the calibrated ensemble (13.6832).** Rejected: the
  ensemble is a serving-layer derivation (ADR 0003), not a feature basis;
  pairing feature rows against a 7-member blend would mix the two axes and
  multiply the CI work by 7.

## Consequences

- Future feature rows (`--base`/`--candidate` in `seeds_compare.py`, and the
  paired Δs in the README/iteration ladder) use `iter12-status`.
- The figure keeps its zero at naive iter1 and its config-v2 marker; the
  re-baseline appears as a documented reference change, not a new bar.
- Rows executed before this ADR stay exactly as scored; nothing is
  recomputed retroactively (same policy as ADR 0001).
- The ensemble/serving line (ADR 0003) should be re-derived on the new
  feature set before its number is compared to a future row — an explicitly
  open follow-up, not part of this decision.
