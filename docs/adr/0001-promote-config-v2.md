# ADR 0001 — Promote config v2 as the pinned training config

- **Status:** Accepted (2026-11-03)
- **Deciders:** Project lead, with the model-improvement experiments
- **Supersedes:** the implicit "config v1 is the pinned default" of the
  frozen protocol
- **Commissioned by:** the hyperparameter re-baseline, the loss ablation,
  the refit/rolling work, and the feature-machinery work

## Context

The pinned config (`v1`: RMSE loss, 1500 iterations, lr 0.05, depth 6,
`early_stopping_rounds=100`) was sized for iteration 1's 12-feature table
and reused unchanged for the 270-feature ladder. Follow-up
experiments re-measured it:

- **Loss/target mismatch (loss ablation):** the ladder trains RMSE (conditional
  mean) but is scored by MAE (conditional median) on a right-skewed target;
  iter3 overpredicted 81% of components. RMSE on `log1p(sold)` wins the
  ablation decisively (test ΔMAE −0.892 [−1.131, −0.680] vs the RMSE
  control) and is seed-robust (−0.871 [−1.107, −0.642] over 4 seeds).
- **Hyperparameter re-baseline:** an 80-trial Optuna TPE study on
  two temporal folds (never the test window) pinned `v2` — trial 23: RMSE
  on `log1p(sold)`, 5000 iterations, `early_stopping_rounds=200`, depth 7,
  lr 0.0699, `l2_leaf_reg` 28.77, Bayesian bootstrap
  (`bagging_temperature` 0.336), `one_hot_max_size` 4, `border_count` 254,
  `SymmetricTree`. Acceptance holds: iter3-v2 vs iter3 paired ΔMAE
  **−0.934 [−1.164, −0.717]** (5-seed two-level CI95), every slice
  improves.
- **Verdict flips under v2 (findings in their own right):** the
  gated-embedding gain over iter2 was partly an artifact of the mis-sized
  v1 package; under v2 the ladder reference would be **iter2-v2**, not
  iter3. The calendar group (iter4) stays an honest null under both
  configs.
- **Known cost:** the log1p tail trade — top-20-volume components regress
  (+26.5 mean ΔMAE vs iter3 under the v2 package), Δvw-MAE +8.74; the
  `mae`-loss tuning landscape is recorded as a follow-up, not measured.

## Decision
1. **Config `v2` is the pinned training config** for iteration 5 and every
   later ladder row. `train.py --config` selects it; the default in
   `configs.py` documentation reflects this (v1 stays registered and
   bit-reproducible for the executed iters 1–4 artifacts and any re-run).
2. **The ladder reference moves to iter2-v2** (plain ungated embeddings
   under v2) per the re-baseline verdict; feature-group deltas for iterations 6+
   attribute against it.
3. **v1 is not deleted.** It remains in the append-only registry as the
   config under which canonical iters 1–4 artifacts were fit; the
   evaluation-setup table in `src/gradient-boosting/README.md` records both.
4. **Open follow-ups (not blocking):** the `mae`-loss tuning landscape
   (the re-baseline recorded it as a follow-up), the iter5 calibration disposition
   (marginal value +1.1% on log1p at v1 hypers — drop/shrink/re-size is still
   to be decided), and the top-20-volume tail policy.

## Implementation status (2026-11-03, superseded by the 2026-11-13 status below)

- **Decision 1 is not yet reflected in code:** `train.py` still has
  `DEFAULT_CONFIG = "v1"`, and the `configs.py`/`fslices.py` docstrings say
  v2 was documented as not the default until promotion was decided. Until the code is
  changed, `train.py` without `--config` trains under v1. Promotion of the
  default is still an open item.
- **Decision 2 is realized on the docs/artifact side** (README ladder
  reference `iter2-v2`; `score.py`/`compare.py` honor the recorded
  `run.json` bases) but code defaults still encode iter3
  (`compare.py` `PAIRED_BASE = {5: 3}`, `tune.py` default reference 3).

## Implementation status (2026-11-13)

- **Decision 1 is now realized in code:** `configs.DEFAULT_CONFIG = "v2"`
  (imported by `train.py`), so `train.py` without `--config` trains v2. The
  canonical iters 1–4 feature-set entries pin `config: v1` — a bare
  `train.py --iteration 1..4` still reproduces the v1 artifacts
  bit-identically (predictions; the `.cbm` differs only in its random model
  GUID, as always), and any other archival re-run passes `--config v1`.
  `run.json` records the resolved config (name + full dict) for every run, so
  a run's package is never inferred from the default of the day.
- **The remaining code defaults named above are not config-default
  decisions:** `compare.py`'s `PAIRED_BASE = {5: 3}` is iteration 5's recorded
  calibration base (iteration 5's calibration is paired against iter3) and `tune.py`'s
  default reference 3 is the re-baseline study's feature set — both unchanged.

## Consequences

- Every future ladder row trains under v2; ΔMAE attributions for
  iterations 6+ compare v2-trained candidates against the iter2-v2
  reference (identical test rows, so paired CIs stay legal).
- Executed iters 1–4 artifacts are untouched; their numbers were produced
  under v1 and stay comparable via the ladder-v2 rerun
  (`ladder-v2.*`, `seeds-v2.*`), which re-fit iters 1–4 under v2.
- The quantile serving work was measured under v1 defaults; its
  serving config follows the v2 pin when it lands (already noted in its
  README section).
