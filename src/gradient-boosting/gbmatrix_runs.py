"""Append-only registry of named batch runs for ``gbmatrix.py``.

One entry per named run of the "smart variant" matrix — the curated
config x loss x seed x feature-variant combinations that the study
questions demand, re-executed as ONE batch on the training hosts
instead of hand-written command sequences.

Append-only: once an entry has been executed, its steps never change, so
every logged sweep row stays reproducible as
``gbmatrix.py dry-run --only <name>`` at any time. Adding an entry never
changes an existing one (same convention as ``configs.py`` / ``features.py``).

Entry schema::

    "<run-id>": {
        "description": "what this run measures and which item it serves",
        "steps": [                       # executed in order, cwd = repo root
            ["src/gradient-boosting/train.py", "--iteration", "2", ...],
            ["src/gradient-boosting/report.py", ...],
        ],
        "est_minutes": 5,                # optional wall-clock hint on ONE training host
                                         # unit; used for greedy (LPT) shard
                                         # balancing across the two training hosts
        "done_marker": "data/tuning/mae-v3.sqlite",   # optional; default:
        # the entry's output model dir containing run.json + predictions.csv
    }

``est_minutes`` assumptions (from the recorded v2 study: 80 trials x 2
folds ~= 2.5 h on one unit => ~1 min per fold-fit at the 5000/200 cap):
a train+report on iter2 ~ 5 min, a refit entry ~ 10, rolling monthly (9
folds) ~ 20 / weekly (39 folds) ~ 75, an iter10/iter11 process+train+report
~ 25-30, the 80-trial mae study ~ 150. The runner logs measured
``wall_seconds`` per entry, so these hints converge to real numbers.

Guardrails enforced by ``gbmatrix.py validate`` (never trust defaults):

- every ``train.py`` step passes ``--config`` explicitly (never rely
  on the registry default, which is ``v2`` since the promotion) and
  ``--model-dir`` pointing at a *tagged* dir under
  ``data/models/gradient-boosting/`` — a canonical ``iter<N>`` dir is
  rejected, so ladder artifacts stay untouched;
- ``--loss`` / ``--iteration`` / ``--variant`` values must exist in the
  registries (``train.LOSS_SPECS``, ``features.FEATURE_SETS`` incl. the
  entry's ``variants`` map);
- ``process.py`` steps pass a tagged ``--out`` feature table;
- ``rolling.py`` steps pass a tagged ``--out-dir``.

Paths reference data that lives on the training host only (``data/`` is gitignored) —
validation checks structure, never file existence.
"""

# fmt: off
RUNS = {
    # --- refit + rolling-origin retraining under config v2 ---------
    # Reference: iter2-v2 (ADR 0001). How the rolling fold tree count is
    # derived under v2 is its own open question — these entries only
    # express the commands.
    "i003-refit-v2-trainval": {
        "description": "refit and rolling-retraining study stage-1 refit (train+val, best+1 trees) under config v2, base iter2",
        "est_minutes": 10,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--refit", "trainval",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-refit-trainval"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-refit-trainval"],
        ],
    },
    "i003-refit-v2-trainval-scaled": {
        "description": "refit and rolling-retraining study stage-1 refit (train+val, row-scaled tree count) under config v2, base iter2",
        "est_minutes": 10,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--refit", "trainval-scaled",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-refit-trainval-scaled"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-refit-trainval-scaled"],
        ],
    },
    "i003-rolling-v2-monthly": {
        "description": "rolling-origin retraining (monthly, 9 folds) under the v2 base fit iter2-v2",
        "est_minutes": 20,
        "steps": [
            ["src/gradient-boosting/rolling.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2",
             "--cadence", "monthly",
             "--out-dir", "data/models/gradient-boosting/iter2-v2-rolling-monthly"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-rolling-monthly"],
        ],
    },
    "i003-rolling-v2-weekly": {
        "description": "rolling-origin retraining (weekly, 39 folds) under the v2 base fit iter2-v2",
        "est_minutes": 75,
        "steps": [
            ["src/gradient-boosting/rolling.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2",
             "--cadence", "weekly",
             "--out-dir", "data/models/gradient-boosting/iter2-v2-rolling-weekly"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-rolling-weekly"],
        ],
    },
    # --- embedding-prior study ablation matrix under config v2 vs iter2-v2 --------
    # f3's v1 gain (-0.108) is below the seed std (~0.12), so f3 gets the
    # 3-seed treatment (seed-variance study rule); f23 single-seed as the screen.
    "i007-f3-v2": {
        "description": "embedding-prior study variant f3 (category + PCA) under config v2, seed 42",
        "est_minutes": 25,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "11",
             "--variant", "f3",
             "--out", "data/features/gradient-boosting/iter11-f3.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "11",
             "--variant", "f3", "--config", "v2",
             "--model-dir", "data/models/gradient-boosting/iter11-f3-v2"],
            ["src/gradient-boosting/report.py", "--iteration", "11",
             "--model-dir", "data/models/gradient-boosting/iter11-f3-v2"],
        ],
    },
    "i007-f3-v2-seed1": {
        "description": "embedding-prior study variant f3 under config v2, seed 1 (seed-robustness; own process step + feature table so the entry is shard-independent and never races another entry's iter11-f3.csv on a shared fs)",
        "est_minutes": 25,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "11",
             "--variant", "f3",
             "--out", "data/features/gradient-boosting/iter11-f3-seed1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "11",
             "--variant", "f3", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter11-f3-seed1.csv",
             "--model-dir", "data/models/gradient-boosting/iter11-f3-v2-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "11",
             "--model-dir", "data/models/gradient-boosting/iter11-f3-v2-seed1"],
        ],
    },
    "i007-f3-v2-seed2": {
        "description": "embedding-prior study variant f3 under config v2, seed 2 (seed-robustness; own process step + feature table so the entry is shard-independent and never races another entry's iter11-f3.csv on a shared fs)",
        "est_minutes": 25,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "11",
             "--variant", "f3",
             "--out", "data/features/gradient-boosting/iter11-f3-seed2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "11",
             "--variant", "f3", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter11-f3-seed2.csv",
             "--model-dir", "data/models/gradient-boosting/iter11-f3-v2-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "11",
             "--model-dir", "data/models/gradient-boosting/iter11-f3-v2-seed2"],
        ],
    },
    "i007-f23-v2": {
        "description": "embedding-prior study variant f23 (category + kNN + PCA) under config v2, seed 42",
        "est_minutes": 25,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "11",
             "--variant", "f23",
             "--out", "data/features/gradient-boosting/iter11-f23.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "11",
             "--variant", "f23", "--config", "v2",
             "--model-dir", "data/models/gradient-boosting/iter11-f23-v2"],
            ["src/gradient-boosting/report.py", "--iteration", "11",
             "--model-dir", "data/models/gradient-boosting/iter11-f23-v2"],
        ],
    },
    # --- quantile serving model under config v2 ---------------------
    "i008-quantiles-v2": {
        "description": "MultiQuantile P10/P50/P90 on the iter2-v2 feature basis under config v2, + CQR report",
        "est_minutes": 10,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--loss", "multiquantile",
             "--alphas", "0.1,0.5,0.9",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-quantiles"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-quantiles"],
            ["src/gradient-boosting/report_quantiles.py",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-quantiles"],
        ],
    },
    # --- the mae-loss tuning landscape ------------------------------
    # This is a tune.py SEARCH (not a variant re-run): same protocol as the
    # v2 study but under the loss ablation's conservative mae loss. Resumable SQLite +
    # its own trial CSV log; the sweep row just marks it done via the study.
    "i001-mae-study": {
        "description": "Optuna TPE study under the mae loss (hyperparameter re-baseline protocol, folds <= 2025; v2 study was 80 trials x 2 folds ~= 2.5 h)",
        "est_minutes": 150,
        "done_marker": "data/tuning/mae-v3.sqlite",
        "steps": [
            ["src/gradient-boosting/tune.py", "--iteration", "3",
             "--loss", "mae", "--trials", "80",
             "--study", "data/tuning/mae-v3.sqlite"],
        ],
    },
    # --- loss x v2-hypers cells on the iter2 reference ----------------------
    # Loss ablation measured the losses under v1 only; v2's hypers were tuned under
    # log1p only — the loss x tuned-hypers interaction is unmeasured.
    # NOTE: --config v2 pins loss=RMSE/log1p/eval=MAE as ONE package, so each
    # cell passes --target-transform none explicitly to get loss ablation raw-sold
    # semantics under v2's tuned hypers (non-default flags override the
    # config package in train.py). huber stays dropped (loss ablation: only if the
    # others are inconclusive).
    "loss-v2-mae": {
        "description": "loss ablation mae loss on raw sold under v2's tuned hypers (iter2), seed 42",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--loss", "mae", "--target-transform", "none",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-mae"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-mae"],
        ],
    },
    "loss-v2-mae-seed1": {
        "description": "loss ablation mae loss under v2 hypers (iter2), seed 1 (the tail policy couples to mae)",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--loss", "mae", "--target-transform", "none",
             "--seed", "1",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-mae-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-mae-seed1"],
        ],
    },
    "loss-v2-mae-seed2": {
        "description": "loss ablation mae loss under v2 hypers (iter2), seed 2",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--loss", "mae", "--target-transform", "none",
             "--seed", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-mae-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-mae-seed2"],
        ],
    },
    "loss-v2-rmse-raw": {
        "description": "plain RMSE on raw sold under v2's tuned hypers (iter2) — isolates the log1p transform from the tuned hypers",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--loss", "rmse", "--target-transform", "none",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-rmse-raw"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-rmse-raw"],
        ],
    },
    "loss-v2-q50": {
        "description": "median (Quantile alpha=0.5) loss on raw sold under v2 hypers (iter2)",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--loss", "q50", "--target-transform", "none",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-q50"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-q50"],
        ],
    },
    "loss-v2-tweedie": {
        "description": "Tweedie(1.5) loss on raw sold under v2 hypers (iter2)",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--loss", "tweedie", "--target-transform", "none",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-tweedie"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-tweedie"],
        ],
    },
    "loss-v2-poisson": {
        "description": "Poisson loss on raw sold under v2 hypers (iter2)",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--loss", "poisson", "--target-transform", "none",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-poisson"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-loss-poisson"],
        ],
    },
    # --- component-history feature study history matrix under config v2 -----------------------
    "i005-e1-v2": {
        "description": "component-history feature study variant e1 (component-history statistics) under config v2",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "10",
             "--variant", "e1",
             "--out", "data/features/gradient-boosting/iter10-e1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "10",
             "--variant", "e1", "--config", "v2",
             "--model-dir", "data/models/gradient-boosting/iter10-e1-v2"],
            ["src/gradient-boosting/report.py", "--iteration", "10",
             "--model-dir", "data/models/gradient-boosting/iter10-e1-v2"],
        ],
    },
    "i005-e2-v2": {
        "description": "component-history feature study variant e2 (mensa-level demand) under config v2",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "10",
             "--variant", "e2",
             "--out", "data/features/gradient-boosting/iter10-e2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "10",
             "--variant", "e2", "--config", "v2",
             "--model-dir", "data/models/gradient-boosting/iter10-e2-v2"],
            ["src/gradient-boosting/report.py", "--iteration", "10",
             "--model-dir", "data/models/gradient-boosting/iter10-e2-v2"],
        ],
    },
    "i005-full-v2": {
        "description": "component-history feature study full (E1+E2) under config v2 — the entry's canonical column set",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "10",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter10-full.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "10",
             "--variant", "full", "--config", "v2",
             "--model-dir", "data/models/gradient-boosting/iter10-full-v2"],
            ["src/gradient-boosting/report.py", "--iteration", "10",
             "--model-dir", "data/models/gradient-boosting/iter10-full-v2"],
        ],
    },
    # --- revalidate the local-lab findings under the protocol -------
    # The local-lab exploration (feat/gradient-boosting-improvments, merged
    # 2026-11-13) found the two transferable single-model levers: the refit
    # regime (best matrix cell, -0.25 single-seed) and a sqrt target scale
    # (lab base 15.10 -> 13.5x with rolling+bag on top; test was looked at,
    # so nothing there is promotable as-is). These entries re-measure both
    # under the ladder protocol: selection on validation, 3 seeds each,
    # acceptance via seeds_compare.py vs iter2-v2 (seed-variance study rule).
    "i003-refit-v2-trainval-scaled-seed1": {
        "description": "refit (trainval-scaled) under config v2, seed 1 — 3-seed significance for the best matrix cell",
        "est_minutes": 10,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--refit", "trainval-scaled", "--seed", "1",
             "--model-dir",
             "data/models/gradient-boosting/iter2-v2-refit-trainval-scaled-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir",
             "data/models/gradient-boosting/iter2-v2-refit-trainval-scaled-seed1"],
        ],
    },
    "i003-refit-v2-trainval-scaled-seed2": {
        "description": "refit (trainval-scaled) under config v2, seed 2",
        "est_minutes": 10,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--refit", "trainval-scaled", "--seed", "2",
             "--model-dir",
             "data/models/gradient-boosting/iter2-v2-refit-trainval-scaled-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir",
             "data/models/gradient-boosting/iter2-v2-refit-trainval-scaled-seed2"],
        ],
    },
    "reval-sqrt-v2": {
        "description": "sqrt(sold) target scale under the v2 hyperparameter package (iter2), seed 42 — the lab's top transferable lever, protocol-clean screen",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--target-transform", "sqrt",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-sqrt"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-sqrt"],
        ],
    },
    "reval-sqrt-v2-seed1": {
        "description": "sqrt target scale under v2 hypers (iter2), seed 1",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--target-transform", "sqrt", "--seed", "1",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-sqrt-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-sqrt-seed1"],
        ],
    },
    "reval-sqrt-v2-seed2": {
        "description": "sqrt target scale under v2 hypers (iter2), seed 2",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--target-transform", "sqrt", "--seed", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-sqrt-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-sqrt-seed2"],
        ],
    },
    "reval-sqrt-v2-mae": {
        "description": "sqrt scale + mae loss under v2 hypers (iter2), seed 42 — the lab's second scale/loss combo (c_hc_sqrt_mae) as a screen",
        "est_minutes": 5,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "2",
             "--config", "v2", "--target-transform", "sqrt", "--loss", "mae",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-sqrt-mae"],
            ["src/gradient-boosting/report.py", "--iteration", "2",
             "--model-dir", "data/models/gradient-boosting/iter2-v2-sqrt-mae"],
        ],
    },
    # --- lab feature-group ablation on the iter2-v2 basis -----------
    # Reference: iter2-v2 (ungated embeddings under config v2), the current
    # ladder reference (14.92 +- 0.03 over seeds 42/1/2). Acceptance follows
    # the seed-variance study rule via seeds_compare.py: a variant matters only if it
    # beats the iter2-v2 reference beyond the seed spread on validation.
    # The lab claims for these groups (wp_* -0.51, hc_* -0.08 n.s.) came from
    # an EMBEDDING-LESS basis against a weaker base, with the test window in
    # the loop for every experiment — nothing there is promotable as-is, so
    # this sweep re-measures every group on the embedding basis with the
    # test window scored for reporting only. Variant groups: w = week-pattern
    # (schedule-class published menu), hc = conditional history (quantities
    # <= cutoff), hx = the lab-only history extras, whc = w + hc, full =
    # w + hc + hx (canonical table). Each entry runs its own process step
    # writing a tagged feature CSV so shards cannot race on a shared fs.
    # Follow-up cells after the sweep: refit stacking on the SIG winner
    # (i023-full-refit*, refit and rolling-retraining study refit on top of `full`) and a 3-seed
    # confirmation of the single-seed sqrt interaction screen
    # (i023-full-sqrt-seed1/2).
    "i023-w": {
        "description": "week-pattern variant w (schedule-class offering pattern) under config v2, seed 42",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "w",
             "--out", "data/features/gradient-boosting/iter12-w.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "w", "--config", "v2",
             "--features", "data/features/gradient-boosting/iter12-w.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-w"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-w"],
        ],
    },
    "i023-w-seed1": {
        "description": "week-pattern variant w under config v2, seed 1 (own process + feature CSV so the entry is shard-independent)",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "w",
             "--out", "data/features/gradient-boosting/iter12-w-seed1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "w", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-w-seed1.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-w-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-w-seed1"],
        ],
    },
    "i023-w-seed2": {
        "description": "week-pattern variant w under config v2, seed 2",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "w",
             "--out", "data/features/gradient-boosting/iter12-w-seed2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "w", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-w-seed2.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-w-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-w-seed2"],
        ],
    },
    "i023-hc": {
        "description": "conditional-history variant hc (mean sold at past <= cutoff occurrences with the same days-per-week / run position) under config v2, seed 42",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "hc",
             "--out", "data/features/gradient-boosting/iter12-hc.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "hc", "--config", "v2",
             "--features", "data/features/gradient-boosting/iter12-hc.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-hc"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-hc"],
        ],
    },
    "i023-hc-seed1": {
        "description": "conditional-history variant hc under config v2, seed 1",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "hc",
             "--out", "data/features/gradient-boosting/iter12-hc-seed1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "hc", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-hc-seed1.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-hc-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-hc-seed1"],
        ],
    },
    "i023-hc-seed2": {
        "description": "conditional-history variant hc under config v2, seed 2",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "hc",
             "--out", "data/features/gradient-boosting/iter12-hc-seed2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "hc", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-hc-seed2.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-hc-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-hc-seed2"],
        ],
    },
    "i023-hx": {
        "description": "lab-only history extras variant hx (last-8 max/min, last-2 mean, age, same-weekday all-time mean/count) under config v2, seed 42",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "hx",
             "--out", "data/features/gradient-boosting/iter12-hx.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "hx", "--config", "v2",
             "--features", "data/features/gradient-boosting/iter12-hx.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-hx"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-hx"],
        ],
    },
    "i023-hx-seed1": {
        "description": "lab-only history extras variant hx under config v2, seed 1",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "hx",
             "--out", "data/features/gradient-boosting/iter12-hx-seed1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "hx", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-hx-seed1.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-hx-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-hx-seed1"],
        ],
    },
    "i023-hx-seed2": {
        "description": "lab-only history extras variant hx under config v2, seed 2",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "hx",
             "--out", "data/features/gradient-boosting/iter12-hx-seed2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "hx", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-hx-seed2.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-hx-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-hx-seed2"],
        ],
    },
    "i023-whc": {
        "description": "week-pattern + conditional history variant whc under config v2, seed 42",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "whc",
             "--out", "data/features/gradient-boosting/iter12-whc.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "whc", "--config", "v2",
             "--features", "data/features/gradient-boosting/iter12-whc.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-whc"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-whc"],
        ],
    },
    "i023-whc-seed1": {
        "description": "week-pattern + conditional history variant whc under config v2, seed 1",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "whc",
             "--out", "data/features/gradient-boosting/iter12-whc-seed1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "whc", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-whc-seed1.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-whc-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-whc-seed1"],
        ],
    },
    "i023-whc-seed2": {
        "description": "week-pattern + conditional history variant whc under config v2, seed 2",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "whc",
             "--out", "data/features/gradient-boosting/iter12-whc-seed2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "whc", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-whc-seed2.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-whc-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-whc-seed2"],
        ],
    },
    "i023-full": {
        "description": "full variant (week-pattern + conditional history + history extras) under config v2, seed 42",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2",
             "--features", "data/features/gradient-boosting/iter12-full.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full"],
        ],
    },
    "i023-full-seed1": {
        "description": "full variant under config v2, seed 1",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full-seed1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-full-seed1.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full-seed1"],
        ],
    },
    "i023-full-seed2": {
        "description": "full variant under config v2, seed 2",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full-seed2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-full-seed2.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full-seed2"],
        ],
    },
    "i023-full-sqrt": {
        "description": "full variant + sqrt target scale under config v2, seed 42 — the lab's claimed features x transform interaction, protocol-clean screen",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full-sqrt.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--target-transform", "sqrt",
             "--features", "data/features/gradient-boosting/iter12-full-sqrt.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full-sqrt"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full-sqrt"],
        ],
    },
    "i023-full-refit": {
        "description": "full variant + trainval-scaled refit under config v2, seed 42 — refit stacking on the SIG winner",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full-refit.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--refit", "trainval-scaled",
             "--features", "data/features/gradient-boosting/iter12-full-refit.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full-refit"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full-refit"],
        ],
    },
    "i023-full-refit-seed1": {
        "description": "full variant + trainval-scaled refit under config v2, seed 1 (own process + feature CSV so the entry is shard-independent)",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full-refit-seed1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--refit", "trainval-scaled",
             "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-full-refit-seed1.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full-refit-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full-refit-seed1"],
        ],
    },
    "i023-full-refit-seed2": {
        "description": "full variant + trainval-scaled refit under config v2, seed 2",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full-refit-seed2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--refit", "trainval-scaled",
             "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-full-refit-seed2.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full-refit-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full-refit-seed2"],
        ],
    },
    "i023-full-sqrt-seed1": {
        "description": "full variant + sqrt target scale under config v2, seed 1 — 3-seed confirmation of the features x transform interaction",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full-sqrt-seed1.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--target-transform", "sqrt",
             "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-full-sqrt-seed1.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full-sqrt-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full-sqrt-seed1"],
        ],
    },
    "i023-full-sqrt-seed2": {
        "description": "full variant + sqrt target scale under config v2, seed 2 — 3-seed confirmation of the features x transform interaction",
        "est_minutes": 30,
        "steps": [
            ["src/gradient-boosting/process.py", "--iteration", "12",
             "--variant", "full",
             "--out", "data/features/gradient-boosting/iter12-full-sqrt-seed2.csv"],
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--target-transform", "sqrt",
             "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-full-sqrt-seed2.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-full-sqrt-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-full-sqrt-seed2"],
        ],
    },
    # --- four-arm dish-role + veg-fix ablation on the iter12 recipe --
    # (a) control = the pre-veg-fix canonical (`--veg-label-mode first`), (b) the
    # veg fix (`strict`, the default), (c) + the static role feature and
    # (d) + the same-day-context role feature — all on the iter12 `full` variant
    # under config v2, seeds 42/1/2 (the vegfix-iter12 batch, so (b) is directly
    # comparable to the recorded +0.2054 MAE).
    #
    # CANONICAL GENERATION AND FEATURE BUILDS ARE NOT MATRIX STEPS: the
    # canonical driver is `generate_mensa_json.sh` (validate only accepts
    # `src/gradient-boosting/*.py` steps) and a canonical/feature table
    # regenerated inside a shard would race on a shared filesystem. The
    # runbook's prerequisite builds the two canonical JSONs and the four arm
    # feature CSVs first; these entries are the 12 pure fits. Each arm reads its
    # own CSV (`iter12-i026-<arm>.csv`) and writes its own scratch model dir;
    # the seed-42 dir is `iter12-i026-<arm>` and seeds 1/2 are its `-seedN`
    # siblings, the layout `seeds_compare.py` expects.
    "i026-a": {
        "description": "control (pre-veg-fix canonical (--veg-label-mode first), role=none), iter12 full under config v2, seed 42",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "42",
             "--features", "data/features/gradient-boosting/iter12-i026-a.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-a"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-a"],
        ],
    },
    "i026-a-seed1": {
        "description": "control (pre-veg-fix canonical (--veg-label-mode first), role=none), iter12 full under config v2, seed 1",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-i026-a.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-a-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-a-seed1"],
        ],
    },
    "i026-a-seed2": {
        "description": "control (pre-veg-fix canonical (--veg-label-mode first), role=none), iter12 full under config v2, seed 2",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-i026-a.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-a-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-a-seed2"],
        ],
    },
    "i026-b": {
        "description": "vegfix (strict canonical, role=none), iter12 full under config v2, seed 42",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "42",
             "--features", "data/features/gradient-boosting/iter12-i026-b.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-b"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-b"],
        ],
    },
    "i026-b-seed1": {
        "description": "vegfix (strict canonical, role=none), iter12 full under config v2, seed 1",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-i026-b.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-b-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-b-seed1"],
        ],
    },
    "i026-b-seed2": {
        "description": "vegfix (strict canonical, role=none), iter12 full under config v2, seed 2",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-i026-b.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-b-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-b-seed2"],
        ],
    },
    "i026-c": {
        "description": "static-role (strict canonical + --role-feature static), iter12 full under config v2, seed 42",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "42",
             "--features", "data/features/gradient-boosting/iter12-i026-c.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-c"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-c"],
        ],
    },
    "i026-c-seed1": {
        "description": "static-role (strict canonical + --role-feature static), iter12 full under config v2, seed 1",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-i026-c.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-c-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-c-seed1"],
        ],
    },
    "i026-c-seed2": {
        "description": "static-role (strict canonical + --role-feature static), iter12 full under config v2, seed 2",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-i026-c.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-c-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-c-seed2"],
        ],
    },
    "i026-d": {
        "description": "day-role (strict canonical + --role-feature day), iter12 full under config v2, seed 42",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "42",
             "--features", "data/features/gradient-boosting/iter12-i026-d.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-d"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-d"],
        ],
    },
    "i026-d-seed1": {
        "description": "day-role (strict canonical + --role-feature day), iter12 full under config v2, seed 1",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "1",
             "--features", "data/features/gradient-boosting/iter12-i026-d.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-d-seed1"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-d-seed1"],
        ],
    },
    "i026-d-seed2": {
        "description": "day-role (strict canonical + --role-feature day), iter12 full under config v2, seed 2",
        "est_minutes": 15,
        "steps": [
            ["src/gradient-boosting/train.py", "--iteration", "12",
             "--variant", "full", "--config", "v2", "--seed", "2",
             "--features", "data/features/gradient-boosting/iter12-i026-d.csv",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-d-seed2"],
            ["src/gradient-boosting/report.py", "--iteration", "12",
             "--model-dir", "data/models/gradient-boosting/iter12-i026-d-seed2"],
        ],
    },
}
# fmt: on
