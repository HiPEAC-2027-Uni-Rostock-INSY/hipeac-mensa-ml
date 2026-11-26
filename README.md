# HiPEAC Mensa ML

Machine learning forecasting **daily canteen consumption** at the
Studierendenwerk Mensa (University of Rostock). The target is portions sold per
prediction unit `(location, component, day)`, predicted **one week in advance**
from historical point-of-sale (POS) sales plus exogenous signals: LSF (the
university's course-schedule portal) and Stud.IP (its course-management
system) schedules, semester status, holidays, and weather.

## The question

The kitchen plans ordering, preparation, and staffing a week ahead. The model
answers: how many portions of each dish component (a part of a meal sold at the
counter, such as *Pommes frites*) will be sold at a location on a given weekday,
using only information available before that week starts.

## Overview

A single global CatBoost model over all prediction units, trained on an
incremental *iteration ladder*. Each iteration adds one feature family or one
scoring-layer step and is measured against its recorded base under a frozen
evaluation protocol (same data splits, hyperparameters, and seed), so the
difference isolates that one change. The pinned training config is **v2**
(RMSE on `log1p(sold)` with Optuna-tuned hyperparameters;
[ADR 0001](docs/adr/0001-promote-config-v2.md)).

Data-handling principles (one pipeline per source, immutable raw data,
versioned [contracts](docs/schemas/), no bulk data in the repo) are in
[`docs/architecture.md`](docs/architecture.md).

## Status

Best row on record: **`12se`**, a 3-seed weighted ensemble of `iter12-status`
with calibration (Form v2). Test MAE **13.61** on the 2026 test window
(2026-01-05 … 2026-09-30; 21,468 rows, 771 components). For comparison: the
best single model, `12s` (calibrated), is 13.73, and the week-ahead-legal naive
baselines are 20.58 and 20.26. The gain of `12se` over `12s` is significant
under a day-block bootstrap.

- Served by default: the 7-seed ensemble `12e` (13.68) until the promotion of
  `12se` is decided ([ADR 0003](docs/adr/0003-ensemble-serving-layer.md),
  [ADR 0004](docs/adr/0004-rebaseline-on-iter12-status.md)).
- Iteration 7 (menu context) is scored as an honest null. Iteration 6
  (Südstadt campus occupancy) is implemented but not yet trained.

Every row, with its base and verdict: [`docs/iteration-ladder.md`](docs/iteration-ladder.md).

## Project structure

```
src/
  data-processing/   # one fetcher + normalizer per source: lsf, studip, mensa, semesterstatus, weather
  gradient-boosting/ # CatBoost ladder, calibration, ensemble (see src/gradient-boosting/README.md)
data/                # raw, canonical, feature and model data (gitignored, not distributed)
docs/                # architecture, schemas, ADRs, iteration ladder, GB guide
```

## Getting started

Prerequisites: Python 3 with `venv`.

```bash
git clone <repo-url> && cd hipeac-mensa-ml

# main environment: gradient boosting
python3 -m venv .venv
.venv/bin/pip install -r src/gradient-boosting/requirements.txt

# optional embeddings environment (google/embeddinggemma-2)
python3 -m venv .venv-embeddings
.venv-embeddings/bin/pip install sentence-transformers
```

The mensa CSV converter is stdlib-only (system `python3`). The LSF/Stud.IP
fetchers (`lsf_cli.py`, `studip_cli.py`) need `requests`.

### Running the pipeline

Run from the repo root. `N` is the ladder iteration (integer or named, e.g. `4-v2`).

```bash
# 0. regenerate canonical mensa JSON from raw CSVs (-e adds embeddings)
bash src/data-processing/mensa/generate_mensa_json.sh

# 1. canonical JSON -> data/features/gradient-boosting/iterN.csv
.venv/bin/python src/gradient-boosting/process.py --iteration N

# 2. train -> model dir (model.cbm, run.json, predictions.csv)
.venv/bin/python src/gradient-boosting/train.py --iteration N

# 3. score (serving path): frozen model + features -> predictions, no retraining
.venv/bin/python src/gradient-boosting/score.py --iteration N

# 4. report -> metrics.json + per-component breakdown
.venv/bin/python src/gradient-boosting/report.py --iteration N

# 5. compare iterations -> ladder.csv / ladder.json
.venv/bin/python src/gradient-boosting/compare.py --iterations 1 2 ...

# 6. figures for analysis and the paper
.venv/bin/python src/gradient-boosting/viz.py --iteration N
```

Steps 4–6 never retrain; they read only `predictions.csv`. Unit tests sit next
to the code (`test_*.py`, pytest-compatible, e.g.
`.venv/bin/python src/gradient-boosting/test_gbsemester.py`).

Walkthrough: [`docs/gradient-boosting-guide.md`](docs/gradient-boosting-guide.md).
Protocol reference: [`src/gradient-boosting/README.md`](src/gradient-boosting/README.md).

## Data sources

| Source | Entity | Purpose |
|---|---|---|
| [mensa](docs/schemas/mensa.md) | sales record | Prediction target: portion-normalized sales per `(location, component, day)`; Mensa SÜD, 2023–2026 (2026 partial) |
| [lsf](docs/schemas/lsf.md) | course | Course schedules as an occupancy signal |
| [studip](docs/schemas/studip.md) | course | Registration counts behind the LSF schedules |
| [semesterstatus](docs/schemas/semesterstatus.md) | day | Lecture/exam periods, breaks, special weeks, public holidays (Mecklenburg-Vorpommern) |
| [weather](docs/schemas/weather.md) | day | Precipitation and temperature (DWD station data) |

Each schema is a versioned contract. Consumers read the declared
`schema_version` and never assume it ([rules](docs/architecture.md#interfaces)).
Raw source data is normalized into *canonical* datasets: clean JSON that
validates against that contract.

**Availability.** The mensa sales export is the only private source. It was
handed over by the canteen operator, cannot be re-fetched, and is not
redistributed in this repository. The other sources come from public portals
and public data (LSF, Stud.IP, DWD weather, Mecklenburg-Vorpommern holidays)
and are fetched locally into the gitignored `data/` directory.

## Methodology

- **Prediction unit:** `(location, component, day)`, ISO weekdays (Mon–Fri) only.
- **Week-ahead contract:** the knowledge cutoff for a target day in ISO week `W`
  is the Sunday ending week `W−1`. `spotcheck.py` verifies cutoff legality.
- **Scoring layer:** raw model output lives in `predictions.csv`. Per-component
  calibration is its own row (`iterN-calibrated`), paired with its base model on
  identical test rows ([ADR 0002](docs/adr/0002-calibration-as-scoring-layer-row.md)).
- **Frozen protocol:** hyperparameters come from a config registry
  (`configs.py`), with overrides recorded in `run.json`.

Rationale and details: [`docs/gradient-boosting-guide.md`](docs/gradient-boosting-guide.md)
and [`src/gradient-boosting/README.md`](src/gradient-boosting/README.md).

## Resources

- [CatBoost documentation](https://catboost.ai/docs/en/)

## License

Licensed under GPL-3.0.
