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
[`docs/architecture.md`](docs/architecture.md), which also describes the
components and data flow.

## Status

The pipeline produces calibrated, per-component portion forecasts for each
weekday, from a CatBoost model with a per-component calibration layer. Every
iteration, its base model, and its verdict are recorded in
[`docs/iteration-ladder.md`](docs/iteration-ladder.md).

## Getting started

Prerequisites: Python 3.

```bash
git clone <repo-url> && cd hipeac-mensa-ml
```

Start with the synthetic example. It runs the iteration-1 pipeline end to end
on synthetic data:

```bash
bash examples/synthetic/run_example.sh
```

It needs `catboost`, `pandas`, and `numpy`. The venv setup and dependency
pins are in [`src/gradient-boosting/README.md`](src/gradient-boosting/README.md#setup).
To point the script at a specific interpreter, set `PYTHON=.venv/bin/python`.

To run the pipeline on real data, see
[`src/gradient-boosting/README.md`](src/gradient-boosting/README.md) (usage
and protocol reference) and the walkthrough in
[`docs/gradient-boosting-guide.md`](docs/gradient-boosting-guide.md).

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
- **Week-ahead contract:** a target day's features use only data up to the
  Sunday ending the preceding ISO week.

Details: [`docs/gradient-boosting-guide.md`](docs/gradient-boosting-guide.md)
and [`src/gradient-boosting/README.md`](src/gradient-boosting/README.md).

## Limitations

- **Weekdays only.** Predictions cover ISO weekdays (Mon–Fri); Saturday
  event and bar sales are out of scope
  ([guide](docs/gradient-boosting-guide.md)).
- **One location.** The delivered sales files cover Mensa SÜD only
  ([mensa schema](docs/schemas/mensa.md)).
- **Retrospective evaluation.** Results are scored on an already-observed
  held-out window with the week-ahead cutoff applied. This is not live
  forecasting ([iteration ladder](docs/iteration-ladder.md)).
- **Cold-start blind spot.** A component's first occurrence has no history,
  so its lag features are empty ([guide](docs/gradient-boosting-guide.md)).
- **Not reproducible from this repository alone.** The sales export is private
  and not redistributed, so the full pipeline cannot be rerun without the
  operator's export. The synthetic example runs without it.

## License
Copyright (C) 2026 Julius Beyer, Torben Dahl and Malte Schumann

Licensed under GPL-3.0.
