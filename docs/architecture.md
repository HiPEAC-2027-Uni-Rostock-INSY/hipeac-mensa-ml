# Architecture

The project predicts canteen consumption at one Studierendenwerk mensa, for
one dish component on one day. Inputs are historical sales plus exogenous
signals: course schedules (LSF, the university's course-schedule portal, and
Stud.IP, its course-management system), weather, semester phase, menu and
prices.

## Principles

- One fetcher and one normalizer per data source.
- Raw data is never changed. Cleaning happens downstream, so everything can
  be reprocessed without refetching.
- Canonical data (the normalized form of each source) is JSON: `.jsonl` for
  bulk exports, `.json` for single records. Raw data keeps its arrival format
  (JSON, CSV, HTML).
- Canonical datasets are contracts, versioned in `docs/schemas/`.
- Bulk data stays out of the repo. Only raw files that cannot be refetched
  are committed. The mensa sales export is the exception that is not
  committed either: it was handed over by the canteen operator, cannot be
  re-fetched, and is not redistributed.

## Components

| Component | Path | Responsibility |
|---|---|---|
| Data processing | `src/data-processing/<source>/` | Fetch and normalize one source: raw → canonical (`lsf`, `mensa`, `semesterstatus`, `studip`, `weather`) |
| Gradient boosting | `src/gradient-boosting/` | Feature builds, the training and calibration ladder, scoring, reports |

Each directory under `src/` is a component with its own README, interface
and validation. Commands and script inventories are documented in the
component READMEs, not here.

The prediction unit is `(location, component, day)`. Every canonical dataset
carries these keys or lets them be derived.

Model work is an append-only ladder of iterations. Each iteration makes one
change against a frozen protocol and owns its feature table and model
directory. A large change is a cluster of iterations. Results are in
[iteration-ladder.md](iteration-ladder.md).

## Layers

| # | Layer | Contents | Component |
|---|---|---|---|
| 1 | Sources | LSF portal, Stud.IP, mensa (export and historical CSVs), weather API, semester status | external |
| 2 | Ingestion | Per-source fetchers, raw data | `data-processing` |
| 3 | Normalization | Raw → canonical, schema-validated | `data-processing` |
| 4 | Features | Joins of canonical datasets into feature tables per prediction unit | `gradient-boosting` |
| 5 | Modeling | Gradient-boosting ladder and calibration | `gradient-boosting` |
| 6 | Operation | Frozen-model scoring and the ensemble serving layer; monitoring and the learning loop are **(planned)** | `gradient-boosting` |

## Data flow

Ingestion and normalization:

```
 LSF portal ──▶ lsf fetcher ──▶ data/raw/lsf ──▶ normalize ──▶ data/canonical/lsf ─┐
 Stud.IP ────▶ studip fetcher ▶ data/raw/studip ▶ normalize ▶ data/canonical/studip ┤
 Mensa ─────▶ (CSV by mail) ▶ data/raw/mensa-csv ▶ normalize ▶ data/canonical/mensa ─┤
 Weather ────▶ weather fetcher ▶ data/raw/weather ▶ normalize ▶ data/canonical/weather ┘
```

Modeling (layers 4–6):

```
 data/canonical/* ──▶ feature build ──▶ data/features/gradient-boosting/<iteration>.csv
                                            │
                                            ▼
                              ladder training (CatBoost) ──▶ model + predictions.csv
                                                                    │
                                                                    ▼
                                                     calibration (scoring layer)
                                                                    │
                                                                    ▼
                                                     serving / monitoring  (monitoring planned)
```

- **Feature build** writes one feature table per iteration. Nothing is shared
  on disk between iterations.
- **Ladder training** writes a model directory: the model, a provenance
  record and raw predictions.
- **`predictions.csv` is the canonical modeling artifact.** Metrics,
  comparisons and figures are pure functions of it and are regenerated
  without retraining.
- **Calibration** is a property of the scoring layer and is refit for each
  model. It is stored as its own row beside the raw model output.

The commands that run each stage are listed in the
[gradient-boosting README](../src/gradient-boosting/README.md#usage).

## Storage & state

```
src/data-processing/<source>/   # fetcher + normalizer per source
src/gradient-boosting/          # feature builds, ladder, calibration, reports
data/
  raw/<source>/                 # as received, immutable
                                #   gitignored, except handed-over files
  canonical/<source>/           # normalized, versioned        (gitignored)
  features/gradient-boosting/   # per-iteration feature tables (gitignored)
  models/gradient-boosting/     # per-iteration models and predictions (gitignored)
  results/                      # published result artifacts   (tracked)
docs/
  schemas/<source>.md           # data contracts
  adr/                          # accepted architecture decisions
```

- Fetched bulk data is gitignored. Raw files that cannot be refetched, or
  are heavily rate-limited, are committed.

## Interfaces

Each data source has a contract in `docs/schemas/<source>.md` with six
sections: Purpose, Access, Raw format, Canonical format, Known issues, and
Version and changelog.

- Canonical data has a top-level `"schema_version"` field. Consumers read it;
  they never assume it.
- Additive changes (new optional fields) bump the minor version (`v1` → `v1.1`).
- Breaking changes (types, renames, semantics, removals) bump the major
  version (`v1` → `v2`) and come with a migration note.
- Datasets keep the version they were produced with.
- The schema doc and the producing code change together.
- Schema changes need review by at least one consumer of the data, so
  contracts cannot drift silently.
