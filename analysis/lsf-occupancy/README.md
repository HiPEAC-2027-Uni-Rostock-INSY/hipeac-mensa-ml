# LSF occupancy × mensa demand — exploratory statistical analysis

Groundwork for gradient-boosting ladder **iteration 6** (campus occupancy:
daily scheduled course activity from LSF) and the question:
*does scheduled course activity — e.g. a Medizin Vorlesung on campus —
predict mensa demand?*

## Question

Mensa SÜD sits on the Südstadt campus. If daily lunch demand tracks how many
courses are scheduled that day (and how many end around the 11:00–14:00 lunch
window), LSF schedule data is a cutoff-legal occupancy feature: semester
plans are published weeks before, so a week-ahead model can use them.
The key contrast is **per campus cluster**:

- `suedstadt_campus` — buildings within walking distance of Mensa SÜD
- `medizin_campus` — medical faculty / Klinikum area (~2 km away; own
  cafeteria options) → expectation: weak or no signal for Mensa SÜD
- `city_center`, `external`, `unknown` — control clusters

## Pipeline

```
data/canonical/lsf/*.json ──lsf_daily_occupancy.py──> data/occurrences.csv
                                                    └ data/daily_building.csv
data/canonical/mensa.json ──mensa_daily.py──────────> data/mensa_daily.csv
buildings.tsv ──(web research)──> building_clusters.json
                                    │
data/canonical/semesterstatus.json │  data/raw/weather/*.txt
                └─────────analyze_occupancy.py─────────┘
                                    │
              results/05-lsf-occupancy/{findings.md,findings.json,
                                       joined_daily.csv, *.png}
```

- `buildings.tsv` — distinct `Raum` building strings extracted from the LSF
  termine (with counts), the input for the cluster research
- `building_clusters.json` — researcher-verified building → campus cluster
  mapping (incl. the verified Mensa SÜD address)
- `lsf_daily_occupancy.py` — expands LSF `termine` (Dauer/Rhythmus/fällt-aus)
  into concrete per-day occurrences; stdlib only
- `mensa_daily.py` — canonical mensa JSON (schema v3) → daily per-category
  portion totals
- `analyze_occupancy.py` — joins all sources; descriptives by semester phase,
  Pearson/Spearman correlations per cluster, weekday/month fixed-effect OLS
  (own stdlib solver), Medizin-vs-Südstadt bootstrap contrast, holiday
  adjacency, weather correlations (iteration-6/7 groundwork)
- `analyze_correlation_significance.py` — significance companion to
  `findings.*`: p-values for every published `r`/`rho`, Fisher-z 95 %
  CI, precipitation wet-vs-dry contrast and permutation cross-check, OLS
  coefficient p-values. Reads the **committed** `joined_daily.csv` only — no
  canonical inputs, so it runs anywhere and is reproducible offline
- the full-data pipeline runs on a separate GPU workstation and its results are
  copied back here; that transfer step is not part of the public export

## Run

The full-data pipeline is not reproduced here (it needs the canonical inputs and
runs on the separate workstation). Significance companion, run from this folder
(light: derived from the committed join table):

```bash
python3 analyze_correlation_significance.py
python3 test_correlation_significance.py
```

## Analysis population

Mon–Fri, non-holiday, LSF-covered days with mensa rows (the GB prediction
population; Saturday = disco/bar sales, Sunday one-offs). Correlations and
regressions are additionally restricted to the **lecture phase** to avoid the
semester-phase confound (break/exam days have both fewer courses and fewer
guests — the phase itself was already tested as iteration 4 and found null).

## LSF coverage caveat

The harvested LSF files cover **WS 2024/25 … WS 2026/27 only** (`20242` …
`20262`). WS 2023/24 and SS 2024 are **not obtainable from LSF** (confirmed
2026-10-31), so the coverage gap is permanent. Iteration 5 therefore handles
the gap with **NaN occupancy columns outside covered semesters** (CatBoost
native missing-value handling; never zero — 0 would falsely mean "no courses
scheduled"). This exploratory analysis runs on the covered sub-window (from 2024-10).

## Findings

See `results/05-lsf-occupancy/findings.md` (generated).
`findings.*` publish `r` and `rho` only; the matching p-values, CIs and the
precipitation significance block are in
`results/05-lsf-occupancy/correlation_significance.md`.
