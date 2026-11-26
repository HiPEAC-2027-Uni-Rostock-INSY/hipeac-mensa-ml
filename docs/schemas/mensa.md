# Mensa Sales & Menu Data

Source: **mensa** · Entity: **sales record** (`(day, item)`)

## Purpose

Daily sales data of the Studierendenwerk Mensa. **This dataset carries the prediction target**:
sold quantity per `(location, component, day)`. The delivered files cover **Mensa SÜD only** and
are **the only dataset for training and development** (2023–2026).

## Access

Not fetchable so far. Historical data (2023–2026) was handed over by mail as four CSV files and is
committed under `data/raw/mensa-csv/` (raw files that cannot be re-fetched are committed; see
`docs/architecture.md`). A live sales feed is not yet available; the converter reads the delivered
CSVs only.

## Raw format

Files: `data/raw/mensa-csv/2023.csv` … `2026.csv`, one per calendar year. UTF-8 **with BOM**;
comma-separated; **no header row**; exactly 4 columns; 125,872 rows total (2026 partial, ends Sep 30).

| Column | Content | Notes |
|---|---|---|
| 1 | day | `<Monat>-<Tag>`, German month abbreviations (`Jan`, `Feb`, `Mrz`, `Apr`, `Mai`, `Jun`, `Jul`, `Aug`, `Sep`, `Okt`, `Nov`, `Dez`), day **not zero-padded** (`Jan-2`). Year only from the filename. |
| 2 | item name | verbatim POS label (see row-type mix); quoted when it contains commas. |
| 3 | sold quantity | usually a positive int; **sometimes fractional** (`101.5`, ~500–800 rows/year) and **negative for fee/refill rows** (`-1`, `-2`). |
| 4 | revenue | total EUR for that `(day, item)`; decimal point; **contains float artifacts** (e.g. `122.59999999999999`); derivable per-unit price only as `revenue / sold`. |

| File | Rows | Selling days | Range |
|---|---|---|---|
| `2023.csv` | 36,051 | 261 | Jan 2 – Dec 30 |
| `2024.csv` | 33,019 | 254 | Jan 2 – Dec 24 |
| `2025.csv` | 31,918 | 239 | Jan 6 – Dec 30 |
| `2026.csv` | 24,884 | 179 | Jan 5 – Sep 30 (partial) |

Mostly Mon–Fri, but Saturdays and a few Sundays occur (openings/events). One row per `(day, item)`:
no duplicates, no zero-sold rows.

**Row-type mix.** The item column mixes several kinds of rows:

- **`+`-prefixed items (87,415 rows, ~69%)**: the meal *components* of the lunch system (e.g.
  `+Bohnen (vegetarisch)`, `+Pommes frites (vegan)`), including `BIG` portion variants and
  `(vegetarisch)`/`(vegan)` labels.
- **non-`+` rows (~31%)**: snacks and beverages (chocolate bars, ice cream, `Fritz-Kola`, water),
  bakery (`KU`-prefixed items, `Brötchen`), side portions (`Portionsbutter`, `Portionssauce`),
  **deposit rows** (`LG MW-Flasche 0,08/0,15/0,25 EURO`), **card accounting** (`Kartenaufladung`,
  `Kartenleihgebühr`, `Aufladung InterCard`, `Belastung Terminal`, `10 Cent Rabatt`), **event
  tickets** (`TICKET für Mensa Disko`), **tally buttons** (`Zähltaste Bediensteter/Gäste/Student`),
  packaging (`Tragetasche`), and a few one-off food items.

The leading `+` is a strong but incomplete separation signal: some non-`+` rows are food too (e.g.
`Chili con Carne mit Reis`, `Suppe 250ml`). Canonical classifies rows by category instead (see Row
classification).

## Canonical format (schema v3)

The converter writes a validation report at build time (folds, alias hits, catering flags, refused
merges). It is not distributed with the repo.

Envelope: `{"schema_version": "v3", "data": [ <record>, ... ]}`, one record per `(date, component)`,
sorted by `(date, component)`. `schema_version` is not repeated per record.

| Field | Type | Semantics |
|---|---|---|
| `location` | string | always `"mensa-sued"`: raw has no location column; the delivered files cover Mensa SÜD only |
| `date` | string | ISO `YYYY-MM-DD`, zero-padded |
| `component` | string | canonical physical dish. Portion variants folded via multipliers; POS label variants unified by the curated alias table. |
| `category` | string | `lunch_component` / `cafe_bakery` / `snack_beverage` / `condiment` / `fruit` / `catering_event` / `other_food` (`tables/categories.json`) |
| `menu_context` | string\|null | `"vegan"` / `"vegetarian"` / `null` (mechanical rule below) |
| `sold` | number | **normalized (klein-equivalent) portions**: summed `sold × multiplier`, rounded to 2 decimals |
| `provenance` | object | `{"raw_names": [...], "variants": [{"raw_name", "multiplier", "rows"}]}`: reversible audit trail of what was folded into the record |

**`sold` semantics: normalized (klein-equivalent) portions.** `sold` is *not* the raw POS count.
Each raw row is multiplied by its portion multiplier (`klein` = 1, `gross`/`groß` = 2, `BIG` = 1.5,
pack sizes `(Nx)` = N, egg counts = N, count tokens = N ÷ smallest observed count, weights = value ÷
smallest observed weight for the same normalized base dataset-wide, plus explicit overrides) and
summed per `(date, component)`. A `gross` soup and a `klein` soup of the same dish on the same day
are therefore one record.

Count tokens are a leading `N <dish>` (e.g. `4 Maultaschen …`) or an embedded or parenthesised
`<digit> Stück` / `(N Stück)`. A digit is required, so `Marmorkuchen Stück 75g` and
`Wiener Würstchen Stück Imbiß` are not count tokens.

**Generic normalization.** Besides the whitespace/punctuation collapse and abbreviation expansions
(`Gem.`→`Gemüse`, `Kart.`→`Kartoffel`, `Kohlr.`→`Kohlrabi`, `Hamb.`→`Hamburger`), the procurement
label **`TK`** (Tiefkühl) is stripped as a standalone token (bare ` TK` or `(TK)`), because it is not
a dish property. Embedded occurrences stay: `Bandn.RucundKirschtTK` is unchanged. Examples:
`+Basmatireis TK` ↔ `+Basmatireis`, `+Seelachsfilet in Sesampanade TK` ↔
`+Seelachsfilet in Sesampanade`, `+Rotkohl (TK) mit Apfelwürfeln` ↔ `+Rotkohl TK mit Apfelwürfeln`.
No further generic abbreviation, singular/plural or punctuation rule is applied, to avoid
over-merging.

**`menu_context` (mechanical rule).** Exactly the parenthesised diet labels count: `"vegan"` iff the
raw name contains `(vegan)`, else `"vegetarian"` iff it contains `(vegetarisch)`, else `null`.
Substrings such as `vegane` or `vegetarische` do not fire, which keeps the `/`-separated catch-all
rows (mixed pork-based and vegan alternatives) at `null` instead of mislabelling them. On merge, a
unique non-null label wins. The record value is `null` only when no variant carries a label or when
distinct non-null labels conflict (e.g. `vegan` and `vegetarian`). So portion variants such as
`+Kartoffeln BIG`, which carry no diet token, stay attached to their labelled sibling row.

**Row classification.** Canonical keeps every row that is not provably non-consumption. The leading
`+` is *not* a filter: café items carry it, and real food such as `Frikadelle - 125g` or
`Suppe 250ml` does not. Dropped: deposits (`LG … EURO`), card accounting (`Kartenaufladung`,
`Kartenleihgebühr`, `Kartenabwertung`, `Aufladung InterCard`, `Belastung Terminal`),
`Rabatt`/`Gutschein`/`Abschlag`/`Auffüllbetrag`, tally buttons, event tickets, packaging,
free-text invoices, and every row with `sold < 0`. Unmatched food rows batch into `other_food`. A
raw unit revenue (`revenue / sold`) strictly above 10 € overrides the category to
`catering_event` (logged only; revenue is never emitted).

**Data tables** (version-controlled, `src/data-processing/mensa/tables/`): `portion_multipliers.json`
(fixed token values + explicit overrides), `aliases.json` (curated variant → canonical; the only
merge authority besides exact equality), `categories.json` (drop + category patterns). Detection and
merge logic is code; the values and patterns are data. **No fuzzy matching**: identity is exact
`groupby (date, component)` after deterministic normalization plus the alias table. Similarity
metrics may propose alias candidates but never decide merges.

Conventions from [`_common.md`](_common.md) apply (all keys present, missing = `null`). Revenue and
price are not emitted.

## Embeddings

`data/canonical/mensa/component_embeddings.json`: one semantic text embedding per unique `component`
string, so modeling can use dish identity as a dense feature. It mainly helps **rare components**
(~340 of ~1.3k appear ≤2 times) by generalizing to barely-seen dishes.

Produced by `src/data-processing/mensa/generate_mensa_embeddings.py` as the optional `-e` step of
`generate_mensa_json.sh`; the converter stays model-free. Embeddings are a pure function of the
canonical `component` string, with no name cleanup. They are a separate artifact, not a per-row
field: mensa.json has 108k+ records but only ~1.3k unique components, so inline vectors would
duplicate each vector ~80×. Join on `component` in the feature layer.

| Field | Type | Semantics |
|---|---|---|
| `schema_version` | string | `vx.x` |
| `model` | object | `id` (`google/embeddinggemma-2`), `revision` (git sha of the HF checkpoint), `task_prefix` (`Classification` → `task: classification \| query: {component}`), `truncate_dim` (256, official MRL truncation, 768-dim native), `normalize` (`"l2"`), `dtype` (`"float32"`) |
| `library_versions` | object | exact `sentence-transformers` / `transformers` versions used to produce the artifact |
| `components` | map | `component` → 256-dim L2-normalized vector, floats rounded to 6 decimals |

- **Model**: EmbeddingGemma-2 (Apache 2.0, not gated, 270M text-only params; vision and audio
  encoders left unloaded). Run on CPU in float32, **never fp16**, which gives silent NaN with this
  model. Fallback if its bleeding-edge `transformers` requirement proves brittle here:
  `intfloat/multilingual-e5-small` (MIT, 384-dim, `"query: "` prefix).
- **Reproducibility**: sorted components, recorded model id, checkpoint revision and library
  versions, rounded floats; re-running yields identical output.
- **Sanity check**: no German benchmark exists for EG-2, so the script checks that similar pairs
  (Pommes variants) score higher cosine similarity than dissimilar pairs (e.g. `Pommes frites` vs
  `Apfelmus`), and fails otherwise. The current artifact passes (0.892 vs 0.781 mean).

## Known issues

- **Row classification:** v3 drops only provably non-consumption rows and batches the rest into
  categories, with the top names per category curated and checked. Least-certain buckets:
  `other_food` (5 names / 191 rows: `Eier …`, `BeJeSalCarBrPeac !PLU Handelsware!`,
  `SchmelzPort. PLU Handelsware!`, `Wrap Becher …`) and the `!PLU …!` POS keys, which may be
  accounting rather than sales. Raw keeps everything, so re-classification is always possible.
- **Catering flag is mechanical:** the >10 €/unit rule flags 98 kept raw rows across 22 names,
  including POS artifacts (a single `sold=1` row carrying a whole day's revenue, e.g.
  `KU Franzbrötchen`, `JOKOLADE Riegel`). These become `catering_event` on that date only.
- **Fractional `sold`** (~500–800/year, e.g. `101.5`): semantics unknown (half portions? 100 g
  quantities?). v3 keeps them verbatim in the normalized sum rather than guessing.
- **Float artifacts in `revenue`** (e.g. `122.59999999999999`): revenue feeds only the catering check
  and is never emitted.
- **Revenue excludes mensa-card payments:** per-unit prices are meaningless, so the price field was
  dropped (v2). Corollary: BIG = 1.5× quantity is domain knowledge, not price-verifiable. Cash-only
  price ratios still corroborate `gross` ≈ 2× `klein` (measured ≈ 1.9–2.2).
- **Residue label variants stay separate (by design):** v3 merges only exact equality after
  normalization plus the alias table. Variants not in the table (e.g. `+Bratkart.aus Garkart.` vs
  `+Bratkartoffeln aus Garkartoffeln`, sandwich fillings, bun types) remain separate components.
  About 1,900 same-date events (73 pairs) that the old fuzzy rule would have merged stay separate;
  they are candidates for future alias entries.
- **2026 is partial** (ends Sep 30): a growing dataset, not a full year.
- Raw dates have no year in the row (year from the filename) and no zero padding.

## Version & changelog

- **v0**: raw format documented from the delivered files. Canonical decisions: location fixed to
  `mensa-sued`; meal rows only (leading `+`). Open at the time: fractional `sold`, price rounding,
  component name normalization.
- **v2**: removed price per piece, because the data excludes payments via mensa cards.
- **v3**: Canonical rebuilt around physical-dish identity. Portion multipliers and a curated alias
  table replace the earlier fuzzy merge, which wrongly merged about 2,700 distinct products (e.g.
  soup `gross`/`klein`, egg counts, `Kartoffelecken`↔`Kartoffeln`, espresso `doppelt`↔`single`).
  `category` replaces the `+` filter, `provenance` is added, and `sold` becomes normalized
  (klein-equivalent) portions. Revenue stays dropped. The file is much larger than v2 (~73 MB vs
  ~15 MB pretty-printed) because of `provenance`.
- **v3 rev2**: `TK` stripped as a standalone token; `<digit> Stück` / `(N Stück)` count token added;
  three alias entries: `Bratkart.aus Garkart.` → `Bratkartoffeln aus Garkartoffeln` →
  `Bratkartoffeln`; `Kartoffeltaschen gefüllt mit Frischkäse Beilage` as the singular/plural fold of
  the `1 Stück` / `2 Stück` pair (the 2-count variant keeps its ×2 multiplier);
  `Spargel-Kart.-Salat m.Radieschen` → `Spargel-Kartoffelsalat mit Radieschen`.
- **v3 rev3**: the `menu_context` merge rule changed so a unique non-null label wins over unlabelled
  variants; `Kartoffeln BIG` and similar now inherit `vegan`/`vegetarian` instead of nulling the
  record. Canonical JSON regenerated from the raw CSVs.
- **Embeddings artifact**: regenerated for the rev2 component set (1,319 → 1,311 components,
  × 256 dims, join key `component`); sanity check passes.
