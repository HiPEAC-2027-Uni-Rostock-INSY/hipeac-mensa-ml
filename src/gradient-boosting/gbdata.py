"""Loading and feature building for the gradient-boosting model (iteration 1).

Reads the canonical mensa JSON (schema v3, produced by
``src/data-processing/mensa`` — the canonicalization pipeline) and builds one feature
row per prediction unit ``(location, component, day)``.

Week-ahead contract (iteration 1 — naive foundation):

- for a target day ``X`` in ISO week ``W`` the knowledge cutoff is the Sunday
  ending week ``W-1`` (``cutoff(X) = monday(W) - 1 day``), kept as the
  ``cutoff`` column of the feature table;
- every feature is computable from data dated ``<= cutoff(X)``: the
  occurrence lags are cutoff-relative (most recent occurrences of the
  component on or before the cutoff — *not* as-of-X), and the ``sw_*``
  features look at the same weekday in weeks ``W-1 .. W-4``, which are all
  ``<= cutoff`` by construction;
- no weather, no ``year`` (extrapolation risk), no price placeholder.

Input basis (canonical schema v3): rule-based row classification with
``category`` (``lunch_component`` / ``cafe_bakery`` / ``snack_beverage`` / …,
deposits and card accounting dropped upstream), alias merges, and
portion-normalized ``sold`` (klein-equivalent units, floats kept as floats).
``category`` is loaded for future iterations but is **not** an iteration-1
feature — the re-baseline changes the input basis only, not the feature set.

Prediction population: **ISO weekdays (Mon–Fri) only** — Saturday rows
(event/bar sales) and the few Sunday one-offs are excluded from targets,
lag history, and cutoff means alike.
"""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

TARGET = "sold"

# prediction-unit group: history is per (location, component)
GROUP_KEYS = ["location", "component"]

CATEGORICAL_FEATURES = ["component", "weekday", "month", "veg"]

NUMERIC_FEATURES = [
    "day_of_year",
    "week_of_year",
    "lag_last_sold",
    "lag_mean4_sold",
    "lag_gap_days",
    "has_history",
    "sw_last_sold",
    "sw_mean4_sold",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# --- dish-role feature ---------------------------------------------
# Structure-driven "Hauptkomponente vs. Nebenkomponente" proxy, selectable at
# feature-build time. ``role`` is deliberately *never* a member of
# FEATURE_COLUMNS / CATEGORICAL_FEATURES: a table carries it only when its
# builder was asked for it (``build_features(..., role_feature=...)``), and the
# effective-column helpers below make every column-list consumer pick it up
# dynamically. Attaching a role is therefore an explicit ablation arm and never
# a change to the frozen canonical column sets.
ROLE_FEATURE = "role"

# valid ``--role-feature`` modes (process.py) / ``role_feature`` kwargs
ROLE_MODES = ("none", "static", "day")

# ``static`` derivation vocabulary. Empirically derived from the delivered raw
# name corpus (``data/raw/mensa-csv/2023..2026.csv``, 125,872 rows) and applied
# to the *normalized* canonical ``component`` string: the mensa pipeline strips portion
# tokens (BIG/gross/klein, \d+g / \d+ml / \d+l / \d+cl, ``N Stück``) when it
# folds raw variants, so the structural words below survive into ``component``.
# Matching is a case-insensitive **word** test on the normalized name (see
# ``_has_content_token`` / ``_has_marker_token``), never a raw substring test:
# token boundaries are respected so ``reis`` does not match ``Preiselbeeren``
# and ``mit`` does not match ``Mittag`` / ``Mittelmeer``. Kept intentionally
# small (documented sets, not an exhaustive taxonomy):
ROLE_SOUP_TOKENS = ("suppe",)
ROLE_DESSERT_TOKENS = ("dessert", "pudding", "kompott", "kuchen", "strudel", "waffel")
ROLE_SIDE_TOKENS = (
    "beilage", "salat", "kartoffel", "pommes", "reis", "nudel",
    "gemüse", "soße", "sauce", "brot", "butter", "quark",
)
ROLE_COMPOUND_TOKENS = ("mit", "dazu")

# German nouns commonly reach the canonical name as compounds (head noun last:
# ``Vollkornbrot``) or in a plural form (``Kartoffeln``). A content token is
# matched when it ends a word, tolerating one of these small endings; the empty
# string is the exact-word case. Deliberately not exhaustive.
_ROLE_TOKEN_SUFFIXES = ("", "e", "en", "er", "n", "s")

# Portion heuristic: the canonical schema has no scalar size/portion field —
# the only portion signal it carries is ``provenance.variants[].multiplier``
# (the raw portion multipliers folded into the record). ``load_mensa`` surfaces
# the row's maximum as ``portion_max``; a value >= this threshold means the
# component was offered as a large portion (BIG = 1.5x, gross = 2.0x) and is
# treated as a main course by the static rule.
ROLE_LARGE_PORTION = 1.5

# ``day`` derivation vocabulary: the category-scoped quartile levels (scheme
# 5c). Documented here so a table's role values can be discovered without
# reading the derivation and so tests share one source of truth.
ROLE_DAY_LEVELS = ("top", "q2", "q3", "q4")


def _role_words(name: str) -> list:
    """Lowercased alphabetic words of a normalized component name."""
    return re.findall(r"[a-zäöüß]+", name)


def _has_content_token(name: str, tokens) -> bool:
    """True when ``name`` carries a content token from ``tokens``.

    German compounds place the head noun last, so a token matches a word when
    the token *ends* that word (``Vollkornbrot`` -> ``brot``), tolerating the
    common plural/derivation endings in :data:`_ROLE_TOKEN_SUFFIXES`
    (``Kartoffeln`` -> ``kartoffel``); the empty suffix is exact-word equality.
    This is deliberately not a substring test: ``reis`` must not match
    ``Preiselbeeren`` nor ``beilage`` match an arbitrary mid-word occurrence.
    """
    for word in _role_words(name):
        for token in tokens:
            if any(word.endswith(token + suffix) for suffix in _ROLE_TOKEN_SUFFIXES):
                return True
    return False


def _has_marker_token(name: str, tokens) -> bool:
    """True when ``name`` carries a standalone function word (``mit``/``dazu``).

    Compound markers are whole words, never German compound heads, so they are
    matched exactly. This keeps ``mit`` from hitting ``Mittag``/``Mittelmeer``.
    """
    words = set(_role_words(name))
    return any(token in words for token in tokens)


def _head_segment(name: str) -> str:
    """Part of a normalized name before the first whole-word compound marker.

    German menu names are head-final for compounds, but a marker (``mit`` /
    ``dazu``) introduces an *accompaniment* (``Schnitzel mit Pommes``), so the
    dish identity lives in the head segment only. Splitting there lets the
    head decide the role: ``Hähnchen mit Reis`` is a ``main`` (head has no side
    token), whereas ``Salat mit Hähnchen`` stays ``side`` (head ``Salat`` is a
    side even though the accompaniment is meat). A name without a marker — or a
    name that *starts* with a marker (``mit Gemüse``) and therefore has no head
    segment — is returned unchanged, preserving the previous behaviour exactly.

    The marker is matched as a whole word (``mit`` does not hit
    ``Mittagessen``), mirroring :func:`_has_marker_token`.
    """
    pattern = r"\b(?:%s)\b" % "|".join(re.escape(t) for t in ROLE_COMPOUND_TOKENS)
    match = re.search(pattern, name)
    # A marker at index 0 would yield an empty head; keep the full name instead
    # so a leading accompaniment (``mit Gemüse``) is still classified by its
    # content token rather than falling through to the ``main`` marker rule.
    return name[: match.start()] if match and match.start() > 0 else name


def _static_category(values) -> str:
    """Per-component category: most frequent non-null value (mode).

    A single outlier row (e.g. one ``catering_event`` among many
    ``lunch_component`` rows) must not flip the whole component, so the mode is
    taken over the non-null values and ``catering_event`` is excluded from the
    pool whenever a ``lunch_component``/``other_food`` value is also present.
    Equal counts fall back to the lexicographically smallest value, so the
    result stays deterministic. No non-null value at all -> ``other_food``.
    """
    clean = [str(v) for v in values if pd.notna(v)]
    if not clean:
        return "other_food"
    lunch = [v for v in clean if v in ("lunch_component", "other_food")]
    counts = Counter(lunch if lunch else clean)
    return min(counts, key=lambda value: (-counts[value], value))


def _static_role_one(category, component, portion_max) -> str:
    """One component's ``static`` role (documented decision order).

    German menu names are head-final for compounds, but a compound marker
    (``mit`` / ``dazu``) introduces an accompaniment, so role-bearing content
    tokens are read from the **head segment** only — the part before the first
    whole-word marker (see :func:`_head_segment`). The head decides:
    ``Hähnchen mit Reis`` is ``main`` (the head carries no side token), while
    ``Salat mit Hähnchen`` is ``side`` (the head ``Salat`` is a side even
    though the accompaniment is meat). Names without a marker keep their full
    name and hence their previous classification.

    Combines the structural signals into a single small categorical:

    1. the head segment contains a :data:`ROLE_SOUP_TOKENS` word -> ``soup``;
    2. ... a :data:`ROLE_DESSERT_TOKENS` word -> ``dessert``;
    3. the ``category`` is ``snack_beverage`` (drinks) or ``cafe_bakery``
       (café/bakery counter items) -> ``cafe``;
    4. ``category`` is ``condiment`` or ``fruit`` -> ``side``;
    5. ``category`` is ``catering_event`` -> ``other`` (rare, not a lunch row);
    6. the head segment contains a :data:`ROLE_SIDE_TOKENS` word -> ``side``;
    7. remaining ``lunch_component`` / ``other_food`` rows: a folded large
       portion (``portion_max >= ROLE_LARGE_PORTION``) or a
       :data:`ROLE_COMPOUND_TOKENS` marker (``mit`` / ``dazu``) in the full
       name -> ``main``, otherwise -> ``side`` (a plain, small, token-less
       lunch component).

    Missing signals fall back deterministically: an absent/NaN ``portion_max``
    is treated as 1.0 and an absent category as ``other_food``.
    """
    name = str(component).lower()
    category = str(category) if pd.notna(category) else "other_food"
    head = _head_segment(name)
    if _has_content_token(head, ROLE_SOUP_TOKENS):
        return "soup"
    if _has_content_token(head, ROLE_DESSERT_TOKENS):
        return "dessert"
    if category in ("snack_beverage", "cafe_bakery"):
        return "cafe"
    if category in ("condiment", "fruit"):
        return "side"
    if category == "catering_event":
        return "other"
    if _has_content_token(head, ROLE_SIDE_TOKENS):
        return "side"
    large = pd.notna(portion_max) and float(portion_max) >= ROLE_LARGE_PORTION
    if large or _has_marker_token(name, ROLE_COMPOUND_TOKENS):
        return "main"
    return "side"


def derive_static_role(df: pd.DataFrame) -> pd.Series:
    """Component-static ``role`` for every row of ``df``.

    The role is a pure function of the component's normalized name, its
    ``category`` and its ``portion_max`` — the same component always receives
    the same value regardless of date or location, so this is arm (c)'s
    component-static signal. Aggregation is over the **whole frame
    (train+val+test)**, exactly how the frozen embeddings are built, not per
    split: when a component's category is not unique in the frame (only
    possible through the upstream catering-unit-revenue override), the most
    frequent non-null category wins (``catering_event`` cannot override a
    present ``lunch_component``/``other_food``); ``portion_max`` is the
    component's maximum over the frame. A missing ``category`` column falls
    back to ``other_food``, a missing/NaN ``portion_max`` to 1.0.
    """
    cats = (
        df["category"] if "category" in df.columns
        else pd.Series("other_food", index=df.index)
    )
    pmax = (
        pd.to_numeric(df["portion_max"], errors="coerce") if "portion_max" in df.columns
        else pd.Series(float("nan"), index=df.index)
    )
    info = pd.DataFrame(
        {"component": df["component"], "category": cats, "portion_max": pmax}
    )
    agg = info.groupby("component", sort=True).agg(
        category=("category", _static_category),
        portion_max=("portion_max", "max"),
    )
    mapping = {
        component: _static_role_one(row["category"], component, row["portion_max"])
        for component, row in agg.iterrows()
    }
    return df["component"].map(mapping)


def derive_day_role(df: pd.DataFrame) -> pd.Series:
    """Category-scoped day-context ``role`` for every row of ``df`` (scheme 5c).

    The value is the component's **relative expected-volume position within its
    category on that day**, collapsed into the four levels :data:`ROLE_DAY_LEVELS`:

    - ``top`` — the dense-highest expected-volume component(s) of the group
                (dense rank 1; ties share it);
    - ``q2``  — next, dense rank ``<= ceil(n / 4)``;
    - ``q3``  — next, dense rank ``<= ceil(n / 2)``;
    - ``q4``  — the rest (the lower half by rank).

    with ``n`` the number of components in the ``(location, date, category)``
    group and the rank taken by **descending** expected volume using a *dense*
    rank (equal volumes share a rank). Expected volume is the frozen
    ``lag_mean4_sold`` (NaN -> 0.0), itself cutoff-relative (history
    ``<= cutoff``).

    **Why category-scoped.** The lab signal this ports is the lab-feature pair
    ``c_rank_cat`` / ``c_n_day_cat``, which is explicitly category-scoped. The
    first attempt scoped a "day" to ``(location, date)`` instead and derived
    ``sole`` / ``main`` / ``main_tie`` / ``side_sparse`` / ``side_dense``; on
    the real data ``location`` has exactly one value (``mensa-sued``), so a
    "day" is the entire ~125-component menu. Its ``side_sparse`` /
    ``side_dense`` split (``n_day <= 8``) never fired (11 of 106,517 rows) and
    the column collapsed to 98.64 % ``side_dense`` — the degeneracy
    guard tripped. Category scoping shrinks the group to a menu line
    (median 24 components; ``lunch_component`` 59) where a real within-line
    ranking exists, and it is the faithful port of the lab signal.

    **Legality.** Grouping by ``(location, date, category)`` reads only *which
    components share the published menu on that day* — the same published-menu
    co-existence assumption ``lab_features.menu_context`` already makes (see
    its docstring) — and the ordering quantity is the cutoff-frozen
    ``lag_mean4_sold``, computable from data dated ``<= cutoff``. No target
    value and no future row enters, and every aggregate is an order-invariant
    groupby transform, so the role is deterministic and invariant to row order
    within a group.

    **Known warts.** Because the role is a monotone transform of
    ``lag_mean4_sold`` *within* a category-day, its value is the relative
    position — effectively an interaction of the component with ``category``
    and ``date`` — which is inherent to the item's design (it is what makes
    the value day-contextual). Two consequences are accepted and measured:
    (a) rows whose entire category-day has zero history (607 rows, 0.57 %)
    all tie at rank 1 and land in ``top``; (b) the tiny categories (``fruit``,
    ``other_food``, ``catering_event`` — 833 rows, 0.78 %) are trivially
    ``top`` because a 1–2-component category-day has no spread. The smallest
    level overall is ``top`` at 4.40 %, so no level is rare.
    """
    level = pd.to_numeric(df["lag_mean4_sold"], errors="coerce").fillna(0.0)
    # category is the per-row classification (load_mensa always carries
    # it); a frame without it is bucketed as one fallback category rather than
    # failing, mirroring derive_static_role's missing-category behaviour.
    cats = (
        df["category"] if "category" in df.columns
        else pd.Series("other_food", index=df.index)
    )
    work = pd.DataFrame(
        {"location": df["location"], "date": df["date"],
         "category": cats, "level": level}
    )
    keys = ["location", "date", "category"]
    grp = work.groupby(keys, sort=False)
    work["n_cat"] = grp["level"].transform("size")
    work["rank"] = grp["level"].rank(method="dense", ascending=False)
    role = np.where(
        work["rank"] == 1,
        "top",
        np.where(
            work["rank"] <= np.ceil(work["n_cat"] / 4),
            "q2",
            np.where(work["rank"] <= np.ceil(work["n_cat"] / 2), "q3", "q4"),
        ),
    )
    return pd.Series(role, index=df.index)


def add_role_column(columns, df=None) -> list:
    """``columns`` + :data:`ROLE_FEATURE` iff ``df`` actually carries a role.

    The frozen column lists never contain ``role``; a table a builder produced
    with ``role_feature='static'|'day'`` does. Every column-list consumer
    (feature build, variant derivation, train.py's CatBoost ``cat_features``)
    routes through this helper, so a table with a role column is treated
    consistently and a table without one is byte-for-byte untouched.
    """
    out = list(columns)
    if df is not None and ROLE_FEATURE in df.columns and ROLE_FEATURE not in out:
        out.append(ROLE_FEATURE)
    return out


def resolve_role_columns(feature_columns, categorical_features, df):
    """Role-aware ``(feature_columns, categorical_features)`` for a built table.

    The single detection path shared by the training consumer (``train.py``)
    and the serving consumer (``score.py``): when the loaded frame carries the
    ``role`` column — only tables built with ``--role-feature static|day``
    do — the column is normalized to non-null strings (CatBoost requires string
    cats) and appended to both lists, since the frozen registry lists cannot
    know about it. A frame without ``role`` returns the two lists copied
    unchanged, so a canonical table stays byte-for-byte untouched.

    ``df`` is normalized in place when it carries ``role``.
    """
    if df is None or ROLE_FEATURE not in df.columns:
        return list(feature_columns), list(categorical_features)
    # pandas 3 keeps NaN in the new str dtype; CatBoost requires string cats.
    df[ROLE_FEATURE] = df[ROLE_FEATURE].fillna("").astype("object").astype(str)
    return (
        add_role_column(feature_columns, df),
        add_role_column(categorical_features, df),
    )


def effective_feature_columns(df=None) -> list:
    """:data:`FEATURE_COLUMNS` + ``role`` when ``df`` has one."""
    return add_role_column(FEATURE_COLUMNS, df)


def effective_categorical_features(df=None) -> list:
    """:data:`CATEGORICAL_FEATURES` + ``role`` when ``df`` has one."""
    return add_role_column(CATEGORICAL_FEATURES, df)


def load_mensa(path: Path) -> pd.DataFrame:
    """Load canonical mensa sales records (one row per day/component).

    Besides the modeling columns this surfaces ``portion_max`` — the maximum
    ``provenance.variants[].multiplier`` of the record (1.0 when the record
    has no provenance, e.g. a v2 file or a synthetic fixture). It is the only
    portion/size signal the canonical schema carries and is used solely by the
    ``role`` feature; the frozen feature sets never read it.
    """
    with open(path, encoding="utf-8") as f:
        import json

        payload = json.load(f)

    df = pd.DataFrame(payload["data"])
    df["date"] = pd.to_datetime(df["date"])
    # schema v3: 'menu_context' carries 'vegan' / 'vegetarian' / null
    # (null also when the raw row aggregates mixed alternatives)
    df["veg"] = df.get("menu_context", pd.Series(dtype="object"))
    df["portion_max"] = [
        max(
            (variant.get("multiplier", 1.0)
             for variant in (record.get("provenance") or {}).get("variants") or []),
            default=1.0,
        )
        for record in payload["data"]
    ]
    df = df[["location", "date", "component", "category", "sold", "veg",
             "portion_max"]].copy()
    df["sold"] = df["sold"].astype(float)
    return df


def build_features(mensa: pd.DataFrame, role_feature: str = "none") -> pd.DataFrame:
    """Build the iteration-1 (naive foundation) feature table.

    All lag/``sw`` features are cutoff-relative: for a target day ``X`` in
    ISO week ``W`` only occurrences dated ``<= cutoff(X)`` (the Sunday ending
    week ``W-1``) may enter any feature value.

    ``role_feature`` selects the structure-driven dish-role column:
    ``none`` (default) appends nothing and is byte-identical to the frozen
    iteration-1 builder; ``static`` / ``day`` append exactly one categorical
    :data:`ROLE_FEATURE` column derived by :func:`derive_static_role` /
    :func:`derive_day_role`. The column flows through the downstream iter2 /
    iter12 builders because they build on this function's output.
    """
    if role_feature not in ROLE_MODES:
        raise SystemExit(
            f"unknown role feature {role_feature!r}; expected one of {ROLE_MODES}"
        )
    # --- prediction population: ISO weekdays (Mon–Fri) only --------------------
    # The operational planning scenario is the weekday lunch operation.
    # Saturday rows are dominated by event/bar sales (mensa disco: Longdrink,
    # Bier, Wodka — unknowable week-ahead without an event calendar); Sunday
    # rows are a handful of one-offs. Weekend occurrences are excluded from
    # the whole table: no targets, no lag history, no cutoff means.
    df = mensa[mensa["date"].dt.dayofweek < 5].copy()
    df = df.sort_values(GROUP_KEYS + ["date"], kind="stable").reset_index(drop=True)

    # --- calendar features ---------------------------------------------------
    iso = df["date"].dt.isocalendar()
    df["weekday"] = iso["day"].astype(str)  # ISO: 1=Mon .. 7=Sun
    df["month"] = df["date"].dt.month.astype(str)
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = iso["week"].astype(int)

    # --- knowledge cutoff -----------------------------------------------------
    # Monday of X's ISO week minus 1 day = the Sunday ending week W-1.
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")
    df["cutoff"] = df["week_start"] - pd.Timedelta(days=1)

    # --- cutoff-relative occurrence lags ---------------------------------------
    # Rows of one (location, component) inside one ISO week form a block: they
    # share the same cutoff, hence the same cutoff-relative history (every
    # occurrence dated <= cutoff lies strictly before the block). Per-row
    # "strictly earlier occurrence" statistics are therefore frozen at each
    # block's first row and broadcast within the block.
    group_change = pd.Series(False, index=df.index)
    for key in GROUP_KEYS:
        group_change |= df[key].ne(df[key].shift())
    week_change = df["week_start"].ne(df["week_start"].shift())
    block_start = group_change | week_change
    block = block_start.cumsum()

    grp = df.groupby(GROUP_KEYS, sort=False)
    prev_sold = grp["sold"].shift(1)
    prev_mean4 = grp["sold"].transform(
        lambda s: s.rolling(4, min_periods=1).mean().shift(1)
    )
    prev_date = grp["date"].shift(1)

    def frozen_at_block_start(series: pd.Series) -> pd.Series:
        """Broadcast each block's first-row value to all rows of the block."""
        return series.where(block_start).groupby(block).ffill()

    df["lag_last_sold"] = frozen_at_block_start(prev_sold)
    df["lag_mean4_sold"] = frozen_at_block_start(prev_mean4)
    last_occurrence = frozen_at_block_start(prev_date)
    df["lag_gap_days"] = (df["date"] - last_occurrence).dt.total_seconds() / 86400.0
    df["has_history"] = last_occurrence.notna().astype(int)

    # --- same-weekday features (weeks W-1 .. W-4, all <= cutoff) ----------------
    df["iso_weekday"] = df["date"].dt.dayofweek + 1  # int 1..5 after the filter
    sw_keys = ["location", "component", "week_start", "iso_weekday"]
    # one entry per (location, component, week, weekday); schema v3 keys are
    # unique per (date, component), so this mean() is a no-op grouping
    sw_lookup = df.groupby(sw_keys, sort=False)["sold"].mean()
    for k in (1, 2, 3, 4):
        target = pd.MultiIndex.from_arrays(
            [
                df["location"],
                df["component"],
                df["week_start"] - pd.Timedelta(days=7 * k),
                df["iso_weekday"],
            ],
            names=sw_keys,
        )
        df[f"sw_{k}"] = sw_lookup.reindex(target).to_numpy()
    df["sw_last_sold"] = df["sw_1"]  # same weekday, week W-1 (NaN if absent)
    df["sw_mean4_sold"] = df[["sw_1", "sw_2", "sw_3", "sw_4"]].mean(axis=1)

    # --- diet flag --------------------------------------------------------------
    df["veg"] = df["veg"].map({"vegan": "vegan", "vegetarian": "vegetarian"}).fillna("none")

    # --- dish-role feature (opt-in) -------------------------------------
    if role_feature == "static":
        df[ROLE_FEATURE] = derive_static_role(df)
    elif role_feature == "day":
        df[ROLE_FEATURE] = derive_day_role(df)

    cols = list(dict.fromkeys(
        ["location", "date", "cutoff", "component", TARGET] + effective_feature_columns(df)
    ))
    out = df[cols].copy()
    out["date"] = out["date"].dt.date
    out["cutoff"] = out["cutoff"].dt.date
    return out
