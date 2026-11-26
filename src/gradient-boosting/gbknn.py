"""Iteration-11 feature layer: ``category`` + embedding kNN volume prior + compact embeddings.

Embedding-prior study targets the
ladder's worst slice — unseen first occurrences (MAE 53.4 vs 15.8 on seen
rows) — with an *explicit* similarity signal instead of 256 axis-aligned
splits, and finally promotes the ``category`` column that :mod:`gbdata` loads
but no iteration uses as a model input.

Feature groups (all week-ahead cutoff-legal):

- **``category``** (:data:`CATEGORY_FEATURE`): the row-classification
  category (``lunch_component`` / ``cafe_bakery`` / ``snack_beverage`` / …),
  joined per row from the canonical mensa frame. A handful of components carry
  more than one category across their rows, so the join is on
  ``(location, date, component)``, not on the name.
- **kNN volume prior** (:func:`knn_prior`): for row ``(c, X)`` with
  cutoff ``C = cutoff(X)``: among components ``c' != c`` with ≥ 1 occurrence
  dated ≤ ``C``, take the ``k = 10`` nearest by cosine similarity of the
  name embeddings and summarize their cutoff-known mean sold in four scalar
  columns (:data:`KNN_FEATURES`). The neighbour *pool* is rebuilt per cutoff
  (183 distinct cutoffs in the current table), so a component that first
  appears after ``C`` is never a neighbour — the leak the spot check targets.
  ``k`` and the similarity weighting are fixed up front (:data:`K`,
  linear weights — no softmax, no tuning on test).
- **Compact embeddings**: 16 PCA components replacing the 256 raw
  ``emb_*`` columns; see :func:`gbembed.fit_pca`. Gated like iter3's
  embeddings (``× (1 - has_history)``).

Superset + variants: the ablation matrix (variant tags ``f1``, ``f2u``,
``f2g``, ``f3``, ``f23``) shares one registry entry
(:data:`features.FEATURE_SETS` key 11) whose ``variants`` map selects the
column set per fit. :func:`build_iter11_superset` builds the superset table
(iteration-1 features + raw ``emb_*`` + ``category`` + ungated kNN + gated
PCA), and :func:`variant_frame` derives each variant by column subsetting
plus the gates — deriving from one superset is exactly equivalent to
building each variant separately (the kNN/PCA values do not depend on which
columns the variant keeps). The registry entry's own build
(:func:`build_iter11_features`) returns the canonical column set (variant ``f23``).

The kNN computation is pure numpy (matmul of n_week × n_pool on 256-dim
vectors, per cutoff); this module imports no CatBoost.
"""

import numpy as np
import pandas as pd

from gbdata import FEATURE_COLUMNS, build_features
from gbembed import (
    DEFAULT_EMBEDDINGS_REL,
    build_iter2_features,
    embedding_columns,
    fit_pca,
    load_component_embeddings,
    pca_columns,
)

# --- embedding-prior study constants (k and weighting are frozen before any fit) ------

# neighbour count: fixed at 10 up front (not tuned on test)
K = 10

# the same-category sub-variant flag is implemented but
# OFF for every embedding-prior study fit; the ablation matrix uses unfiltered pools
KNN_SAME_CATEGORY = False

# the four appended model-input columns, in registry order
KNN_FEATURES = ["knn_mean_sold", "knn_median_sold", "knn_sim1", "knn_sim_mean"]

# The category feature's single categorical column
CATEGORY_FEATURE = "category"


def knn_prior(
    df: pd.DataFrame,
    embeddings: pd.DataFrame,
    k: int = K,
    same_category: bool = False,
) -> pd.DataFrame:
    """Cutoff-relative kNN volume-prior columns for every row of ``df``.

    ``df`` is a feature-table-like frame (one row per prediction unit) with
    the columns ``cutoff``, ``date``, ``component``, ``sold`` (plus
    ``category`` when ``same_category`` is set). For each distinct cutoff
    (processed in ascending order, pool state accumulated from rows dated
    ≤ cutoff):

    - the **pool** is every component with ≥ 1 occurrence dated ≤ cutoff,
      with its cutoff-known mean sold (mean over all its rows dated ≤ cutoff
      — the same "known at prediction time" quantity as the B2 baseline, but
      name-level rather than row-level);
    - the components occurring in the cutoff's week block are scored against
      the pool by cosine similarity of their embeddings (both sides are
      L2-normalized in the artifact, so a dot product is the cosine);
    - the row's own component is excluded from its neighbours (otherwise
      rows with history would leak their own mean and the kNN prior would
      degenerate into a duplicate of ``lag_mean4_sold``);
    - the top-``min(k, pool size)`` neighbours produce the four
      :data:`KNN_FEATURES` columns: similarity-weighted mean (linear weights,
      no softmax; unweighted fallback if the weights sum to ≤ 0 — the
      embeddinggemma-2 vectors live in a positive cone, so similarities are
      ≥ 0.6 in practice), plain median, nearest similarity, mean similarity.

    Rows whose pool is empty (the first weeks) get NaN; CatBoost handles NaN
    natively. Returns a frame with the four columns, index-aligned to ``df``.

    Determinism: the pool array is sorted by component name and per-component
    means accumulate in date order, so the output is a pure function of the
    input rows (the cutoff-legality spot check rebuilds from truncated data
    and requires exact matches).
    """
    if k < 1:
        raise SystemExit(f"k must be >= 1, got {k}")
    for col in ("cutoff", "date", "component", "sold"):
        if col not in df.columns:
            raise SystemExit(f"knn_prior: input frame lacks the {col!r} column")
    if same_category and CATEGORY_FEATURE not in df.columns:
        raise SystemExit(
            "knn_prior: same_category=True requires a 'category' column"
        )

    missing = sorted(set(df["component"]) - set(embeddings.index))
    if missing:
        raise SystemExit(
            f"knn_prior: no component embedding for {len(missing)} "
            f"component(s): {missing[:10]}"
        )

    date = pd.to_datetime(df["date"])
    cutoff = pd.to_datetime(df["cutoff"])
    comps = df["component"].to_numpy()
    sold = df["sold"].to_numpy(dtype="float64")
    cats = df[CATEGORY_FEATURE].to_numpy() if same_category else None

    out = pd.DataFrame(np.nan, index=df.index, columns=KNN_FEATURES)

    date_values = date.to_numpy()
    date_order = np.argsort(date_values, kind="stable")
    n = len(df)

    # cumulative pool state (ascending cutoffs; rows added in date order)
    pool_sum: dict = {}
    pool_cnt: dict = {}
    pool_cat: dict = {}
    pos = 0

    for cutoff_value in np.sort(cutoff.unique()):
        while pos < n and date_values[date_order[pos]] <= cutoff_value:
            i = date_order[pos]
            c = comps[i]
            pool_sum[c] = pool_sum.get(c, 0.0) + float(sold[i])
            pool_cnt[c] = pool_cnt.get(c, 0) + 1
            if same_category:
                pool_cat[c] = cats[i]
            pos += 1
        if not pool_cnt:
            continue  # first weeks: no legal neighbours at all

        block = np.flatnonzero((cutoff == cutoff_value).to_numpy())
        pool_names = sorted(pool_cnt)
        pool_means = np.array([pool_sum[c] / pool_cnt[c] for c in pool_names])
        pool_index = {c: j for j, c in enumerate(pool_names)}
        pool_emb = embeddings.loc[pool_names].to_numpy(dtype="float64")
        pool_cats = (
            np.array([pool_cat[c] for c in pool_names]) if same_category else None
        )

        # unique (component, category) pairs of the week block: values depend
        # only on the pair, so compute once per pair and broadcast
        if same_category:
            pairs = list(dict.fromkeys(zip(comps[block], cats[block])))
        else:
            pairs = [(c, None) for c in pd.unique(comps[block])]
        pair_emb = embeddings.loc[[p[0] for p in pairs]].to_numpy(dtype="float64")
        sims = pair_emb @ pool_emb.T  # cosine: both sides L2-normalized

        for row, (comp, cat) in enumerate(pairs):
            s = sims[row]
            if same_category:
                cat_mask = pool_cats == cat
                s = np.where(cat_mask, s, -np.inf)
                pool_size = int(cat_mask.sum())
            else:
                pool_size = len(pool_names)
            # exclude c from its own neighbours (masked pools only when the
            # self entry would have survived the category filter)
            self_in_pool = comp in pool_index and (
                not same_category or bool(cat_mask[pool_index[comp]])
            )
            if self_in_pool:
                s = s.copy()
                s[pool_index[comp]] = -np.inf
            k_eff = min(k, pool_size - (1 if self_in_pool else 0))
            if k_eff < 1:
                continue
            top = np.argpartition(-s, k_eff - 1)[:k_eff]
            top = top[np.argsort(-s[top], kind="stable")]
            sim_k = s[top]
            mean_k = pool_means[top]
            w_sum = float(sim_k.sum())
            if w_sum > 0:
                knn_mean = float((sim_k * mean_k).sum() / w_sum)  # linear weights
            else:
                knn_mean = float(mean_k.mean())  # degenerate all-nonpositive sims
            values = (
                knn_mean,
                float(np.median(mean_k)),
                float(sim_k[0]),
                float(sim_k.mean()),
            )
            if same_category:
                rows_mask = (cutoff == cutoff_value).to_numpy() & (
                    comps == comp
                ) & (cats == cat)
            else:
                rows_mask = (cutoff == cutoff_value).to_numpy() & (comps == comp)
            out.loc[np.flatnonzero(rows_mask), KNN_FEATURES] = values
    return out


def _join_category(superset: pd.DataFrame, mensa: pd.DataFrame) -> pd.DataFrame:
    """Join the ``category`` column per row from the canonical mensa frame.

    The category comes from the row's own mensa record (join key
    ``(location, date, component)``): a handful of components carry more than
    one category across their rows, so the name alone is not a valid key. A
    missing category is a hard pipeline error (no silent defaults).
    """
    cats = mensa[["location", "date", "component", CATEGORY_FEATURE]].copy()
    cats["date"] = pd.to_datetime(cats["date"]).dt.date  # match the table's date objects
    cats = cats.drop_duplicates(["location", "date", "component"])
    sup = superset.copy()
    sup["date"] = pd.to_datetime(sup["date"]).dt.date
    joined = sup.merge(
        cats, on=["location", "date", "component"], how="left", validate="many_to_one"
    )
    if len(joined) != len(sup):
        raise SystemExit("internal error: category join changed the row count")
    missing = joined[CATEGORY_FEATURE].isna().sum()
    if missing:
        raise SystemExit(
            f"{missing} feature rows have no category in the canonical mensa "
            "frame — the category join key (location, date, component) is broken"
        )
    return joined


def build_iter11_superset(mensa: pd.DataFrame) -> pd.DataFrame:
    """Build the embedding-prior study superset table (all candidate columns at once).

    Iteration-1 features (frozen :func:`gbdata.build_features`) + raw
    ``emb_000`` … ``emb_255`` (frozen iter2 builder join) + ``category`` +
    the four ungated kNN columns + the 16 gated PCA columns. The registry
    variants are derived from this superset by :func:`variant_frame`; the
    raw (ungated) ``emb_*`` / ``knn_*`` values live here so both gating
    variants can be derived without recomputation.
    """
    superset = build_iter2_features(mensa)  # iter1 features + raw emb columns
    superset = _join_category(superset, mensa)

    embeddings = load_component_embeddings()
    knn = knn_prior(superset, embeddings, k=K, same_category=KNN_SAME_CATEGORY)

    first_occurrence = pd.to_datetime(
        superset.groupby("component")["date"].min()
    )
    pca = fit_pca(embeddings, first_occurrence)
    pca_gated = superset.join(pca, on="component")
    gate = (1 - pca_gated["has_history"]).to_numpy(dtype="float64")
    for col in pca_columns():
        pca_gated[col] = pca_gated[col].to_numpy(dtype="float64") * gate

    out = pd.concat([pca_gated, knn], axis=1)
    missing = [
        c
        for c in [CATEGORY_FEATURE] + KNN_FEATURES + pca_columns()
        if c not in out.columns
    ]
    if missing:
        raise SystemExit(f"internal error: superset columns missing: {missing}")
    return out


# --- ablation variants (embedding-prior study: one registry entry, per-fit column sets) -----
# emb: None (drop) | "gated" (x (1 - has_history), like iter3)
# knn: None (drop) | "ungated" | "gated"
# pca: False (drop) | True (already gated in the superset)
VARIANT_TRANSFORMS = {
    "f1": {
        "description": (
            "category added to the iter3 base (gated emb_* unchanged) — "
            "the free baseline for the kNN and PCA variants"
        ),
        "emb": "gated",
        "knn": None,
        "pca": False,
    },
    "f2u": {
        "description": (
            "category + kNN ungated: kNN volume prior present on all rows (the bet — "
            "trees combine it with has_history)"
        ),
        "emb": "gated",
        "knn": "ungated",
        "pca": False,
    },
    "f2g": {
        "description": (
            "category + kNN gated: kNN prior x (1 - has_history), like the iter3 "
            "embedding gate (the safety net against iter2's later-row pull)"
        ),
        "emb": "gated",
        "knn": "gated",
        "pca": False,
    },
    "f3": {
        "description": (
            "category + PCA: 16 gated PCA components replace the 256 emb_* columns"
        ),
        "emb": None,
        "knn": None,
        "pca": True,
    },
    "f23": {
        "description": (
            "category + ungated kNN prior + gated PCA — the "
            "registry entry's canonical column set"
        ),
        "emb": None,
        "knn": "ungated",
        "pca": True,
    },
}


def variant_columns(variant: str) -> list:
    """Model-input columns of ``variant`` (registry order, category first)."""
    spec = VARIANT_TRANSFORMS[variant]
    cols = list(FEATURE_COLUMNS) + [CATEGORY_FEATURE]
    if spec["emb"] is not None:
        cols += embedding_columns()
    if spec["knn"] is not None:
        cols += KNN_FEATURES
    if spec["pca"]:
        cols += pca_columns()
    return cols


def variant_frame(superset: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Derive a variant's feature table from the superset (exact columns).

    Applies the gates (``emb``/``knn`` × (1 − has_history) where the
    variant gates them) and drops the groups the variant does not keep.
    Equivalent to building the variant from scratch: the superset's knn/PCA
    values do not depend on the kept columns.
    """
    if variant not in VARIANT_TRANSFORMS:
        raise SystemExit(
            f"unknown embedding-prior study variant {variant!r}; known: "
            f"{sorted(VARIANT_TRANSFORMS)}"
        )
    spec = VARIANT_TRANSFORMS[variant]
    out = superset.copy()
    gate = (1 - out["has_history"]).to_numpy(dtype="float64")
    if spec["emb"] is None:
        out = out.drop(columns=embedding_columns())
    elif spec["emb"] == "gated":
        for col in embedding_columns():
            out[col] = out[col].to_numpy(dtype="float64") * gate
    if spec["knn"] is None:
        out = out.drop(columns=KNN_FEATURES)
    elif spec["knn"] == "gated":
        for col in KNN_FEATURES:
            out[col] = out[col].to_numpy(dtype="float64") * gate
    if not spec["pca"]:
        out = out.drop(columns=pca_columns())
    return out


def build_iter11_variant(mensa: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Build one ablation variant's feature table (superset + derivation)."""
    return variant_frame(build_iter11_superset(mensa), variant)


def build_iter11_features(mensa: pd.DataFrame) -> pd.DataFrame:
    """Build the canonical iteration-11 feature table (registry entry build).

    The registry entry's column set is the ``f23`` composite (:data:`VARIANT_TRANSFORMS`
    key ``"f23"``): iteration-1 features + ``category`` + the four ungated kNN
    columns + 16 gated PCA components; the 256 ``emb_*`` columns are dropped
    (the PCA components replace them). Same call convention as the other registry builders.
    """
    out = build_iter11_variant(mensa, "f23")
    expected = variant_columns("f23")
    if [c for c in out.columns if c in expected] != expected:
        raise SystemExit("internal error: canonical iter11 columns out of order")
    return out
