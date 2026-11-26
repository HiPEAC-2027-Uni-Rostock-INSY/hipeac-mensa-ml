"""Iteration-12 feature layer: week-pattern + conditional history.

This layer ports the two local-lab feature groups that the protocol
ladder has never measured on the embedding basis (``iter2-v2``):

- **week-pattern ``wp_*``** — the component's offering pattern in the target
  week. Legality class: **menu-publication / schedule-class**, exactly like
  iteration-7's menu context (:mod:`gbmenu`): the Studierendenwerk publishes
  week W's Speiseplan before the week-ahead cutoff, so *which* days a
  component is offered in week W is known in advance. The historical table
  uses the canonical **row-set proxy** (a component is "offered" on a weekday
  when a mensa row ``(location, component, date)`` exists for it — every
  offered component sold ≥ 1). The week-pattern columns are derived purely
  from row existence and never from a sold quantity.
- **conditional history ``hc_*``** — component-level (pooling locations)
  quantities over occurrences dated ``<= cutoff(X)``: mean sold at past
  occurrences with the same ``wp_days_week`` / the same ``wp_run_pos``, and
  the per-day mean sold of the component's last offered week ``<= cutoff``.
  Cutoff-legal by the same argument as iteration-E1 (:mod:`gbhistory`): for a
  target day X in week W the cutoff is the Sunday ending week W-1, and every
  referenced occurrence is dated ``<= cutoff``.
- **history extras ``h_*``** — the lab's remaining component-history columns
  (``h_max8`` / ``h_min8`` / ``h_age_days`` / ``h_sw_mean_all`` / ``h_sw_n``
  / ``h_last2_mean``), computed per ``(location, component)`` with the same
  block-freeze pattern as E1 (:mod:`gbhistory`).

Cutoff legality summary (target day X in ISO week W, ``cutoff`` = the Sunday
ending W-1):

- ``wp_*`` values describe week W's offering schedule (published menu) — the
  row set of week W, never a quantity. ``wp_last_days_week`` looks at week
  W-1, all of which is ``<= cutoff``.
- ``hc_*`` and ``h_*`` only ever aggregate/compare occurrences dated
  ``<= cutoff(X)``. The ``wp_days_week`` / ``wp_run_pos`` values used as
  *matching conditions* are themselves schedule-class (week-W menu), so using
  the target row's own value is legal.

Implementation notes (decisions; see also the work item's Clarifications):

- ``wp_*`` is scoped per ``(location, component, week)`` — the same
  prediction unit as :mod:`gbdata` — so two locations offering the same
  component have independent patterns (the canonical data has a single
  location, but the layer does not assume it).
- ``wp_run_len`` / ``wp_run_pos`` are computed inside one ISO-week block:
  two consecutive calendar weekdays belong to the same run, and a run never
  spans a week boundary (the same rule as the lab's ``w2_run_len``).
- ``wp_prev_day`` / ``wp_next_day`` follow the Mon-Fri offering pattern: a
  Monday has no previous and a Friday no next offering day (the lab's
  ``w2_prev_day`` / ``w2_next_day`` guard).
- ``wp_last_days_week`` is the number of days the component was offered in
  week W-1 at the same location; missing (not offered) stays NaN, never 0.
- ``hc_*`` pools locations (the lab's component-level history): a past
  occurrence contributes to the mean whenever the *component* matches and its
  own schedule condition matches, regardless of location.
- ``h_age_days`` is ``date(X) - first_occurrence_date`` of the same
  ``(location, component)`` (the lab's ``h_age_days``), NaN before history.
- ``h_max8`` / ``h_min8`` / ``h_last2_mean`` are the max / min / mean of the
  last ``<= 8`` / ``<= 2`` occurrences strictly before X's own week block
  (block-frozen like E1's ``hist_median8``); ``h_sw_mean_all`` /
  ``h_sw_n`` aggregate the component's same-ISO-weekday occurrences
  ``<= cutoff``.

The module mirrors :mod:`gbhistory`: :func:`compute_weekpattern_features` is
the pure recompute core (one row per weekday occurrence, reused by the
builder, the spot check and the unit tests); :func:`build_iter12_features` /
:func:`build_iter12_superset` wire it onto the frozen iteration-2 base table,
and :func:`variant_frame` derives the registry entry's ablation variants by
column subsetting. It imports no CatBoost (unit tests run on numpy/pandas).
"""

import numpy as np
import pandas as pd

from gbdata import FEATURE_COLUMNS, GROUP_KEYS, add_role_column
from gbembed import build_iter2_features, embedding_columns
from gbsemester import STATUS_FEATURE, STATUS_LEVELS, unified_status

# --- week pattern (schedule-class, row-set proxy per location/component) -----
WEEK_PATTERN_FEATURES = [
    "wp_days_week",
    "wp_day_index",
    "wp_run_len",
    "wp_run_pos",
    "wp_prev_day",
    "wp_next_day",
    "wp_last_days_week",
]

# --- conditional history (component-level quantities <= cutoff) --------------
CONDITIONAL_HISTORY_FEATURES = [
    "hc_same_days_mean",
    "hc_same_runpos_mean",
    "hc_lastweek_perday",
]

# --- lab-only history extras (per location/component, block-frozen like E1) --
HISTORY_EXTRAS_FEATURES = [
    "h_max8",
    "h_min8",
    "h_age_days",
    "h_sw_mean_all",
    "h_sw_n",
    "h_last2_mean",
]

ALL_FEATURES = (
    WEEK_PATTERN_FEATURES + CONDITIONAL_HISTORY_FEATURES + HISTORY_EXTRAS_FEATURES
)

# fixed parameters
LAST8_WINDOW = 8   # h_max8 / h_min8 window (occurrences)
LAST2_WINDOW = 2   # h_last2_mean window (occurrences)


def _frozen_factory(block_start: pd.Series, block: pd.Series):
    """gbdata/gbhistory block freeze: broadcast each block's first-row value."""

    def frozen(series: pd.Series) -> pd.Series:
        return series.where(block_start).groupby(block).ffill()

    return frozen


def compute_weekpattern_features(mensa: pd.DataFrame) -> pd.DataFrame:
    """Pure week-pattern + conditional-history + history-extras frame.

    Returns one row per weekday occurrence with the columns
    ``location, date, component`` + :data:`ALL_FEATURES`, sorted by
    ``(location, component, date)`` (the same order
    :func:`gbdata.build_features` produces). ``wp_*`` values are
    schedule-class (the week-W row set); ``hc_*`` / ``h_*`` values only ever
    aggregate occurrences dated ``<= cutoff(X)``. This function is the
    recomputation core reused by the builder and the unit tests — no base
    table, no embeddings, no CatBoost involved.

    NaN semantics: ``wp_last_days_week`` is NaN when the component was not
    offered in week W-1 at the location; ``hc_*`` is NaN when no past
    occurrence matches; ``h_*`` is NaN before the component has cutoff
    history (``h_sw_n`` is a count and is 0.0, not NaN, when there are no
    same-weekday occurrences).
    """
    # --- weekday population + sort (identical to gbdata.build_features) ----- #
    wd = mensa[mensa["date"].dt.dayofweek < 5].copy()
    wd = wd.sort_values(GROUP_KEYS + ["date"], kind="stable").reset_index(drop=True)
    wd["week_start"] = wd["date"] - pd.to_timedelta(wd["date"].dt.dayofweek, unit="D")
    wd["cutoff"] = wd["week_start"] - pd.Timedelta(days=1)

    week_keys = GROUP_KEYS + ["week_start"]
    grp_week = wd.groupby(week_keys, sort=False)

    # --- week pattern: the published menu of week W (row existence only) ----- #
    wd["wp_days_week"] = grp_week["date"].transform("size").astype("int64")
    wd["wp_day_index"] = (
        grp_week["date"].rank(method="first").astype("int64")
    )

    # consecutive-offering run inside the week block: date gap of exactly one
    # calendar day keeps a run alive, anything else (or a new block) starts one
    gap_days = grp_week["date"].diff().dt.days
    new_run = (gap_days != 1).fillna(True)
    run_id = new_run.cumsum()
    wd["wp_run_len"] = wd.groupby(run_id)["date"].transform("size").astype("int64")
    wd["wp_run_pos"] = wd.groupby(run_id).cumcount().astype("int64") + 1

    # adjacent-day offering within the Mon-Fri pattern (Monday has no previous,
    # Friday no next offering day), membership from the row-set proxy
    members = set(zip(wd["location"], wd["component"], wd["date"]))
    dow = wd["date"].dt.dayofweek.to_numpy()
    prev_day = wd["date"] - pd.Timedelta(days=1)
    next_day = wd["date"] + pd.Timedelta(days=1)
    wd["wp_prev_day"] = np.array(
        [
            int(wday > 0 and (loc, comp, pdate) in members)
            for loc, comp, pdate, wday in zip(
                wd["location"], wd["component"], prev_day, dow
            )
        ],
        dtype="int64",
    )
    wd["wp_next_day"] = np.array(
        [
            int(wday < 4 and (loc, comp, ndate) in members)
            for loc, comp, ndate, wday in zip(
                wd["location"], wd["component"], next_day, dow
            )
        ],
        dtype="int64",
    )

    # days offered in the previous week (fully <= cutoff for every target day)
    week_size = (
        wd.drop_duplicates(week_keys)
        .set_index(week_keys)["wp_days_week"]
    )
    prev_week_key = pd.MultiIndex.from_arrays(
        [
            wd["location"],
            wd["component"],
            wd["week_start"] - pd.Timedelta(days=7),
        ],
        names=week_keys,
    )
    wd["wp_last_days_week"] = week_size.reindex(prev_week_key).to_numpy()

    # --- conditional history: quantities over occurrences <= cutoff ---------- #
    # component-level (locations pooled), matching on the target row's own
    # schedule-class condition
    hc = pd.DataFrame(
        np.nan, index=wd.index, columns=CONDITIONAL_HISTORY_FEATURES
    )
    for _, g in wd.groupby("component", sort=False):
        g = g.sort_values("date", kind="stable")
        idx = g.index.to_numpy()
        dates = g["date"].to_numpy()
        sold = g["sold"].to_numpy(dtype="float64")
        cut = g["cutoff"].to_numpy()
        days = g["wp_days_week"].to_numpy()
        runpos = g["wp_run_pos"].to_numpy()

        # last offered week <= cutoff: the most recent occurrence's ISO week,
        # then the per-day mean of the component's rows in that week
        k = np.searchsorted(dates, cut, side="right")
        has = k > 0
        last = np.maximum(k - 1, 0)
        weeks = g["week_start"].to_numpy()
        week_mean = g.groupby("week_start")["sold"].mean()
        last_week = np.where(has, weeks[last], np.datetime64("NaT"))
        hc.loc[idx, "hc_lastweek_perday"] = np.where(
            has, week_mean.reindex(pd.DatetimeIndex(last_week)).to_numpy(), np.nan
        )

        for col, condition in (
            ("hc_same_days_mean", days),
            ("hc_same_runpos_mean", runpos),
        ):
            res = np.full(len(g), np.nan)
            for value in np.unique(condition):
                sel = condition == value
                d_sel = dates[sel]
                s_sel = sold[sel]
                cut_sel = cut[sel]
                kk = np.searchsorted(d_sel, cut_sel, side="right")
                cumsum = np.concatenate([[0.0], np.cumsum(s_sel)])
                ok = kk > 0
                res[sel] = np.where(ok, cumsum[kk] / np.maximum(kk, 1), np.nan)
            hc.loc[idx, col] = res

    # --- history extras: per (location, component), block-frozen like E1 ------ #
    group_change = pd.Series(False, index=wd.index)
    for key in GROUP_KEYS:
        group_change |= wd[key].ne(wd[key].shift())
    week_change = wd["week_start"].ne(wd["week_start"].shift())
    block_start = group_change | week_change
    block = block_start.cumsum()
    frozen = _frozen_factory(block_start, block)

    comp_grp = wd.groupby(GROUP_KEYS, sort=False)
    extras = pd.DataFrame(index=wd.index)

    extras["h_max8"] = frozen(
        comp_grp["sold"].transform(
            lambda s: s.rolling(LAST8_WINDOW, min_periods=1).max().shift(1)
        )
    )
    extras["h_min8"] = frozen(
        comp_grp["sold"].transform(
            lambda s: s.rolling(LAST8_WINDOW, min_periods=1).min().shift(1)
        )
    )
    extras["h_last2_mean"] = frozen(
        comp_grp["sold"].transform(
            lambda s: s.rolling(LAST2_WINDOW, min_periods=1).mean().shift(1)
        )
    )
    # h_age_days: date(X) - first occurrence of the (location, component);
    # NaN before the group has any cutoff history
    hist_n = frozen(comp_grp.cumcount().astype("float64"))
    first_date = comp_grp["date"].transform("first")
    age = (wd["date"] - first_date).dt.days.astype("float64")
    extras["h_age_days"] = age.where(hist_n > 0)

    # h_sw_mean_all / h_sw_n: same-ISO-weekday occurrences <= cutoff
    sw_n = np.zeros(len(wd), dtype="float64")
    sw_mean = np.full(len(wd), np.nan)
    wd["_sw"] = wd["date"].dt.dayofweek
    for _, g in wd.groupby(GROUP_KEYS, sort=False):
        g = g.sort_values("date", kind="stable")
        idx = g.index.to_numpy()
        dates = g["date"].to_numpy()
        sold = g["sold"].to_numpy(dtype="float64")
        cut = g["cutoff"].to_numpy()
        sw = g["_sw"].to_numpy()
        for value in np.unique(sw):
            sel = sw == value
            kk = np.searchsorted(dates[sel], cut[sel], side="right")
            cumsum = np.concatenate([[0.0], np.cumsum(sold[sel])])
            idx_sel = idx[sel]
            sw_n[idx_sel] = kk
            ok = kk > 0
            sw_mean[idx_sel[ok]] = cumsum[kk[ok]] / kk[ok]
    wd.drop(columns=["_sw"], inplace=True)
    extras["h_sw_n"] = sw_n
    extras["h_sw_mean_all"] = sw_mean

    result = wd[["location", "date", "component"]].copy()
    result[WEEK_PATTERN_FEATURES] = wd[WEEK_PATTERN_FEATURES]
    result[CONDITIONAL_HISTORY_FEATURES] = hc[CONDITIONAL_HISTORY_FEATURES]
    result[HISTORY_EXTRAS_FEATURES] = extras[HISTORY_EXTRAS_FEATURES]
    return result


def build_iter12_superset(mensa: pd.DataFrame, role_feature: str = "none") -> pd.DataFrame:
    """Build the iteration-12 superset table (iteration-2 + all candidate columns).

    Frozen iteration-2 features (iteration-1 features + the 256 ``emb_*``
    columns) plus **all** week-pattern, conditional-history and history-extra
    columns. The registry variants are derived from this superset by
    :func:`variant_frame`; since every candidate value is a pure function of
    the canonical mensa frame, deriving by column subsetting is exactly
    equivalent to building each variant separately.

    ``role_feature`` is threaded into the iteration-2 base; ``role``
    is not a candidate column, so it lives in the base block and every
    derived variant keeps it (it is never part of the ``ALL_FEATURES`` drop
    set). ``none`` (default) leaves the table exactly as before.
    """
    base = build_iter2_features(mensa, role_feature=role_feature)
    wf = compute_weekpattern_features(mensa)

    if len(base) != len(wf):
        raise SystemExit(
            f"internal error: iter-12 feature row count {len(wf)} != "
            f"iteration-2 base row count {len(base)}"
        )
    keys_match = (
        (base["location"].to_numpy() == wf["location"].to_numpy())
        & (base["component"].to_numpy() == wf["component"].to_numpy())
        & (pd.to_datetime(base["date"]).to_numpy() == wf["date"].to_numpy())
    )
    if not keys_match.all():
        raise SystemExit(
            "internal error: iter-12 feature rows are not aligned with the "
            "iteration-2 base table (weekday filter or sort order diverged)"
        )

    joined = pd.concat([base.reset_index(drop=True), wf[ALL_FEATURES]], axis=1)
    missing = [c for c in ALL_FEATURES if c not in joined.columns]
    if missing:
        raise SystemExit(f"internal error: iter-12 columns missing: {missing}")
    return joined


# --- ablation variants (one registry entry, per-fit column sets) ------
VARIANT_TRANSFORMS = {
    "w": {
        "description": (
            "week-pattern only: the target week's published offering schedule "
            "(days offered, day/run position, adjacent-day offering, previous "
            "week's days) on the iter2 base"
        ),
        "features": list(WEEK_PATTERN_FEATURES),
    },
    "hc": {
        "description": (
            "conditional history only: mean sold at past <= cutoff "
            "occurrences with the same days-per-week / run position, and the "
            "last offered week's per-day mean, on the iter2 base"
        ),
        "features": list(CONDITIONAL_HISTORY_FEATURES),
    },
    "hx": {
        "description": (
            "lab-only history extras only: max/min of the last <= 8, last-2 "
            "mean, age since first occurrence, same-weekday all-time mean and "
            "count, on the iter2 base"
        ),
        "features": list(HISTORY_EXTRAS_FEATURES),
    },
    "whc": {
        "description": "week-pattern + conditional history (the two lab groups)",
        "features": list(WEEK_PATTERN_FEATURES) + list(CONDITIONAL_HISTORY_FEATURES),
    },
    "full": {
        "description": (
            "week-pattern + conditional history + history extras — the "
            "registry entry's canonical column set"
        ),
        "features": list(ALL_FEATURES),
    },
}


def variant_columns(variant: str, frame: pd.DataFrame | None = None) -> list:
    """Model-input columns of ``variant`` (registry order).

    ``frame`` is an optional built table: when it carries the ``role``
    column, ``role`` is inserted right after the frozen iteration-1 block
    (matching the builder's output order); without a frame, or on a frame
    without a role column, the frozen list is returned unchanged. The
    registry itself calls this without a frame, so the canonical column
    declarations stay role-free.
    """
    try:
        spec = VARIANT_TRANSFORMS[variant]
    except KeyError:
        raise SystemExit(
            f"unknown iteration-12 variant {variant!r}; known: "
            f"{sorted(VARIANT_TRANSFORMS)}"
        )
    base = add_role_column(FEATURE_COLUMNS, frame)
    return list(base) + embedding_columns() + list(spec["features"])


def variant_frame(superset: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Derive a variant's feature table from the superset (exact columns).

    Drops the candidate columns the variant does not keep; the iteration-2
    base columns (metadata + frozen iter2 features, including an optional
    ``role``) always stay. Equivalent to building the variant from
    scratch because every candidate value is a pure function of the canonical
    mensa frame. ``role`` is not a member of :data:`ALL_FEATURES`, so it is
    never dropped and propagates to every variant automatically.
    """
    if variant not in VARIANT_TRANSFORMS:
        raise SystemExit(
            f"unknown iteration-12 variant {variant!r}; known: "
            f"{sorted(VARIANT_TRANSFORMS)}"
        )
    keep = set(variant_columns(variant, superset))
    drop = [c for c in ALL_FEATURES if c not in keep]
    return superset.drop(columns=drop)


def build_iter12_variant(
    mensa: pd.DataFrame, variant: str, role_feature: str = "none"
) -> pd.DataFrame:
    """Build one ablation variant's feature table (superset + derivation)."""
    return variant_frame(build_iter12_superset(mensa, role_feature=role_feature), variant)


def build_iter12_status_features(
    mensa: pd.DataFrame, role_feature: str = "none"
) -> pd.DataFrame:
    """Iteration-12 feature table + the unified ``semester_status`` column.

    Combination row: the canonical iteration-12 column set (iter2 base +
    week-pattern + conditional history + history extras) plus the single
    iter4-v2 categorical ``semester_status`` — the two independent feature
    gains the ladder never measured together. The status is a pure function of
    the target date (calendar published a year in advance), so the
    week-ahead contract is preserved for both groups; nothing else about
    entry 12 changes.
    """
    superset = build_iter12_superset(mensa, role_feature=role_feature)
    status = unified_status(superset["date"])

    joined = superset.assign(**{STATUS_FEATURE: status.astype("object")})
    if joined[STATUS_FEATURE].isna().any():
        raise SystemExit("internal error: semester status contains missing values")
    unknown_levels = sorted(set(joined[STATUS_FEATURE].unique()) - set(STATUS_LEVELS))
    if unknown_levels:
        raise SystemExit(
            f"internal error: unknown status level(s): {unknown_levels}"
        )
    return variant_frame(joined, "full")


def iter12_status_columns(frame: pd.DataFrame | None = None) -> list:
    """Registry column list of the entry-12-plus-status row.

    The iteration-12 ``full`` column set with the single ``semester_status``
    categorical appended (the builder's output order).
    """
    return variant_columns("full", frame) + [STATUS_FEATURE]


def build_iter12_features(mensa: pd.DataFrame, role_feature: str = "none") -> pd.DataFrame:
    """Build the canonical iteration-12 feature table (registry entry build).

    The registry entry's column set is the ``full`` variant (week-pattern +
    conditional history + history extras); the canonical table shares the
    ``full`` variant table. Same call convention as the other registry
    builders: takes the loaded mensa frame and returns one row per prediction
    unit. ``role_feature`` is threaded through the superset so the
    canonical table can carry the categorical ``role`` column; ``none``
    (default) keeps the table byte-identical to the frozen one.
    """
    out = build_iter12_variant(mensa, "full", role_feature=role_feature)
    expected = variant_columns("full", out)
    if [c for c in out.columns if c in expected] != expected:
        raise SystemExit("internal error: canonical iter-12 columns out of order")
    return out
