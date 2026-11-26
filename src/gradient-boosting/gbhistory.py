"""Iteration-E feature layer: iteration-3 features + history/demand group.

Component-history feature study of the model-improvements track
appends two new
feature groups to the frozen iteration-3 column set:

**E1 — richer component history** (:data:`E1_FEATURES`). ``H`` is the
component's weekday occurrences dated ``<= cutoff(X)``; within one
``(location, component)`` ISO-week block every row shares the same cutoff,
so all strictly-earlier occurrence statistics are frozen at the block's
first row and broadcast within the block — the same block-freeze pattern
:mod:`gbdata` uses for the iteration-1 lags.

**E2 — mensa-level demand** (:data:`E2_FEATURES`). ``T(d)`` is the total
sold over all components on weekday ``d`` (one location in the canonical
data, so "mensa-level" is unambiguous). All E2 features are lookups into
per-week totals tables joined on ``week_start`` offsets — every referenced
week is ``<= W-1``, i.e. dated ``<= cutoff(X)`` by construction, so E2 needs
no block freeze: the join key is a pure function of the target day.

Cutoff legality summary (for a target day ``X`` in ISO week ``W``):

- E1 statistics only ever see occurrences strictly before X's own
  ``(location, component)`` week block (shift-then-freeze, as in gbdata);
- ``hist_offer_rate8w`` counts occurrences in weeks ``W-8 .. W-1`` (all
  ``<= cutoff``) and divides by the location's observed weekday dates in
  those weeks;
- ``hist_yoy_sold`` looks up per-(component, week) sums/counts at the
  week_start offsets of ISO weeks ``W-53 .. W-51`` (all end ``>= 350`` days
  before week ``W`` starts, hence ``<= cutoff``);
- E2 week/weekday totals are looked up at week_start offsets ``W-1``,
  ``W-4 .. W-1``, ``W-52`` and ``W-51``.

Implementation decisions:

- **ISO-week offsets**: "ISO week ``W-k``" is implemented as the week whose
  ``week_start`` is ``7*k`` days before ``W``'s. ISO weeks drift by ±1 day
  across 53-week years; this alignment ("use W-52") is used for all
  year-over-year features. The semester-relative sub-variant is skipped
  (open decision, component-history feature study).
- ``hist_ewm``: pandas ``ewm(halflife=4, adjust=True)`` over all strictly
  earlier occurrences (weights decay by half every 4 occurrences).
- ``hist_std8``: sample standard deviation (ddof=1, pandas default) over
  the last ``<= 8`` strictly earlier occurrences; NaN when fewer than 2.
- ``hist_trend``: ``lag_mean4_sold / mean(occurrences 5..12 counted from
  the most recent)`` — the ratio of the last-4 mean to the previous-8 mean;
  NaN when fewer than 5 strictly earlier occurrences (or a zero baseline).
- ``hist_offer_rate8w``: numerator = the component's weekday occurrences in
  weeks ``W-8..W-1``; denominator = the location's **observed** weekday
  dates in those weeks (days with any sales row) — closed days do not
  dilute the rate. NaN when the denominator is 0 (no observed days).
- ``mensa_yoy_ratio4``: numerator = sum of the week totals of ``W-4..W-1``
  (absent weeks count as 0); denominator = sum over ``W-56..W-53``; NaN
  when no ``W-56..W-53`` week is present at all or the denominator sums to
  0. This is what makes the year-over-year features NaN for the first
  year of data (train starts 2023-07; they exist from ~2024-07 on).
- ``hist_share``: mean over the last ``<= 8`` strictly earlier occurrences
  of ``sold / T(day of that occurrence)``.
- Absent lookup keys (week without data, weekday without rows) stay NaN —
  never silently 0 — except where the semantics make 0 the natural
  value (occurrence counts in ``hist_offer_rate8w``, ratio numerator).

The module is append-only like the other iteration layers: it imports the
frozen iteration-1 builder (:mod:`gbdata`) only for constants and the frozen
iteration-3 builder (:mod:`gbembed`) for the base table, and imports no
CatBoost (unit tests run with numpy/pandas only). :func:`compute_E_features`
is the pure per-row feature computation (used by the builder, by
``spotcheck.py``'s cutoff-legality recomputation, and by the unit tests);
:func:`build_iter_E_features` wires it onto the iteration-3 base table.
"""

import numpy as np
import pandas as pd

from gbdata import GROUP_KEYS
from gbembed import build_iter3_features

# --- E1 — component history (H = weekday occurrences <= cutoff) ------------- #
# hist_n             — number of occurrences in H
# hist_mean_all      — mean sold over H
# hist_median8       — median over the last <= 8 occurrences in H
# hist_std8          — sample std over the last <= 8 (NaN if < 2)
# hist_ewm           — EWMA over H, halflife 4 occurrences
# hist_trend         — lag_mean4_sold / mean(occurrences 5..12) (NaN if < 5)
# hist_offer_rate8w  — occurrences in the 8 ISO weeks before W / observed
#                      weekday dates of the location in those weeks
# hist_yoy_sold      — mean sold in ISO weeks W-53 .. W-51 (NaN if none)
E1_FEATURES = [
    "hist_n",
    "hist_mean_all",
    "hist_median8",
    "hist_std8",
    "hist_ewm",
    "hist_trend",
    "hist_offer_rate8w",
    "hist_yoy_sold",
]

# --- E2 — mensa-level demand (T(d) = total sold on weekday d) ---------------- #
# mensa_total_w1         — Σ T over week W-1
# mensa_total_sw1        — T on X's weekday in week W-1
# mensa_total_yoy_w      — Σ T over ISO week W-52 (last year's target week)
# mensa_total_yoy_next   — Σ T over ISO week W-51 (shape of the coming week
#                          a year ago)
# mensa_yoy_ratio4       — Σ T over W-4..W-1 / Σ T over W-56..W-53
# mensa_n_components_w1 — distinct components offered in week W-1
# hist_share             — component's mean share of daily T over its last
#                          <= 8 occurrences
E2_FEATURES = [
    "mensa_total_w1",
    "mensa_total_sw1",
    "mensa_total_yoy_w",
    "mensa_total_yoy_next",
    "mensa_yoy_ratio4",
    "mensa_n_components_w1",
    "hist_share",
]

E_FEATURES = E1_FEATURES + E2_FEATURES

# fixed parameters
EWM_HALFLIFE = 4            # hist_ewm: halflife in occurrences
MEDIAN_WINDOW = 8           # hist_median8 / hist_std8 / hist_share windows
TREND_RECENT = 4            # hist_trend numerator: mean of last <= 4
TREND_BASELINE = 8          # hist_trend denominator: mean of occurrences 5..12
TREND_BASELINE_SHIFT = 5    # rolling(TREND_BASELINE).mean().shift(5) -> occ 5..12
OFFER_RATE_WEEKS = 8        # hist_offer_rate8w window: weeks W-8 .. W-1
HIST_YOY_WEEKS = (53, 52, 51)   # hist_yoy_sold window: ISO weeks W-53 .. W-51
YOY_WEEK = 52               # mensa_total_yoy_w: ISO week W-52
YOY_NEXT_WEEK = 51          # mensa_total_yoy_next: ISO week W-51
RATIO_RECENT_WEEKS = (1, 2, 3, 4)     # numerator: W-4 .. W-1
RATIO_BASE_WEEKS = (53, 54, 55, 56)   # denominator: W-56 .. W-53
SHARE_WINDOW = 8            # hist_share: last <= 8 occurrences


def _lookup(series: pd.Series, names: list, arrays: list) -> np.ndarray:
    """Per-row MultiIndex lookup (gbdata's ``sw_lookup`` pattern).

    ``series`` has a unique MultiIndex over ``names``; ``arrays`` are
    row-aligned key arrays. Missing keys become NaN — never an error.
    """
    target = pd.MultiIndex.from_arrays(arrays, names=names)
    return series.reindex(target).to_numpy()


def _frozen_factory(block_start: pd.Series, block: pd.Series):
    """gbdata's block-freeze: broadcast each block's first-row value."""

    def frozen(series: pd.Series) -> pd.Series:
        return series.where(block_start).groupby(block).ffill()

    return frozen


def compute_E_features(mensa: pd.DataFrame) -> pd.DataFrame:
    """Pure E1+E2 feature frame for the weekday rows of ``mensa``.

    Returns one row per weekday occurrence with the columns
    ``location, date, component`` + :data:`E_FEATURES`, sorted by
    ``(location, component, date)`` (the same order :func:`gbdata.build_features`
    produces). Every value is cutoff-relative: only data dated
    ``<= cutoff(X)`` (the Sunday ending week W-1) enters any feature of a
    target day X. This function is the recomputation core reused by the
    builder, the spot check, and the unit tests — no base table, no
    embeddings, no CatBoost involved.
    """
    # --- weekday population + sort (identical to gbdata.build_features) ----- #
    wd = mensa[mensa["date"].dt.dayofweek < 5].copy()
    wd = wd.sort_values(GROUP_KEYS + ["date"], kind="stable").reset_index(drop=True)
    ws = wd["date"] - pd.to_timedelta(wd["date"].dt.dayofweek, unit="D")
    wd["week_start"] = ws
    wd["iso_weekday"] = wd["date"].dt.dayofweek + 1  # int 1..5

    # --- block freeze (gbdata pattern): rows of one (location, component) ---- #
    # ISO-week block share one cutoff, hence one cutoff-relative history.
    group_change = pd.Series(False, index=wd.index)
    for key in GROUP_KEYS:
        group_change |= wd[key].ne(wd[key].shift())
    week_change = wd["week_start"].ne(wd["week_start"].shift())
    block_start = group_change | week_change
    block = block_start.cumsum()
    frozen = _frozen_factory(block_start, block)

    grp = wd.groupby(GROUP_KEYS, sort=False)
    sold = wd["sold"]
    out = pd.DataFrame(index=wd.index)

    # --- E1: strictly-earlier occurrence statistics -------------------------- #
    out["hist_n"] = frozen(grp.cumcount().astype("float64"))
    out["hist_mean_all"] = frozen(
        grp["sold"].transform(lambda s: s.expanding().mean().shift(1))
    )
    out["hist_median8"] = frozen(
        grp["sold"].transform(
            lambda s: s.rolling(MEDIAN_WINDOW, min_periods=1).median().shift(1)
        )
    )
    out["hist_std8"] = frozen(
        grp["sold"].transform(
            lambda s: s.rolling(MEDIAN_WINDOW, min_periods=2).std().shift(1)
        )
    )
    out["hist_ewm"] = frozen(
        grp["sold"].transform(
            lambda s: s.ewm(halflife=EWM_HALFLIFE, adjust=True).mean().shift(1)
        )
    )
    # hist_trend: lag_mean4_sold / mean(occurrences 5..12). The numerator is
    # recomputed exactly as gbdata's lag_mean4_sold (same rolling/shift/freeze
    # on the same sorted frame), so the two agree bit for bit.
    mean4 = grp["sold"].transform(
        lambda s: s.rolling(TREND_RECENT, min_periods=1).mean().shift(1)
    )
    baseline_5_12 = grp["sold"].transform(
        lambda s: s.rolling(TREND_BASELINE, min_periods=1).mean().shift(
            TREND_BASELINE_SHIFT
        )
    )
    out["hist_trend"] = frozen(mean4 / baseline_5_12.where(baseline_5_12 != 0))

    # --- weekly occurrence tables (per location/component/week) ------------- #
    week_keys = GROUP_KEYS + ["week_start"]
    comp_week_n = wd.groupby(week_keys, sort=False).size()
    comp_week_sum = wd.groupby(week_keys, sort=False)["sold"].sum()
    loc_week_days = wd.groupby(["location", "week_start"], sort=False)[
        "date"
    ].nunique()

    location = wd["location"]
    component = wd["component"]

    def comp_week_lookup(series: pd.Series, days_back: int) -> np.ndarray:
        return _lookup(
            series,
            week_keys,
            [location, component, ws - pd.Timedelta(days=days_back)],
        )

    def loc_week_lookup(series: pd.Series, days_back: int) -> np.ndarray:
        return _lookup(
            series,
            ["location", "week_start"],
            [location, ws - pd.Timedelta(days=days_back)],
        )

    # hist_offer_rate8w: occurrences in weeks W-8..W-1 over observed days
    offer_num = np.zeros(len(wd), dtype="float64")
    offer_den = np.zeros(len(wd), dtype="float64")
    for k in range(1, OFFER_RATE_WEEKS + 1):
        days_back = 7 * k
        offer_num += np.nan_to_num(comp_week_lookup(comp_week_n, days_back))
        offer_den += np.nan_to_num(loc_week_lookup(loc_week_days, days_back))
    with np.errstate(invalid="ignore", divide="ignore"):
        offer_rate = np.where(offer_den > 0, offer_num / offer_den, np.nan)
    out["hist_offer_rate8w"] = offer_rate

    # hist_yoy_sold: component mean sold in ISO weeks W-53..W-51 (offset join)
    yoy_sum = np.zeros(len(wd), dtype="float64")
    yoy_n = np.zeros(len(wd), dtype="float64")
    for k in HIST_YOY_WEEKS:
        yoy_sum += np.nan_to_num(comp_week_lookup(comp_week_sum, 7 * k))
        yoy_n += np.nan_to_num(comp_week_lookup(comp_week_n, 7 * k))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["hist_yoy_sold"] = np.where(yoy_n > 0, yoy_sum / yoy_n, np.nan)

    # --- E2: mensa-level weekly/weekday totals (offset joins) ---------------- #
    week_keys2 = ["location", "week_start"]
    week_totals = wd.groupby(week_keys2, sort=False)["sold"].sum()
    week_ncomp = wd.groupby(week_keys2, sort=False)["component"].nunique()
    day_keys = ["location", "week_start", "iso_weekday"]
    day_totals = wd.groupby(day_keys, sort=False)["sold"].sum()

    def week_total_at(days_back: int) -> np.ndarray:
        return loc_week_lookup(week_totals, days_back)

    out["mensa_total_w1"] = week_total_at(7)                    # week W-1
    out["mensa_total_yoy_w"] = week_total_at(7 * YOY_WEEK)      # ISO week W-52
    out["mensa_total_yoy_next"] = week_total_at(7 * YOY_NEXT_WEEK)  # W-51
    out["mensa_n_components_w1"] = loc_week_lookup(week_ncomp, 7)
    out["mensa_total_sw1"] = _lookup(
        day_totals,
        day_keys,
        [location, ws - pd.Timedelta(days=7), wd["iso_weekday"]],
    )

    # mensa_yoy_ratio4: Σ T over W-4..W-1 / Σ T over W-56..W-53
    ratio_num = np.zeros(len(wd), dtype="float64")
    for k in RATIO_RECENT_WEEKS:
        ratio_num += np.nan_to_num(week_total_at(7 * k))
    ratio_den = np.zeros(len(wd), dtype="float64")
    den_present = np.zeros(len(wd), dtype="float64")
    for k in RATIO_BASE_WEEKS:
        v = week_total_at(7 * k)
        ratio_den += np.nan_to_num(v)
        den_present += (~np.isnan(v)).astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        out["mensa_yoy_ratio4"] = np.where(
            (den_present > 0) & (ratio_den > 0), ratio_num / ratio_den, np.nan
        )

    # hist_share: mean share of the day's total over the last <= 8 occurrences
    # (a zero-total day — every row sold 0 — yields NaN, not a warning)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = sold.to_numpy(dtype="float64") / _lookup(
            day_totals, day_keys, [location, ws, wd["iso_weekday"]]
        )
    wd["_e_share"] = share
    out["hist_share"] = frozen(
        grp["_e_share"].transform(
            lambda s: s.rolling(SHARE_WINDOW, min_periods=1).mean().shift(1)
        )
    )
    wd.drop(columns=["_e_share"], inplace=True)

    result = wd[["location", "date", "component"]].copy()
    result[E_FEATURES] = out[E_FEATURES]
    return result


def build_iter_E_features(mensa: pd.DataFrame) -> pd.DataFrame:
    """Build the component-history feature study feature table (iteration-3 features + E1 + E2).

    Same call convention as the other registry builders: takes the loaded
    mensa frame and returns one row per prediction unit. The base table is
    the frozen iteration-3 builder (gated embeddings included, untouched);
    the E columns come from :func:`compute_E_features` and are joined
    positionally after asserting identical sort order (both builders apply
    the same weekday filter and ``(location, component, date)`` stable sort).
    """
    base = build_iter3_features(mensa)
    e = compute_E_features(mensa)

    if len(base) != len(e):
        raise SystemExit(
            f"internal error: iter-E feature row count {len(e)} != "
            f"iteration-3 base row count {len(base)}"
        )
    keys_match = (
        (base["location"].to_numpy() == e["location"].to_numpy())
        & (base["component"].to_numpy() == e["component"].to_numpy())
        & (pd.to_datetime(base["date"]).to_numpy() == e["date"].to_numpy())
    )
    if not keys_match.all():
        raise SystemExit(
            "internal error: iter-E feature rows are not aligned with the "
            "iteration-3 base table (weekday filter or sort order diverged)"
        )

    joined = pd.concat([base.reset_index(drop=True), e[E_FEATURES]], axis=1)
    missing = [c for c in E_FEATURES if c not in joined.columns]
    if missing:
        raise SystemExit(f"internal error: E columns missing after join: {missing}")
    return joined
