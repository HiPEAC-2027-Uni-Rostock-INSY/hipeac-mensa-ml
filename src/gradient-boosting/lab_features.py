#!/usr/bin/env python3
"""Local lab: extended feature table on top of iter1.csv (exploration, not a ladder row).

Builds ``data/lab/features_ext.csv`` = iter1 features + extra feature groups.
Every group respects the week-ahead contract: component/mensa history uses only
rows dated ``<= cutoff``; the menu-context group uses only *which* components
are offered on day X / in week W (the menu is planned in advance — the same
assumption as ladder iteration 7 "menu context"; caveat: the
population only contains components with sold >= 1, so "offered" is derived
from sales presence).

Groups (column prefixes):

- ``h_``  component history <= cutoff: occurrence count, all-time mean/std,
  median/max of last 8, EWMA, trend, days since first occurrence,
  same-weekday all-time mean, year-over-year (same ISO week a year earlier)
- ``m_``  mensa-level demand <= cutoff: total sold in week W-1, mean of
  W-4..W-1, total in week W-52 (year-ago target week) and W-53, YoY ratio
- ``c_``  menu context of day X / week W: components offered on the day /
  in the same category, open days in week W, the component's expected share
  of its category's expected demand on the day
- ``category`` (row classification, categorical)

Usage: ``python src/gradient-boosting/lab_features.py``
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
IN_FEATURES = REPO / "data/features/gradient-boosting/iter1.csv"
MENSA = REPO / "data/canonical/mensa.json"
OUT = REPO / "data/lab/features_ext.csv"


def load() -> pd.DataFrame:
    df = pd.read_csv(IN_FEATURES, parse_dates=["date", "cutoff"])
    recs = json.load(open(MENSA, encoding="utf-8"))["data"]
    cat = pd.DataFrame(
        [(r["location"], r["date"], r["component"], r["category"]) for r in recs],
        columns=["location", "date", "component", "category"],
    )
    cat["date"] = pd.to_datetime(cat["date"])
    cat = cat.drop_duplicates(["location", "date", "component"])
    df = df.merge(cat, on=["location", "date", "component"], how="left")
    df["category"] = df["category"].fillna("unknown")
    return df.sort_values(["component", "date"]).reset_index(drop=True)


def component_history(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row stats over the component's occurrences dated <= cutoff."""
    out = {c: np.full(len(df), np.nan) for c in (
        "h_n", "h_mean_all", "h_std_all", "h_med8", "h_max8", "h_min8",
        "h_ewm", "h_trend", "h_age_days", "h_sw_mean_all", "h_sw_n",
        "h_yoy_sold", "h_last2_mean",
    )}
    for _, g in df.groupby("component", sort=False):
        idx = g.index.to_numpy()
        d = g["date"].to_numpy()
        s = g["sold"].to_numpy(dtype="float64")
        cut = g["cutoff"].to_numpy()
        k = np.searchsorted(d, cut, side="right")  # history = occurrences [0, k)
        cs = np.concatenate([[0.0], np.cumsum(s)])
        cs2 = np.concatenate([[0.0], np.cumsum(s * s)])
        ss = pd.Series(s)
        med8 = ss.rolling(8, min_periods=1).median().to_numpy()
        max8 = ss.rolling(8, min_periods=1).max().to_numpy()
        min8 = ss.rolling(8, min_periods=1).min().to_numpy()
        ewm = ss.ewm(alpha=0.3).mean().to_numpy()
        m2 = ss.rolling(2, min_periods=1).mean().to_numpy()
        m4 = ss.rolling(4, min_periods=1).mean().to_numpy()
        m4p = ss.shift(4).rolling(4, min_periods=1).mean().to_numpy()
        has = k > 0
        kk = k[has]
        last = kk - 1
        ii = idx[has]
        n = kk.astype("float64")
        mean = cs[kk] / n
        var = np.maximum(cs2[kk] / n - mean**2, 0.0)
        out["h_n"][idx] = k
        out["h_mean_all"][ii] = mean
        out["h_std_all"][ii] = np.sqrt(var)
        out["h_med8"][ii] = med8[last]
        out["h_max8"][ii] = max8[last]
        out["h_min8"][ii] = min8[last]
        out["h_ewm"][ii] = ewm[last]
        out["h_last2_mean"][ii] = m2[last]
        out["h_trend"][ii] = np.log1p(m4[last]) - np.log1p(m4p[last])
        out["h_age_days"][ii] = (g["date"].to_numpy()[has] - d[0]) / np.timedelta64(1, "D")
        # year-over-year: mean sold in [X-371, X-357] (all well before cutoff)
        lo = np.searchsorted(d, d - np.timedelta64(371, "D"), side="left")
        hi = np.searchsorted(d, d - np.timedelta64(357, "D"), side="right")
        ok = hi > lo
        yoy = np.full(len(d), np.nan)
        yoy[ok] = (cs[hi[ok]] - cs[lo[ok]]) / (hi[ok] - lo[ok])
        out["h_yoy_sold"][idx] = yoy
        # same weekday, all-time <= cutoff
        wd = g["weekday"].to_numpy()
        for w in np.unique(wd):
            sel = wd == w
            dw, sw = d[sel], s[sel]
            kw = np.searchsorted(dw, cut[sel], side="right")
            csw = np.concatenate([[0.0], np.cumsum(sw)])
            iw = idx[sel]
            out["h_sw_n"][iw] = kw
            okw = kw > 0
            out["h_sw_mean_all"][iw[okw]] = csw[kw[okw]] / kw[okw]
    return pd.DataFrame(out, index=df.index)


def mensa_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Mensa-level weekly demand totals known at cutoff (+ year-ago target week)."""
    monday = df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")
    weekly = df.groupby(monday)["sold"].sum()
    weekly.index = pd.DatetimeIndex(weekly.index)
    full = weekly.reindex(pd.date_range(weekly.index.min(), weekly.index.max(), freq="7D"))

    def at(offset_weeks: int) -> np.ndarray:
        return full.reindex(monday - pd.to_timedelta(7 * offset_weeks, unit="D")).to_numpy()

    w1 = at(1)
    w4 = np.nanmean(np.vstack([at(i) for i in range(1, 5)]), axis=0)
    w52 = at(52)
    w53 = at(53)
    out = pd.DataFrame(index=df.index)
    out["m_week_w1"] = w1
    out["m_week_mean4"] = w4
    out["m_week_yoy_target"] = w52  # year-ago version of the target week
    out["m_week_yoy_w1"] = w53
    out["m_yoy_ratio"] = w1 / w53
    out["m_yoy_target_x_ratio"] = w52 * (w1 / w53)  # year-ago target week scaled by trend
    # same, at the weekday level: year-ago same weekday total
    daily = df.groupby("date")["sold"].sum()
    out["m_day_yoy"] = daily.reindex(df["date"] - pd.Timedelta(days=364)).to_numpy()
    return out


def menu_context(df: pd.DataFrame) -> pd.DataFrame:
    """Which components are offered on day X / in week W (menu, known ahead)."""
    out = pd.DataFrame(index=df.index)
    out["c_n_day"] = df.groupby("date")["component"].transform("size")
    out["c_n_day_cat"] = df.groupby(["date", "category"])["component"].transform("size")
    monday = df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")
    out["c_open_days_week"] = df.groupby(monday)["date"].transform("nunique")
    out["c_n_new_day"] = df.groupby("date")["has_history"].transform(lambda x: (x == 0).sum())
    level = df["lag_mean4_sold"].fillna(0.0)
    tot_cat = level.groupby([df["date"], df["category"]]).transform("sum")
    tot_day = level.groupby(df["date"]).transform("sum")
    out["c_cat_expected"] = tot_cat
    out["c_share_cat"] = np.where(tot_cat > 0, level / tot_cat, np.nan)
    out["c_day_expected"] = tot_day
    # rank of the component's expected level within its category on the day
    out["c_rank_cat"] = level.groupby([df["date"], df["category"]]).rank(ascending=False)
    # ratio of the day's expected demand to the mensa's recent week-average day
    return out


def error_history(df: pd.DataFrame) -> pd.DataFrame:
    """``e_``: how far the component's past sales deviated from its own naive forecast.

    For every past occurrence i: r_i = log1p(sold_i) - log1p(lag_mean4_sold_i)
    (both known once date_i <= cutoff of the target row). Aggregated over the
    occurrences dated <= cutoff: mean of the last 4 r (systematic drift of the
    naive forecast), mean |r| of the last 8 (predictability), share of r > 0.
    Also derived history ratios and the 8-week offer rate.
    """
    out = {c: np.full(len(df), np.nan) for c in (
        "e_r_mean4", "e_absr_mean8", "e_pos_share8", "e_r_last",
        "h_n8w", "h_cv", "h_last_vs_all", "h_mean4_vs_all",
    )}
    r_all = np.log1p(df["sold"].to_numpy()) - np.log1p(df["lag_mean4_sold"].to_numpy())
    for _, g in df.groupby("component", sort=False):
        idx = g.index.to_numpy()
        d = g["date"].to_numpy()
        cut = g["cutoff"].to_numpy()
        k = np.searchsorted(d, cut, side="right")
        r = pd.Series(r_all[idx])
        rm4 = r.rolling(4, min_periods=1).mean().to_numpy()
        ra8 = r.abs().rolling(8, min_periods=1).mean().to_numpy()
        rp8 = (r > 0).astype(float).where(r.notna()).rolling(8, min_periods=1).mean().to_numpy()
        has = k > 0
        last = k[has] - 1
        ii = idx[has]
        out["e_r_mean4"][ii] = rm4[last]
        out["e_absr_mean8"][ii] = ra8[last]
        out["e_pos_share8"][ii] = rp8[last]
        out["e_r_last"][ii] = r.to_numpy()[last]
        lo = np.searchsorted(d, cut - np.timedelta64(56, "D"), side="right")
        out["h_n8w"][idx] = k - lo
    out = pd.DataFrame(out, index=df.index)
    return out


def week_menu(df: pd.DataFrame) -> pd.DataFrame:
    """``w_``: the component's offering pattern in the target week (menu, known ahead)."""
    monday = df["date"] - pd.to_timedelta(df["date"].dt.day_of_week, unit="D")
    out = pd.DataFrame(index=df.index)
    key = [df["component"], monday]
    out["w_days_week"] = df.groupby(key)["date"].transform("size")
    out["w_day_idx_week"] = df.groupby(key)["date"].rank(method="first")
    out["w_n_week"] = df.groupby(monday)["component"].transform("nunique")
    return out


def main() -> None:
    df = load()
    parts = [df, component_history(df), mensa_demand(df), menu_context(df),
             error_history(df), week_menu(df)]
    ext = pd.concat(parts, axis=1)
    ext["m_day_ratio"] = ext["c_day_expected"] / (ext["m_week_mean4"] / 5.0)
    ext["h_cv"] = ext["h_std_all"] / ext["h_mean_all"]
    ext["h_last_vs_all"] = np.log1p(ext["lag_last_sold"]) - np.log1p(ext["h_mean_all"])
    ext["h_mean4_vs_all"] = np.log1p(ext["lag_mean4_sold"]) - np.log1p(ext["h_mean_all"])
    ext = ext.sort_values(["date", "component"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ext.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(ext)} rows, {ext.shape[1]} cols)")


if __name__ == "__main__":
    main()
