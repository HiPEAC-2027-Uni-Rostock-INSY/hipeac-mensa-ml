#!/usr/bin/env python3
"""Local lab, round 3+: extends ``data/lab/features_ext.csv`` -> ``features_ext2.csv``.

Existing columns and row order stay identical (superset). New groups — all
week-ahead legal (history <= cutoff, or the menu of week W / the academic
calendar / the course schedule, which are known in advance):

- ``w2_`` menu neighbourhood of day X: component offered on the previous /
  next weekday of week W, length of its consecutive offering run in W and the
  position inside that run, days-per-week at its last past occurrence
- ``hc_`` conditional history <= cutoff: mean sold of the component at past
  occurrences with the same ``w_days_week`` / the same run position, and the
  mean of its last offered-week per-day average
- ``cal_`` academic calendar + holidays (gbcalendar, iteration-4 features)
- ``occ_`` Albert-Einstein-Str. course occupancy (iteration-6 table)
- ``x_`` explicit categorical crosses (component x weekday,
  component x days-per-week) and name tokens (first / last word, the full
  name as a CatBoost text feature)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from gbcalendar import compute_calendar_features, load_semesterstatus

REPO = Path(__file__).resolve().parents[2]
IN = REPO / "data/lab/features_ext.csv"
ITER6 = REPO / "data/features/gradient-boosting/iter6.csv"
OUT = REPO / "data/lab/features_ext2.csv"


def menu_neighbourhood(df):
    out = pd.DataFrame(index=df.index)
    key = set(zip(df["component"], df["date"]))
    prev = df["date"] - pd.Timedelta(days=1)
    nxt = df["date"] + pd.Timedelta(days=1)
    wd = df["date"].dt.day_of_week
    out["w2_prev_day"] = [int(w > 0 and (c, p) in key) for c, p, w in zip(df["component"], prev, wd)]
    out["w2_next_day"] = [int(w < 4 and (c, n) in key) for c, n, w in zip(df["component"], nxt, wd)]
    # consecutive run inside week W
    d = df.sort_values(["component", "date"])
    monday = d["date"] - pd.to_timedelta(d["date"].dt.day_of_week, unit="D")
    gap = d.groupby(d["component"])["date"].diff().dt.days
    new_run = (gap != 1) | (monday != monday.groupby(d["component"]).shift())
    run_id = new_run.cumsum()
    out.loc[d.index, "w2_run_len"] = d.groupby(run_id)["date"].transform("size").to_numpy()
    out.loc[d.index, "w2_run_pos"] = d.groupby(run_id).cumcount().to_numpy() + 1
    return out


def conditional_history(df):
    """Mean sold over past occurrences (<= cutoff) sharing a menu condition."""
    out = {c: np.full(len(df), np.nan) for c in (
        "hc_same_days_mean", "hc_same_runpos_mean", "w2_last_days_week", "hc_lastweek_perday")}
    monday = df["date"] - pd.to_timedelta(df["date"].dt.day_of_week, unit="D")
    df = df.assign(_monday=monday)
    for _, g in df.groupby("component", sort=False):
        g = g.sort_values("date")
        idx = g.index.to_numpy()
        d = g["date"].to_numpy()
        cut = g["cutoff"].to_numpy()
        s = g["sold"].to_numpy(dtype="float64")
        k = np.searchsorted(d, cut, side="right")
        has = k > 0
        wdw = g["w_days_week"].to_numpy()
        out["w2_last_days_week"][idx[has]] = wdw[k[has] - 1]
        # per-day average of the last offered week <= cutoff
        mon = g["_monday"].to_numpy()
        wk_mean = g.groupby("_monday")["sold"].mean()
        last_mon = np.where(has, mon[np.maximum(k - 1, 0)], np.datetime64("NaT"))
        vals = wk_mean.reindex(pd.DatetimeIndex(last_mon)).to_numpy()
        out["hc_lastweek_perday"][idx] = np.where(has, vals, np.nan)
        for col, src in (("hc_same_days_mean", "w_days_week"), ("hc_same_runpos_mean", "w2_run_pos")):
            v = g[src].to_numpy()
            for u in np.unique(v):
                sel = v == u
                ds, ss = d[sel], s[sel]
                kk = np.searchsorted(ds, cut[sel], side="right")
                cs = np.concatenate([[0.0], np.cumsum(ss)])
                ok = kk > 0
                res = np.full(sel.sum(), np.nan)
                res[ok] = cs[kk[ok]] / kk[ok]
                out[col][idx[sel]] = res
    return pd.DataFrame(out, index=df.index)


def main():
    df = pd.read_csv(IN, parse_dates=["date", "cutoff"])
    parts = [menu_neighbourhood(df)]
    df2 = pd.concat([df] + parts, axis=1)
    parts.append(conditional_history(df2))
    cal = compute_calendar_features(df["date"], load_semesterstatus())
    parts.append(cal.add_prefix("cal_"))
    occ = pd.read_csv(ITER6, parse_dates=["date"])
    occ_cols = [c for c in occ.columns if c.startswith("occ_")]
    occ = occ[["date", "component"] + occ_cols].drop_duplicates(["date", "component"])
    m = df[["date", "component"]].merge(occ, on=["date", "component"], how="left")
    parts.append(m[occ_cols].set_axis(df.index))
    x = pd.DataFrame(index=df.index)
    x["x_comp_wd"] = df["component"] + "|" + df["weekday"].astype(str)
    x["x_comp_days"] = df["component"] + "|" + df["w_days_week"].astype(str)
    words = df["component"].str.split()
    x["x_first_word"] = words.str[0]
    x["x_last_word"] = words.str[-1]
    x["x_name_text"] = df["component"].str.lower()
    parts.append(x)
    ext = pd.concat([df] + parts, axis=1)
    ext.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(ext)} rows, {ext.shape[1]} cols)")


if __name__ == "__main__":
    main()
