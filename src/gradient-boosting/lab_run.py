#!/usr/bin/env python3
"""Local lab runner: named CatBoost/LightGBM experiments on the frozen protocol splits.

Exploration tool for a local Windows/x86 machine (not a ladder row; the
canonical pipeline stays train.py on the primary training host). Same splits as score.py:

- train      2023-07-01 .. 2025-06-30
- validation 2025-07-01 .. 2025-12-24  (early stopping + model selection)
- test       2026-01-05 .. 2026-09-30  (reported; selection never uses it)

Each experiment writes one JSON line to ``data/lab/results.jsonl`` and its
validation/test predictions to ``data/lab/preds/<name>.npz`` (for ensembles
and post-hoc calibration in ``lab_post.py``).

Usage::

    python src/gradient-boosting/lab_run.py base_v2 ext_all ...
    python src/gradient-boosting/lab_run.py --list
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FEATURES = REPO / "data/lab/features_ext2.csv"  # superset of features_ext.csv (old columns identical)
LAB = REPO / "data/lab"
SPLITS = {
    "seed": ("2023-01-10", "2023-06-30"),  # protocol: history only; lab may fit on it
    "train": ("2023-07-01", "2025-06-30"),
    "validation": ("2025-07-01", "2025-12-24"),
    "test": ("2026-01-05", "2026-09-30"),
}
THREADS = 8

ITER1_CAT = ["component", "weekday", "month", "veg"]
ITER1_NUM = [
    "day_of_year", "week_of_year", "lag_last_sold", "lag_mean4_sold",
    "lag_gap_days", "has_history", "sw_last_sold", "sw_mean4_sold",
]
H = ["h_n", "h_mean_all", "h_std_all", "h_med8", "h_max8", "h_min8", "h_ewm",
     "h_trend", "h_age_days", "h_sw_mean_all", "h_sw_n", "h_yoy_sold", "h_last2_mean"]
M = ["m_week_w1", "m_week_mean4", "m_week_yoy_target", "m_week_yoy_w1",
     "m_yoy_ratio", "m_yoy_target_x_ratio", "m_day_yoy"]
C = ["c_n_day", "c_n_day_cat", "c_open_days_week", "c_n_new_day",
     "c_cat_expected", "c_share_cat", "c_day_expected", "c_rank_cat", "m_day_ratio"]

V2 = dict(
    loss_function="RMSE", eval_metric="MAE", iterations=5000,
    early_stopping_rounds=200, learning_rate=0.06987381263238443, depth=7,
    l2_leaf_reg=28.769012895127663, random_strength=9.967516291405111,
    bootstrap_type="Bayesian", bagging_temperature=0.336337650877625,
    one_hot_max_size=4, border_count=254, grow_policy="SymmetricTree",
    random_seed=42,
)


def exp(cat=ITER1_CAT, num=ITER1_NUM, params=None, **kw):
    e = dict(cat=list(cat), num=list(num), params={**V2, **(params or {})},
             transform="log1p", weight=None, offset=None, lib="catboost",
             refit=False, train_from=None)
    e.update(kw)
    return e


ALL_NUM = ITER1_NUM + H + M + C
EXPERIMENTS = {
    # --- reproduction of the reference package (iter1 + config v2)
    "base_v2": exp(),
    # --- feature groups (one at a time, then all)
    "f_cat": exp(cat=ITER1_CAT + ["category"]),
    "f_hist": exp(num=ITER1_NUM + H),
    "f_mensa": exp(num=ITER1_NUM + M),
    "f_menu": exp(cat=ITER1_CAT + ["category"], num=ITER1_NUM + C),
    "f_all": exp(cat=ITER1_CAT + ["category"], num=ALL_NUM),
    # --- target transforms / losses (iter1 features)
    "t_sqrt": exp(transform="sqrt"),
    "t_pow025": exp(transform="pow0.25"),
    "t_log_mae": exp(params=dict(loss_function="MAE")),
    "t_log_huber": exp(params=dict(loss_function="Huber:delta=0.5")),
    "t_raw_mae": exp(transform="none", params=dict(loss_function="MAE")),
    "t_log_logcosh": exp(params=dict(loss_function="LogCosh")),
    # --- residual learning: CatBoost baseline = log1p(recent level)
    "r_offset": exp(offset="level"),
    # --- weights: align the log-scale loss with absolute-scale MAE
    "w_level05": exp(weight="level^0.5"),
    "w_level1": exp(weight="level^1"),
    "w_recency": exp(weight="recency"),
    # --- CatBoost structural knobs
    "k_hastime": exp(has_time=True),
    "k_depth9": exp(params=dict(depth=9)),
    "k_depth5": exp(params=dict(depth=5)),
    "k_lr03": exp(params=dict(learning_rate=0.03, iterations=10000, early_stopping_rounds=400)),
    "k_lossguide": exp(params=dict(grow_policy="Lossguide", max_leaves=64, min_data_in_leaf=20)),
    "k_ctr": exp(params=dict(max_ctr_complexity=1)),
    "k_noperm": exp(params=dict(random_strength=1.0, l2_leaf_reg=3.0)),
    "k_mvs": exp(params=dict(bootstrap_type="MVS", subsample=0.8)),
    # --- batch 2: less obvious ideas
    "d_seedrows": exp(include_seed=True),  # also fit on the 2023-H1 seed rows
    "f_nocomp": exp(cat=["weekday", "month", "veg"]),  # no component identity
    "f_nodoy": exp(num=[c for c in ITER1_NUM if c not in ("day_of_year", "week_of_year")]),
    "k_langevin": exp(params=dict(langevin=True, diffusion_temperature=10000)),
    "k_mono": exp(params=dict(monotone_constraints={
        "lag_mean4_sold": 1, "sw_mean4_sold": 1})),
    # --- batch 3: combinations of the batch-1 winners
    "x_all_sqrt": exp(cat=ITER1_CAT + ["category"], num=ALL_NUM, transform="sqrt"),
    "x_all_pow025": exp(cat=ITER1_CAT + ["category"], num=ALL_NUM, transform="pow0.25"),
    "x_all_logmae": exp(cat=ITER1_CAT + ["category"], num=ALL_NUM,
                        params=dict(loss_function="MAE")),
    "x_all_logcosh": exp(cat=ITER1_CAT + ["category"], num=ALL_NUM,
                         params=dict(loss_function="LogCosh")),
    "x_all_sqrt_mae": exp(cat=ITER1_CAT + ["category"], num=ALL_NUM, transform="sqrt",
                          params=dict(loss_function="MAE")),
    "x_hm_sqrt": exp(cat=ITER1_CAT + ["category"], num=ITER1_NUM + H + C, transform="sqrt"),
    "x_all_sqrt_lr03": exp(cat=ITER1_CAT + ["category"], num=ALL_NUM, transform="sqrt",
                           params=dict(learning_rate=0.03, iterations=10000,
                                       early_stopping_rounds=400)),
    # --- batch 4: drop the (unhelpful) mensa-demand group
    "x_hm_sqrt_lr03": exp(cat=ITER1_CAT + ["category"], num=ITER1_NUM + H + C,
                          transform="sqrt", params=dict(learning_rate=0.03, iterations=10000,
                                                        early_stopping_rounds=400)),
    "x_hm_pow025": exp(cat=ITER1_CAT + ["category"], num=ITER1_NUM + H + C,
                       transform="pow0.25"),
    "x_hm_sqrt_mae": exp(cat=ITER1_CAT + ["category"], num=ITER1_NUM + H + C,
                         transform="sqrt", params=dict(loss_function="MAE")),
    "x_hm_logmae": exp(cat=ITER1_CAT + ["category"], num=ITER1_NUM + H + C,
                       params=dict(loss_function="MAE")),
}


E = ["e_r_mean4", "e_absr_mean8", "e_pos_share8", "e_r_last"]
H2 = ["h_n8w", "h_cv", "h_last_vs_all", "h_mean4_vs_all"]
W = ["w_days_week", "w_day_idx_week", "w_n_week"]
CC = ITER1_CAT + ["category"]
HM = ITER1_NUM + H + C
EXPERIMENTS.update({
    # --- round 2: new feature groups on the x_hm_sqrt base (val 16.257)
    "y_e_sqrt": exp(cat=CC, num=HM + E, transform="sqrt"),
    "y_h2_sqrt": exp(cat=CC, num=HM + H2, transform="sqrt"),
    "y_w_sqrt": exp(cat=CC, num=HM + W, transform="sqrt"),
    "y_ehw_sqrt": exp(cat=CC, num=HM + E + H2 + W, transform="sqrt"),
    # --- round 2: transform grid between sqrt and pow0.25
    "y_hm_pow033": exp(cat=CC, num=HM, transform="pow0.333"),
    "y_hm_pow04": exp(cat=CC, num=HM, transform="pow0.4"),
    "y_hm_pow06": exp(cat=CC, num=HM, transform="pow0.6"),
    # --- round 2: one model per category regime (brainstorm: per-group models)
    "y_percat_sqrt": exp(cat=CC, num=HM, transform="sqrt", lib="percat"),
    # --- round 3: ensemble members on the full round-2 feature set
    "z_pow033": exp(cat=CC, num=HM + E + H2 + W, transform="pow0.333"),
    "z_pow025": exp(cat=CC, num=HM + E + H2 + W, transform="pow0.25"),
    "z_sqrt_mae": exp(cat=CC, num=HM + E + H2 + W, transform="sqrt",
                      params=dict(loss_function="MAE")),
    "z_log_mae": exp(cat=CC, num=HM + E + H2 + W, params=dict(loss_function="MAE")),
    "z_w_only_sqrt": exp(cat=CC, num=HM + W, transform="sqrt",
                         params=dict(random_seed=7)),
})


def resolve(name):
    """``base@sN`` = seed N, ``base@refit`` = refit on train+val, combinable."""
    base, *mods = name.split("@")
    e = json.loads(json.dumps(EXPERIMENTS[base]))
    for m in mods:
        if m == "refit":
            e["refit"] = True
        elif m.startswith("s"):
            e["params"]["random_seed"] = int(m[1:])
        else:
            raise SystemExit(f"unknown modifier {m}")
    return e


def load() -> pd.DataFrame:
    df = pd.read_csv(FEATURES, parse_dates=["date", "cutoff"], low_memory=False)
    df["split"] = "none"
    for name, (lo, hi) in SPLITS.items():
        df.loc[(df["date"] >= lo) & (df["date"] <= hi), "split"] = name
    for c in ("weekday", "month"):
        df[c] = df[c].astype(int).astype(str)
    for c in ("component", "veg", "category", "cal_semester_phase", "x_comp_wd",
              "x_comp_days", "x_first_word", "x_last_word", "x_name_text"):
        df[c] = df[c].fillna("none").astype(str)
    return df


def fwd(y, t):
    if t == "log1p":
        return np.log1p(y)
    if t == "sqrt":
        return np.sqrt(y)
    if t.startswith("pow"):
        return np.power(y, float(t[3:]))
    return y


def inv(z, t):
    if t == "log1p":
        return np.expm1(z)
    if t == "sqrt":
        return np.square(np.maximum(z, 0))
    if t.startswith("pow"):
        return np.power(np.maximum(z, 0), 1.0 / float(t[3:]))
    return z


def level(d: pd.DataFrame) -> np.ndarray:
    """Cutoff-known recent level of the component (global fallback)."""
    lv = d["lag_mean4_sold"].fillna(d["sw_mean4_sold"])
    return lv.fillna(9.0).to_numpy(dtype="float64")  # 9 = median sold, cold-start prior


def weights(d: pd.DataFrame, spec):
    if spec is None:
        return None
    if spec.startswith("level^"):
        p = float(spec.split("^")[1])
        w = np.power(np.maximum(level(d), 1.0), p)
        return w / w.mean()
    if spec == "recency":
        age = (d["date"].max() - d["date"]).dt.days.to_numpy()
        return np.power(0.5, age / 365.0)  # half-life one year
    raise ValueError(spec)


def fit_predict(e, tr, va, te):
    if e["lib"] == "percat":
        main_cats = ["lunch_component", "cafe_bakery", "snack_beverage"]
        grp = lambda d: d["category"].where(d["category"].isin(main_cats), "rest")
        gtr, gva, gte = grp(tr), grp(va), grp(te)
        pv, pt = np.zeros(len(va)), np.zeros(len(te))
        bests, fit_s, imp = {}, 0.0, {}
        for g in main_cats + ["rest"]:
            sub = {**e, "lib": "catboost"}
            a, b, best, s, imp = fit_predict(sub, tr[gtr == g], va[gva == g], te[gte == g])
            pv[(gva == g).to_numpy()], pt[(gte == g).to_numpy()] = a, b
            bests[g], fit_s = best, fit_s + s
        print("  per-category best iterations:", bests, flush=True)
        return pv, pt, None, fit_s, imp
    y_tr = fwd(tr["sold"].to_numpy(), e["transform"])
    y_va = fwd(va["sold"].to_numpy(), e["transform"])
    cols = e["cat"] + e["num"] + e.get("text", [])
    base = {}
    if e["offset"] == "level":
        for k, d in (("tr", tr), ("va", va), ("te", te)):
            base[k] = fwd(level(d), e["transform"])
    t0 = time.time()
    if e["lib"] == "catboost":
        from catboost import CatBoostRegressor, Pool

        p = dict(e["params"])
        model = CatBoostRegressor(**p, thread_count=THREADS, verbose=0,
                                  allow_writing_files=False,
                                  has_time=e.get("has_time", False))

        def pool(d, y=None, b=None, w=None):
            return Pool(d[cols], y, cat_features=e["cat"], baseline=b, weight=w,
                        text_features=e.get("text") or None)

        model.fit(pool(tr, y_tr, base.get("tr"), weights(tr, e["weight"])),
                  eval_set=pool(va, y_va, base.get("va")), use_best_model=True)
        best = model.get_best_iteration()
        if e["refit"]:
            trv = pd.concat([tr, va])
            n_trees = int((best + 1) * len(trv) / len(tr))
            p2 = {**p, "iterations": n_trees}
            p2.pop("early_stopping_rounds", None)
            m2 = CatBoostRegressor(**p2, thread_count=THREADS, verbose=0,
                                   allow_writing_files=False)
            btv = np.concatenate([base["tr"], base["va"]]) if base else None
            m2.fit(pool(trv, fwd(trv["sold"].to_numpy(), e["transform"]), btv,
                        weights(trv, e["weight"])))
            pred_model = m2
        else:
            pred_model = model
        z_va = model.predict(pool(va, b=base.get("va")))
        z_te = pred_model.predict(pool(te, b=base.get("te")))
        # Pool baseline is added by predict() only through the pool; be explicit
        importance = dict(zip(cols, map(float, model.get_feature_importance())))
    else:  # lightgbm
        import lightgbm as lgb

        p = dict(e["params"])
        X = {k: d[cols].copy() for k, d in (("tr", tr), ("va", va), ("te", te))}
        for c in e["cat"]:
            cats = pd.Categorical(tr[c]).categories
            for k in X:
                X[k][c] = pd.Categorical(X[k][c], categories=cats)
        model = lgb.LGBMRegressor(**p, n_jobs=THREADS, verbose=-1)
        model.fit(X["tr"], y_tr, sample_weight=weights(tr, e["weight"]),
                  init_score=base.get("tr"),
                  eval_set=[(X["va"], y_va)], eval_init_score=[base.get("va")] if base else None,
                  eval_metric="l1",
                  callbacks=[lgb.early_stopping(p.get("_es", 200), verbose=False)])
        best = model.best_iteration_
        z_va = model.predict(X["va"]) + base.get("va", 0)
        z_te = model.predict(X["te"]) + base.get("te", 0)
        importance = dict(zip(cols, map(float, model.feature_importances_)))
    fit_s = time.time() - t0
    return inv(z_va, e["transform"]), inv(z_te, e["transform"]), best, fit_s, importance


def metrics(y, p):
    err = p - y
    return dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err**2).mean())),
                vw_mae=float((np.abs(err) * y).sum() / y.sum()),
                bias=float(err.mean()))


def run(name, e, df):
    tr = df[df.split.isin(["train", "seed"] if e.get("include_seed") else ["train"])]
    if e.get("train_from"):
        tr = tr[tr.date >= e["train_from"]]
    va, te = df[df.split == "validation"], df[df.split == "test"]
    pv, pt, best, fit_s, imp = fit_predict(e, tr, va, te)
    pv, pt = np.maximum(pv, 0), np.maximum(pt, 0)
    LAB.joinpath("preds").mkdir(parents=True, exist_ok=True)
    np.savez(LAB / "preds" / f"{name}.npz", val=pv, test=pt)
    mv, mt = metrics(va["sold"].to_numpy(), pv), metrics(te["sold"].to_numpy(), pt)
    rec = dict(name=name, best_iter=int(best) if best is not None else None,
               fit_s=round(fit_s, 1), val_mae=mv["mae"], test_mae=mt["mae"],
               test_rmse=mt["rmse"], test_vw_mae=mt["vw_mae"], test_bias=mt["bias"],
               val_vw_mae=mv["vw_mae"],
               top_importance=dict(sorted(imp.items(), key=lambda kv: -kv[1])[:8]),
               spec={k: v for k, v in e.items() if k not in ("cat", "num")},
               n_features=len(e["cat"]) + len(e["num"]))
    with open(LAB / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{name:24s} val {mv['mae']:.3f}  test {mt['mae']:.3f}  rmse {mt['rmse']:.2f}  "
          f"vw {mt['vw_mae']:.2f}  best {best}  {fit_s:.0f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(EXPERIMENTS))
        return
    df = load()
    for n in a.names:
        if n.split("@")[0] not in EXPERIMENTS:
            sys.exit(f"unknown experiment {n}")
        run(n, resolve(n), df)



# ===================== rounds A-F (2026-11-04) =====================
BEST_NUM = HM + E + H2 + W          # y_ehw_sqrt feature set (val 15.977)
W2 = ["w2_prev_day", "w2_next_day", "w2_run_len", "w2_run_pos"]
HC = ["hc_same_days_mean", "hc_same_runpos_mean", "w2_last_days_week", "hc_lastweek_perday"]
CAL_NUM = ["cal_phase_days_since_start", "cal_phase_days_to_end",
           "cal_days_since_prev_holiday", "cal_days_to_next_holiday", "cal_holiday_in_week"]
OCC = ["occ_aes_hours", "occ_aes_midday", "occ_aes_sessions", "occ_aes_participants",
       "occ_aes_participants_midday", "occ_aes_participants_known_share"]
EXPERIMENTS.update({
    # round A: menu neighbourhood / conditional history / calendar / occupancy / crosses
    "a_w2": exp(cat=CC, num=BEST_NUM + W2, transform="sqrt"),
    "a_hc": exp(cat=CC, num=BEST_NUM + HC, transform="sqrt"),
    "a_cal": exp(cat=CC + ["cal_semester_phase"], num=BEST_NUM + CAL_NUM, transform="sqrt"),
    "a_occ": exp(cat=CC, num=BEST_NUM + OCC, transform="sqrt"),
    "a_cross": exp(cat=CC + ["x_comp_wd", "x_comp_days"], num=BEST_NUM, transform="sqrt"),
    # round B: dish-name tokens / CatBoost text feature
    "b_tok": exp(cat=CC + ["x_first_word", "x_last_word"], num=BEST_NUM, transform="sqrt"),
    "b_text": exp(cat=CC, num=BEST_NUM, text=["x_name_text"], transform="sqrt"),
})


BEST2 = BEST_NUM + HC  # a_hc feature set (val 15.846)
EXPERIMENTS.update({
    # round C members (fast MAE-loss member + the RMSE/sqrt best)
    "c_hc_sqrt_mae": exp(cat=CC, num=BEST2, transform="sqrt", params=dict(loss_function="MAE")),
    "c_hc_pow033": exp(cat=CC, num=BEST2, transform="pow0.333"),
    # round E: model structure / loss variants on the a_hc feature set
    "e_lr03": exp(cat=CC, num=BEST2, transform="sqrt",
                  params=dict(learning_rate=0.03, iterations=10000, early_stopping_rounds=400)),
    "e_depthwise": exp(cat=CC, num=BEST2, transform="sqrt",
                       params=dict(grow_policy="Depthwise", depth=8, min_data_in_leaf=30)),
    "e_raw_mae": exp(cat=CC, num=BEST2, transform="none", params=dict(loss_function="MAE")),
    "e_huber_sqrt": exp(cat=CC, num=BEST2, transform="sqrt",
                        params=dict(loss_function="Huber:delta=1.0")),
    "e_offset_sqrt": exp(cat=CC, num=BEST2, transform="sqrt", offset="level"),
    "e_rmsewithunc": exp(cat=CC, num=BEST2, transform="sqrt",
                         params=dict(loss_function="Expectile:alpha=0.5")),
})


if __name__ == "__main__":
    main()
