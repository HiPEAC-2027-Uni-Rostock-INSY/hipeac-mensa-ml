#!/usr/bin/env python3
"""Local lab post-processing: leaderboard, paired CIs, ensembles, calibration.

Reads ``data/lab/results.jsonl`` + ``data/lab/preds/*.npz`` (written by
``lab_run.py``). Selection decisions (ensemble weights, calibration factors)
use the validation window only; the test window is reported.

Usage::

    python src/gradient-boosting/lab_post.py board
    python src/gradient-boosting/lab_post.py ci base_v2 f_all ...
    python src/gradient-boosting/lab_post.py blend NAME1 NAME2 ... [--ref base_v2]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lab_run import LAB, load

DF = None


def frames():
    global DF
    if DF is None:
        DF = load()
    va = DF[DF.split == "validation"]
    te = DF[DF.split == "test"]
    return va, te


def preds(name):
    z = np.load(LAB / "preds" / f"{name}.npz")
    return z["val"], z["test"]


def paired_ci(y, p_ref, p_new, days, n=1000, seed=42):
    """Day-block bootstrap CI95 of MAE(new) - MAE(ref) on the test rows."""
    d = np.abs(p_new - y) - np.abs(p_ref - y)
    g = pd.DataFrame({"d": d, "day": days}).groupby("day")["d"].agg(["sum", "size"])
    s, c = g["sum"].to_numpy(), g["size"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n, len(s)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def board():
    rows = [json.loads(l) for l in open(LAB / "results.jsonl", encoding="utf-8")]
    df = pd.DataFrame(rows).drop_duplicates("name", keep="last")
    print(df[["name", "val_mae", "test_mae", "test_rmse", "test_vw_mae", "test_bias",
              "best_iter", "fit_s"]].sort_values("val_mae").to_string(index=False))


def ci(ref, names):
    va, te = frames()
    y, days = te["sold"].to_numpy(), te["date"].to_numpy()
    _, r = preds(ref)
    for n in names:
        _, p = preds(n)
        m, lo, hi = paired_ci(y, r, p, days)
        sig = "SIG" if (hi < 0 or lo > 0) else "n.s."
        print(f"{n:28s} test MAE {np.abs(p-y).mean():.3f}  d vs {ref}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {sig}")


def fit_blend(P, y, steps=200):
    """Non-negative weights summing to 1 minimising MAE (coordinate search)."""
    k = P.shape[1]
    w = np.full(k, 1.0 / k)
    best = np.abs(P @ w - y).mean()
    for _ in range(steps):
        improved = False
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                for eps in (0.05, 0.01):
                    if w[j] < eps:
                        continue
                    w2 = w.copy(); w2[i] += eps; w2[j] -= eps
                    m = np.abs(P @ w2 - y).mean()
                    if m < best - 1e-9:
                        w, best, improved = w2, m, True
        if not improved:
            break
    return w, best


def scale_fit(p, y, grid=np.linspace(0.85, 1.15, 61)):
    maes = [np.abs(c * p - y).mean() for c in grid]
    return float(grid[int(np.argmin(maes))])


def blend(names, ref, out):
    va, te = frames()
    yv, yt = va["sold"].to_numpy(), te["sold"].to_numpy()
    PV = np.column_stack([preds(n)[0] for n in names])
    PT = np.column_stack([preds(n)[1] for n in names])
    w, mv = fit_blend(PV, yv)
    pv, pt = PV @ w, PT @ w
    c = scale_fit(pv, yv)
    print("weights:", dict(zip(names, np.round(w, 3))))
    print(f"blend        val {mv:.3f} test {np.abs(pt-yt).mean():.3f}")
    print(f"blend*{c:.3f} val {np.abs(c*pv-yv).mean():.3f} test {np.abs(c*pt-yt).mean():.3f}")
    mean_v, mean_t = PV.mean(1), PT.mean(1)
    print(f"equal-mean   val {np.abs(mean_v-yv).mean():.3f} test {np.abs(mean_t-yt).mean():.3f}")
    if out:
        np.savez(LAB / "preds" / f"{out}.npz", val=pv, test=pt)
        np.savez(LAB / "preds" / f"{out}_cal.npz", val=c * pv, test=c * pt)
        ci(ref, [out, f"{out}_cal"])


def bag(names, out):
    """Average the val/test predictions of several runs (e.g. seeds) into ``out``."""
    pv = np.mean([preds(n)[0] for n in names], axis=0)
    pt = np.mean([preds(n)[1] for n in names], axis=0)
    np.savez(LAB / "preds" / f"{out}.npz", val=pv, test=pt)
    va, te = frames()
    print(f"{out}: val {np.abs(pv - va['sold'].to_numpy()).mean():.3f} "
          f"test {np.abs(pt - te['sold'].to_numpy()).mean():.3f}")


def wmedian(r, w):
    o = np.argsort(r)
    cw = np.cumsum(w[o])
    return float(r[o][np.searchsorted(cw, 0.5 * cw[-1])])


def calib(name, out, K=10.0, cap=(0.5, 2.0), window_days=183):
    """Per-component multiplicative calibration, the project's pre-registered form v2.

    For each test cutoff c: window = validation + test rows dated in
    (c - 6 months, c] with their out-of-sample predictions; per-component
    factor = weighted median of sold/pred (weights pred), shrunk toward the
    window's global factor with s = n/(n+K), clipped to ``cap``; components
    without window support get the global factor.
    """
    va, te = frames()
    pv, pt = preds(name)
    win = pd.concat([
        pd.DataFrame({"date": va["date"].to_numpy(), "comp": va["component"].to_numpy(),
                      "y": va["sold"].to_numpy(), "p": pv}),
        pd.DataFrame({"date": te["date"].to_numpy(), "comp": te["component"].to_numpy(),
                      "y": te["sold"].to_numpy(), "p": pt}),
    ])
    win = win[win.p > 0.5]
    win["r"] = win.y / win.p
    out_t = pt.copy()
    tcut = te["cutoff"].to_numpy()
    tcomp = te["component"].to_numpy()
    for c in np.unique(tcut):
        w = win[(win.date <= c) & (win.date > c - np.timedelta64(window_days, "D"))]
        g = wmedian(w.r.to_numpy(), w.p.to_numpy())
        fac = {}
        for comp, gg in w.groupby("comp"):
            n = len(gg)
            s = n / (n + K)
            fac[comp] = float(np.clip(s * wmedian(gg.r.to_numpy(), gg.p.to_numpy()) + (1 - s) * g, *cap))
        sel = tcut == c
        out_t[sel] = pt[sel] * np.array([fac.get(x, g) for x in tcomp[sel]])
    np.savez(LAB / "preds" / f"{out}.npz", val=pv, test=out_t)
    print(f"{out}: test {np.abs(out_t - te['sold'].to_numpy()).mean():.3f} "
          f"(uncalibrated {np.abs(pt - te['sold'].to_numpy()).mean():.3f})")


STACK_CTX = ["lag_mean4_sold", "h_n", "has_history", "w_days_week", "c_n_day_cat",
             "weekday", "category", "h_cv", "e_absr_mean8"]


def stack(names, out, seed=42):
    """Feature-dependent blend: shallow CatBoost on validation member predictions.

    Fit on the first 2/3 of the validation window (by date), early stopping on
    the last 1/3, then refit on all validation rows with that tree count and
    apply to the members' test predictions. Target sqrt(sold), MAE loss;
    inputs = sqrt of each member prediction + a few context columns.
    """
    from catboost import CatBoostRegressor, Pool

    va, te = frames()
    def X(d, which):
        x = pd.DataFrame({n: np.sqrt(np.maximum(preds(n)[which], 0)) for n in names}, index=d.index)
        for c in STACK_CTX:
            x[c] = d[c]
        return x
    xv, xt = X(va, 0), X(te, 1)
    yv = np.sqrt(va["sold"].to_numpy())
    cats = ["weekday", "category"]
    cut = va["date"].quantile(2 / 3)
    a, b = (va["date"] <= cut).to_numpy(), (va["date"] > cut).to_numpy()
    prm = dict(loss_function="MAE", depth=4, learning_rate=0.05, l2_leaf_reg=10,
               iterations=3000, random_seed=seed, verbose=0, allow_writing_files=False,
               thread_count=8)
    m = CatBoostRegressor(**prm, early_stopping_rounds=200)
    m.fit(Pool(xv[a], yv[a], cat_features=cats), eval_set=Pool(xv[b], yv[b], cat_features=cats),
          use_best_model=True)
    n = max(m.get_best_iteration() + 1, 50)
    holdout = np.square(np.maximum(m.predict(Pool(xv[b], cat_features=cats)), 0))
    mean_b = np.mean([preds(k)[0][b] for k in names], axis=0)
    ys_b = va["sold"].to_numpy()[b]
    print(f"stack holdout (last 1/3 val): {np.abs(holdout - ys_b).mean():.3f} "
          f"vs member mean {np.abs(mean_b - ys_b).mean():.3f}  ({n} trees)")
    m2 = CatBoostRegressor(**{**prm, "iterations": n})
    m2.fit(Pool(xv, yv, cat_features=cats))
    pt = np.square(np.maximum(m2.predict(Pool(xt, cat_features=cats)), 0))
    pv = np.square(np.maximum(m2.predict(Pool(xv, cat_features=cats)), 0))
    np.savez(LAB / "preds" / f"{out}.npz", val=pv, test=pt)
    print(f"{out}: test {np.abs(pt - te['sold'].to_numpy()).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["board", "ci", "blend", "bag", "calib", "stack"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--ref", default="base_v2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "board":
        board()
    elif a.cmd == "ci":
        ci(a.ref, a.names)
    elif a.cmd == "bag":
        bag(a.names, a.out)
    elif a.cmd == "calib":
        calib(a.names[0], a.out)
    elif a.cmd == "stack":
        stack(a.names, a.out)
    else:
        blend(a.names, a.ref, a.out)


if __name__ == "__main__":
    main()
