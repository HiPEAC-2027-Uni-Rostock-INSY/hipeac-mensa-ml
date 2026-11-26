#!/usr/bin/env python3
"""Local lab, round C: rolling-origin monthly retraining (serving regime).

For a lab experiment: one selection fit (train -> early stopping on
validation) fixes the tree count; then for every test month m a fresh model is
fit on all rows dated 2023-07-01 .. cutoff_m (train + validation + earlier
test months), where cutoff_m = the earliest cutoff among the month's scored
rows (rows grouped by the month of their ISO week's Monday, so every scored
row's cutoff is >= cutoff_m — legality asserted). The tree count is scaled by
the fit-row ratio (the refit and rolling-retraining study's trainval-scaled heuristic). Validation predictions
are the selection fit's (for blending); test predictions are stitched from
the folds. Logged like lab_run as ``<name>@roll``.

Usage::

    python src/gradient-boosting/lab_roll.py z_sqrt_mae y_ehw_sqrt@s1
"""

import json
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from lab_run import LAB, THREADS, fwd, inv, load, metrics, resolve, weights


def roll(name, df):
    e = resolve(name)
    if e["lib"] != "catboost" or e["offset"]:
        sys.exit("lab_roll supports plain catboost experiments only")
    cols = e["cat"] + e["num"] + e.get("text", [])
    tf = e["transform"]
    pool = lambda d, y=None, w=None: Pool(d[cols], y, cat_features=e["cat"], weight=w,
                                          text_features=e.get("text") or None)
    tr, va, te = (df[df.split == s] for s in ("train", "validation", "test"))
    t0 = time.time()
    sel = CatBoostRegressor(**e["params"], thread_count=THREADS, verbose=0,
                            allow_writing_files=False)
    sel.fit(pool(tr, fwd(tr["sold"].to_numpy(), tf), weights(tr, e["weight"])),
            eval_set=pool(va, fwd(va["sold"].to_numpy(), tf)), use_best_model=True)
    best = sel.get_best_iteration()
    pv = np.maximum(inv(sel.predict(pool(va)), tf), 0)
    monday = te["date"] - pd.to_timedelta(te["date"].dt.day_of_week, unit="D")
    fold = monday.dt.to_period("M")
    pt = pd.Series(np.nan, index=te.index)
    fit_pool = df[df.date >= "2023-07-01"]
    folds = []
    for f in sorted(fold.unique()):
        rows = te[fold == f]
        cut = rows["cutoff"].min()
        fit = fit_pool[fit_pool.date <= cut]
        assert fit["date"].max() <= rows["cutoff"].min()
        n_trees = int((best + 1) * len(fit) / len(tr))
        p = {k: v for k, v in e["params"].items() if k != "early_stopping_rounds"}
        p["iterations"] = n_trees
        m = CatBoostRegressor(**p, thread_count=THREADS, verbose=0, allow_writing_files=False)
        m.fit(pool(fit, fwd(fit["sold"].to_numpy(), tf), weights(fit, e["weight"])))
        pt.loc[rows.index] = np.maximum(inv(m.predict(pool(rows)), tf), 0)
        folds.append(dict(month=str(f), cutoff=str(cut.date()), fit_rows=len(fit),
                          trees=n_trees, rows=len(rows)))
        print(f"  fold {f}: fit {len(fit)} rows, {n_trees} trees", flush=True)
    pt = pt.to_numpy()
    out = f"{name}@roll"
    np.savez(LAB / "preds" / f"{out}.npz", val=pv, test=pt)
    mv, mt = metrics(va["sold"].to_numpy(), pv), metrics(te["sold"].to_numpy(), pt)
    rec = dict(name=out, best_iter=int(best), fit_s=round(time.time() - t0, 1),
               val_mae=mv["mae"], test_mae=mt["mae"], test_rmse=mt["rmse"],
               test_vw_mae=mt["vw_mae"], test_bias=mt["bias"], val_vw_mae=mv["vw_mae"],
               folds=folds, spec={k: v for k, v in e.items() if k not in ("cat", "num")})
    with open(LAB / "results.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"{out:24s} val {mv['mae']:.3f}  test {mt['mae']:.3f}  rmse {mt['rmse']:.2f}  "
          f"vw {mt['vw_mae']:.2f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    data = load()
    for n in sys.argv[1:]:
        roll(n, data)
