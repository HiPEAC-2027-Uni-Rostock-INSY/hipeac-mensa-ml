#!/usr/bin/env python3
"""Local lab: seeded random search of CatBoost hyperparameters for one lab experiment.

(Optuna is listed in requirements.txt but not installable offline here, so this
is a plain random search.) Objective = validation MAE of the selection fit; the
test window never enters the objective (recorded per trial for reporting only).
Each trial is logged via lab_run.run() as ``<base>~t<N>`` (results.jsonl + preds)
and its params to ``data/lab/tune_<base>.jsonl``.

Usage::

    python src/gradient-boosting/lab_tune.py y_ehw_sqrt --trials 20
"""

import argparse
import json

import numpy as np

from lab_run import LAB, load, resolve, run


def sample(rng):
    lu = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return dict(
        depth=int(rng.integers(6, 10)),
        learning_rate=lu(0.04, 0.14),
        l2_leaf_reg=lu(3, 80),
        random_strength=lu(0.5, 20),
        bagging_temperature=float(rng.uniform(0.0, 1.5)),
        border_count=int(rng.choice([128, 254, 512])),
        one_hot_max_size=int(rng.choice([2, 4, 8, 16])),
        loss_function=str(rng.choice(["RMSE", "MAE"])),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    df = load()
    base = resolve(a.base)
    rng = np.random.default_rng(a.seed)
    log = LAB / f"tune_{a.base}.jsonl"
    for t in range(a.trials):
        p = sample(rng)
        e = json.loads(json.dumps(base))
        e["params"].update(p)
        rec = run(f"{a.base}~t{t}", e, df)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(trial=t, params=p, val_mae=rec["val_mae"],
                                    test_mae=rec["test_mae"])) + "\n")


if __name__ == "__main__":
    main()
