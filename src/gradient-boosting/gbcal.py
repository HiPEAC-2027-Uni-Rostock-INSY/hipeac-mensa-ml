"""Scoring-layer overprediction calibration (iteration 5).

Iteration 5 is not a feature iteration: the feature table, model and
hyperparameters are exactly iter3's. It exists as its own
ladder row so the iter5 - iter3 paired delta isolates the calibration effect
on identical test rows.

Mechanism: CatBoost's RMSE loss fits the conditional mean E[sold | x] of a
right-skewed, heteroscedastic target; the per-component MAE metric is
minimized by a lower (median-like) scale. iter3 overpredicts 81% of
components (median rel bias +10%), so a per-component multiplicative
correction ``pred' = c_k * pred`` moves predictions toward the MAE-optimal
scale.

Calibration form:

- **per-component factor, closed form.** The minimizer of
  ``sum_i |y_i - c * p_i|`` over c is the weighted median of the ratios
  ``y_i / p_i`` with weights ``p_i`` (the objective is piecewise linear in
  c with kinks at the ratios). No grid search, no seed — deterministic.
- **shrinkage toward a global factor.** For a component with n fitting rows:
  ``c_k = s * c_k_raw + (1 - s) * c_global`` with ``s = n / (n + K)``,
  K = 10 (the sizing value for iter5).
- **factor cap (form parameter, for iter6+ refits; iter5 is
  uncapped).** The shrunk per-component factor is clipped to
  ``FACTOR_CAP = (0.5, 2.0)`` after shrinkage — a monotone clip that only
  targets the pathological low-support tail (a 50x ratio on n=1 shrinks only
  to ~5.7 under K=10); the global factor / fallback path is never capped.
- **fitting window:** per distinct test cutoff, the trailing 6 months of
  data dated <= cutoff(X) — serving-realistic (actual sold is known for
  those days at prediction time) and refreshed against drift. Requires
  scoring the frozen model on the fitting rows (their features are
  cutoff-relative, i.e. the predictions the model would have made then).
- **fallback:** components without support in a cutoff's window (unseen
  components, first occurrences) use that cutoff's global factor — the
  correction is defined for every row, never NaN.
- **monotone and multiplicative:** preserves ranking and sign; a negative
  prediction stays negative (and cannot flip below zero).

Rows with ``pred <= 0`` cannot enter the ratio fit (the weights must be
positive for the weighted median); they are excluded and counted, and such
components shrink toward / fall back to the global factor like any other
low-support component.
"""

import numpy as np
import pandas as pd
from catboost import Pool

# iteration 5 = the scoring-layer calibration iteration
CALIBRATION_ITERATION = 5
# the frozen base iteration whose feature table and model.cbm are reused
BASE_ITERATION = 3
# trailing fitting window per cutoff: cutoff - L months < date <= cutoff
WINDOW_MONTHS = 6
# shrinkage strength toward the global factor: s = n / (n + K)
SHRINKAGE_K = 10
# factor cap: optional (lo, hi) clip on the shrunk per-component factor
# (applied after shrinkage; the global factor / fallback path is never
# capped). None = uncapped.
FACTOR_CAP = (0.5, 2.0)

# These three constants are the module defaults of the calibration *form* —
# the **pre-registered form for iteration 6+'s calibration refits**
# (pre-registered 2026-11-02 on validation windows no test score has ever
# touched, plus a late-2024/early-2025 replication: see
# the calibration-form research note and the sweep script
# src/gradient-boosting/gbcal_sweep.py). The frozen iteration-5 ladder row
# uses exactly (window_months=6, k=10, cap=None) and score.py / spotcheck.py
# pin that form explicitly via ITER5_CALIBRATION_FORM, so these defaults can
# never alter a rescore of iteration 5.


def clip_factor(c: float, cap) -> float:
    """Apply the form's factor cap to one shrunk per-component factor."""
    if cap is None:
        return c
    lo, hi = cap
    return float(min(max(c, lo), hi))

# calibration_factors.csv contract (written next to predictions.csv)
FACTOR_COLUMNS = ["cutoff", "component", "n_fit_rows", "c_raw", "c_shrunk"]


def weighted_median(values, weights) -> float:
    """Minimizer of ``sum_i w_i |c - v_i|``: the weighted median.

    Deterministic convention: the smallest ``v_i`` at which the cumulative
    weight (ascending by value, stable within ties) reaches half the total —
    i.e. the leftmost minimizer when the piecewise-linear objective is flat
    between two adjacent ratios.
    """
    v = np.asarray(values, dtype="float64")
    w = np.asarray(weights, dtype="float64")
    if len(v) == 0:
        raise ValueError("weighted median of an empty input")
    if (w <= 0).any():
        raise ValueError("weighted-median weights must be positive")
    order = np.argsort(v, kind="stable")
    v_sorted = v[order]
    cum = np.cumsum(w[order])
    return float(v_sorted[np.searchsorted(cum, cum[-1] / 2.0, side="left")])


def fit_window_factors(window: pd.DataFrame, k: int = SHRINKAGE_K,
                       cap=FACTOR_CAP) -> dict:
    """Fit per-component + global factors on one cutoff's fitting window.

    ``window`` holds the fitting rows (columns ``component``, ``sold``,
    ``pred``); the caller guarantees every row is dated <= the cutoff
    (:func:`assert_window_legal`). Returns a dict:

    - ``global`` — the same weighted-median form over all valid rows;
    - ``per_component`` — {component: (c_shrunk, n_fit_rows, c_raw)};
    - ``n_rows`` / ``n_invalid`` — window size / rows excluded because the
      model's prediction was <= 0.

    A window with no valid row at all yields the identity global factor 1.0
    (the correction degenerates to "no correction" rather than NaN).
    """
    valid = window["pred"] > 0
    n_invalid = int((~valid).sum())
    result = {
        "global": 1.0,
        "per_component": {},
        "n_rows": int(len(window)),
        "n_invalid": n_invalid,
    }
    if not valid.any():
        return result
    v = window.loc[valid, ["component", "sold", "pred"]]
    global_c = weighted_median(v["sold"] / v["pred"], v["pred"])
    result["global"] = global_c
    per = {}
    for component, g in v.groupby("component", sort=True):
        c_raw = weighted_median(g["sold"] / g["pred"], g["pred"])
        n = int(len(g))
        s = n / (n + k)
        per[component] = (clip_factor(s * c_raw + (1.0 - s) * global_c, cap),
                          n, c_raw)
    result["per_component"] = per
    return result


def window_slice(win: pd.DataFrame, cutoff, months: int = WINDOW_MONTHS
                 ) -> pd.DataFrame:
    """The trailing fitting window for one cutoff:
    ``cutoff - months < date <= cutoff`` (calendar-month offset)."""
    cutoff = pd.Timestamp(cutoff)
    lo = cutoff - pd.DateOffset(months=months)
    return win[(win["date"] > lo) & (win["date"] <= cutoff)]


def assert_window_legal(window: pd.DataFrame, cutoff) -> None:
    """Protocol guard: the calibration may only fit on data dated <= cutoff.

    Any row dated after the cutoff would mean the factor saw information
    unavailable at prediction time (in particular test targets of the same
    or later weeks) — a hard abort, never a silent skip.
    """
    cutoff = pd.Timestamp(cutoff)
    if (window["date"] > cutoff).any():
        bad = window.loc[window["date"] > cutoff, "date"].max()
        raise SystemExit(
            f"calibration window violated: rows dated after cutoff "
            f"{cutoff.date()} (latest {bad.date()}) — factors must only fit "
            "on data <= cutoff(X)"
        )


def compute_calibration(
    df: pd.DataFrame,
    model,
    feature_columns: list,
    categorical_features: list,
    cutoffs,
    window_months: int = WINDOW_MONTHS,
    k: int = SHRINKAGE_K,
    cap=FACTOR_CAP,
    predict=None,
) -> tuple:
    """Score the frozen model on the fitting windows and fit all factors.

    ``predict`` (optional, loss ablation) overrides how window predictions are
    made: ``callable(window_frame) -> predictions on the sold scale``. The
    default (None) calls ``model.predict(Pool(...))`` exactly as before, so
    the canonical calibration path is bit-identical.

    ``df`` is the full base-iteration feature table (dates parsed — see
    ``score.load_feature_table``); ``cutoffs`` are the distinct test cutoffs.
    The model is scored once over the union of all fitting windows (each
    window row's features are cutoff-relative, i.e. the prediction the frozen
    model would have made for that row at its own cutoff).

    Returns ``(factors, globals, stats)``:

    - ``factors`` — DataFrame [cutoff, component, n_fit_rows, c_raw,
      c_shrunk], one row per (cutoff, component-with-window-support);
    - ``globals`` — {cutoff: global factor} (the fallback for components
      without support in that cutoff's window);
    - ``stats`` — window/fit counts for run.json provenance.
    """
    cutoffs = sorted(pd.Timestamp(c) for c in cutoffs)
    if not cutoffs:
        raise SystemExit("calibration needs at least one test cutoff")
    lo_all = cutoffs[0] - pd.DateOffset(months=window_months)
    hi_all = cutoffs[-1]
    win = df[(df["date"] > lo_all) & (df["date"] <= hi_all)]
    if win.empty:
        raise SystemExit("calibration fitting windows are empty")
    if predict is None:
        win_pred = model.predict(
            Pool(win[feature_columns], cat_features=categorical_features)
        )
    else:
        win_pred = predict(win)
    win = win.assign(pred=win_pred)

    rows = []
    globals_ = {}
    n_invalid_total = 0
    window_rows_total = 0
    for cutoff in cutoffs:
        w = window_slice(win, cutoff, months=window_months)
        assert_window_legal(w, cutoff)
        fit = fit_window_factors(w, k=k, cap=cap)
        globals_[cutoff] = fit["global"]
        n_invalid_total += fit["n_invalid"]
        window_rows_total += fit["n_rows"]
        for component, (c_shrunk, n, c_raw) in sorted(fit["per_component"].items()):
            rows.append(
                {
                    "cutoff": cutoff,
                    "component": component,
                    "n_fit_rows": n,
                    "c_raw": c_raw,
                    "c_shrunk": c_shrunk,
                }
            )
    factors = pd.DataFrame(rows, columns=FACTOR_COLUMNS)
    stats = {
        "n_cutoffs": len(cutoffs),
        "n_factors": int(len(factors)),
        "window_union_rows": int(len(win)),
        "window_rows_total": int(window_rows_total),
        "excluded_pred_leq0_rows": n_invalid_total,
    }
    return factors, globals_, stats


def apply_factors(
    test: pd.DataFrame, factors: pd.DataFrame, globals_: dict
) -> np.ndarray:
    """Per-test-row calibrated factor (never NaN).

    The (cutoff, component) factor when the component has support in that
    cutoff's window, else that cutoff's global factor.
    """
    merged = test[["cutoff", "component"]].merge(
        factors, on=["cutoff", "component"], how="left"
    )
    # the merge produces a fresh range index; the global fallback joins the
    # same way (merge on the datetime column — no dict-key dtype guessing,
    # no index misalignment against the caller's frame)
    globals_frame = pd.DataFrame(
        {"cutoff": list(globals_.keys()), "c_global": list(globals_.values())}
    )
    merged = merged.merge(globals_frame, on="cutoff", how="left")
    c = merged["c_shrunk"].fillna(merged["c_global"])
    if c.isna().any():
        raise SystemExit(
            "calibration factor undefined for some test rows "
            "(missing global factor?) — the correction must never be NaN"
        )
    return c.to_numpy(dtype="float64")
