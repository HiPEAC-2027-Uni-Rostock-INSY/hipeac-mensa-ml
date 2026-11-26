"""Quantile / interval forecasts: MultiQuantile serving + CQR (quantile-forecast study).

The quantile-forecast study is a parallel
serving track, not a ladder row: the model's point output stays ``pred`` (=
P50 of a MultiQuantile model, so ``report.py`` / ``compare.py`` work
unchanged) and the P10/P50/P90 forecasts plus their calibrated variants go
to a sidecar ``quantiles.csv``. Canonical ladder artifacts stay untouched.

Mechanisms:

- **MultiQuantile loss.** ``train.py --loss multiquantile --alphas
  0.1,0.5,0.9`` trains one CatBoost model with k outputs (columns in alpha
  order); ``model.predict`` returns an (n, k) matrix. 0.5 must be in the
  alpha set — ``pred`` is contractually the P50 column. Verified on the
  primary training host (catboost 1.2.10): the loss trains, early-stops on ``MAE``,
  saves/loads and predicts (n, k) — the three-separate-Quantile
  fallback is not needed.
- **Monotone rearrangement.** The k outputs can cross (P10 > P50 on some
  row). Every served matrix is sorted per row (ascending) and the rows
  where the raw order was violated are counted (``crossed`` column of the
  sidecar; the crossing rate is a quantile-forecast study metric).
- **Conformalized quantile regression (CQR).** Raw quantile regressors
  under-cover on new regimes. Per test cutoff, over the trailing 6 months
  of rows dated <= cutoff (the same serving-realistic window design as
  iter5, ``gbcal``), the conformity scores ``max(P10 - y, y - P90)`` of the
  model's own cutoff-relative predictions are computed and their empirical
  q-level quantile widens the interval on both sides. The q level follows
  the standard CQR form (Romano et al. 2019): for an interval [P_a_lo,
  P_a_hi] targeting coverage a_hi - a_lo, the score quantile is taken at
  level = a_hi - a_lo (0.8 for P10/P90; the "(1-alpha)" convention with the
  per-tail alpha 0.1 would give 0.9 — one notch more conservative than the
  80% acceptance band, see the run.json provenance block). Finite-sample
  convention: the ceil((n+1)*level)-th smallest score.
- **Stratified CQR.** unseen-first (no cutoff history) is the expected
  failure mode, so a second variant calibrates each protocol stratum
  (seen / unseen-later / unseen-first — exactly the row slices of
  ``slices.py``) against its own window population; an empty stratum at a
  cutoff falls back to that cutoff's global q (counted in stats).

Deterministic: no seed, no sampling beyond the empirical score quantile.
"""

import numpy as np
import pandas as pd
from catboost import Pool

from gbcal import assert_window_legal

# MultiQuantile loss-function prefix (catboost): "MultiQuantile:alpha=..."
MULTIQUANTILE_PREFIX = "MultiQuantile"

# default alpha set of the quantile-forecast study serving run (recorded in run.json)
DEFAULT_ALPHAS = (0.1, 0.5, 0.9)

# trailing CQR fitting window per cutoff: cutoff - 6 months < date <= cutoff
# (same design as the iter5 calibration, gbcal.WINDOW_MONTHS)
CQR_WINDOW_MONTHS = 6

# protocol strata of the stratified CQR (identical to the slices.py row
# slices, so calibration targets exactly what report_quantiles.py reports)
CQR_STRATA = ("seen", "unseen_later", "unseen_first")

# cqr_q.csv contract (per cutoff x stratum conformity quantiles)
CQR_Q_COLUMNS = ["cutoff", "stratum", "n_window_rows", "q"]


def is_multiquantile(loss_function: str) -> bool:
    """True if the loss_function string is a MultiQuantile loss."""
    return str(loss_function).startswith(MULTIQUANTILE_PREFIX)


def validate_alphas(alphas) -> tuple:
    """Validate an alpha tuple: strictly ascending, all in (0, 1), 0.5 in.

    0.5 is required because the predictions.csv contract pins ``pred`` to
    the P50 column. Ascending order pins the output-column mapping (the
    predict matrix's columns follow the alpha order of the loss string).
    """
    alphas = tuple(float(a) for a in alphas)
    if len(alphas) < 2:
        raise SystemExit("--alphas needs at least two quantile levels")
    if any(not (0.0 < a < 1.0) for a in alphas):
        raise SystemExit(f"alphas must be in (0, 1), got {alphas}")
    if any(b <= a for a, b in zip(alphas, alphas[1:])):
        raise SystemExit(f"alphas must be strictly ascending, got {alphas}")
    if 0.5 not in alphas:
        raise SystemExit(
            f"alphas must contain 0.5 (predictions.csv pred = P50), got {alphas}"
        )
    return alphas


def resolve_alphas(raw) -> tuple:
    """--alphas CLI value (comma-separated) or None (-> the default)."""
    if raw is None:
        return DEFAULT_ALPHAS
    try:
        alphas = tuple(float(part) for part in str(raw).split(","))
    except ValueError:
        raise SystemExit(f"--alphas must be comma-separated numbers, got {raw!r}")
    return validate_alphas(alphas)


def loss_string(alphas) -> str:
    """CatBoost loss_function string for a validated alpha tuple."""
    return (
        f"{MULTIQUANTILE_PREFIX}:alpha="
        + ",".join(f"{a:g}" for a in validate_alphas(alphas))
    )


def parse_alphas(loss_function: str) -> tuple:
    """Alpha tuple from a MultiQuantile loss_function string (validated)."""
    if not is_multiquantile(loss_function):
        raise SystemExit(f"not a MultiQuantile loss: {loss_function!r}")
    try:
        raw = str(loss_function).split("alpha=", 1)[1]
    except IndexError:
        raise SystemExit(f"MultiQuantile loss without alphas: {loss_function!r}")
    try:
        alphas = tuple(float(part) for part in raw.split(","))
    except ValueError:
        raise SystemExit(f"unparsable MultiQuantile alphas: {loss_function!r}")
    return validate_alphas(alphas)


def quantile_column_name(alpha: float) -> str:
    """Sidecar column name of one quantile level (p10 / p50 / p90)."""
    return f"p{int(round(float(alpha) * 100))}"


def quantile_columns(alphas) -> list:
    """Sidecar quantile column names in alpha order."""
    return [quantile_column_name(a) for a in alphas]


def sidecar_columns(alphas) -> list:
    """The quantiles.csv contract: the base columns plus the quantile-forecast study extras.

    Fixed columns: date, location, component, p10, p50, p90, p10_cqr, p90_cqr.
    Appended (additive, documented): the stratified-CQR interval and the
    monotone-rearrangement crossing flag — report_quantiles.py is a pure
    function of this file, so the crossing rate needs the flag on disk.
    """
    lo = quantile_column_name(alphas[0])
    hi = quantile_column_name(alphas[-1])
    return (
        ["date", "location", "component"]
        + quantile_columns(alphas)
        + [f"{lo}_cqr", f"{hi}_cqr", f"{lo}_cqr_strat", f"{hi}_cqr_strat",
           "crossed"]
    )


def rearrange_rows(matrix):
    """Monotone rearrangement: per-row ascending sort + crossing flags.

    Returns ``(sorted_matrix, crossed)`` where ``crossed`` marks rows whose
    raw outputs violated the quantile order (any strict decrease across
    adjacent columns). Everything served downstream uses the sorted matrix.
    """
    m = np.asarray(matrix, dtype="float64")
    if m.ndim != 2:
        raise SystemExit(
            f"multi-output predictions must be a 2-d matrix, got shape {m.shape}"
        )
    sorted_m = np.sort(m, axis=1)
    crossed = (np.diff(m, axis=1) < 0).any(axis=1)
    return sorted_m, crossed


def row_stratum(seen_in_training, has_history) -> str:
    """Protocol row stratum (the slices.py row slices, single source here).

    seen / unseen_later / unseen_first — used identically for CQR window
    rows and test rows, so each stratum calibrates against the window
    population the reported coverage slice is drawn from.
    """
    if seen_in_training:
        return "seen"
    return "unseen_first" if has_history == 0 else "unseen_later"


def conformal_q(scores, level: float) -> float:
    """Empirical level-quantile of the conformity scores, conformal form.

    The ceil((n+1)*level)-th smallest score (>= the level quantile, the
    standard finite-sample CQR convention); the largest score when the
    index runs past the sample.
    """
    v = np.sort(np.asarray(scores, dtype="float64"))
    n = int(v.size)
    if n == 0:
        raise ValueError("conformal quantile of an empty score set")
    k = int(np.ceil((n + 1) * level))
    if k > n:
        return float(v[-1])
    return float(v[k - 1])


def cqr_q_level(alphas) -> float:
    """Score-quantile level for the interval [P_a_lo, P_a_hi].

    Standard CQR (Romano et al. 2019): an interval with nominal coverage
    a_hi - a_lo is conformalized with the (a_hi - a_lo) empirical quantile
    of the conformity scores. For P10/P90 (80% interval): 0.8.
    """
    return float(alphas[-1] - alphas[0])


def compute_cqr(
    df: pd.DataFrame,
    model,
    feature_columns: list,
    categorical_features: list,
    alphas,
    cutoffs,
    predict=None,
) -> tuple:
    """Conformity quantiles per (cutoff, stratum) for the CQR calibration.

    ``df`` is the full feature table (dates parsed, ``split`` assigned —
    see ``score.build_quantile_test_frame``); ``cutoffs`` the distinct test
    cutoffs. The model is scored once over the union of the per-cutoff
    trailing 6-month windows (each window row's features are
    cutoff-relative, i.e. the prediction the frozen model would have made
    then — never a test target dated after its own cutoff, guarded by
    ``gbcal.assert_window_legal``). ``predict`` (optional) overrides how
    window predictions are made: ``callable(window_frame) -> (n, k)
    matrix`` (used for non-identity target transforms); the default calls
    ``model.predict(Pool(...))``.

    Returns ``(q_table, stats)``:

    - ``q_table`` — DataFrame [cutoff, stratum, n_window_rows, q] with one
      ``global`` row per cutoff plus one row per protocol stratum (empty
      strata fall back to the global q of that cutoff, counted in stats);
    - ``stats`` — provenance for run.json (window counts, level, fallbacks).
    """
    alphas = validate_alphas(alphas)
    cutoffs = sorted(pd.Timestamp(c) for c in cutoffs)
    if not cutoffs:
        raise SystemExit("CQR needs at least one test cutoff")
    if "split" not in df.columns:
        raise SystemExit("CQR needs the split column (assign_split first)")
    level = cqr_q_level(alphas)
    i_lo, i_hi = 0, len(alphas) - 1

    lo_all = cutoffs[0] - pd.DateOffset(months=CQR_WINDOW_MONTHS)
    hi_all = cutoffs[-1]
    win = df[(df["date"] > lo_all) & (df["date"] <= hi_all)]
    if win.empty:
        raise SystemExit("CQR fitting windows are empty")
    if predict is None:
        raw = model.predict(
            Pool(win[feature_columns], cat_features=categorical_features)
        )
    else:
        raw = predict(win)
    m, _ = rearrange_rows(raw)
    scores = np.maximum(m[:, i_lo] - win["sold"].to_numpy("float64"),
                       win["sold"].to_numpy("float64") - m[:, i_hi])

    train_components = set(
        df.loc[df["split"] == "train", "component"].unique()
    )
    strata = [
        row_stratum(c in train_components, h)
        for c, h in zip(win["component"], win["has_history"])
    ]
    win = win.assign(score=scores, stratum=strata)

    rows = []
    n_fallback = 0
    window_rows_total = 0
    for cutoff in cutoffs:
        lo = cutoff - pd.DateOffset(months=CQR_WINDOW_MONTHS)
        w = win[(win["date"] > lo) & (win["date"] <= cutoff)]
        assert_window_legal(w, cutoff)
        window_rows_total += int(len(w))
        q_global = conformal_q(w["score"], level)
        rows.append(
            {"cutoff": cutoff, "stratum": "global",
             "n_window_rows": int(len(w)), "q": q_global}
        )
        for stratum in CQR_STRATA:
            s = w.loc[w["stratum"] == stratum]
            if len(s) == 0:
                # empty stratum: this cutoff's global q (counted)
                rows.append(
                    {"cutoff": cutoff, "stratum": stratum,
                     "n_window_rows": 0, "q": q_global}
                )
                n_fallback += 1
            else:
                rows.append(
                    {"cutoff": cutoff, "stratum": stratum,
                     "n_window_rows": int(len(s)),
                     "q": conformal_q(s["score"], level)}
                )
    q_table = pd.DataFrame(rows, columns=CQR_Q_COLUMNS)
    stats = {
        "n_cutoffs": len(cutoffs),
        "window_union_rows": int(len(win)),
        "window_rows_total": window_rows_total,
        "q_level": level,
        "q_level_form": "empirical (a_hi - a_lo) quantile of the conformity "
                        "scores (standard CQR, Romano et al. 2019)",
        "strata": list(CQR_STRATA),
        "empty_stratum_fallbacks": n_fallback,
        "window_months": CQR_WINDOW_MONTHS,
    }
    return q_table, stats


def attach_cqr(t: pd.DataFrame, q_table: pd.DataFrame, alphas) -> pd.DataFrame:
    """Attach the plain + stratified CQR interval columns to the test frame.

    Plain: every row of a cutoff is widened by that cutoff's global q.
    Stratified: by the q of the row's protocol stratum (seen / unseen_later
    / unseen_first — the q_table rows fall back to the global q where a
    stratum had no window support, so the lookup is never NaN).
    """
    lo = quantile_column_name(alphas[0])
    hi = quantile_column_name(alphas[-1])
    cutoffs = t["cutoff"]
    strata = [
        row_stratum(s, h)
        for s, h in zip(t["seen_in_training"], t["has_history"])
    ]
    lookup = q_table.set_index(["cutoff", "stratum"])["q"]
    q_plain = np.array(
        [lookup[(c, "global")] for c in cutoffs], dtype="float64"
    )
    q_strat = np.array(
        [lookup[(c, s)] for c, s in zip(cutoffs, strata)], dtype="float64"
    )
    if np.isnan(q_plain).any() or np.isnan(q_strat).any():
        raise SystemExit("CQR q undefined for some test rows — never NaN")
    t = t.copy()
    t[f"{lo}_cqr"] = t[lo] - q_plain
    t[f"{hi}_cqr"] = t[hi] + q_plain
    t[f"{lo}_cqr_strat"] = t[lo] - q_strat
    t[f"{hi}_cqr_strat"] = t[hi] + q_strat
    return t


def dump_quantiles(t: pd.DataFrame, path, alphas) -> None:
    """Write the quantiles.csv sidecar (sorted like predictions.csv)."""
    out = t[sidecar_columns(alphas)].sort_values(
        ["date", "location", "component"], kind="stable"
    ).copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(6)
    out["crossed"] = out["crossed"].astype(int)
    out.to_csv(path, index=False)


def dump_cqr_q(q_table: pd.DataFrame, path) -> None:
    """Write cqr_q.csv (per cutoff x stratum conformity quantiles)."""
    out = q_table.copy()
    out["cutoff"] = out["cutoff"].dt.strftime("%Y-%m-%d")
    out["q"] = out["q"].round(6)
    out.to_csv(path, index=False)
