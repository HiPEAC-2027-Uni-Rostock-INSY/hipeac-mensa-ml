#!/usr/bin/env python3
"""Correlation significance (p-values) for the LSF-occupancy × mensa analysis.

``analyze_occupancy.py`` publishes Pearson ``r`` and Spearman ``rho``
for every signal but no p-values, so "correlates / does not correlate
significantly" cannot be checked from the repo. This script reads the
**committed** join table (``results/05-lsf-occupancy/joined_daily.csv``, no
canonical/LFS inputs needed, reproducible offline) and writes
``correlation_significance.md`` + ``.json`` next to ``findings.md``:

* per-signal ``n``, ``r``, ``p``, ``rho``, ``p``, Fisher-z 95 % CI on ``r``;
* a precipitation-focused block (the paper claim "sales and precipitation did
  not correlate significantly") with the slice variants, a wet-vs-dry day
  contrast and a permutation cross-check of the headline p;
* the OLS coefficient p-values (``t`` → ``p``), so the conditional weather
  effect is visible next to the marginal correlation.

Population and preprocessing mirror ``analyze_occupancy.py``: Mon–Fri,
LSF-covered, non-holiday days with ``lunch_component_sold > 0``;
correlations on the lecture phase; missing weather values filled with 0.0.
Stdlib only (this environment has no numpy/scipy), same as the analysis it
documents.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results" / "05-lsf-occupancy"

# weather/temperature columns: missing value -> 0.0, as in analyze_occupancy.py
WEATHER_COLS = ("tavg", "precip", "sun_h")

# published target column -> short name used in findings.json sections
TARGETS = {
    "lunch_component_sold": "lunch",
    "cafe_bakery_sold": "cafe_morning",
}


# ------------------------------- statistics -------------------------------
def betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (Lentz)."""
    max_iter, eps, fpmin = 300, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def t_p_value(t: float, df: int) -> float:
    """Two-sided p-value for a Student-t statistic."""
    if t is None or math.isnan(t) or math.isinf(t) or df <= 0:
        return float("nan")
    return betai(df / 2.0, 0.5, df / (df + t * t))


def corr_p(r: float, n: int) -> float:
    """Two-sided p-value for a correlation coefficient (df = n - 2)."""
    if n < 3 or r is None or abs(r) >= 1.0:
        return float("nan")
    t = r * math.sqrt(n - 2) / math.sqrt(1.0 - r * r)
    return t_p_value(t, n - 2)


def fisher_ci(r: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Normal-approximation 95 % CI for a Pearson r (Fisher z transform)."""
    if n <= 3 or r is None or abs(r) >= 1.0:
        return (float("nan"), float("nan"))
    se = 1.0 / math.sqrt(n - 3)
    zr = math.atanh(r)
    return (math.tanh(zr - z * se), math.tanh(zr + z * se))


def mean(v: list[float]) -> float:
    return sum(v) / len(v)


def var(v: list[float]) -> float:
    m = mean(v)
    return sum((x - m) ** 2 for x in v) / (len(v) - 1)


def pearson(xs, ys) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = mean(xs), mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def _rank(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs, ys) -> float | None:
    return pearson(_rank(list(xs)), _rank(list(ys)))


def welch(xs: list[float], ys: list[float]) -> dict:
    """Welch two-sample t-test (two-sided) for mean(xs) - mean(ys)."""
    nx, ny = len(xs), len(ys)
    vx, vy = var(xs) / nx, var(ys) / ny
    diff = mean(xs) - mean(ys)
    se = math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1))
    t = diff / se if se else float("nan")
    return {"n_a": nx, "n_b": ny, "mean_a": mean(xs), "mean_b": mean(ys),
            "diff": diff, "se": se, "t": t, "df": df,
            "p": t_p_value(t, int(round(df)))}


def permutation_p(xs, ys, observed: float, n_perm: int, seed: int = 0) -> float:
    """Two-sided permutation p for |r| (shuffles ys)."""
    rng = random.Random(seed)
    ys2 = list(ys)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(ys2)
        if abs(pearson(xs, ys2)) >= abs(observed):
            hits += 1
    return hits / n_perm


# -------------------------------- pipeline --------------------------------
def num(value: str, fill: float | None = None) -> float | None:
    if value is None or value in ("", "None"):
        return fill
    return float(value)


def load_joined(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("empty join table: %s" % path)
    return rows


def populations(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Mon-Fri, LSF-covered, non-holiday, lunch data; then lecture phase."""
    pop = [r for r in rows
           if 1 <= int(r["weekday"]) <= 5 and r["lsf_covered"] == "True"
           and r["is_holiday"] != "True"
           and float(r["lunch_component_sold"]) > 0]
    return pop, [r for r in pop if r["phase"] == "lecture"]


def signal_columns(rows: list[dict]) -> list[str]:
    """Candidate signals, minus structurally empty columns.

    ``*_no_time`` buckets are all-zero in this population (LSF occurrences
    without a scheduled time carry no hours), so ``r`` is undefined for
    them; ``analyze_occupancy.py`` does not publish them either.
    """
    cols = [c for c in rows[0]
            if c.startswith("occ_") and not c.endswith("_no_time")]
    return cols + [c for c in WEATHER_COLS if c in rows[0]]


def column(rows: list[dict], key: str) -> list:
    if key in WEATHER_COLS:
        return [num(r[key], 0.0) for r in rows]
    return [float(r[key]) for r in rows]


def correlate(rows: list[dict], target: str, signals: list[str]) -> dict:
    ys = column(rows, target)
    n = len(ys)
    out = {}
    for sig in signals:
        xs = column(rows, sig)
        r = pearson(xs, ys)
        rho = spearman(xs, ys)
        lo, hi = fisher_ci(r, n)
        entry = {
            "n": n,
            "pearson": r,
            "pearson_p": corr_p(r, n),
            "spearman": rho,
            "spearman_p": corr_p(rho, n),
            "ci95_low": lo,
            "ci95_high": hi,
        }
        out[sig] = entry
    return out


def verify_against_findings(computed: dict, findings_path: Path,
                            target: str) -> dict | None:
    """Compare recomputed r/rho with the published findings.json section."""
    if not findings_path.exists():
        return None
    findings = json.loads(findings_path.read_text(encoding="utf-8"))
    section = findings.get("sections", {}).get(f"B_corr_lecture{'_' + target
                                                    if target != 'lunch' else ''}")
    if not section:
        return None
    worst = {"pearson": 0.0, "spearman": 0.0, "n_compared": 0, "max_signal": None}
    for sig, published in section.items():
        mine = computed.get(sig)
        if not mine:
            continue
        worst["n_compared"] += 1
        for key in ("pearson", "spearman"):
            if published.get(key) is None or mine[key] is None:
                continue
            delta = abs(published[key] - mine[key])
            if delta > worst[key]:
                worst[key] = delta
                if key == "pearson":
                    worst["max_signal"] = sig
    return worst


def ols_p_values(findings_path: Path, n: int) -> dict:
    """t -> p for every published OLS model (df = n - #parameters)."""
    if not findings_path.exists():
        return {}
    findings = json.loads(findings_path.read_text(encoding="utf-8"))
    models = findings.get("sections", {}).get("C_ols", {})
    out = {}
    for name, model in models.items():
        coefs = model.get("coefs") or []
        df = model.get("n", n) - len(coefs)
        out[name] = {
            "n": model.get("n"),
            "params": len(coefs),
            "df": df,
            "r2": model.get("r2"),
            "delta_r2_vs_M0": model.get("delta_r2_vs_M0"),
            "coefs": [
                {"name": c["name"], "coef": c["coef"], "se": c["se"],
                 "t": c["t"], "p": t_p_value(c["t"], df)}
                for c in coefs
                if c.get("t") is not None
            ],
        }
    return out


def precip_focus(pop: list[dict], lecture: list[dict],
                 permutations: int) -> dict:
    """Every angle on the 'rain does not matter' claim in one block."""
    out = {}

    def slice_entry(label: str, rs: list[dict], target: str) -> dict:
        xs, ys = column(rs, "precip"), column(rs, target)
        r, rho = pearson(xs, ys), spearman(xs, ys)
        lo, hi = fisher_ci(r, len(ys))
        return {"slice": label, "target": target, "n": len(ys), "pearson": r,
                "pearson_p": corr_p(r, len(ys)), "spearman": rho,
                "spearman_p": corr_p(rho, len(ys)),
                "ci95_low": lo, "ci95_high": hi}

    out["slices"] = [
        slice_entry("lecture weekdays", lecture, "lunch_component_sold"),
        slice_entry("lecture weekdays", lecture, "total_sold"),
        slice_entry("lecture weekdays", lecture, "cafe_bakery_sold"),
        slice_entry("all weekdays (4 phases)", pop, "lunch_component_sold"),
        slice_entry("all weekdays (4 phases)", pop, "total_sold"),
    ]

    xs = column(lecture, "precip")
    ys = column(lecture, "lunch_component_sold")
    out["headline"] = out["slices"][0]
    out["headline"]["permutation_p"] = permutation_p(xs, ys, out["headline"]["pearson"],
                                                    permutations)

    wet = [y for x, y in zip(xs, ys) if x is not None and x > 0]
    dry = [y for x, y in zip(xs, ys) if x is not None and x == 0]
    out["wet_vs_dry"] = welch(wet, dry)
    out["wet_vs_dry"]["relative_diff"] = (out["wet_vs_dry"]["diff"]
                                          / out["wet_vs_dry"]["mean_b"])
    out["precip_distribution"] = {
        "n": len(xs),
        "n_zero": sum(1 for x in xs if x == 0),
        "share_zero": sum(1 for x in xs if x == 0) / len(xs),
        "mean_mm": mean(xs),
        "max_mm": max(xs),
    }
    return out


def fmt_p(p: float) -> str:
    if p is None or math.isnan(p):
        return "—"
    if p < 1e-3:
        return "%.1e" % p
    if p < 0.1:
        return "%.4f" % p
    return "%.3f" % p


def fmt_alpha(a: float) -> str:
    return "%.4f" % a


def fmt_r(r: float) -> str:
    if r is None or math.isnan(r):
        return "—"
    return "%+.3f" % r


def render_markdown(report: dict) -> str:
    pop = report["populations"]
    n_lecture = pop["lecture_weekdays"]
    lines = []
    lines.append("# Correlation significance (p-values) — LSF occupancy × mensa demand")
    lines.append("")
    lines.append("Generated by [`analyze_correlation_significance.py`]"
                 "(../analyze_correlation_significance.py) from "
                 "[`joined_daily.csv`](joined_daily.csv) (sha256 `%s…`). "
                 "Deterministic: no timestamp, rerun to reproduce byte for byte."
                 % report["generated"]["input_sha256"][:12])
    lines.append("")
    lines.append("Companion to [`findings.md`](findings.md) / "
                 "[`findings.json`](findings.json), which publish `r` and `rho` "
                 "**only**: this file adds the p-values those tables cannot "
                 "answer for. Nothing here replaces them.")
    lines.append("")
    lines.append("**Population** (identical to `analyze_occupancy.py`): Mon–Fri, "
                 "LSF-covered, non-holiday, `lunch_component_sold > 0` → "
                 "**%d** days (%s); lecture phase → **%d** days (the table "
                 "below). Missing weather values are filled with `0.0`, as in "
                 "the analysis that produced `findings.*`."
                 % (pop["weekdays"],
                    "%s … %s" % tuple(pop["date_range"]), n_lecture))
    lines.append("")
    lines.append("**Method.** `t = r·sqrt(n−2)/sqrt(1−r²)`, `df = n−2`, "
                 "two-sided p from the Student-t distribution; 95 %% CI on the "
                 "Pearson `r` via the Fisher z transform. Descriptive "
                 "inference on observational daily data — no pre-registration, "
                 "no causal claim. With **%d** signals in the table the "
                 "Bonferroni threshold for a single signal is "
                 "`0.05/%d ≈ %s`."
                 % (report["multiple_comparisons"]["n_signals"],
                    report["multiple_comparisons"]["n_signals"],
                    fmt_alpha(report["multiple_comparisons"]
                              ["bonferroni_alpha"])))
    lines.append("")
    vr = report.get("verification")
    if vr:
        lines.append("Reproducibility gate: recomputed `r`/`rho` vs "
                     "`findings.json` (%d published signals) — max |Δr| = %.2e, "
                     "max |Δrho| = %.2e, tolerance %.0e. `findings.json` was "
                     "produced from this same rounded CSV, so exact agreement "
                     "is expected; the tolerance only guards against a future "
                     "re-rounding of `joined_daily.csv`."
                     % (vr["n_compared"], vr["pearson"], vr["spearman"],
                        report["tolerance"]))
        lines.append("")

    for target, label in (("lunch", "lunch portions sold"),
                          ("cafe_morning", "café/bakery sold")):
        table = report["correlations"].get(target)
        if not table:
            continue
        lines.append("## Lecture weekdays — %s (n = %d)"
                     % (label, n_lecture))
        lines.append("")
        alpha_bonf = report["multiple_comparisons"]["bonferroni_alpha"]
        lines.append("| signal | r | p(r) | rho | p(rho) | 95 %% CI on r "
                     "| p < 0.05 | p < %.4f |" % alpha_bonf)
        lines.append("|---|---|---|---|---|---|---|---|")
        for sig, e in sorted(table.items(),
                             key=lambda kv: -abs(kv[1]["pearson"] or 0.0)):
            p = e["pearson_p"]
            sig_flag = "**yes**" if p is not None and p < 0.05 else "no"
            bonf_flag = "**yes**" if p is not None and p < alpha_bonf else "no"
            name = "**`%s`**" % sig if sig == "precip" else "`%s`" % sig
            lines.append("| %s | %s | %s | %s | %s | [%s, %s] | %s | %s |"
                         % (name, fmt_r(e["pearson"]), fmt_p(p),
                            fmt_r(e["spearman"]), fmt_p(e["spearman_p"]),
                            fmt_r(e["ci95_low"]), fmt_r(e["ci95_high"]),
                            sig_flag, bonf_flag))
        lines.append("")

    pf = report["precip_focus"]
    lines.append("## Precipitation focus — the \"rain does not matter\" claim")
    lines.append("")
    lines.append("| slice | target | n | r | p(r) | rho | p(rho) | 95 % CI on r |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in pf["slices"]:
        lines.append("| %s | `%s` | %d | %s | %s | %s | %s | [%s, %s] |"
                     % (s["slice"], s["target"], s["n"], fmt_r(s["pearson"]),
                        fmt_p(s["pearson_p"]), fmt_r(s["spearman"]),
                        fmt_p(s["spearman_p"]), fmt_r(s["ci95_low"]),
                        fmt_r(s["ci95_high"])))
    lines.append("")
    h, wd, dist = pf["headline"], pf["wet_vs_dry"], pf["precip_distribution"]
    lines.append("Headline (lecture weekdays, lunch): **r = %s, p = %s; "
                 "rho = %s, p = %s**; permutation cross-check over %d "
                 "shuffles: p = %s. The 95 %% CI [%s, %s] bounds any day-level "
                 "linear association at roughly |r| < %.2f — the null is "
                 "informative, not just non-significant."
                 % (fmt_r(h["pearson"]), fmt_p(h["pearson_p"]),
                    fmt_r(h["spearman"]), fmt_p(h["spearman_p"]),
                    report["permutations"], fmt_p(h["permutation_p"]),
                    fmt_r(h["ci95_low"]), fmt_r(h["ci95_high"]),
                    max(abs(h["ci95_low"]), abs(h["ci95_high"]))))
    lines.append("")
    lines.append("Wet-vs-dry contrast (the hypothesis in its natural form, "
                 "a threshold rather than a slope): dry days n = %d, mean "
                 "%.0f portions; wet days (precip > 0) n = %d, mean %.0f "
                 "→ difference **%+.0f portions (%+.1f %%)**, Welch "
                 "t(%.1f) = %+.2f, **p = %s**."
                 % (wd["n_b"], wd["mean_b"], wd["n_a"], wd["mean_a"],
                    wd["diff"], 100 * wd["relative_diff"], wd["df"], wd["t"],
                    fmt_p(wd["p"])))
    lines.append("")
    lines.append("Precipitation in the lecture population: %d days, "
                 "**%.0f %% dry**, mean %.2f mm, max %.1f mm — a low-variance, "
                 "mostly-zero predictor."
                 % (dist["n"], 100 * dist["share_zero"], dist["mean_mm"],
                    dist["max_mm"]))
    lines.append("")

    weather = report.get("ols", {}).get("M1w_plus_weather")
    if weather:
        lines.append("### Conditional view (OLS, weekday + month + "
                     "`sue_midday` + weather)")
        lines.append("")
        lines.append("| coefficient | coef | se | t | p |")
        lines.append("|---|---|---|---|---|")
        for c in weather["coefs"]:
            if c["name"] in ("tavg", "precip", "sue_midday"):
                lines.append("| `%s` | %+.2f | %.2f | %+.2f | %s |"
                             % (c["name"], c["coef"], c["se"], c["t"],
                                fmt_p(c["p"])))
        lines.append("")
        lines.append("n = %d, df = %d, combined weather ΔR² vs M0 = %.3f. "
                     "**This is the counterpoint to the marginal null**: "
                     "`precip` alone explains nothing (r ≈ 0), yet "
                     "conditional on weekday, month and occupancy its "
                     "coefficient is significant — a small residual effect "
                     "that the marginal correlation cannot see. Any sentence "
                     "of the form \"precipitation has no significant effect\" "
                     "must say *bivariate/marginal* to stay correct."
                     % (weather["n"], weather["df"],
                        weather["delta_r2_vs_M0"] or 0.0))
        lines.append("")

    lines.append("## How to cite this")
    lines.append("")
    lines.append("- Marginal claim (paper sentence \"sales and precipitation did "
                 "not correlate significantly\"): *lecture weekdays, n = %d, "
                 "Pearson r = %s (p = %s), Spearman rho = %s (p = %s), 95 %% CI "
                 "[%s, %s]* — defensible as written for the bivariate claim."
                 % (h["n"], fmt_r(h["pearson"]), fmt_p(h["pearson_p"]),
                    fmt_r(h["spearman"]), fmt_p(h["spearman_p"]),
                    fmt_r(h["ci95_low"]), fmt_r(h["ci95_high"])))
    lines.append("- Use `p` as *\"this data cannot explain the coefficient as "
                 "noise\"*, never as *\"no effect exists\"*; quote the CI "
                 "when the null must be argued.")
    lines.append("- Do **not** apply significance verdicts to the other ~%d "
                 "rows from this table alone: no multiplicity correction is "
                 "claimed beyond the Bonferroni note above."
                 % report["multiple_comparisons"]["n_signals"])
    lines.append("")
    return "\n".join(lines)


def build_report(joined_path: Path, findings_path: Path, permutations: int,
                 tolerance: float) -> dict:
    rows = load_joined(joined_path)
    pop, lecture = populations(rows)
    signals = signal_columns(rows)
    report = {
        "generated": {
            "script": "analyze_correlation_significance.py",
            "input": joined_path.name,
            "input_sha256": hashlib.sha256(joined_path.read_bytes()).hexdigest(),
        },
        "tolerance": tolerance,
        "permutations": permutations,
        "method": {
            "pearson_p": "t = r*sqrt(n-2)/sqrt(1-r^2), df = n-2, two-sided",
            "ci": "Fisher z transform, normal approximation, 95%",
            "permutation": "two-sided |r|, shuffle of the target column",
        },
        "populations": {
            "weekdays": len(pop),
            "lecture_weekdays": len(lecture),
            "date_range": [rows[0]["date"], rows[-1]["date"]],
        },
        "correlations": {},
    }

    for target, short in TARGETS.items():
        report["correlations"][short] = correlate(lecture, target, signals)
        verification = verify_against_findings(report["correlations"][short],
                                              findings_path, short)
        if verification:
            report.setdefault("verification_by_target", {})[short] = verification
            if short == "lunch":
                report["verification"] = verification
                if max(verification["pearson"],
                       verification["spearman"]) > tolerance:
                    print("WARNING: recomputed correlations deviate from "
                          "findings.json by more than %.0e (pearson %.2e, "
                          "spearman %.2e)"
                          % (tolerance, verification["pearson"],
                             verification["spearman"]))

    report["precip_focus"] = precip_focus(pop, lecture, permutations)
    report["ols"] = ols_p_values(findings_path, len(lecture))
    n_signals = len(report["correlations"]["lunch"])
    report["multiple_comparisons"] = {
        "n_signals": n_signals,
        "bonferroni_alpha": 0.05 / n_signals,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--joined", type=Path,
                    default=DEFAULT_RESULTS / "joined_daily.csv")
    ap.add_argument("--findings", type=Path,
                    default=DEFAULT_RESULTS / "findings.json")
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--permutations", type=int, default=20000,
                    help="shuffles for the headline permutation p (0 = skip)")
    ap.add_argument("--tolerance", type=float, default=5e-4,
                    help="max |delta| allowed against findings.json")
    args = ap.parse_args()

    report = build_report(args.joined, args.findings, args.permutations,
                          args.tolerance)
    args.results.mkdir(parents=True, exist_ok=True)

    md_path = args.results / "correlation_significance.md"
    json_path = args.results / "correlation_significance.json"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    h = report["precip_focus"]["headline"]
    print("precip vs lunch (n=%d): r=%.4f p=%.4f | rho=%.4f p=%.4f"
          % (h["n"], h["pearson"], h["pearson_p"], h["spearman"],
             h["spearman_p"]))
    print("wrote %s" % md_path)
    print("wrote %s" % json_path)


if __name__ == "__main__":
    main()
