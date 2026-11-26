#!/usr/bin/env python3
"""Statistical analysis: mensa daily sales vs campus occupancy + calendar + weather.

Joins per-day artifacts:

- ``mensa_daily.csv``            (from ``mensa_daily.py``, canonical mensa JSON)
- ``occurrences.csv``            (from ``lsf_daily_occupancy.py``, LSF termine)
- ``building_clusters.json``     (building -> campus cluster, researcher output)
- ``data/canonical/semesterstatus.json`` (semester phases + MV holidays)
- DWD daily weather (``data/raw/weather/produkt_klima_tag_*.txt``)

and computes descriptives, correlations, fixed-effect OLS regressions and a
bootstrap contrast for the key question: does scheduled course activity —
split by campus cluster (Suedstadt campus near Mensa SUED vs. Medizin campus
vs. city center) — explain daily mensa demand, and which occupancy signals
look usable as gradient-boosting features (ladder iteration 5)?

Population for correlation/regression sections: ISO weekdays Mon-Fri,
non-holiday, with LSF coverage, lunch_sold present (the gradient-boosting
prediction population; Saturday is disco/bar sales, Sunday one-offs).

Stdlib only for all statistics; matplotlib imported opportunistically for
figures (skipped with a note when unavailable). Deterministic: bootstrap seed
is fixed.
"""

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# calendar semantics (mirrors src/gradient-boosting/gbcalendar.py, iter4)
PHASE_COLLAPSE = {0: "lecture", 1: "exam", 2: "exam", 3: "break",
                  4: "special", 5: "break", 6: "special"}
PHASE_PRIORITY = (3, 4, 0, 2, 1, 6)  # highest priority first
DEFAULT_PHASE = "break"

# building cluster -> short column name
CLUSTER_SHORT = {
    "suedstadt_campus": "sue",
    "medizin_campus": "med",
    "city_center": "city",
    "external": "ext",
    "unknown": "unk",
}
SHORT_CLUSTERS = list(CLUSTER_SHORT.values())

# time buckets: lunch window is 11:00-14:00
#   morning    : session ends <= 12:00
#   midday     : session overlaps the 11:00-14:00 lunch window
#   afternoon  : session starts >= 14:00
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 0


def iso(d: str) -> date:
    return date.fromisoformat(d)


# ---------------------------------------------------------------------------
# loading
def load_mensa_daily(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rec = {k: (v if k in ("date",) else float(v) if v else 0.0)
                   for k, v in row.items()}
            rec["weekday"] = int(row["weekday"])
            out[row["date"]] = rec
    return out


def load_clusters(path: Path) -> tuple[dict[str, str], dict]:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    mapping = {}
    for b, meta in doc["buildings"].items():
        cluster = meta.get("cluster", "unknown")
        if cluster not in CLUSTER_SHORT:
            cluster = "unknown"
        mapping[b] = cluster
    return mapping, doc


def load_occurrences(path: Path):
    """-> per (date, building) aggregates + per-semester min/max dates."""
    agg: dict[str, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {
            "sess": 0, "hours": 0.0, "morning": 0, "midday": 0,
            "afternoon": 0, "no_time": 0, "courses": set(),
        })
    )
    sem_range: dict[str, list] = defaultdict(lambda: [None, None])
    n_rows = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            d = row["date"]
            b = row["building"] or ""
            sem = row["semester_file"]
            r = sem_range[sem]
            r[0] = d if r[0] is None or d < r[0] else r[0]
            r[1] = d if r[1] is None or d > r[1] else r[1]
            a = agg[d][b]
            a["sess"] += 1
            a["courses"].add(row["publishid"])
            start, end, hours = row["start"], row["end"], row["hours"]
            if start and end:
                sh, sm = map(int, start.split(":"))
                eh, em = map(int, end.split(":"))
                s_min, e_min = sh * 60 + sm, eh * 60 + em
                if e_min <= 12 * 60:
                    a["morning"] += 1
                if s_min < 14 * 60 and e_min > 11 * 60:
                    a["midday"] += 1
                if s_min >= 14 * 60:
                    a["afternoon"] += 1
            else:
                a["no_time"] += 1
            if hours:
                a["hours"] += float(hours)
    return agg, sem_range, n_rows


def walk_weights(cluster_doc: dict) -> tuple[dict[str, float | None],
                                             dict[str, int | None]]:
    """(building -> distance weight 1/(1 + walk_min/10), building -> walk min).

    Weight and raw minutes both keyed by building string; None if unknown."""
    weights: dict[str, float | None] = {}
    minutes: dict[str, int | None] = {}
    for b, meta in cluster_doc["buildings"].items():
        w = meta.get("walk_minutes_to_mensa")
        minutes[b] = w
        weights[b] = None if w is None else 1.0 / (1.0 + w / 10.0)
    return weights, minutes


NEAR_WALK_MAX = 15  # minutes on foot to count as "near mensa"


def load_calendar(path: Path):
    """-> phase_by_date dict, holiday set, coverage [start, end]."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    data = doc["data"]
    intervals: dict[int, list] = {}
    for s in data["semesterstatus"]:
        intervals[s["code"]] = [(iso(lo), iso(hi)) for lo, hi in s["intervals"]]
    holidays = {h["date"] for h in data["feiertage"]}
    starts = [lo for ivs in intervals.values() for lo, _ in ivs]
    ends = [hi for ivs in intervals.values() for _, hi in ivs]
    coverage = (min(starts + [min(iso(h) for h in holidays)]),
                max(ends + [max(iso(h) for h in holidays)]))

    def phase_of(d: date) -> str:
        p = DEFAULT_PHASE
        for code in reversed(PHASE_PRIORITY):
            for lo, hi in intervals.get(code, []):
                if lo <= d <= hi:
                    p = PHASE_COLLAPSE[code]
        return p

    return phase_of, holidays, coverage


def load_weather(paths: list[Path]) -> dict[str, dict]:
    """Merge DWD daily climate files; later files win."""
    out: dict[str, dict] = {}
    for p in paths:
        with open(p, encoding="latin-1") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        header = [h.strip() for h in lines[0].split(";")]
        idx = {name: i for i, name in enumerate(header)}
        for ln in lines[1:]:
            parts = ln.split(";")
            if len(parts) < len(header):
                continue
            md = parts[idx["MESS_DATUM"]].strip()
            d = f"{md[0:4]}-{md[4:6]}-{md[6:8]}"

            def num(name):
                v = parts[idx[name]].strip()
                try:
                    x = float(v)
                except ValueError:
                    return None
                return None if x <= -900 else x

            out[d] = {
                "tavg": num("TMK"), "tmax": num("TXK"),
                "precip": num("RSK"), "sun_h": num("SDK"),
            }
    return out


# ---------------------------------------------------------------------------
# statistics (stdlib)
def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def _rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def spearman(xs, ys):
    return pearson(_rank(list(xs)), _rank(list(ys)))


def solve(A, b):
    """Gaussian elimination with partial pivoting; returns x or None."""
    n = len(A)
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, n):
            f = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def invert(A):
    n = len(A)
    cols = []
    for i in range(n):
        e = [0.0] * n
        e[i] = 1.0
        cols.append(solve(A, e))
    if any(c is None for c in cols):
        return None
    # cols[j] = A^-1 e_j -> A^-1[j][i] = cols[j][i]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def ols(X, y, names):
    """OLS with SEs/t-stats. X rows exclude intercept (added here)."""
    rows = [[1.0] + list(r) for r in X]
    n, p = len(rows), len(rows[0])
    xtx = [[sum(r[i] * r[j] for r in rows) for j in range(p)] for i in range(p)]
    xty = [sum(r[i] * yy for r, yy in zip(rows, y)) for i in range(p)]
    beta = solve(xtx, xty)
    if beta is None:
        return None
    yhat = [sum(r[i] * beta[i] for i in range(p)) for r in rows]
    rss = sum((yy - yh) ** 2 for yy, yh in zip(y, yhat))
    tss = sum((yy - sum(y) / n) ** 2 for yy in y)
    xtx_inv = invert(xtx)
    dof = n - p
    sigma2 = rss / dof if dof > 0 else None
    se = [math.sqrt(sigma2 * xtx_inv[i][i]) if sigma2 is not None else None
          for i in range(p)]
    coefs = []
    for i, nm in enumerate(["(intercept)"] + names):
        t = beta[i] / se[i] if se[i] and se[i] > 0 else None
        coefs.append({"name": nm, "coef": round(beta[i], 4),
                      "se": round(se[i], 4) if se[i] else None,
                      "t": round(t, 2) if t else None})
    return {
        "n": n, "r2": round(1 - rss / tss, 4) if tss else None,
        "r2_adj": round(1 - (rss / dof) / (tss / (n - 1)), 4) if dof > 0 else None,
        "rss": round(rss, 2), "coefs": coefs,
    }


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def stdev(xs):
    if len(xs) < 2:
        return None
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def fmt(x, nd=2):
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mensa-daily", type=Path,
                    default=HERE / "data" / "mensa_daily.csv")
    ap.add_argument("--occurrences", type=Path,
                    default=HERE / "data" / "occurrences.csv")
    ap.add_argument("--clusters", type=Path,
                    default=HERE / "building_clusters.json")
    ap.add_argument("--calendar", type=Path,
                    default=REPO_ROOT / "data" / "canonical" / "semesterstatus.json")
    ap.add_argument("--weather", type=Path, nargs="*",
                    default=[REPO_ROOT / "data" / "raw" / "weather" /
                             "produkt_klima_tag_19470101_20251231_04271.txt",
                             REPO_ROOT / "data" / "raw" / "weather" /
                             "produkt_klima_tag_20250416_20261017_04271.txt"])
    ap.add_argument("--results", type=Path,
                    default=HERE / "results" / "05-lsf-occupancy")
    args = ap.parse_args()

    findings: dict = {"sections": {}}
    sec = findings["sections"]

    # ---- load & join ------------------------------------------------------
    mensa = load_mensa_daily(args.mensa_daily)
    clusters, cluster_doc = load_clusters(args.clusters)
    walk, walk_min = walk_weights(cluster_doc)
    find = findings["setup"] = {
        "mensa_sued_address": cluster_doc.get("mensa_sued_address"),
        "building_counts": {s: sum(1 for v in clusters.values() if v == s)
                            for s in CLUSTER_SHORT},
    }
    occ, sem_range, n_occ_rows = load_occurrences(args.occurrences)  # per (date, building)
    phase_of, holidays, cal_cov = load_calendar(args.calendar)
    weather = load_weather(args.weather)

    sem_windows = sorted(
        (sem, r[0], r[1]) for sem, r in sem_range.items())
    find["lsf_semesters"] = [
        {"semester": sem, "first": lo, "last": hi} for sem, lo, hi in sem_windows]

    # joined per-day table over mensa dates
    all_dates = sorted(mensa)
    joined = []
    for dstr in all_dates:
        d = iso(dstr)
        rec = dict(mensa[dstr])  # date, weekday, *_sold
        rec["month"] = d.month
        rec["phase"] = phase_of(d)
        rec["is_holiday"] = dstr in holidays
        prev_h = max((h for h in holidays if iso(h) < d), default=None)
        next_h = min((h for h in holidays if iso(h) > d), default=None)
        rec["days_since_holiday"] = ((d - iso(prev_h)).days
                                     if prev_h else None)
        rec["days_to_holiday"] = ((iso(next_h) - d).days if next_h else None)
        covered = False
        for _, lo, hi in sem_windows:
            if lo <= dstr <= hi:
                covered = True
                break
        rec["lsf_covered"] = covered
        w = weather.get(dstr, {})
        rec["tavg"] = w.get("tavg")
        rec["tmax"] = w.get("tmax")
        rec["precip"] = w.get("precip")
        rec["sun_h"] = w.get("sun_h")
        day_occ = occ.get(dstr, {})
        cluster_agg = {s: defaultdict(float) for s in SHORT_CLUSTERS}
        dw_sess = dw_midday = near_sess = near_midday = 0.0
        for b, a in day_occ.items():
            short = CLUSTER_SHORT[clusters.get(b) or clusters.get("") or "unknown"]
            ca = cluster_agg[short]
            for key in ("sess", "hours", "morning", "midday", "afternoon",
                        "no_time"):
                ca[key] += a[key]
            ca["courses"] = ca.get("courses", 0.0) + len(a["courses"])
            w = walk.get(b)
            if w is not None:
                dw_sess += a["sess"] * w
                dw_midday += a["midday"] * w
                if walk_min.get(b) <= NEAR_WALK_MAX:
                    near_sess += a["sess"]
                    near_midday += a["midday"]
        for short in SHORT_CLUSTERS:
            ca = cluster_agg[short]
            for key in ("sess", "hours", "morning", "midday", "afternoon",
                        "no_time"):
                rec[f"occ_{short}_{key}"] = round(ca[key], 3)
            rec[f"occ_{short}_courses"] = int(ca.get("courses", 0))
        rec["occ_dw_sess"] = round(dw_sess, 3)
        rec["occ_dw_midday"] = round(dw_midday, 3)
        rec["occ_near_sess"] = round(near_sess, 3)
        rec["occ_near_midday"] = round(near_midday, 3)
        joined.append(rec)

    args.results.mkdir(parents=True, exist_ok=True)
    with open(args.results / "joined_daily.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(joined[0].keys()))
        w.writeheader()
        w.writerows(joined)

    # population: Mon-Fri, covered, not holiday, has lunch data
    pop = [r for r in joined
           if 1 <= r["weekday"] <= 5 and r["lsf_covered"]
           and not r["is_holiday"] and r["lunch_component_sold"] > 0]
    pop_lecture = [r for r in pop if r["phase"] == "lecture"]
    findings["population"] = {
        "mensa_days": len(joined),
        "lsf_covered_days": sum(1 for r in joined if r["lsf_covered"]),
        "weekday_population": len(pop),
        "weekday_population_lecture": len(pop_lecture),
        "date_range": [all_dates[0], all_dates[-1]],
    }

    def vals(rows, key):
        return [r[key] for r in rows]

    # ---- A. descriptives by phase x weekday --------------------------------
    grid = {}
    for phase in ("lecture", "exam", "break", "special"):
        for wd in range(1, 6):
            rows = [r for r in joined
                    if r["weekday"] == wd and r["phase"] == phase
                    and not r["is_holiday"] and r["lunch_component_sold"] > 0]
            if rows:
                grid[f"{phase}-wd{wd}"] = {
                    "n": len(rows), "mean": round(mean(vals(rows, "lunch_component_sold")), 1),
                    "sd": round(stdev(vals(rows, "lunch_component_sold")), 1),
                }
    sec["A_phase_weekday"] = grid

    # ---- B. correlations ----------------------------------------------------
    def corr_table(rows, target):
        out = {}
        for short in SHORT_CLUSTERS:
            for key in ("sess", "hours", "midday", "morning", "afternoon"):
                col = f"occ_{short}_{key}"
                xs = vals(rows, col)
                out[col] = {"pearson": pearson(xs, vals(rows, target)),
                            "spearman": spearman(xs, vals(rows, target))}
        for col in ("occ_dw_sess", "occ_dw_midday", "occ_near_sess",
                    "occ_near_midday"):
            xs = vals(rows, col)
            out[col] = {"pearson": pearson(xs, vals(rows, target)),
                        "spearman": spearman(xs, vals(rows, target))}
        for wcol in ("tavg", "precip", "sun_h"):
            xs = [x if x is not None else 0.0 for x in vals(rows, wcol)]
            out[wcol] = {"pearson": pearson(xs, vals(rows, target)),
                         "spearman": spearman(xs, vals(rows, target))}
        return out

    sec["B_corr_lecture"] = corr_table(pop_lecture, "lunch_component_sold")
    sec["B_corr_lecture_cafe_morning"] = corr_table(
        pop_lecture, "cafe_bakery_sold")

    # ---- C. OLS models ------------------------------------------------------
    def dummies(rows, key):
        levels = sorted({r[key] for r in rows})
        return levels, [[1.0 if r[key] == lv else 0.0 for lv in levels[1:]]
                        for r in rows]

    wd_levels, wd_D = dummies(pop_lecture, "weekday")
    mo_levels, mo_D = dummies(pop_lecture, "month")
    y = vals(pop_lecture, "lunch_component_sold")

    def design(extra_cols, extra_names):
        rows = []
        for i, r in enumerate(pop_lecture):
            rows.append(wd_D[i] + mo_D[i] + [r[c] for c in extra_cols])
        names = [f"wd{lv}" for lv in wd_levels[1:]] + \
                [f"mo{lv}" for lv in mo_levels[1:]] + extra_names
        return rows, names

    X0, n0 = design([], [])
    M0 = ols(X0, y, n0)
    X1, n1 = design(["occ_sue_midday"], ["sue_midday"])
    M1 = ols(X1, y, n1)
    X1h, n1h = design(["occ_sue_hours"], ["sue_hours"])
    M1h = ols(X1h, y, n1h)
    X2, n2 = design(["occ_sue_midday", "occ_med_midday", "occ_city_midday",
                     "occ_unk_midday"],
                    ["sue_midday", "med_midday", "city_midday", "unk_midday"])
    M2 = ols(X2, y, n2)
    # weather-augmented model: missing weather values replaced by column mean
    tavg_mean = mean([x for x in vals(pop_lecture, "tavg") if x is not None])
    prec_mean = mean([x for x in vals(pop_lecture, "precip") if x is not None])
    X1w, n1w = design(["occ_sue_midday"], ["sue_midday"])
    for i, r in enumerate(pop_lecture):
        X1w[i] = X1w[i] + [
            r["tavg"] if r["tavg"] is not None else tavg_mean,
            r["precip"] if r["precip"] is not None else prec_mean,
        ]
    M1w = ols(X1w, y, n1w + ["tavg", "precip"])

    # pooled across phases (weekday + phase dummies + occupancy)
    pop_all = pop
    wdA, wda_D = dummies(pop_all, "weekday")
    phA, pha_D = dummies(pop_all, "phase")
    moA, moa_D = dummies(pop_all, "month")
    yA = vals(pop_all, "lunch_component_sold")
    X3 = [wda_D[i] + pha_D[i] + moa_D[i] + [pop_all[i]["occ_sue_midday"],
                                            pop_all[i]["occ_sue_midday"] *
                                            (pop_all[i]["phase"] == "lecture")]
           for i in range(len(pop_all))]
    n3 = ([f"wd{lv}" for lv in wdA[1:]] + [f"ph{lv}" for lv in phA[1:]]
          + [f"mo{lv}" for lv in moA[1:]]
          + ["sue_midday", "sue_midday_x_lecture"])
    M3 = ols(X3, yA, n3)

    for m, tag in ((M0, "M0_weekday_month"), (M1, "M1_plus_sue_midday"),
                   (M1h, "M1h_sue_hours"), (M2, "M2_all_clusters"),
                   (M1w, "M1w_plus_weather"), (M3, "M3_pooled_phases")):
        if m:
            m["delta_r2_vs_M0"] = round(m["r2"] - M0["r2"], 4)
            sec.setdefault("C_ols", {})[tag] = m

    # ---- D. Medizin contrast with bootstrap ----------------------------------
    sue_x = vals(pop_lecture, "occ_sue_midday")
    med_x = vals(pop_lecture, "occ_med_midday")
    yl = vals(pop_lecture, "lunch_component_sold")
    r_sue = pearson(sue_x, yl)
    r_med = pearson(med_x, yl)

    def fisher_z(r):
        return 0.5 * math.log((1 + r) / (1 - r))

    rng = random.Random(BOOTSTRAP_SEED)
    n = len(pop_lecture)
    diffs = []
    for _ in range(BOOTSTRAP_N):
        idx = [rng.randrange(n) for _ in range(n)]
        rs = pearson([sue_x[i] for i in idx], [yl[i] for i in idx])
        rm = pearson([med_x[i] for i in idx], [yl[i] for i in idx])
        if rs is not None and rm is not None:
            diffs.append(rs - rm)
    diffs.sort()
    lo_q = diffs[int(0.025 * len(diffs))]
    hi_q = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    sec["D_medizin_contrast"] = {
        "r_suedstadt_midday": r_sue, "r_medizin_midday": r_med,
        "z_diff": round(fisher_z(r_sue) - fisher_z(r_med), 3) if r_med else None,
        "bootstrap_diff_ci95": [round(lo_q, 4), round(hi_q, 4)],
        "bootstrap_n": BOOTSTRAP_N,
        "note": ("positive = Suedstadt occupancy tracks mensa demand "
                 "more strongly than Medizin-campus occupancy"),
    }

    # medizin presence on suEDstadt campus: sessions by building, med courses
    med_buildings = {b for b, c in clusters.items() if c == "medizin_campus"}
    med_sessions_by_building = defaultdict(int)
    med_titled = defaultdict(int)
    KW = ("anatomie", "physiologie", "medizin", "chirurgie", "klinik",
          "pharmakologie", "pathologie", "innere medizin")
    with open(args.occurrences, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b = row["building"] or ""
            if b in med_buildings:
                med_sessions_by_building[b] += 1
            tl = (row["title"] or "").lower()
            if any(k in tl for k in KW):
                med_titled[b] += 1
    sec["D_medizin_detail"] = {
        "sessions_in_medizin_buildings": dict(sorted(
            med_sessions_by_building.items(), key=lambda x: -x[1])),
        "sessions_of_medically_titled_courses_by_building": dict(sorted(
            med_titled.items(), key=lambda x: -x[1])[:12]),
    }

    # ---- G. per-building signals (robustness to cluster-taxonomy calls)
    b_midday_total = defaultdict(int)
    for dstr, day_occ in occ.items():
        for b, a in day_occ.items():
            b_midday_total[b] += a["midday"]
    top_buildings = [b for b, _ in sorted(b_midday_total.items(),
                                          key=lambda kv: -kv[1])[:12]]
    per_building = {}
    for b in top_buildings:
        xs = [occ.get(r["date"], {}).get(b, {"midday": 0})["midday"]
              for r in pop_lecture]
        per_building[b] = {
            "cluster": clusters.get(b) or "(unmapped)",
            "walk_minutes": walk_min.get(b),
            "total_midday_sessions": b_midday_total[b],
            "pearson_vs_lunch": pearson(xs, yl),
            "spearman_vs_lunch": spearman(xs, yl),
        }
    sec["G_per_building"] = per_building

    # ---- E. holiday adjacency -------------------------------------------------
    bridge = [r for r in pop_lecture
              if (r["days_since_holiday"] == 1) or (r["days_to_holiday"] == 1)]
    bridge_next = [r for r in bridge if r["days_to_holiday"] == 1]
    bridge_prev = [r for r in bridge if r["days_since_holiday"] == 1]
    normal = [r for r in pop_lecture
              if (r["days_since_holiday"] or 99) > 1
              and (r["days_to_holiday"] or 99) > 1]
    sec["E_holiday_adjacency"] = {
        "lecture_day_before_holiday": {"n": len(bridge_next),
                                       "mean_lunch": fmt(mean(vals(bridge_next, "lunch_component_sold")), 1)},
        "lecture_day_after_holiday": {"n": len(bridge_prev),
                                      "mean_lunch": fmt(mean(vals(bridge_prev, "lunch_component_sold")), 1)},
        "regular_lecture_days": {"n": len(normal),
                                 "mean_lunch": fmt(mean(vals(normal, "lunch_component_sold")), 1)},
    }

    # ---- F. occupancy sanity: exam-phase occupancy ---------------------------
    # does LSF occupancy actually drop in exam/break phase as expected?
    for ph in ("lecture", "exam", "break"):
        rows = [r for r in joined if r["phase"] == ph and 1 <= r["weekday"] <= 5
                and r["lsf_covered"] and not r["is_holiday"]]
        if rows:
            sec.setdefault("F_occupancy_by_phase", {})[ph] = {
                "n": len(rows),
                "mean_sue_midday": fmt(mean(vals(rows, "occ_sue_midday")), 1),
                "mean_med_midday": fmt(mean(vals(rows, "occ_med_midday")), 1),
            }

    # ---- write findings --------------------------------------------------------
    with open(args.results / "findings.json", "w", encoding="utf-8") as f:
        json.dump(findings, f, indent=1, ensure_ascii=False)

    # markdown summary
    md = ["# LSF occupancy vs mensa demand — findings", ""]
    md.append(f"Mensa SUED address (researcher-verified): "
              f"**{cluster_doc.get('mensa_sued_address')}**")
    md.append("")
    md.append(f"Population (Mon-Fri, LSF-covered, non-holiday, lunch data): "
              f"**{len(pop)}** days, of which lecture-phase **{len(pop_lecture)}**.")
    md.append("")
    md.append("## Correlations (lecture weekdays) — lunch sold")
    md.append("")
    md.append("| signal | pearson | spearman |")
    md.append("|---|---|---|")
    for col, r in sorted(sec["B_corr_lecture"].items(),
                         key=lambda kv: -(kv[1]["pearson"] or 0)):
        md.append(f"| `{col}` | {fmt(r['pearson'],3)} | {fmt(r['spearman'],3)} |")
    md.append("")
    md.append("## OLS (lecture weekdays; target lunch sold)")
    md.append("")
    md.append("| model | n | R2 | adj R2 | dR2 vs M0 |")
    md.append("|---|---|---|---|---|")
    for tag, m in sec.get("C_ols", {}).items():
        md.append(f"| {tag} | {m['n']} | {fmt(m['r2'],3)} | "
                  f"{fmt(m['r2_adj'],3)} | {fmt(m.get('delta_r2_vs_M0'),3)} |")
    md.append("")
    for tag in ("M1_plus_sue_midday", "M2_all_clusters", "M3_pooled_phases"):
        m = sec.get("C_ols", {}).get(tag)
        if not m:
            continue
        md.append(f"### {tag}")
        md.append("")
        md.append("| coefficient | value | se | t |")
        md.append("|---|---|---|---|")
        for c in m["coefs"]:
            if c["name"].startswith(("wd", "mo")):
                continue
            md.append(f"| {c['name']} | {c['coef']} | {c['se']} | {c['t']} |")
        md.append("")
    md.append("## Per-building signals (lecture weekdays)")
    md.append("")
    md.append("| building | cluster | walk | total midday | pearson | spearman |")
    md.append("|---|---|---|---|---|---|")
    for b, v in sorted(sec["G_per_building"].items(),
                       key=lambda kv: -kv[1]["total_midday_sessions"]):
        md.append(f"| {b or '(empty)'} | {v['cluster']} | {v['walk_minutes']} | "
                  f"{v['total_midday_sessions']} | {fmt(v['pearson_vs_lunch'],3)} | "
                  f"{fmt(v['spearman_vs_lunch'],3)} |")
    md.append("")
    d = sec["D_medizin_contrast"]
    md.append("## Medizin contrast (bootstrap over lecture weekdays)")
    md.append("")
    md.append(f"- r(Suedstadt midday occupancy, lunch sold) = **{fmt(d['r_suedstadt_midday'],3)}**")
    md.append(f"- r(Medizin-campus midday occupancy, lunch sold) = **{fmt(d['r_medizin_midday'],3)}**")
    md.append(f"- bootstrap 95% CI of r-difference: **[{d['bootstrap_diff_ci95'][0]:.3f}, "
              f"{d['bootstrap_diff_ci95'][1]:.3f}]** (n={BOOTSTRAP_N} resamples)")
    md.append("")
    e = sec["E_holiday_adjacency"]
    md.append("## Holiday adjacency (lecture weekdays)")
    md.append("")
    md.append(f"- day before holiday: n={e['lecture_day_before_holiday']['n']}, "
              f"mean lunch {e['lecture_day_before_holiday']['mean_lunch']}")
    md.append(f"- day after holiday: n={e['lecture_day_after_holiday']['n']}, "
              f"mean lunch {e['lecture_day_after_holiday']['mean_lunch']}")
    md.append(f"- regular lecture day: n={e['regular_lecture_days']['n']}, "
              f"mean lunch {e['regular_lecture_days']['mean_lunch']}")
    md.append("")
    f_ = sec.get("F_occupancy_by_phase", {})
    if f_:
        md.append("## Midday Suedstadt occupancy by semester phase")
        md.append("")
        md.append("| phase | n | mean sue midday | mean med midday |")
        md.append("|---|---|---|---|")
        for ph, v in f_.items():
            md.append(f"| {ph} | {v['n']} | {v['mean_sue_midday']} | {v['mean_med_midday']} |")
        md.append("")
    with open(args.results / "findings.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # ---- figures (optional) ----------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable — figures skipped")
        plt = None

    if plt is not None:
        covered = [r for r in joined if r["lsf_covered"]]
        ds = [r["date"] for r in covered]
        x = list(range(len(ds)))
        fig, ax1 = plt.subplots(figsize=(14, 5))
        ax1.plot(x, [r["lunch_component_sold"] for r in covered],
                 lw=0.7, color="tab:blue", label="lunch sold")
        ax2 = ax1.twinx()
        ax2.plot(x, [r["occ_sue_midday"] for r in covered],
                 lw=0.7, color="tab:red", alpha=0.7,
                 label="Suedstadt midday sessions")
        ax2.plot(x, [r["occ_med_midday"] for r in covered],
                 lw=0.7, color="tab:green", alpha=0.7,
                 label="Medizin midday sessions")
        ticks = list(range(0, len(ds), max(1, len(ds) // 12)))
        ax1.set_xticks(ticks)
        ax1.set_xticklabels([ds[t] for t in ticks], rotation=45, fontsize=7)
        ax1.set_ylabel("lunch portions (klein-equiv)", color="tab:blue")
        ax2.set_ylabel("LSF midday sessions", color="tab:red")
        ax1.set_title("Daily mensa lunch sold vs campus midday occupancy (LSF-covered days)")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(args.results / "timeseries_lunch_occupancy.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(sue_x, yl, s=8, alpha=0.5, color="tab:red",
                   label="Suedstadt midday")
        ax.scatter(med_x, yl, s=8, alpha=0.5, color="tab:green",
                   label="Medizin midday")
        ax.set_xlabel("midday sessions")
        ax.set_ylabel("lunch portions")
        ax.set_title("Lunch sold vs midday occupancy (lecture weekdays)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.results / "scatter_occupancy.png", dpi=150)
        plt.close(fig)

    print(f"analyze_occupancy: {len(pop)} population days "
          f"({len(pop_lecture)} lecture); results -> {args.results}")


if __name__ == "__main__":
    main()
