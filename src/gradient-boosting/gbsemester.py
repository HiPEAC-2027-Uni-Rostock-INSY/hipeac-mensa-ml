"""Iteration-4-v2 feature layer: iter2 features + unified semester status.

The v2-ladder re-attempt of the calendar feature group (ladder name
``iter4-v2`` — the number marks *which feature group* the row adds, not the
execution order; the row was executed after iter5-v2 and is based on it). Scope: **the semester
status only** — one new categorical column
``semester_status`` on top of the frozen iteration-2 feature set (the v2
ladder's feature basis, the one iter5-v2 calibrates). Holiday-distance
features are deliberately deferred to a later iteration (one change at a
time, so the ladder delta stays attributable).

Difference to the v1 iteration 4 (honest null under both configs): instead of the a-priori 4-phase collapse
(lecture / exam / break / special) the status levels are a **data-driven
unification** — raw codes whose demand effects on train+validation data are
practically equivalent are merged, per the pre-registered rule (evidence produced by
``semester_effect_analysis.py``; test window never touched). The unification
map (:data:`STATUS_UNIFY`) is fixed in this module *before* the iteration's
first training run and never changed after.

Cutoff legality: the status is a pure function of the target day ``X``
computed from the canonical academic calendar (published a year in advance)
— legal by construction, like the v1 calendar group. The GB layer joins
``data/canonical/semesterstatus.json`` (schema v1) via the frozen loader in
:mod:`gbcalendar` (reused read-only; :mod:`gbcalendar` itself stays frozen —
its iter4 behavior is untouched).

This module deliberately imports no CatBoost (the tests run with
numpy/pandas only).
"""

import pandas as pd

from gbcalendar import load_semesterstatus
from gbembed import build_iter2_features

# the single appended model-input column
STATUS_FEATURE = "semester_status"

# Raw status codes (docs/schemas/semesterstatus.md). Codes 0-6 are the
# canonical JSON's raw codes; the unmapped default of a covered weekday is
# code 5 ("vorlesungsfrei ohne Prüfungen" — the schema doc's documented
# default for a covered day that matches no interval).
RAW_LABELS = {
    0: "vorlesungszeit",
    1: "pruefungszeit",
    2: "lehramtsfrei",
    3: "ferien",
    4: "projektwoche",
    5: "vorlesungsfrei (default)",
    6: "einfuehrungswoche",
}

# Overlap resolution order, highest priority first — identical to
# gbcalendar.PHASE_PRIORITY so a day whose intervals overlap keeps the raw
# module's meaning (Ferien beats Projektwoche beats Vorlesungszeit; the
# Lehramt intervals sit inside exam periods and win over them).
RAW_STATUS_PRIORITY = (3, 4, 0, 2, 1, 6)

# the documented default for a covered day matching no interval (the raw
# module's code 5 semantics; gbcalendar collapses it to "break")
UNMAPPED_CODE = 5

# --------------------------------------------------------------------------- #
# The unification map (fixed 2026-11-04, before iter4-v2's first training
# run, by a rule set in advance; evidence: demand effects from
# semester_effect_analysis.py on train+validation rows only):
#
#   code  label                    days  controlled effect (CI95)
#     0   vorlesungszeit            407   +1.1% [+0.0, +2.2]
#     1   pruefungszeit            127   +0.4% [-1.4, +2.5]
#     2   lehramtsfrei              111   -1.0% [-2.9, +0.9]
#     3   ferien                      3  -17.0% [-98.2, -12.2]
#     4   projektwoche              12   -8.2% [-14.2, -1.1]
#     5   vorlesungsfrei (default)  16  -16.0% [-19.9, -12.3]
#     6   einfuehrungswoche         15   -4.7% [-11.5, +3.8]
#
# Rule outcome (reference class 0, pairwise |diff| < 5% + CI overlap;
# thin statuses < 10 days decided with documented judgment):
#   - teaching = {0, 1, 2}: all three pairwise rule-4 merges; the v1
#     ladder's exam-null (iter4 test slice -0.003 n.s.; +0.098 n.s.
#     seed-robust) is corroborated from train-side data — exam-week demand
#     is indistinguishable from lecture-week demand after controls.
#   - break = {3, 5}: rule-4 merge (|diff| 0.97%, CI overlap) — the
#     vorlesungsfrei default behaves exactly like Ferien.
#   - special = {4, 6}: rule-4 merge (|diff| 3.5%, CI overlap). Judgment
#     note: code 6 also pairwise-merges with code 2 (|diff| 3.6%) — rejected
#     as spurious chaining: against the reference class 0 the einfuehrungs-
#     woche effect is 5.8% away (above the threshold) and outside the
#     teaching cluster's CI, while projektwoche/einfuehrungswoche are both
#     one-week calendar specials; the v1 ladder showed real signal in
#     special weeks (project week -1.67 SIG seed-robust).
#
# The map is frozen from iter4-v2's first training run on; it never changes
# after results are known (that would be test-set selection).
# --------------------------------------------------------------------------- #
STATUS_UNIFY = {
    0: "teaching",
    1: "teaching",
    2: "teaching",
    3: "break",
    4: "special",
    5: "break",
    6: "special",
}
STATUS_LEVELS = ("teaching", "break", "special")


def resolve_status_codes(dates, calendar=None) -> pd.Series:
    """Raw status code (int 0-6) per date, priority-resolved.

    ``dates`` is any pandas-convertible sequence of target days; the return
    value is a Series aligned to the input's index. A day matching several
    codes keeps the highest-priority code (:data:`RAW_STATUS_PRIORITY`); a
    covered day matching no interval resolves to :data:`UNMAPPED_CODE` (5).
    Unparseable dates or dates outside the calendar's covered range raise
    :class:`SystemExit` (hard-failure policy, same as gbcalendar).
    """
    if calendar is None:
        calendar = load_semesterstatus()
    if isinstance(dates, pd.Series):
        raw = dates
    else:
        raw = pd.Series(list(dates))
    parsed = pd.to_datetime(raw, errors="coerce")
    if parsed.isna().any():
        bad = raw[parsed.isna()].tolist()
        raise SystemExit(
            f"semesterstatus: unparseable target date(s): {bad[:5]} "
            f"(+{max(len(bad) - 5, 0)} more)"
        )
    parsed = parsed.dt.normalize()

    out_of_range = (parsed < calendar.coverage_start) | (
        parsed > calendar.coverage_end
    )
    if out_of_range.any():
        bad = sorted({d.date().isoformat() for d in parsed[out_of_range]})
        raise SystemExit(
            "semesterstatus: target date(s) outside the calendar's covered "
            f"range {calendar.coverage_start.date()} .. "
            f"{calendar.coverage_end.date()}: {bad[:5]}"
            f" (+{max(len(bad) - 5, 0)} more)"
        )

    # assign lowest priority first so higher-priority codes overwrite
    codes = pd.Series(UNMAPPED_CODE, index=raw.index, dtype="int64")
    for code in reversed(RAW_STATUS_PRIORITY):
        for lo, hi in calendar.intervals_by_code.get(code, []):
            mask = (parsed >= lo) & (parsed <= hi)
            codes[mask] = code
    return codes


def unified_status(dates, calendar=None) -> pd.Series:
    """The single categorical feature value per date (status level string).

    Composition of :func:`resolve_status_codes` and :data:`STATUS_UNIFY`;
    hard-fails (never NaN) on a raw code absent from the map (a future
    canonical schema extension must extend the map explicitly).
    """
    codes = resolve_status_codes(dates, calendar)
    unknown = sorted(set(codes.unique()) - set(STATUS_UNIFY))
    if unknown:
        raise SystemExit(
            f"semesterstatus: raw code(s) {unknown} absent from STATUS_UNIFY "
            "— extend the unification map explicitly"
        )
    return codes.map(STATUS_UNIFY)


def build_iter4v2_features(mensa: pd.DataFrame) -> pd.DataFrame:
    """Build the iter4-v2 feature table (iter2 features + semester status).

    Same call convention as the other registry builders: takes the loaded
    mensa frame, returns one row per prediction unit with the frozen
    iteration-2 columns plus the single ``semester_status`` categorical
    joined on the target day. The status is a pure function of the date,
    known a year in advance, so cutoff legality of the iteration-2 table is
    preserved. A date outside the canonical calendar range is a hard
    pipeline error; the returned frame has no missing status values.
    """
    base = build_iter2_features(mensa)
    calendar = load_semesterstatus()
    status = unified_status(base["date"], calendar)

    joined = base.assign(**{STATUS_FEATURE: status.astype("object")})
    missing = [c for c in (STATUS_FEATURE,) if c not in joined.columns]
    if missing:
        raise SystemExit(f"internal error: status column missing: {missing}")
    if joined[STATUS_FEATURE].isna().any():
        raise SystemExit("internal error: semester status contains missing values")
    unknown_levels = sorted(set(joined[STATUS_FEATURE].unique()) - set(STATUS_LEVELS))
    if unknown_levels:
        raise SystemExit(
            f"internal error: unknown status level(s): {unknown_levels}"
        )
    return joined
