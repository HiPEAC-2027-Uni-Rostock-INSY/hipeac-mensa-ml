"""Iteration-4 feature layer: iteration-3 features + academic-calendar group.

Iteration 4 (sections
"Features" and "Implementation") appends exactly one new feature group to the
frozen iteration-3 column set — **academic-calendar phase and holiday-distance
features**, pure calendar derivations with no new external data source. Both
inputs already exist in the repo and are canonicalized into a single artifact,
``data/canonical/semesterstatus.json`` (schema v1), produced by the
``src/data-processing/semesterstatus`` generator and joined by the GB layer on
the target day ``X``. The GB layer never imports the raw module directly.

The iteration-3 builder in :mod:`gbembed` is frozen and imported unchanged;
this module only loads the canonical calendar artifact, validates it, and
appends the six calendar columns. All six are pure functions of the target day
``X`` computed from published calendars — deterministic and known a year in
advance, hence **cutoff-legal by construction** (stronger than
cutoff-relative features: no dependence on data at all). They apply to all
rows, seen and unseen alike; no gate is needed.

Six appended columns (exact names/semantics as specified for iteration 4):

- ``semester_phase`` — collapsed raw status code:
  ``0 -> lecture``, ``1/2 -> exam``, ``3/5 -> break``, ``4/6 -> special``;
  a day inside coverage matching no interval defaults to ``break``.
- ``phase_days_since_start`` / ``phase_days_to_end`` — position within the
  current phase run, where a run is a maximal sequence of consecutive days
  sharing the same collapsed phase (special weeks split lecture runs, Lehramt
  intervals merge seamlessly into exam runs).
- ``days_since_prev_holiday`` / ``days_to_next_holiday`` — unsigned integer
  day distance to the nearest MV public holiday strictly before / after ``X``,
  capped at :data:`HOLIDAY_CAP` (14) days.
- ``holiday_in_week`` — number of MV public holidays in ``X``'s ISO week.

Hard-failure policy (no silent NaNs / silent defaults): an unreadable or
invalid artifact, an unknown schema version, a missing raw status code used by
the collapse map, malformed intervals, or a target date outside the calendar's
covered range all raise :class:`SystemExit` with a clear message. Coverage is
``min interval start .. max interval end`` across all codes, extended by the
holiday list range.

The calendar computation is a pure function
(:func:`compute_calendar_features`, dates + validated calendar -> feature
frame) separate from the builder (:func:`build_iter4_features`), so it is
unit-testable without any mensa data.

The default artifact path follows the module-family convention
(``REPO_ROOT / "data/..."`` via :data:`gbdata.REPO_ROOT`). For local synthetic
testing only, the environment variable :data:`SEMESTERSTATUS_PATH_ENV` may
point at an alternative artifact; production runs use the default. This module
deliberately imports no CatBoost (the tests run with numpy/pandas only).
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gbdata import REPO_ROOT
from gbembed import build_iter3_features

# artifact contract (iteration 4 design decisions)
SCHEMA_VERSION = "v1"
SEMESTERSTATUS_PATH_ENV = "SEMESTERSTATUS_JSON"
DEFAULT_SEMESTERSTATUS_REL = "data/canonical/semesterstatus.json"
DEFAULT_SEMESTERSTATUS_PATH = REPO_ROOT / DEFAULT_SEMESTERSTATUS_REL

# six appended model-input columns, in registry order
CALENDAR_FEATURES = [
    "semester_phase",
    "phase_days_since_start",
    "phase_days_to_end",
    "days_since_prev_holiday",
    "days_to_next_holiday",
    "holiday_in_week",
]

# decision 3: collapse the 7 raw status codes into 4 phases. The raw codes
# stay in the canonical JSON for provenance.
PHASE_COLLAPSE = {
    0: "lecture",  # Vorlesungszeit
    1: "exam",     # Prüfungszeit
    2: "exam",     # prüfungsfreie Zeit Lehramt (sits inside exam periods)
    3: "break",    # Ferien
    4: "special",  # Projektwoche
    5: "break",    # vorlesungsfrei ohne Prüfungen (also the default)
    6: "special",  # Einführungswoche
}
REQUIRED_CODES = tuple(sorted(PHASE_COLLAPSE))

# Overlap resolution order, highest priority first. This mirrors the
# evaluation order of the raw ``get_semester_status`` function so a day whose
# intervals overlap keeps the source module's meaning (Ferien beats
# Projektwoche beats Vorlesungszeit; Lehramt merges into exam either way).
PHASE_PRIORITY = (3, 4, 0, 2, 1, 6)

DEFAULT_PHASE = "break"
HOLIDAY_CAP = 14


@dataclass(frozen=True)
class AcademicCalendar:
    """Validated calendar artifact plus precomputed daily phase state.

    ``day_index`` covers ``[coverage_start, coverage_end]`` at daily
    frequency; ``phases``, ``run_starts`` and ``run_ends`` are aligned to it.
    """

    intervals_by_code: dict
    holidays: pd.DatetimeIndex
    coverage_start: pd.Timestamp
    coverage_end: pd.Timestamp
    day_index: pd.DatetimeIndex
    phases: np.ndarray
    run_starts: np.ndarray
    run_ends: np.ndarray


def resolve_semesterstatus_path(path=None) -> Path:
    """Artifact path: explicit argument > ``SEMESTERSTATUS_JSON`` > default."""
    if path is not None:
        return Path(path)
    override = os.environ.get(SEMESTERSTATUS_PATH_ENV)
    if override:
        return Path(override)
    return DEFAULT_SEMESTERSTATUS_PATH


def _parse_iso_date(value, context: str) -> pd.Timestamp:
    """Strict ``YYYY-MM-DD`` -> ``Timestamp``; malformed input is fatal."""
    if not isinstance(value, str):
        raise SystemExit(f"{context}: expected an ISO date string, got {value!r}")
    try:
        parsed = pd.Timestamp(value)
    except (ValueError, TypeError):
        raise SystemExit(f"{context}: unparseable ISO date {value!r}")
    if pd.isna(parsed) or parsed.strftime("%Y-%m-%d") != value:
        raise SystemExit(f"{context}: {value!r} is not a canonical YYYY-MM-DD date")
    return parsed.normalize()


def _build_daily_phase(
    intervals_by_code: dict, coverage_start: pd.Timestamp, coverage_end: pd.Timestamp
) -> tuple:
    """Collapse each covered day to a phase and derive its phase-run state.

    Returns ``(day_index, phases, run_starts, run_ends)``. A run is a maximal
    sequence of consecutive days sharing the collapsed phase; positions are
    zero-based integer day offsets from the run start/end.
    """
    day_index = pd.date_range(coverage_start, coverage_end, freq="D")
    phases = pd.Series(index=day_index, dtype="object")

    # assign lowest priority first so higher-priority codes overwrite
    for code in reversed(PHASE_PRIORITY):
        label = PHASE_COLLAPSE[code]
        for lo, hi in intervals_by_code.get(code, []):
            mask = (day_index >= lo) & (day_index <= hi)
            phases[mask] = label
    phase_values = phases.fillna(DEFAULT_PHASE).to_numpy(dtype=object)

    n = len(phase_values)
    run_starts = np.empty(n, dtype=np.int64)
    run_ends = np.empty(n, dtype=np.int64)
    start = 0
    for i in range(1, n + 1):
        if i == n or phase_values[i] != phase_values[start]:
            run_starts[start:i] = start
            run_ends[start:i] = i - 1
            start = i
    return day_index, phase_values, run_starts, run_ends


def load_semesterstatus(path=None) -> AcademicCalendar:
    """Load + validate the canonical calendar artifact.

    Hard-fails (:class:`SystemExit`) on a missing file, a non-object payload,
    an unknown schema version, a missing ``data`` block, a missing raw status
    code used by the collapse map, a malformed interval (wrong shape,
    unparseable date, ``start > end``), a malformed holiday entry, or an empty
    interval set. Returns an :class:`AcademicCalendar` with the daily phase
    state precomputed once.
    """
    artifact_path = resolve_semesterstatus_path(path)
    if not artifact_path.exists():
        raise SystemExit(
            f"semesterstatus artifact not found: {artifact_path} — generate it "
            "with the canonicalizer in src/data-processing/semesterstatus/ "
            "first."
        )

    with open(artifact_path, encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        raise SystemExit(f"{artifact_path}: top-level JSON is not an object")

    schema_version = payload.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise SystemExit(
            f"{artifact_path}: schema_version {schema_version!r} != "
            f"expected {SCHEMA_VERSION!r}"
        )

    data = payload.get("data")
    if not isinstance(data, dict):
        raise SystemExit(f"{artifact_path}: missing/invalid 'data' object")

    status_entries = data.get("semesterstatus")
    if not isinstance(status_entries, list):
        raise SystemExit(
            f"{artifact_path}: data.semesterstatus is missing or not a list"
        )

    intervals_by_code = {}
    seen_codes = set()
    for index, entry in enumerate(status_entries):
        context = f"{artifact_path}: data.semesterstatus[{index}]"
        if not isinstance(entry, dict):
            raise SystemExit(f"{context}: entry is not an object")
        code = entry.get("code")
        if not isinstance(code, int) or isinstance(code, bool):
            raise SystemExit(f"{context}: 'code' must be an integer, got {code!r}")
        if code in seen_codes:
            raise SystemExit(f"{context}: duplicate code {code}")
        seen_codes.add(code)
        intervals = entry.get("intervals")
        if not isinstance(intervals, list):
            raise SystemExit(f"{context}: 'intervals' must be a list")
        parsed_intervals = []
        for j, interval in enumerate(intervals):
            ictx = f"{context}.intervals[{j}]"
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise SystemExit(
                    f"{ictx}: expected a [start, end] pair, got {interval!r}"
                )
            start = _parse_iso_date(interval[0], ictx)
            end = _parse_iso_date(interval[1], ictx)
            if start > end:
                raise SystemExit(
                    f"{ictx}: interval start {interval[0]} is after end "
                    f"{interval[1]}"
                )
            parsed_intervals.append((start, end))
        intervals_by_code[code] = parsed_intervals

    missing_codes = [c for c in REQUIRED_CODES if c not in intervals_by_code]
    if missing_codes:
        raise SystemExit(
            f"{artifact_path}: semesterstatus is missing raw code(s) used by "
            f"the phase collapse: {missing_codes}"
        )

    holidays_raw = data.get("feiertage")
    if not isinstance(holidays_raw, list):
        raise SystemExit(f"{artifact_path}: data.feiertage is missing or not a list")
    holidays = []
    for index, entry in enumerate(holidays_raw):
        context = f"{artifact_path}: data.feiertage[{index}]"
        if not isinstance(entry, dict):
            raise SystemExit(f"{context}: entry is not an object")
        if "date" not in entry:
            raise SystemExit(f"{context}: missing 'date'")
        holidays.append(_parse_iso_date(entry["date"], context))
    holiday_index = pd.DatetimeIndex(sorted(set(holidays)))

    interval_starts = [lo for ivs in intervals_by_code.values() for lo, _ in ivs]
    interval_ends = [hi for ivs in intervals_by_code.values() for _, hi in ivs]
    if not interval_starts:
        raise SystemExit(f"{artifact_path}: no semesterstatus intervals at all")
    coverage_start = min(interval_starts)
    coverage_end = max(interval_ends)
    if len(holiday_index):
        coverage_start = min(coverage_start, holiday_index.min())
        coverage_end = max(coverage_end, holiday_index.max())

    day_index, phases, run_starts, run_ends = _build_daily_phase(
        intervals_by_code, coverage_start, coverage_end
    )
    return AcademicCalendar(
        intervals_by_code=intervals_by_code,
        holidays=holiday_index,
        coverage_start=coverage_start,
        coverage_end=coverage_end,
        day_index=day_index,
        phases=phases,
        run_starts=run_starts,
        run_ends=run_ends,
    )


def _holiday_distances(
    dates: pd.DatetimeIndex, holidays: pd.DatetimeIndex
) -> tuple:
    """(days_since_prev, days_to_next), unsigned and capped at ``HOLIDAY_CAP``.

    ``prev`` is the nearest holiday strictly before each date; ``next`` the
    nearest strictly after. When no holiday exists in that direction the
    distance is the cap (14) — coverage is extended over the holiday range, so
    this only happens at the extreme edges.
    """
    x = dates.to_numpy(dtype="datetime64[D]")
    if len(holidays) == 0:
        cap = np.full(len(x), HOLIDAY_CAP, dtype=np.int64)
        return cap, cap.copy()

    h = holidays.to_numpy(dtype="datetime64[D]")
    prev_pos = h.searchsorted(x, side="left") - 1
    next_pos = h.searchsorted(x, side="right")

    prev_ok = prev_pos >= 0
    prev_idx = np.clip(prev_pos, 0, len(h) - 1)
    prev_days = (x - h[prev_idx]).astype("timedelta64[D]").astype(np.int64)
    since_prev = np.where(prev_ok, prev_days, HOLIDAY_CAP)

    next_ok = next_pos < len(h)
    next_idx = np.clip(next_pos, 0, len(h) - 1)
    next_days = (h[next_idx] - x).astype("timedelta64[D]").astype(np.int64)
    to_next = np.where(next_ok, next_days, HOLIDAY_CAP)

    return (
        np.minimum(since_prev, HOLIDAY_CAP).astype(np.int64),
        np.minimum(to_next, HOLIDAY_CAP).astype(np.int64),
    )


def compute_calendar_features(dates, calendar: AcademicCalendar) -> pd.DataFrame:
    """Pure calendar feature frame for ``dates`` (no mensa data involved).

    ``dates`` is any pandas-convertible sequence of target days ``X``;
    returns a frame with :data:`CALENDAR_FEATURES` and the same index as the
    input. Any date outside ``[calendar.coverage_start,
    calendar.coverage_end]`` (or unparseable/NaT) raises :class:`SystemExit` —
    never a silent default. Every returned value is non-null.
    """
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

    positions = calendar.day_index.get_indexer(pd.DatetimeIndex(parsed))
    if (positions < 0).any():
        raise SystemExit("semesterstatus: internal index lookup failed")

    since_prev, to_next = _holiday_distances(
        pd.DatetimeIndex(parsed), calendar.holidays
    )

    week_counts = {}
    for holiday in calendar.holidays:
        iso = holiday.isocalendar()
        key = (int(iso[0]), int(iso[1]))
        week_counts[key] = week_counts.get(key, 0) + 1
    holiday_in_week = np.array(
        [week_counts.get((int(d.isocalendar()[0]), int(d.isocalendar()[1])), 0)
         for d in parsed],
        dtype=np.int64,
    )

    features = pd.DataFrame(
        {
            "semester_phase": calendar.phases[positions],
            "phase_days_since_start": (positions - calendar.run_starts[positions]),
            "phase_days_to_end": (calendar.run_ends[positions] - positions),
            "days_since_prev_holiday": since_prev,
            "days_to_next_holiday": to_next,
            "holiday_in_week": holiday_in_week,
        },
        index=raw.index,
    )
    for column in ("phase_days_since_start", "phase_days_to_end"):
        features[column] = features[column].astype(np.int64)
    return features[CALENDAR_FEATURES]


def build_iter4_features(mensa: pd.DataFrame) -> pd.DataFrame:
    """Build the iteration-4 feature table (iteration-3 features + calendar).

    Same call convention as the other registry builders: takes the loaded
    mensa frame and returns one row per prediction unit with the frozen
    iteration-3 columns plus the six calendar columns joined on the target
    day. The calendar is a pure function of the date, known a year in advance,
    so cutoff legality of the iteration-3 table is preserved. A date outside
    the canonical calendar range is a hard pipeline error; the returned frame
    has no missing calendar values.
    """
    base = build_iter3_features(mensa)
    calendar = load_semesterstatus()
    calendar_features = compute_calendar_features(base["date"], calendar)

    joined = pd.concat([base, calendar_features], axis=1)
    missing = [c for c in CALENDAR_FEATURES if c not in joined.columns]
    if missing:
        raise SystemExit(f"internal error: calendar columns missing: {missing}")
    if joined[CALENDAR_FEATURES].isna().any().any():
        raise SystemExit("internal error: calendar features contain missing values")
    return joined
